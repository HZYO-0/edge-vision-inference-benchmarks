"""Compare a T04 joint ONNX graph with serial pre-gate single-task subgraphs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


TILE = 640
LEAF = 988
WARMUP = 5
REPEATS = 5
COLD_RUNS = 3


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def stats(values, np):
    return {"n": len(values), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)), "mean_ms": mean(values),
            "std_population_ms": pstdev(values)}


def open_session(path, device, ort, profile=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        providers.insert(0, ("CUDAExecutionProvider", {
            "device_id": 0, "use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": 1, "cudnn_conv_use_max_workspace": 0,
            "arena_extend_strategy": "kSameAsRequested",
        }))
    source = path if isinstance(path, bytes) else str(path)
    session = ort.InferenceSession(source, sess_options=options, providers=providers)
    expected = providers[0][0] if device == "cuda" else providers[0]
    if session.get_providers()[0] != expected:
        raise RuntimeError(f"Requested {expected}, got {session.get_providers()}")
    session.disable_fallback()
    return session


def extract_models(model, directory, onnx):
    """Export each pre-gate tensor and its backward dependency closure."""
    helper = onnx.helper
    graph = model.graph
    nodes = list(graph.node)
    producers = {output: node for node in nodes for output in node.output if output}
    specs = {
        "seg": ("/cgam_model/seg_head/conv2/Conv_output_0", "seg_logits", [1, 5, TILE, TILE]),
        "density": ("/cgam_model/Resize_output_0", "density_map", [1, TILE, TILE]),
    }
    files, metadata, reference = {}, {}, {}
    encoder_nodes = []
    for task, (boundary, name, shape) in specs.items():
        final = onnx.NodeProto()
        if task == "seg":
            edge, tensor_name = "standalone_seg_size", "size"
            final.CopyFrom(producers[name])
            final.input[0] = boundary
            final.input[3] = edge
            final.name = "standalone_seg_resize"
            dimensions = shape
        else:
            edge, tensor_name = "standalone_squeeze_axis", "axis"
            final = helper.make_node("Squeeze", [boundary, edge], [name], name="standalone_density_squeeze")
            dimensions = [1]
        final.output[0] = f"standalone_{name}"
        constant = helper.make_node("Constant", [], [edge], name=edge, value=helper.make_tensor(
            tensor_name, onnx.TensorProto.INT64, [len(dimensions)], dimensions,
        ))
        reference[task] = final.output[0]
        graph.node.extend([constant, final])
        graph.output.append(helper.make_tensor_value_info(final.output[0], onnx.TensorProto.FLOAT, shape))

        selected, needed = set(), set()
        pending = list(final.input)
        while pending:
            tensor = pending.pop()
            if not tensor or tensor in needed:
                continue
            needed.add(tensor)
            if tensor in producers:
                node = producers[tensor]
                selected.add(node.name)
                pending.extend(node.input)
        if any("refiner_sd" in node or "d2s_output" in node for node in selected):
            raise ValueError(f"{task} still depends on the joint gate")
        encoder_nodes.append({node for node in selected if "/encoder/" in node})
        final.output[0] = name
        standalone = helper.make_graph(
            [n for n in nodes if n.name in selected] + [constant, final],
            f"T04_independent_{task}", list(graph.input),
            [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)],
            [weight for weight in graph.initializer if weight.name in needed],
        )
        exported = helper.make_model(standalone, opset_imports=list(model.opset_import),
                                     ir_version=model.ir_version, producer_name="stb_t04_cost_benchmark")
        onnx.checker.check_model(exported)
        path = directory / f"{task}.onnx"
        onnx.save(exported, path)
        files[task] = path
        metadata[task] = model_metadata(exported, path, onnx)
    if not encoder_nodes[0] or encoder_nodes[0] != encoder_nodes[1]:
        raise ValueError("The subgraphs do not share an encoder topology")
    onnx.checker.check_model(model)
    return files, metadata, reference


def model_metadata(model, path, onnx):
    weights = model.graph.initializer
    if any(w.data_type != onnx.TensorProto.FLOAT or w.data_location != onnx.TensorProto.DEFAULT for w in weights):
        raise ValueError("Expected embedded FP32 initialisers")
    return {"bytes": path.stat().st_size, "initializer_count": len(weights),
            "parameter_elements_deployed": sum(math.prod(w.dims) for w in weights),
            "onnx_opset": next(op.version for op in model.opset_import if not op.domain)}


def prepare(rgb, np):
    means = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (rgb.astype(np.float32) / 255 - means) / stds
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def run_tile(sessions, data):
    feed = {"input": data}
    if len(sessions) == 1:
        return sessions[0].run(None, feed), ()
    start = perf_counter_ns()
    seg, = sessions[0].run(None, feed)
    seg_ms = elapsed(start)
    start = perf_counter_ns()
    density, = sessions[1].run(None, feed)
    return (seg, density), (seg_ms, elapsed(start))


def run_leaf(sessions, rgb, regions, gaussian, np):
    logits = np.zeros((5, LEAF, LEAF), dtype=np.float32)
    density = np.zeros((LEAF, LEAF), dtype=np.float32)
    weights = np.zeros_like(density)
    for rows, cols in regions:
        (seg, den), _ = run_tile(sessions, prepare(rgb[rows, cols], np))
        logits[:, rows, cols] += seg[0] * gaussian
        density[rows, cols] += den[0] * gaussian
        weights[rows, cols] += gaussian
    return np.argmax(logits, axis=0).astype(np.uint8), density / np.maximum(weights, 1e-6)


def measure(device, groups, rgb, regions, tiles, directory, np, ort):
    if device == "cuda":
        ort.preload_dlls()
    diagonal = np.linspace(-1, 1, TILE) ** 2
    gaussian = (0.9 * np.exp(-(diagonal[:, None] + diagonal) / (2 * 0.25 ** 2)) + 0.1).astype(np.float32)
    measurements = {}
    for name, paths in groups.items():
        sessions = [open_session(path, device, ort) for path in paths]
        for i in range(WARMUP):
            run_tile(sessions, tiles[i % len(tiles)])
        tile_times, serial_stages = [], []
        for _ in range(REPEATS):
            for tile in tiles:
                start = perf_counter_ns()
                outputs, stages = run_tile(sessions, tile)
                tile_times.append(elapsed(start))
                if stages:
                    serial_stages.append(stages)
                if [x.shape for x in outputs] != [(1, 5, TILE, TILE), (1, TILE, TILE)]:
                    raise ValueError("Unexpected segmentation/density shapes")
                if not all(np.isfinite(x).all() for x in outputs):
                    raise ValueError("Non-finite model output")
        for _ in range(WARMUP):
            run_leaf(sessions, rgb, regions, gaussian, np)
        leaf_times = []
        for _ in range(REPEATS):
            start = perf_counter_ns()
            run_leaf(sessions, rgb, regions, gaussian, np)
            leaf_times.append(elapsed(start))
        measurements[name] = {"tile": stats(tile_times, np), "whole_leaf": stats(leaf_times, np)}
        if serial_stages:
            measurements[name]["tile_stages"] = {
                stage: stats(values, np)
                for stage, values in zip(("seg", "density"), zip(*serial_stages), strict=True)
            }
        del sessions

    cold = {name: [] for name in groups}
    for repeat in range(COLD_RUNS):
        order = list(groups) if repeat % 2 == 0 else list(reversed(groups))
        for name in order:
            result = subprocess.check_output([
                sys.executable, "-B", str(Path(__file__).resolve()), "--cold-child", device,
                *(str(path) for path in groups[name]),
            ], text=True)
            cold[name].append(float(result.strip().splitlines()[-1]))
    for name, times in cold.items():
        measurements[name]["cold_load"] = stats(times, np)

    measurements["comparisons"] = {}
    for mode in ("tile", "whole_leaf", "cold_load"):
        joint = measurements["joint"][mode]["p50_ms"]
        serial = measurements["serial"][mode]["p50_ms"]
        measurements["comparisons"][mode] = {
            "speedup": serial / joint, "reduction_pct": 100 * (1 - joint / serial),
        }

    if device == "cuda":
        measurements["executed_nodes_by_provider"] = {}
        for name, path in zip(("joint", "seg", "density"), groups["joint"] + groups["serial"], strict=True):
            profiled = open_session(path, device, ort, directory / name)
            profiled.run(None, {"input": tiles[0]})
            events = json.loads(Path(profiled.end_profiling()).read_text(encoding="utf-8"))
            providers = Counter(event.get("args", {}).get("provider") for event in events)
            providers.pop(None, None)
            if not providers["CUDAExecutionProvider"]:
                raise RuntimeError(f"No CUDA node executed in the {name} graph")
            measurements["executed_nodes_by_provider"][name] = dict(providers)
            del profiled
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-model", type=Path)
    parser.add_argument("--leaf", type=Path, help="External 988×988 RGB leaf image")
    parser.add_argument("--device", choices=("cuda", "cpu", "both"), default="both")
    parser.add_argument("--out", type=Path, help="Path for the summary JSON")
    parser.add_argument("--cold-child", choices=("cuda", "cpu"), help=argparse.SUPPRESS)
    parser.add_argument("models", nargs="*", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cold_child:
        import onnxruntime as ort

        if args.cold_child == "cuda":
            ort.preload_dlls()
        start = perf_counter_ns()
        sessions = [open_session(path, args.cold_child, ort) for path in args.models]
        print(elapsed(start))
        del sessions
        return
    if not all((args.joint_model, args.leaf, args.out)) or args.models:
        parser.error("--joint-model, --leaf and --out are required")

    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image

    with Image.open(args.leaf) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (LEAF, LEAF, 3):
        parser.error(f"--leaf must be {LEAF}×{LEAF} pixels")
    offset = LEAF - TILE
    regions = [(slice(y, y + TILE), slice(x, x + TILE)) for y in (0, offset) for x in (0, offset)]
    tiles = [prepare(rgb[rows, cols], np) for rows, cols in regions]
    devices = ("cuda", "cpu") if args.device == "both" else (args.device,)

    with TemporaryDirectory(prefix="stb-benchmark-") as temp:
        directory = Path(temp)
        model = onnx.load(args.joint_model)
        joint = model_metadata(model, args.joint_model, onnx)
        files, subtasks, reference = extract_models(model, directory, onnx)
        diagnostic = open_session(model.SerializeToString(), "cpu", ort)
        del model
        expected = diagnostic.run(list(reference.values()), {"input": tiles[0]})
        del diagnostic
        errors = {}
        for (task, path), ref in zip(files.items(), expected, strict=True):
            session = open_session(path, "cpu", ort)
            actual, = session.run(None, {"input": tiles[0]})
            np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-4)
            errors[task] = float(np.max(np.abs(actual - ref)))
            del session
        groups = {"joint": [args.joint_model], "serial": list(files.values())}
        benchmarks = {device: measure(device, groups, rgb, regions, tiles, directory, np, ort)
                      for device in devices}

    serial = {field: sum(item[field] for item in subtasks.values()) for field in
              ("bytes", "parameter_elements_deployed")}
    report = {"software": {"onnxruntime": ort.__version__, "onnx": onnx.__version__},
              "reference_max_abs_error": errors, "models": {"joint": joint, **subtasks, "serial": serial},
              "protocol": {"warmup_per_mode": WARMUP, "tile_repeats": REPEATS * len(tiles),
                           "whole_leaf_repeats": REPEATS, "cold_load_fresh_processes": COLD_RUNS,
                           "cpu_intra_op_threads": 8, "cpu_inter_op_threads": 1},
              "benchmarks": benchmarks}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
