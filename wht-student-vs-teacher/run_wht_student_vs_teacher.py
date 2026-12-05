"""Benchmark a dual-view student, six teachers, and YOLO11n-seg plus six teachers."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


TRAITS = ("Ratio", "Density", "Texture", "Compactness", "Yellowness", "Awn")
WARMUP = 10
REPEATS = {"cuda": 50, "cpu": 20}


def load_source(path):
    spec = spec_from_file_location("wht_benchmark_models", path)
    if spec is None or spec.loader is None:
        raise ValueError("--model-source must be a Python file")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_state(model, checkpoint, torch):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Expected FP32 model parameters")
    return model.eval()


def model_size(model, path):
    return {"bytes": path.stat().st_size, "parameters": sum(p.numel() for p in model.parameters())}


def inputs(source, top, side, torch, cv2, np, image_api):
    _, transform = source.build_transforms(augment="v2", img_size=224)
    views = []
    for path in (top, side):
        with image_api.open(path) as image:
            w, h = image.size
            if min(w, h) < 1024:
                raise ValueError("Both views need a 1024×1024 centre crop")
            left, upper = (w - 1024) // 2, (h - 1024) // 2
            patch = image.convert("RGB").crop((left, upper, left + 1024, upper + 1024))
            views.append(transform(patch).unsqueeze(0))
    if any(tensor.shape != (1, 3, 224, 224) or tensor.dtype != torch.float32 for tensor in views):
        raise ValueError("The supplied eval transform must produce a 3×224×224 FP32 tensor")
    bgr = cv2.imdecode(np.fromfile(side, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode side-view image")
    return torch.cat(views, dim=-1).contiguous(), views[1].contiguous(), bgr


def stats(samples, np):
    mean = float(np.mean(samples))
    return {"n": len(samples), "p50_ms": float(np.percentile(samples, 50)),
            "p95_ms": float(np.percentile(samples, 95)), "mean_ms": mean,
            "std_population_ms": float(np.std(samples)), "throughput_samples_s": 1000 / mean}


def measure(device, student, teachers, yolo_class, yolo_weights, tensors, classes, torch, np):
    combined, side, bgr = tensors
    combined, side = combined.to(device), side.to(device)
    student.to(device)
    for teacher in teachers:
        teacher.to(device)
    yolo = yolo_class(str(yolo_weights), task="segment")

    def sync():
        if device == "cuda":
            torch.cuda.synchronize(device)

    def segment():
        return yolo.predict(
            source=bgr, device="0" if device == "cuda" else "cpu", imgsz=1280, rect=True,
            conf=0.1, iou=0.7, max_det=300, half=False, augment=False, verbose=False,
            save=False, save_txt=False, show=False,
        )[0]

    def teach():
        return [teacher(side) for teacher in teachers]

    with torch.inference_mode():
        segment()
        network = yolo.predictor.model.model
        shapes = []

        def record_shape(_module, arguments):
            tensor = arguments[0]
            if tensor.dtype != torch.float32 or tensor.device.type != device:
                raise ValueError("Unexpected precision or device in YOLO forward")
            shapes.append(list(tensor.shape))

        hook = network.register_forward_pre_hook(record_shape)
        try:
            detection = segment()
        finally:
            hook.remove()
        if len(shapes) != 1 or network.yaml.get("scale") != "n":
            raise ValueError("Expected one YOLO11n-seg model forward")
        logits, traits, projections = student(combined)
        teacher_outputs = teach()
        expected = [(1, 1)] * 5 + [(1, 2)]
        if (logits.shape != (1, classes) or [tuple(x.shape) for x in traits] != expected
                or [tuple(x.shape) for x in teacher_outputs] != expected
                or [tuple(x.shape) for x in projections] != [(1, 512)] * 6):
            raise ValueError("Unexpected student or teacher output contract")
        for output in (logits, *traits, *projections, *teacher_outputs):
            if output.dtype != torch.float32 or not bool(torch.isfinite(output).all()):
                raise ValueError("Expected finite FP32 outputs")
        instances = len(detection.boxes)
        if instances and (detection.masks is None or len(detection.masks.data) != instances):
            raise ValueError("Unexpected segmentation output")
        output_checks = {
            "student_classifier_shape": list(logits.shape),
            "student_trait_shapes": [list(t.shape) for t in traits],
            "student_projection_shapes": [list(t.shape) for t in projections],
            "teacher_shapes": [list(t.shape) for t in teacher_outputs],
            "yolo_detected_instances": instances,
            "yolo_mask_tensor_shape": list(detection.masks.data.shape) if instances else None,
        }
        del detection, logits, traits, projections, teacher_outputs

        chains = ("A", "B1", "B2")
        times = {chain: [] for chain in chains}
        stages = {"yolo": [], "teachers": []}
        for index in range(WARMUP + REPEATS[device]):
            offset = index % len(chains)
            for chain in chains[offset:] + chains[:offset]:
                sync()
                start = perf_counter_ns()
                if chain == "A":
                    student(combined)
                elif chain == "B1":
                    teach()
                else:
                    segment()
                    sync()
                    yolo_ms = (perf_counter_ns() - start) / 1e6
                    teacher_start = perf_counter_ns()
                    teach()
                sync()
                end = perf_counter_ns()
                if index >= WARMUP:
                    times[chain].append((end - start) / 1e6)
                    if chain == "B2":
                        stages["yolo"].append(yolo_ms)
                        stages["teachers"].append((end - teacher_start) / 1e6)

    result = {chain: stats(values, np) for chain, values in times.items()}
    result["B2"]["stages"] = {stage: stats(values, np) for stage, values in stages.items()}
    student_ms = result["A"]["p50_ms"]
    result["comparisons"] = {
        chain: {"student_speedup_x": result[chain]["p50_ms"] / student_ms,
                "student_latency_reduction_pct": 100 * (1 - student_ms / result[chain]["p50_ms"])}
        for chain in ("B1", "B2")
    }
    result["output_checks"] = output_checks
    result["yolo_model"] = {"actual_input_nchw": shapes[0], "fused_eval": bool(network.is_fused()),
                            "parameters": sum(p.numel() for p in network.parameters()), "scale": "n"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", type=Path, required=True, help="Trusted WHT model factory module")
    parser.add_argument("--student-weights", type=Path, required=True)
    parser.add_argument("--teacher-weights", type=Path, nargs=6, required=True,
                        help="Checkpoints in Ratio Density Texture Compactness Yellowness Awn order")
    parser.add_argument("--yolo-weights", type=Path, required=True, help="Trusted YOLO11n-seg checkpoint")
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--side", type=Path, required=True)
    parser.add_argument("--classes", type=int, default=38)
    parser.add_argument("--device", choices=("cuda", "cpu", "both"), default="both")
    parser.add_argument("--out", type=Path, required=True, help="Path for the summary JSON")
    args = parser.parse_args()
    for path in [args.model_source, args.student_weights, *args.teacher_weights,
                 args.yolo_weights, args.top, args.side]:
        if not path.is_file():
            parser.error(f"Input must be an existing file ({path.name})")

    import cv2
    import numpy as np
    from PIL import Image
    import torch

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    devices = ("cuda", "cpu") if args.device == "both" else (args.device,)
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu to measure CPU only.")

    sys.dont_write_bytecode = True
    source = load_source(args.model_source)
    student = load_state(source.build_deit_multi_distilled(
        args.classes, list(TRAITS), "deit_base_distilled_patch16_224",
    ), args.student_weights, torch)
    student_meta = model_size(student, args.student_weights)
    projection = sum(p.numel() for p in student.dist_fc.parameters())
    student_meta.update(distillation_projection_parameters=projection,
                        prediction_module_parameters=student_meta["parameters"] - projection)
    teachers = [load_state(source.build_resnet18_teacher(trait), path, torch)
                for trait, path in zip(TRAITS, args.teacher_weights, strict=True)]
    teacher_meta = [model_size(model, path) for model, path in zip(teachers, args.teacher_weights, strict=True)]
    b1 = {field: sum(row[field] for row in teacher_meta) for field in ("bytes", "parameters")}
    tensors = inputs(source, args.top, args.side, torch, cv2, np, Image)

    with TemporaryDirectory(prefix="wht-benchmark-") as settings:
        os.environ["YOLO_CONFIG_DIR"] = settings
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        import ultralytics

        original = ultralytics.YOLO(str(args.yolo_weights), task="segment")
        yolo_meta = model_size(original.model, args.yolo_weights)
        del original
        benchmarks = {device: measure(device, student, teachers, ultralytics.YOLO,
                                     args.yolo_weights, tensors, args.classes, torch, np)
                      for device in devices}

    b2 = {key: b1[key] + yolo_meta[key] for key in b1}
    report = {"software": {"torch": torch.__version__, "ultralytics": ultralytics.__version__},
              "protocol": {"warmup_per_chain": WARMUP, "measured_iterations_per_chain": REPEATS,
                           "cpu_intra_op_threads": 8, "cpu_inter_op_threads": 1,
                           "torch_tensor_precision": "float32", "batch": 1, "amp": False,
                           "tf32_matmul": False, "tf32_cudnn": False},
              "models": {"A": student_meta, "B1": b1, "B2": b2, "yolo": yolo_meta},
              "benchmarks": benchmarks}
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
