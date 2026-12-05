"""Collect or summarise the YQM Android comparison with an external benchmark APK."""

import argparse
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, stdev
import subprocess
import time
from zipfile import ZipFile


PACKAGE = "local.yqm.oldbench"
CONFIGS = (("ssd", 4), ("yolov5", 1), ("yolov5", 4), ("ncnn800", 4))
MODEL_ASSETS = {
    "ssd_model": "detect.tflite",
    "yolov5_model": "best.tflite",
    "ncnn_param": "yolov10.ncnn.param",
    "ncnn_weights": "yolov10.ncnn.bin",
    "labels": "label_xm.txt",
}
WARMUP = 5
REPEATS = 30


def timings(values):
    ordered = sorted(values)
    if len(ordered) != REPEATS or any(not math.isfinite(x) or x < 0 for x in ordered):
        raise ValueError("Expected 30 finite, non-negative measurements per group")
    return {
        "p50": median(ordered), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "mean": fmean(ordered), "std": stdev(ordered),
    }


def parse_meminfo(text, pid):
    if not re.search(rf"(?m)^\*\* MEMINFO in pid {pid} \[{re.escape(PACKAGE)}\] \*\*\s*$", text):
        raise ValueError("No live process snapshot for this group")
    fields = {"total_pss_kib": "TOTAL", "native_heap_pss_kib": "Native Heap",
              "dalvik_heap_pss_kib": "Dalvik Heap"}
    result = {}
    for key, label in fields.items():
        match = re.search(rf"(?m)^\s*{label}\s+(\d+)", text)
        if match is None:
            raise ValueError(f"Missing memory field {key}")
        result[key] = int(match[1])
    return result


def public_summary(build, sizes, frames, loads):
    """Project only timings, settings and aggregate counts into the public schema."""
    sample_names = list(dict.fromkeys(group["sample"] for group in frames))
    expected_frames = set(product(sample_names, CONFIGS))
    actual_frames = {(g["sample"], (g["engine"], g["threads"])) for g in frames}
    if len(sample_names) != 3 or len(frames) != 12 or actual_frames != expected_frames:
        raise ValueError("Incomplete 3-image by 4-config matrix")
    if len(loads) != 4 or {(g["engine"], g["threads"]) for g in loads} != set(CONFIGS):
        raise ValueError("Incomplete loading matrix")
    ids = {sample: f"image_{index}" for index, sample in enumerate(sample_names, 1)}
    fields = ("engine", "target_px", "threads")

    def base(group):
        if len(group["warmups"]) != WARMUP:
            raise ValueError("Expected five warm-ups per group")
        return {**{key: group[key] for key in fields}, "thermal_levels": sorted({
            group["thermal_start"], group["thermal_end"],
            *(row["thermal"] for rows in (group["warmups"], group["samples"]) for row in rows),
        })}

    groups = []
    for group in frames:
        keys = ["pre_ms", "forward_ms", "post_ms", "wall_ms"]
        if group["engine"] == "ncnn800":
            keys.extend(["jni_output_ms", "unattributed_ms"])
        rows = group["samples"]
        counts = [row["detections"] for row in rows]
        entry = {
            **base(group), "image": ids[group["sample"]],
            "image_wh": [group["width"], group["height"]],
            "single_load_ms": group["init_ms"],
            "latency_ms": {key: timings([row[key] for row in rows]) for key in keys},
            "detections_min_max": [min(counts), max(counts)],
            "live_memory_kib": {
                **{key: group["dumpsys_meminfo"][key] for key in
                   ("total_pss_kib", "native_heap_pss_kib", "dalvik_heap_pss_kib")},
                **{key: group["after_frames_live_model"][key] for key in
                   ("vm_rss_kib", "vm_hwm_kib")},
            },
        }
        if "raw_model_rows" in rows[0]:
            entry["raw_rows_p50"] = median([row["raw_model_rows"] for row in rows])
            entry["candidates_p50"] = median([row["threshold_candidates"] for row in rows])
        groups.append(entry)
    device = {key: frames[0][key] for key in ("manufacturer", "model", "soc", "abi", "android")}
    if any(any(g[key] != value for key, value in device.items()) for g in frames + loads):
        raise ValueError("The configurations did not execute on the same device profile")
    return {
        "device": device,
        "protocol": {"warmups_per_group": WARMUP, "repeats_per_group": REPEATS,
                     "annotations_available": False, "predecoded_bitmap": "ARGB_8888",
                     "process_per_group": True, "p95_method": "nearest rank"},
        "tflite_build": {key: build[key] for key in (
            "declared_cpu_tflite", "verified_packaged_cpu_tflite",
            "packaged_cpu_so_matches_cached_aar_after_strip",
        )},
        "asset_sizes_bytes": sizes,
        "frames": groups,
        "repeated_loads": [
            {**base(g), "load_ms": timings([row["init_ms"] for row in g["samples"]])} for g in loads
        ],
    }


def replay(capture, meminfo):
    data = json.loads(capture.read_text(encoding="utf-8-sig"))
    frames = data["frame_groups"]
    sections = re.split(r"(?m)^===== (.+?) =====\r?\n", meminfo.read_text(encoding="utf-8-sig"))[1:]
    snapshots = dict(zip(sections[::2], sections[1::2], strict=True))
    if len(snapshots) != len(frames):
        raise ValueError("Wrong number of live process snapshots")
    for group in frames:
        header = f"{group['sample']} {group['engine']} {group['threads']}T"
        if parse_meminfo(snapshots[header], group["pid"]) != group["dumpsys_meminfo"]:
            raise ValueError("Raw capture and meminfo disagree")
    build = data["build"]
    sizes = {key: build["models"][asset]["bytes"] for key, asset in MODEL_ASSETS.items()
             if key in ("ssd_model", "yolov5_model", "ncnn_weights")}
    sizes["ncnn_param"] = build["models"][MODEL_ASSETS["ncnn_weights"]]["param_bytes"]
    return public_summary(build, sizes, frames, data["init_groups"])


def collect(args):
    def adb(*command, check=True):
        return subprocess.run([args.adb, "-s", args.serial, *command], check=check,
                              capture_output=True, encoding="utf-8", timeout=30)

    images = {}
    for spec in args.image:
        asset, sep, path = spec.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", asset) or asset in images:
            raise ValueError("Pass three distinct --image APK_ASSET=FILE mappings")
        images[asset] = Path(path)
    if len(images) != 3 or images.keys() & MODEL_ASSETS.values():
        raise ValueError("Expected three distinct image assets")

    assets = {asset: getattr(args, key) for key, asset in MODEL_ASSETS.items()}
    with ZipFile(args.apk) as archive:
        build = json.loads(archive.read("assets/build.json"))
        if build.get("package") != PACKAGE:
            raise ValueError("APK does not implement the YQM benchmark activity")
        for asset, path in (assets | images).items():
            with path.open("rb") as disk, archive.open(f"assets/{asset}") as bundled:
                if file_digest(disk, "sha256").digest() != file_digest(bundled, "sha256").digest():
                    raise ValueError(f"External input differs from APK asset {asset}")
    sizes = {key: getattr(args, key).stat().st_size for key in MODEL_ASSETS if key != "labels"}
    remote = adb("shell", "pm", "path", PACKAGE).stdout.strip().removeprefix("package:")
    if not re.fullmatch(r"/[A-Za-z0-9_~./=+-]+\.apk", remote):
        raise ValueError("Install the matching single debug APK first")
    with args.apk.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if adb("shell", "sha256sum", remote).stdout.split()[0] != digest:
        raise ValueError("The installed APK differs from the external benchmark APK")

    def group(asset, config, init_only):
        engine, threads = config
        adb("shell", "am", "force-stop", PACKAGE)
        previous = adb("exec-out", "run-as", PACKAGE, "cat", "files/group.json", check=False).stdout
        launch = adb("shell", "am", "start", "-W", "-n", f"{PACKAGE}/.OldBenchActivity",
                     "--es", "engine", engine, "--es", "sample", asset, "--ei", "threads",
                     str(threads), "--ez", "init_only", str(init_only).lower())
        if "Error" in launch.stdout:
            raise RuntimeError("Android refused to launch the benchmark activity")
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            result = adb("exec-out", "run-as", PACKAGE, "cat", "files/group.json", check=False)
            if result.returncode == 0 and result.stdout and result.stdout != previous:
                data = json.loads(result.stdout)
                if "error" in data:
                    raise RuntimeError("The benchmark activity failed. Diagnose its output locally.")
                mode = "init" if init_only else "whole_image"
                if (data["engine"], data["sample"], data["threads"], data["mode"], data["build"]) != (
                        engine, asset, threads, mode, build):
                    raise ValueError("Response does not match the selected group and build")
                if engine != "ncnn800" and data["runtime_version"] != build["verified_packaged_cpu_tflite"]:
                    raise ValueError("Unexpected CPU TFLite version")
                if not init_only:
                    text = adb("shell", "dumpsys", "meminfo", PACKAGE).stdout
                    data["dumpsys_meminfo"] = parse_meminfo(text, data["pid"])
                return data
            time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for {engine} ({threads} threads)")

    frames = [group(asset, config, False) for asset, config in product(images, CONFIGS)]
    loads = [group("none", config, True) for config in CONFIGS]
    return public_summary(build, sizes, frames, loads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("collect", help="Measure with a matching installed benchmark APK")
    record.add_argument("--apk", type=Path, required=True)
    record.add_argument("--serial", required=True, help="ADB selector for the test device")
    record.add_argument("--adb", default="adb")
    record.add_argument("--timeout", type=float, default=95)
    record.add_argument("--image", action="append", required=True, metavar="APK_ASSET=FILE")
    for key in MODEL_ASSETS:
        record.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True)
    archived = commands.add_parser("replay", help="Summarise an existing capture and its meminfo")
    archived.add_argument("--capture", type=Path, required=True)
    archived.add_argument("--meminfo", type=Path, required=True)
    for command in (record, archived):
        command.add_argument("--out", type=Path, required=True, help="Path for the summary JSON")
    args = parser.parse_args()
    summary = collect(args) if args.command == "collect" else replay(args.capture, args.meminfo)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
