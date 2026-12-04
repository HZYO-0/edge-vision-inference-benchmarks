#!/usr/bin/env python3
"""
STB-Diastudio Cross-Platform & Multi-EP ONNX Runtime Benchmark
==============================================================
Self-contained, PyTorch-free benchmark covering:
1. Cold session load & warmup latency
2. 640x640 pure ONNX Runtime tile inference (4 real T04 tiles, P50/P95/Mean/Std)
3. 988x988 whole-leaf 640x640 sliding-window (20% overlap) + Gaussian fusion
   with stage breakdown (preprocess / ORT forward / fusion+count / total)
4. QR detector ONNX single-image inference latency (auto-reads actual file size)
5. Numerical parity vs upstream PyTorch reference tensors & Cross-EP (CUDA vs CPU) parity
6. Host RSS memory & NVIDIA GPU process VRAM footprint

Runs identically on Windows (CUDA / DirectML / CPU), macOS ARM64 (CPU / CoreML), and Linux.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import psutil
from scipy.ndimage import maximum_filter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info = {
                "available": True,
                "name": parts[0],
                "vram_total": parts[1] if len(parts) > 1 else "",
                "driver": parts[2] if len(parts) > 2 else "",
            }
    except Exception:
        pass
    return info


def get_process_vram_mb() -> Optional[float]:
    pid = str(os.getpid())
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid:
                return float(parts[1])
    except Exception:
        return None
    return None


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def preload_windows_cuda() -> None:
    if os.name != "nt":
        return
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        try:
            preload(cuda=True, cudnn=True, msvc=True)
        except Exception:
            pass


def create_gaussian_weight(size: int = 640, sigma: float = 0.25) -> np.ndarray:
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    g = g * 0.9 + 0.1
    return g.astype(np.float32)


def preprocess_rgb(image_rgb: np.ndarray) -> np.ndarray:
    img_float = image_rgb.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    img_chw = np.transpose(img_norm, (2, 0, 1))
    return np.ascontiguousarray(np.expand_dims(img_chw, axis=0), dtype=np.float32)


def count_from_density(density_map: np.ndarray, relative_threshold: float = 0.3) -> int:
    max_val = float(density_map.max())
    min_val = float(density_map.min())
    if max_val - min_val < 1e-6:
        return 0
    threshold = min_val + (max_val - min_val) * relative_threshold
    local_max = maximum_filter(density_map, size=11)
    peaks = (density_map == local_max) & (density_map > threshold)
    return int(np.sum(peaks))


def summarize_ms(values_ms: List[float]) -> Dict[str, float]:
    arr = np.array(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def predict_whole_leaf_timed(
    session: ort.InferenceSession,
    input_name: str,
    image_rgb: np.ndarray,
    gaussian_weight: np.ndarray,
    tile_size: int = 640,
    overlap: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, int, Dict[str, float]]:
    t_total0 = time.perf_counter()
    h, w = image_rgb.shape[:2]
    stride = int(tile_size * (1.0 - overlap))

    seg_votes = np.zeros((5, h, w), dtype=np.float32)
    density_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    pre_ms = 0.0
    fwd_ms = 0.0
    fuse_ms = 0.0
    tile_count = 0

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tile_count += 1
            t0 = time.perf_counter()
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            tile = image_rgb[y_start:y_end, x_start:x_end]
            pad_h = tile_size - tile.shape[0]
            pad_w = tile_size - tile.shape[1]
            if pad_h > 0 or pad_w > 0:
                tile_padded = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            else:
                tile_padded = tile
            inp = preprocess_rgb(tile_padded)
            t1 = time.perf_counter()

            outputs = session.run(None, {input_name: inp})
            t2 = time.perf_counter()

            tile_h, tile_w = tile.shape[:2]
            seg_valid = outputs[0][0, :, :tile_h, :tile_w]
            density_valid = outputs[1][0, :tile_h, :tile_w]
            weight = gaussian_weight[:tile_h, :tile_w]
            seg_votes[:, y_start:y_end, x_start:x_end] += seg_valid * weight
            density_sum[y_start:y_end, x_start:x_end] += density_valid * weight
            weight_sum[y_start:y_end, x_start:x_end] += weight
            t3 = time.perf_counter()

            pre_ms += (t1 - t0) * 1000.0
            fwd_ms += (t2 - t1) * 1000.0
            fuse_ms += (t3 - t2) * 1000.0

    t_post0 = time.perf_counter()
    weight_sum = np.maximum(weight_sum, 1e-6)
    seg_mask = np.argmax(seg_votes, axis=0).astype(np.uint8)
    density_map = density_sum / weight_sum
    count = count_from_density(density_map)
    t_post1 = time.perf_counter()
    fuse_ms += (t_post1 - t_post0) * 1000.0
    total_ms = (t_post1 - t_total0) * 1000.0

    return seg_mask, density_map, count, {
        "tiles": tile_count,
        "preprocess_ms": pre_ms,
        "ort_forward_ms": fwd_ms,
        "fusion_post_ms": fuse_ms,
        "total_ms": total_ms,
    }


def make_session(
    model_path: Path,
    provider: str,
    intra_threads: int = 0,
    coreml_compute_units: str = "CPUAndGPU",
    coreml_cache_dir: Optional[Path] = None,
) -> Tuple[ort.InferenceSession, float, str]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "CPUExecutionProvider":
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
    elif provider == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if provider == "CPUExecutionProvider":
        providers: List[Any] = [provider]
    elif provider == "CoreMLExecutionProvider":
        coreml_opts: Dict[str, Any] = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": coreml_compute_units,
        }
        if coreml_cache_dir is not None:
            coreml_cache_dir.mkdir(parents=True, exist_ok=True)
            coreml_opts["ModelCacheDirectory"] = str(coreml_cache_dir)
        providers = [("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"]
    else:
        providers = [provider, "CPUExecutionProvider"]
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    load_ms = (time.perf_counter() - t0) * 1000.0
    active = sess.get_providers()[0] if sess.get_providers() else provider
    return sess, load_ms, active


def run_profile(
    profile_name: str,
    provider: str,
    intra_threads: int,
    model_path: Path,
    tiles: List[Dict[str, Any]],
    whole_leaf_rgb: np.ndarray,
    whole_leaf_ref: Optional[Dict[str, np.ndarray]],
    tile_warmups: int,
    tile_repeats: int,
    leaf_warmups: int,
    leaf_repeats: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    gc.collect()
    rss_before = get_rss_mb()

    sess, load_ms, active = make_session(model_path, provider, intra_threads)
    if active != provider:
        raise RuntimeError(f"Requested {provider}, but ORT fell back to {active}")

    rss_after_load = get_rss_mb()
    input_name = sess.get_inputs()[0].name
    gaussian = create_gaussian_weight(640, 0.25)

    # Warmup on tile 0
    t_w0 = time.perf_counter()
    for _ in range(tile_warmups):
        _ = sess.run(None, {input_name: tiles[0]["inp"]})
    warmup_total_ms = (time.perf_counter() - t_w0) * 1000.0

    # Pure 640x640 tile benchmark + upstream PyTorch reference parity
    tile_times_ms: List[float] = []
    parity_rows: List[Dict[str, Any]] = []
    captured_outputs: Dict[str, Any] = {"tiles": {}}

    for tile in tiles:
        seg_out = None
        den_out = None
        for rep in range(tile_repeats):
            t0 = time.perf_counter()
            outs = sess.run(None, {input_name: tile["inp"]})
            dt = (time.perf_counter() - t0) * 1000.0
            tile_times_ms.append(dt)
            if rep == 0:
                seg_out = outs[0][0]
                den_out = outs[1][0]

        captured_outputs["tiles"][tile["name"]] = {
            "seg_logits": seg_out.copy(),
            "density": den_out.copy(),
        }
        ref_seg = tile["ref_seg"]
        ref_den = tile["ref_den"]
        seg_diff = np.abs(seg_out - ref_seg)
        den_diff = np.abs(den_out - ref_den)
        argmax_diff = int(np.sum(np.argmax(seg_out, axis=0) != np.argmax(ref_seg, axis=0)))
        total_px = int(ref_den.size)
        parity_rows.append(
            {
                "tile": tile["name"],
                "density_max_ae": float(den_diff.max()),
                "density_mean_ae": float(den_diff.mean()),
                "seg_logits_max_ae": float(seg_diff.max()),
                "seg_logits_mean_ae": float(seg_diff.mean()),
                "argmax_diff_pixels": argmax_diff,
                "argmax_diff_pct": round(100.0 * argmax_diff / total_px, 6),
            }
        )

    # Whole-leaf 988x988 sliding-window + Gaussian fusion benchmark
    for _ in range(leaf_warmups):
        _ = predict_whole_leaf_timed(sess, input_name, whole_leaf_rgb, gaussian)

    leaf_totals, leaf_pre, leaf_fwd, leaf_fuse = [], [], [], []
    leaf_seg = None
    leaf_den = None
    leaf_count = 0
    leaf_tiles = 0

    for rep in range(leaf_repeats):
        sm, dm, cnt, timing = predict_whole_leaf_timed(sess, input_name, whole_leaf_rgb, gaussian)
        leaf_totals.append(timing["total_ms"])
        leaf_pre.append(timing["preprocess_ms"])
        leaf_fwd.append(timing["ort_forward_ms"])
        leaf_fuse.append(timing["fusion_post_ms"])
        leaf_tiles = int(timing["tiles"])
        if rep == 0:
            leaf_seg = sm.copy()
            leaf_den = dm.copy()
            leaf_count = cnt

    captured_outputs["whole_leaf"] = {
        "seg_mask": leaf_seg,
        "density": leaf_den,
        "count": leaf_count,
    }

    whole_leaf_parity: Dict[str, Any] = {"pycnidia_count": leaf_count}
    if whole_leaf_ref is not None:
        ref_mask = whole_leaf_ref["seg_raw"]
        diff_px = int(np.sum(leaf_seg != ref_mask))
        whole_leaf_parity["vs_ref_seg_raw_diff_pixels"] = diff_px
        whole_leaf_parity["vs_ref_seg_raw_match_pct"] = round(
            100.0 * (1.0 - diff_px / ref_mask.size), 6
        )
        den_err = np.abs(leaf_den - whole_leaf_ref["density"])
        whole_leaf_parity["vs_ref_density_max_ae"] = float(den_err.max())

    rss_peak = get_rss_mb()
    vram_mb = get_process_vram_mb() if active == "CUDAExecutionProvider" else None

    del sess
    gc.collect()

    tile_stats = summarize_ms(tile_times_ms)
    leaf_total_stats = summarize_ms(leaf_totals)

    result = {
        "profile": profile_name,
        "requested_provider": provider,
        "active_provider": active,
        "intra_op_num_threads": intra_threads if provider == "CPUExecutionProvider" else None,
        "cold_load_ms": round(load_ms, 2),
        "warmup_total_ms": round(warmup_total_ms, 2),
        "tile_640_pure_ort": {
            **tile_stats,
            "throughput_tiles_per_sec_p50": round(1000.0 / tile_stats["p50_ms"], 2),
        },
        "whole_leaf_988_tiled": {
            "tiles_per_leaf": leaf_tiles,
            "total": leaf_total_stats,
            "preprocess_p50_ms": round(float(np.percentile(leaf_pre, 50)), 3),
            "ort_forward_p50_ms": round(float(np.percentile(leaf_fwd, 50)), 3),
            "fusion_post_p50_ms": round(float(np.percentile(leaf_fuse, 50)), 3),
        },
        "memory": {
            "rss_before_mb": round(rss_before, 1),
            "rss_after_load_mb": round(rss_after_load, 1),
            "rss_after_run_mb": round(rss_peak, 1),
            "gpu_process_vram_mb": round(vram_mb, 1) if vram_mb is not None else None,
        },
        "parity_vs_pytorch_ref": {
            "max_density_ae": max(r["density_max_ae"] for r in parity_rows),
            "max_seg_logits_ae": max(r["seg_logits_max_ae"] for r in parity_rows),
            "total_argmax_diff_pixels": sum(r["argmax_diff_pixels"] for r in parity_rows),
            "per_tile": parity_rows,
            "whole_leaf": whole_leaf_parity,
        },
    }
    return result, captured_outputs


def run_qr_benchmark(
    qr_model_path: Path,
    sample_img_path: Path,
    provider: str = "CPUExecutionProvider",
    intra_threads: int = 4,
    warmups: int = 3,
    repeats: int = 20,
) -> Dict[str, Any]:
    bgr = cv2.imread(str(sample_img_path))
    if bgr is None:
        raise FileNotFoundError(sample_img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    sess, load_ms, active = make_session(qr_model_path, provider, intra_threads)
    inp_meta = sess.get_inputs()[0]
    in_h = inp_meta.shape[2] if len(inp_meta.shape) > 2 and isinstance(inp_meta.shape[2], int) else 640
    in_w = inp_meta.shape[3] if len(inp_meta.shape) > 3 and isinstance(inp_meta.shape[3], int) else 640

    resized = cv2.resize(rgb, (in_w, in_h))
    tensor = np.ascontiguousarray(
        np.expand_dims(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)
    )

    for _ in range(warmups):
        _ = sess.run(None, {inp_meta.name: tensor})

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_meta.name: tensor})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    del sess
    gc.collect()
    return {
        "model": qr_model_path.name,
        "model_size_mb": round(qr_model_path.stat().st_size / (1024 * 1024), 2),
        "input_shape": [1, 3, in_h, in_w],
        "active_provider": active,
        "intra_op_num_threads": intra_threads if provider == "CPUExecutionProvider" else None,
        "cold_load_ms": round(load_ms, 2),
        "pure_ort": summarize_ms(times_ms),
    }


def compare_profiles(name_a: str, cap_a: Dict[str, Any], name_b: str, cap_b: Dict[str, Any]) -> Dict[str, Any]:
    tile_max_den = 0.0
    tile_max_seg = 0.0
    tile_argmax_diff = 0
    tile_total_px = 0
    for tname in cap_a["tiles"]:
        a = cap_a["tiles"][tname]
        b = cap_b["tiles"][tname]
        tile_max_den = max(tile_max_den, float(np.abs(a["density"] - b["density"]).max()))
        tile_max_seg = max(tile_max_seg, float(np.abs(a["seg_logits"] - b["seg_logits"]).max()))
        tile_argmax_diff += int(
            np.sum(np.argmax(a["seg_logits"], axis=0) != np.argmax(b["seg_logits"], axis=0))
        )
        tile_total_px += int(a["density"].size)

    wa = cap_a["whole_leaf"]
    wb = cap_b["whole_leaf"]
    leaf_mask_diff = int(np.sum(wa["seg_mask"] != wb["seg_mask"]))
    leaf_den_max = float(np.abs(wa["density"] - wb["density"]).max())
    return {
        "pair": f"{name_a} vs {name_b}",
        "tiles_4_density_max_ae": tile_max_den,
        "tiles_4_seg_logits_max_ae": tile_max_seg,
        "tiles_4_argmax_diff_pixels": tile_argmax_diff,
        "tiles_4_argmax_match_pct": round(100.0 * (1.0 - tile_argmax_diff / tile_total_px), 6),
        "whole_leaf_988_mask_diff_pixels": leaf_mask_diff,
        "whole_leaf_988_mask_match_pct": round(
            100.0 * (1.0 - leaf_mask_diff / wa["seg_mask"].size), 6
        ),
        "whole_leaf_988_density_max_ae": leaf_den_max,
        "whole_leaf_count_a": wa["count"],
        "whole_leaf_count_b": wb["count"],
    }


def format_markdown(report: Dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# STB-Diastudio Multi-EP ONNX Runtime Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **OS / Arch**: `{env['os']} ({env['machine']})`",
        f"- **CPU**: `{env['cpu_name']}` ({env['cpu_physical_cores']} physical / {env['cpu_logical_cores']} logical cores, RAM {env['ram_total_gb']} GB)",
        f"- **GPU**: `{env['gpu'].get('name', 'None')}` ({env['gpu'].get('vram_total', '-')}, driver `{env['gpu'].get('driver', '-')}`)",
        f"- **Runtime**: Python `{env['python']}` | ONNX Runtime `{env['onnxruntime']}` | Available EPs: `{env['available_providers']}`",
        f"- **T04 Model**: `{report['model']['name']}` ({report['model']['size_mb']} MiB / {report['model'].get('size_decimal_mb', round(report['model']['size_mb'] * 1.048576, 2))} MB, SHA-256 `{report['model']['sha256'][:16]}...`)",
        f"- **Protocol**: 640×640 pure ORT (`Warmup={report['protocol']['tile_warmups']}`, `Repeat={report['protocol']['tile_repeats']} × 4 tiles = {report['protocol']['tile_repeats']*4} runs`); 988×988 whole-leaf sliding-window 20% overlap (`Warmup={report['protocol']['leaf_warmups']}`, `Repeat={report['protocol']['leaf_repeats']}`).",
        "",
        f"## 1. BioNet T04 ({report['model'].get('size_decimal_mb', round(report['model']['size_mb'] * 1.048576, 2))} MB / {report['model']['size_mb']} MiB FP32 ONNX) Multi-EP Performance",
        "",
        "| Profile | Active EP | Cold Load (ms) | 640×640 Tile P50 (ms) | 640×640 Tile P95 (ms) | Tile Throughput (tiles/s) | 988×988 Whole-Leaf P50 (ms) | Leaf Forward / Fuse (ms) | Argmax Diff vs PyTorch | RSS / VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["profiles"]:
        t = r["tile_640_pure_ort"]
        w = r["whole_leaf_988_tiled"]
        p = r["parity_vs_pytorch_ref"]
        mem = f"{r['memory']['rss_after_run_mb']:.0f} / " + (
            f"{r['memory']['gpu_process_vram_mb']:.0f}" if r["memory"]["gpu_process_vram_mb"] is not None else "-"
        )
        lines.append(
            f"| {r['profile']} | `{r['active_provider']}` | {r['cold_load_ms']:.1f} | "
            f"**{t['p50_ms']:.2f}** | {t['p95_ms']:.2f} | {t['throughput_tiles_per_sec_p50']:.2f} | "
            f"**{w['total']['p50_ms']:.1f}** | {w['ort_forward_p50_ms']:.1f} / {w['fusion_post_p50_ms']:.1f} | "
            f"{p['total_argmax_diff_pixels']} px | {mem} |"
        )

    if report.get("speedups"):
        lines += ["", "## 2. Key Speedup Ratios (P50)", ""]
        for k, v in report["speedups"].items():
            lines.append(f"- **{k}**: `{v}`")

    if report.get("cross_ep_parity"):
        lines += ["", "## 3. Cross-EP Numerical Parity", ""]
        for c in report["cross_ep_parity"]:
            lines.append(
                f"- **{c['pair']}**: 4-tile density Max AE = `{c['tiles_4_density_max_ae']:.3e}`, "
                f"seg logits Max AE = `{c['tiles_4_seg_logits_max_ae']:.3e}`, "
                f"4-tile argmax diff = **{c['tiles_4_argmax_diff_pixels']} px** ({c['tiles_4_argmax_match_pct']}% match); "
                f"988×988 whole-leaf mask diff = **{c['whole_leaf_988_mask_diff_pixels']} px** ({c['whole_leaf_988_mask_match_pct']}% match), "
                f"pycnidia count = `{c['whole_leaf_count_a']}` vs `{c['whole_leaf_count_b']}`."
            )

    if report.get("qr_benchmark"):
        qr_sz_mib = report["qr_benchmark"][0].get("model_size_mb", 0.0)
        qr_sz_mb = round(qr_sz_mib * 1.048576, 2)
        lines += ["", f"## 4. QR Detector ONNX ({qr_sz_mb} MB / {qr_sz_mib} MiB) Benchmark", ""]
        for q in report["qr_benchmark"]:
            s = q["pure_ort"]
            lines.append(
                f"- `{q['active_provider']}` (threads={q['intra_op_num_threads']}): "
                f"Cold Load `{q['cold_load_ms']:.1f} ms`, 640×640 P50 = **`{s['p50_ms']:.2f} ms`** (P95 `{s['p95_ms']:.2f} ms`)."
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    default_is_win = platform.system() == "Windows"
    parser = argparse.ArgumentParser(description="STB-Diastudio Cross-Platform ONNX Runtime Benchmark")
    parser.add_argument(
        "--t04-model",
        type=Path,
        default=Path(r"models/stb_t04_fp32.onnx") if default_is_win else Path("core/models/stb_t04_s42_e35_best_joint_fp32.onnx"),
    )
    parser.add_argument(
        "--qr-model",
        type=Path,
        default=Path(r"models/qr_detector.onnx") if default_is_win else Path("core/models/qr_detector.onnx"),
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=Path(r"fixtures/t04") if default_is_win else Path("tests/fixtures/t04"),
    )
    parser.add_argument(
        "--qr-sample",
        type=Path,
        default=Path(r"data/qr_sample.jpg") if default_is_win else Path("sample-data/sample.jpg"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"results") if default_is_win else Path("benchmark_out"),
    )
    parser.add_argument("--tile-warmups", type=int, default=3)
    parser.add_argument("--tile-repeats", type=int, default=5)
    parser.add_argument("--leaf-warmups", type=int, default=2)
    parser.add_argument("--leaf-repeats", type=int, default=5)
    parser.add_argument("--cpu-threads", type=str, default="", help="Comma-separated CPU intra_op thread sweep, e.g. '4,6,8,0'. Auto-selects by platform if empty.")
    parser.add_argument("--tag", type=str, default="workstation")
    args = parser.parse_args()

    preload_windows_cuda()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    available = ort.get_available_providers()
    gpu_info = get_gpu_info()

    # Load 4 real 640x640 tiles + PyTorch reference tensors
    tiles: List[Dict[str, Any]] = []
    for idx in range(1, 5):
        tp = args.fixture_dir / "tile_parity" / f"tile_0{idx}.npz"
        z = np.load(tp)
        tiles.append(
            {
                "name": f"tile_0{idx}",
                "inp": preprocess_rgb(z["rgb"]),
                "ref_seg": z["seg_logits"].astype(np.float32),
                "ref_den": z["density"].astype(np.float32),
            }
        )

    # Load 988x988 whole-leaf sample + reference
    leaf_npz_path = args.fixture_dir / "same_leaf" / "whole_leaf_outputs.npz"
    leaf_z = np.load(leaf_npz_path)
    whole_leaf_rgb = leaf_z["input_rgb"].copy()
    whole_leaf_ref = {
        "seg_raw": leaf_z["seg_raw"].copy(),
        "density": leaf_z["density"].copy(),
    }

    # Build profile matrix dynamically by available providers
    profile_specs: List[Tuple[str, str, int]] = []
    if "CUDAExecutionProvider" in available:
        profile_specs.append(("CUDA (RTX GPU)", "CUDAExecutionProvider", 0))
    if "DmlExecutionProvider" in available:
        profile_specs.append(("DirectML (GPU)", "DmlExecutionProvider", 0))
    if "CoreMLExecutionProvider" in available:
        profile_specs.append(("CoreML (Apple)", "CoreMLExecutionProvider", 0))

    if args.cpu_threads.strip():
        thread_sweep = [int(x.strip()) for x in args.cpu_threads.split(",") if x.strip()]
    elif platform.system() == "Darwin":
        thread_sweep = [4, 6, 8, 0]
    else:
        thread_sweep = [4, 8, 16, 0]

    for nt in thread_sweep:
        label = "CPU (ORT default)" if nt == 0 else f"CPU ({nt} threads)"
        profile_specs.append((label, "CPUExecutionProvider", nt))

    results: List[Dict[str, Any]] = []
    captured: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []

    for pname, prov, nthreads in profile_specs:
        print(f"[Benchmark] Running {pname} ({prov}, intra={nthreads}) ...", flush=True)
        try:
            res, cap = run_profile(
                profile_name=pname,
                provider=prov,
                intra_threads=nthreads,
                model_path=args.t04_model,
                tiles=tiles,
                whole_leaf_rgb=whole_leaf_rgb,
                whole_leaf_ref=whole_leaf_ref,
                tile_warmups=args.tile_warmups,
                tile_repeats=args.tile_repeats,
                leaf_warmups=args.leaf_warmups,
                leaf_repeats=args.leaf_repeats,
            )
            results.append(res)
            captured[pname] = cap
            print(
                f"  -> tile P50={res['tile_640_pure_ort']['p50_ms']:.2f} ms, "
                f"leaf P50={res['whole_leaf_988_tiled']['total']['p50_ms']:.1f} ms, "
                f"argmax diff={res['parity_vs_pytorch_ref']['total_argmax_diff_pixels']} px",
                flush=True,
            )
        except Exception as e:
            print(f"  -> SKIPPED ({pname}): {e}", flush=True)
            errors.append({"profile": pname, "provider": prov, "error": str(e)})

    # Compute speedups
    speedups: Dict[str, str] = {}
    by_name = {r["profile"]: r for r in results}
    if "CUDA (RTX GPU)" in by_name and "CPU (ORT default)" in by_name:
        cuda_t = by_name["CUDA (RTX GPU)"]["tile_640_pure_ort"]["p50_ms"]
        cpu_t = by_name["CPU (ORT default)"]["tile_640_pure_ort"]["p50_ms"]
        cuda_w = by_name["CUDA (RTX GPU)"]["whole_leaf_988_tiled"]["total"]["p50_ms"]
        cpu_w = by_name["CPU (ORT default)"]["whole_leaf_988_tiled"]["total"]["p50_ms"]
        speedups["CUDA vs CPU (ORT default) — 640×640 tile"] = f"{cpu_t / cuda_t:.2f}x ({cpu_t:.2f} ms -> {cuda_t:.2f} ms)"
        speedups["CUDA vs CPU (ORT default) — 988×988 whole-leaf"] = f"{cpu_w / cuda_w:.2f}x ({cpu_w:.1f} ms -> {cuda_w:.1f} ms)"
    if "CUDA (RTX GPU)" in by_name and "CPU (8 threads)" in by_name:
        cuda_t = by_name["CUDA (RTX GPU)"]["tile_640_pure_ort"]["p50_ms"]
        cpu8_t = by_name["CPU (8 threads)"]["tile_640_pure_ort"]["p50_ms"]
        cuda_w = by_name["CUDA (RTX GPU)"]["whole_leaf_988_tiled"]["total"]["p50_ms"]
        cpu8_w = by_name["CPU (8 threads)"]["whole_leaf_988_tiled"]["total"]["p50_ms"]
        speedups["CUDA vs CPU (8 threads) — 640×640 tile"] = f"{cpu8_t / cuda_t:.2f}x ({cpu8_t:.2f} ms -> {cuda_t:.2f} ms)"
        speedups["CUDA vs CPU (8 threads) — 988×988 whole-leaf"] = f"{cpu8_w / cuda_w:.2f}x ({cpu8_w:.1f} ms -> {cuda_w:.1f} ms)"
    if "CPU (4 threads)" in by_name and "CPU (8 threads)" in by_name:
        c4 = by_name["CPU (4 threads)"]["tile_640_pure_ort"]["p50_ms"]
        c8 = by_name["CPU (8 threads)"]["tile_640_pure_ort"]["p50_ms"]
        speedups["CPU 8 threads vs 4 threads — 640×640 tile"] = f"{c4 / c8:.2f}x ({c4:.2f} ms -> {c8:.2f} ms)"

    # Cross-EP parity
    cross_ep: List[Dict[str, Any]] = []
    if "CUDA (RTX GPU)" in captured and "CPU (ORT default)" in captured:
        cross_ep.append(
            compare_profiles("CUDA (RTX GPU)", captured["CUDA (RTX GPU)"], "CPU (ORT default)", captured["CPU (ORT default)"])
        )
    if "CPU (4 threads)" in captured and "CPU (ORT default)" in captured:
        cross_ep.append(
            compare_profiles("CPU (4 threads)", captured["CPU (4 threads)"], "CPU (ORT default)", captured["CPU (ORT default)"])
        )

    # QR ONNX benchmark
    qr_results: List[Dict[str, Any]] = []
    if args.qr_model.exists() and args.qr_sample.exists():
        for prov, nt in ([("CUDAExecutionProvider", 0)] if "CUDAExecutionProvider" in available else []) + [
            ("CPUExecutionProvider", 4),
            ("CPUExecutionProvider", 0),
        ]:
            try:
                qr_results.append(run_qr_benchmark(args.qr_model, args.qr_sample, prov, nt))
            except Exception as e:
                errors.append({"profile": f"QR-{prov}", "provider": prov, "error": str(e)})

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_name": get_cpu_name(),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "gpu": gpu_info,
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "available_providers": available,
        },
        "model": {
            "name": args.t04_model.name,
            "size_bytes": args.t04_model.stat().st_size,
            "size_mb": round(args.t04_model.stat().st_size / (1024 * 1024), 2),
            "size_decimal_mb": round(args.t04_model.stat().st_size / 1e6, 2),
            "sha256": sha256_file(args.t04_model),
        },
        "protocol": {
            "tile_warmups": args.tile_warmups,
            "tile_repeats": args.tile_repeats,
            "leaf_warmups": args.leaf_warmups,
            "leaf_repeats": args.leaf_repeats,
            "overlap": 0.2,
            "graph_optimization": "ORT_ENABLE_ALL",
        },
        "profiles": results,
        "speedups": speedups,
        "cross_ep_parity": cross_ep,
        "qr_benchmark": qr_results,
        "errors": errors,
    }

    json_path = args.out_dir / f"stb_benchmark_{args.tag}.json"
    md_path = args.out_dir / f"stb_benchmark_{args.tag}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved MD:   {md_path}")


if __name__ == "__main__":
    main()
