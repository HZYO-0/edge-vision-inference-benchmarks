#!/usr/bin/env python3
"""
Experiment 4: ONNX Runtime INT8 Post-Training Quantization (PTQ) Trade-off Benchmark
====================================================================================
Evaluates FP32 vs INT8 PTQ (Static QDQ Full, Static QDQ Head-Excluded Mixed-Precision,
and Dynamic Weight Quantization) on two real production models from STB-Diastudio:

1. QR Detector ONNX (YOLOv8s-seg, 47.38 MB FP32):
   - Calibration: 50 unseen tray scan images from imported_review_origin_images (deduplicated against holdout)
   - Holdout Evaluation: 43 unseen images from sample-data
   - Metrics: file size compression, CPU 8T & 4T P50/P95 latency & speedup,
     box recall/precision (@IoU>=0.50 vs FP32), mean matched IoU, confidence MAE,
     and end-to-end pyzbar decoded QR text agreement.

2. BioNet T04 ONNX (ConvNeXt V2-Tiny multi-task seg + density, 121.22 MB FP32):
   - Calibration: 50 real 640x640 leaf crops from *_roi.png (strictly disjoint from evaluation)
   - Holdout Evaluation:
       (a) 4 golden 640x640 fixture tiles with PyTorch reference tensors (argmax match, mIoU, density MAE)
       (b) 988x988 whole-leaf sliding-window inference (pycnidia count vs PyTorch ref=59, mask match)
       (c) 12 unseen 640x640 leaf crops from disjoint *_roi.png (generalization mIoU & count agreement vs FP32)
   - Metrics: file size compression, CPU 8T P50/P95 tile latency & speedup, segmentation mIoU/pixel match,
     density Max AE / MAE, and pycnidia count error.

All original repository models and data remain strictly read-only.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import psutil
from onnx import version_converter
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from pyzbar import pyzbar
from scipy.ndimage import maximum_filter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def preprocess_qr(image_rgb: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, float]:
    orig_h, orig_w = image_rgb.shape[:2]
    resized = cv2.resize(image_rgb, (size, size))
    norm = resized.astype(np.float32) / 255.0
    chw = np.transpose(norm, (2, 0, 1))
    inp = np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)
    return inp, orig_w / float(size), orig_h / float(size)


def calc_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    a2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def postprocess_qr(
    outputs: List[np.ndarray],
    scale_x: float,
    scale_y: float,
    orig_shape: Tuple[int, int],
    min_confidence: float = 0.5,
    nms_iou: float = 0.5,
) -> List[Dict[str, Any]]:
    if not outputs:
        return []
    out = outputs[0]
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    out = out.T  # (8400, 37)
    orig_h, orig_w = orig_shape
    confs = out[:, 4]
    idxs = np.where(confs >= min_confidence)[0]
    dets: List[Dict[str, Any]] = []
    for i in idxs:
        row = out[i]
        xc, yc, bw, bh, conf = float(row[0]) * scale_x, float(row[1]) * scale_y, float(row[2]) * scale_x, float(row[3]) * scale_y, float(row[4])
        x1 = max(0, min(int(xc - bw / 2.0), orig_w - 1))
        y1 = max(0, min(int(yc - bh / 2.0), orig_h - 1))
        x2 = max(0, min(int(xc + bw / 2.0), orig_w - 1))
        y2 = max(0, min(int(yc + bh / 2.0), orig_h - 1))
        if x2 - x1 < 10 or y2 - y1 < 10:
            continue
        dets.append({"bbox_xyxy": np.array([x1, y1, x2, y2], dtype=np.float32), "confidence": conf})
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    keep: List[Dict[str, Any]] = []
    while dets:
        cur = dets.pop(0)
        keep.append(cur)
        dets = [d for d in dets if calc_iou(cur["bbox_xyxy"], d["bbox_xyxy"]) < nms_iou]
    return keep


def decode_qr_from_boxes(image_rgb: np.ndarray, dets: List[Dict[str, Any]], pad: int = 20) -> List[str]:
    h, w = image_rgb.shape[:2]
    texts: List[str] = []
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = image_rgb[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        decoded = pyzbar.decode(crop)
        if not decoded:
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            decoded = pyzbar.decode(gray)
        for item in decoded:
            txt = item.data.decode("utf-8", errors="ignore").strip()
            if txt and txt not in texts:
                texts.append(txt)
    return sorted(texts)


def preprocess_t04(image_rgb: np.ndarray) -> np.ndarray:
    img_f = image_rgb.astype(np.float32) / 255.0
    img_n = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(img_n, (2, 0, 1))
    return np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)


def extract_center_640(image_rgb: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if h < 640 or w < 640:
        pad_h = max(0, 640 - h)
        pad_w = max(0, 640 - w)
        image_rgb = cv2.copyMakeBorder(image_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        h, w = image_rgb.shape[:2]
    y0 = (h - 640) // 2
    x0 = (w - 640) // 2
    return image_rgb[y0 : y0 + 640, x0 : x0 + 640]


def create_gaussian_weight(size: int = 640, sigma: float = 0.25) -> np.ndarray:
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (g * 0.9 + 0.1).astype(np.float32)


def count_from_density(density_map: np.ndarray, relative_threshold: float = 0.3) -> int:
    max_val = float(density_map.max())
    min_val = float(density_map.min())
    if max_val - min_val < 1e-6:
        return 0
    threshold = min_val + (max_val - min_val) * relative_threshold
    local_max = maximum_filter(density_map, size=11)
    peaks = (density_map == local_max) & (density_map > threshold)
    return int(np.sum(peaks))


def predict_whole_leaf(session: ort.InferenceSession, input_name: str, image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    tile_size = 640
    stride = int(tile_size * 0.8)
    h, w = image_rgb.shape[:2]
    gaussian = create_gaussian_weight(640, 0.25)
    seg_votes = np.zeros((5, h, w), dtype=np.float32)
    density_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)
            tile = image_rgb[y_start:y_end, x_start:x_end]
            pad_h = tile_size - tile.shape[0]
            pad_w = tile_size - tile.shape[1]
            tile_pad = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h > 0 or pad_w > 0) else tile
            outs = session.run(None, {input_name: preprocess_t04(tile_pad)})
            th, tw = tile.shape[:2]
            wt = gaussian[:th, :tw]
            seg_votes[:, y_start:y_end, x_start:x_end] += outs[0][0, :, :th, :tw] * wt
            density_sum[y_start:y_end, x_start:x_end] += outs[1][0, :th, :tw] * wt
            weight_sum[y_start:y_end, x_start:x_end] += wt
    weight_sum = np.maximum(weight_sum, 1e-6)
    seg_mask = np.argmax(seg_votes, axis=0).astype(np.uint8)
    density_map = density_sum / weight_sum
    return seg_mask, density_map, count_from_density(density_map)


def compute_miou(pred_mask: np.ndarray, ref_mask: np.ndarray, num_classes: int = 5) -> Tuple[float, Dict[str, float]]:
    per_class: Dict[str, float] = {}
    valid_ious: List[float] = []
    for c in range(num_classes):
        p = pred_mask == c
        r = ref_mask == c
        union = int(np.logical_or(p, r).sum())
        if union == 0:
            continue
        inter = int(np.logical_and(p, r).sum())
        iou = inter / float(union)
        per_class[f"class_{c}"] = round(iou * 100.0, 3)
        valid_ious.append(iou)
    return (round(float(np.mean(valid_ious)) * 100.0, 3) if valid_ious else 0.0), per_class


def summarize_ms(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3),
    }


def make_cpu_session(model_path: Path, intra_threads: int) -> Tuple[ort.InferenceSession, float]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    return sess, load_ms


class ArrayDataReader(CalibrationDataReader):
    def __init__(self, input_name: str, tensors: List[np.ndarray]):
        self.input_name = input_name
        self.tensors = tensors
        self._iter = iter([{self.input_name: t} for t in self.tensors])

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter([{self.input_name: t} for t in self.tensors])


def collect_nodes_by_prefixes(model_path: Path, prefixes: Sequence[str]) -> List[str]:
    m = onnx.load(str(model_path))
    excluded: List[str] = []
    for n in m.graph.node:
        if any(n.name.startswith(p) for p in prefixes):
            excluded.append(n.name)
    return excluded


def benchmark_qr_suite(
    qr_model_fp32: Path,
    calib_dir: Path,
    holdout_dir: Path,
    out_dir: Path,
    num_calib: int = 50,
    warmups: int = 3,
    repeats: int = 20,
) -> Dict[str, Any]:
    print("\n================ [PART 1] QR Detector (YOLOv8s-seg) INT8 PTQ ================", flush=True)
    holdout_files = sorted([p for p in holdout_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    holdout_stems = {p.stem.lower() for p in holdout_files}

    all_origin = sorted([p for p in calib_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    # Strict deduplication: exclude any origin file whose stem starts with a holdout stem
    clean_origin = [p for p in all_origin if not any(p.stem.lower().startswith(hs) for hs in holdout_stems)]
    step = max(1, len(clean_origin) // num_calib)
    calib_files = clean_origin[::step][:num_calib]
    print(f"QR Calibration set: {len(calib_files)} unseen images (from {len(clean_origin)} deduplicated origins)", flush=True)
    print(f"QR Holdout set:     {len(holdout_files)} unseen images (sample-data)", flush=True)

    # Pre-load calibration tensors
    calib_tensors: List[np.ndarray] = []
    for p in calib_files:
        rgb = cv2.cvtColor(imread_unicode(p), cv2.COLOR_BGR2RGB)
        inp, _, _ = preprocess_qr(rgb, 640)
        calib_tensors.append(inp)

    # Pre-load holdout images & inputs
    holdout_items: List[Dict[str, Any]] = []
    for p in holdout_files:
        rgb = cv2.cvtColor(imread_unicode(p), cv2.COLOR_BGR2RGB)
        inp, sx, sy = preprocess_qr(rgb, 640)
        holdout_items.append({"name": p.name, "rgb": rgb, "inp": inp, "sx": sx, "sy": sy, "shape": rgb.shape[:2]})

    # Check ONNX opset: per-channel QDQ DequantizeLinear requires opset >= 13
    qr_onnx_model = onnx.load(str(qr_model_fp32))
    orig_opset = next((o.version for o in qr_onnx_model.opset_import if o.domain in ("", "ai.onnx")), 0)
    src_for_prep = qr_model_fp32
    upgraded_opset = orig_opset
    if orig_opset < 13:
        op13_path = out_dir / "qr_detector_opset13.onnx"
        m13 = version_converter.convert_version(qr_onnx_model, 13)
        onnx.save(m13, str(op13_path))
        src_for_prep = op13_path
        upgraded_opset = 13
        print(f"QR opset upgraded {orig_opset} -> 13 for per-channel QDQ DequantizeLinear(axis) support", flush=True)

    # Quant pre-process
    prep_path = out_dir / "qr_detector_prep.onnx"
    t0 = time.perf_counter()
    quant_pre_process(str(src_for_prep), str(prep_path), skip_symbolic_shape=False)
    print(f"QR quant_pre_process done in {time.perf_counter() - t0:.1f}s", flush=True)

    head_exclude = collect_nodes_by_prefixes(prep_path, ["/model.22/"])
    print(f"QR /model.22/ head nodes excluded in mixed-precision variant: {len(head_exclude)}", flush=True)

    # Quantize variants
    q_full_minmax = out_dir / "qr_detector_int8_qdq_full_minmax.onnx"
    q_head_minmax = out_dir / "qr_detector_int8_qdq_nohead_minmax.onnx"
    q_head_entropy = out_dir / "qr_detector_int8_qdq_nohead_entropy.onnx"

    if not q_full_minmax.exists() or q_full_minmax.stat().st_size == 0:
        print("Quantizing QR: Static QDQ Full (MinMax)...", flush=True)
        t0 = time.perf_counter()
        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_full_minmax),
            calibration_data_reader=ArrayDataReader("images", calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_full_minmax.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_full_minmax.name} ({q_full_minmax.stat().st_size/1e6:.2f} MB)", flush=True)

    if not q_head_minmax.exists() or q_head_minmax.stat().st_size == 0:
        print("Quantizing QR: Static QDQ Head-Excluded (MinMax)...", flush=True)
        t0 = time.perf_counter()
        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_head_minmax),
            calibration_data_reader=ArrayDataReader("images", calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=head_exclude,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_head_minmax.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_head_minmax.name} ({q_head_minmax.stat().st_size/1e6:.2f} MB)", flush=True)

    if not q_head_entropy.exists() or q_head_entropy.stat().st_size == 0:
        print("Quantizing QR: Static QDQ Head-Excluded (Entropy)...", flush=True)
        t0 = time.perf_counter()
        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_head_entropy),
            calibration_data_reader=ArrayDataReader("images", calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.Entropy,
            nodes_to_exclude=head_exclude,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_head_entropy.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_head_entropy.name} ({q_head_entropy.stat().st_size/1e6:.2f} MB)", flush=True)

    variants = [
        ("FP32 Baseline", qr_model_fp32),
        ("INT8 Static QDQ (Full, MinMax)", q_full_minmax),
        ("INT8 Static QDQ (Head-FP32, MinMax)", q_head_minmax),
        ("INT8 Static QDQ (Head-FP32, Entropy)", q_head_entropy),
    ]

    fp32_ref_dets: List[List[Dict[str, Any]]] = []
    fp32_ref_texts: List[List[str]] = []
    results: List[Dict[str, Any]] = []
    fp32_size = qr_model_fp32.stat().st_size
    fp32_p50_8t = None
    fp32_p50_4t = None

    for vname, mpath in variants:
        print(f"\nEvaluating QR variant: {vname} ...", flush=True)
        size_bytes = mpath.stat().st_size

        # Latency on CPU 8T and CPU 4T using first 4 holdout tensors
        lat_by_t: Dict[str, Any] = {}
        for nt in (8, 4):
            sess, load_ms = make_cpu_session(mpath, nt)
            in_name = sess.get_inputs()[0].name
            for _ in range(warmups):
                sess.run(None, {in_name: holdout_items[0]["inp"]})
            times: List[float] = []
            for r in range(repeats):
                inp = holdout_items[r % min(4, len(holdout_items))]["inp"]
                t0 = time.perf_counter()
                sess.run(None, {in_name: inp})
                times.append((time.perf_counter() - t0) * 1000.0)
            lat_by_t[f"cpu_{nt}t"] = {"cold_load_ms": round(load_ms, 2), **summarize_ms(times)}
            if nt == 8:
                eval_sess = sess
            else:
                del sess
        gc.collect()

        # Accuracy on all 43 unseen holdout images
        in_name = eval_sess.get_inputs()[0].name
        cur_dets: List[List[Dict[str, Any]]] = []
        cur_texts: List[List[str]] = []
        for item in holdout_items:
            outs = eval_sess.run(None, {in_name: item["inp"]})
            dets = postprocess_qr(outs, item["sx"], item["sy"], item["shape"])
            texts = decode_qr_from_boxes(item["rgb"], dets)
            cur_dets.append(dets)
            cur_texts.append(texts)
        del eval_sess
        gc.collect()

        if vname == "FP32 Baseline":
            fp32_ref_dets = cur_dets
            fp32_ref_texts = cur_texts
            fp32_p50_8t = lat_by_t["cpu_8t"]["p50_ms"]
            fp32_p50_4t = lat_by_t["cpu_4t"]["p50_ms"]

        # Compare vs FP32 baseline detections & pyzbar decode
        total_ref_boxes = 0
        total_pred_boxes = 0
        matched_boxes = 0
        matched_ious: List[float] = []
        conf_diffs: List[float] = []
        ref_decoded_imgs = 0
        exact_decode_match_imgs = 0
        pred_decoded_imgs = 0

        for ref_d, pred_d, ref_t, pred_t in zip(fp32_ref_dets, cur_dets, fp32_ref_texts, cur_texts):
            total_ref_boxes += len(ref_d)
            total_pred_boxes += len(pred_d)
            if ref_t:
                ref_decoded_imgs += 1
                if pred_t == ref_t:
                    exact_decode_match_imgs += 1
            if pred_t:
                pred_decoded_imgs += 1
            used = set()
            for rb in ref_d:
                best_iou = 0.0
                best_j = -1
                for j, pb in enumerate(pred_d):
                    if j in used:
                        continue
                    iou = calc_iou(rb["bbox_xyxy"], pb["bbox_xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= 0.50:
                    used.add(best_j)
                    matched_boxes += 1
                    matched_ious.append(best_iou)
                    conf_diffs.append(abs(rb["confidence"] - pred_d[best_j]["confidence"]))

        recall = matched_boxes / total_ref_boxes if total_ref_boxes else 1.0
        precision = matched_boxes / total_pred_boxes if total_pred_boxes else 1.0
        mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
        conf_mae = float(np.mean(conf_diffs)) if conf_diffs else 0.0
        decode_agree = exact_decode_match_imgs / ref_decoded_imgs if ref_decoded_imgs else 1.0

        row = {
            "variant": vname,
            "file": mpath.name,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1e6, 2),
            "size_mib": round(size_bytes / (1024 * 1024), 2),
            "size_reduction_pct": round((1.0 - size_bytes / fp32_size) * 100.0, 2),
            "latency": lat_by_t,
            "speedup_cpu_8t": round(fp32_p50_8t / lat_by_t["cpu_8t"]["p50_ms"], 3) if fp32_p50_8t else 1.0,
            "speedup_cpu_4t": round(fp32_p50_4t / lat_by_t["cpu_4t"]["p50_ms"], 3) if fp32_p50_4t else 1.0,
            "holdout_accuracy_vs_fp32": {
                "images": len(holdout_items),
                "ref_boxes": total_ref_boxes,
                "pred_boxes": total_pred_boxes,
                "matched_boxes_iou50": matched_boxes,
                "box_recall_pct": round(recall * 100.0, 2),
                "box_precision_pct": round(precision * 100.0, 2),
                "mean_matched_iou": round(mean_iou, 4),
                "confidence_mae": round(conf_mae, 4),
                "pyzbar_ref_decoded_imgs": ref_decoded_imgs,
                "pyzbar_pred_decoded_imgs": pred_decoded_imgs,
                "pyzbar_exact_match_imgs": exact_decode_match_imgs,
                "pyzbar_agreement_pct": round(decode_agree * 100.0, 2),
            },
        }
        results.append(row)
        print(
            f"  size={row['size_mb']} MB (-{row['size_reduction_pct']}%), "
            f"CPU8T={lat_by_t['cpu_8t']['p50_ms']:.1f} ms ({row['speedup_cpu_8t']:.2f}x), "
            f"Recall={row['holdout_accuracy_vs_fp32']['box_recall_pct']}%, "
            f"mIoU={row['holdout_accuracy_vs_fp32']['mean_matched_iou']:.4f}, "
            f"pyzbar={exact_decode_match_imgs}/{ref_decoded_imgs} ({row['holdout_accuracy_vs_fp32']['pyzbar_agreement_pct']}%)",
            flush=True,
        )

    return {
        "orig_opset": orig_opset,
        "quant_opset": upgraded_opset,
        "calibration_images": len(calib_files),
        "holdout_images": len(holdout_items),
        "excluded_head_nodes": len(head_exclude),
        "variants": results,
    }


def benchmark_t04_suite(
    t04_model_fp32: Path,
    roi_dir: Path,
    fixture_dir: Path,
    out_dir: Path,
    num_calib: int = 50,
    num_unseen_crops: int = 12,
    warmups: int = 2,
    repeats: int = 4,
) -> Dict[str, Any]:
    print("\n================ [PART 2] BioNet T04 (ConvNeXt V2-Tiny) INT8 PTQ ================", flush=True)
    all_rois = sorted([p for p in roi_dir.iterdir() if p.name.endswith("_roi.png")])
    step = max(1, len(all_rois) // (num_calib + num_unseen_crops))
    picked = all_rois[::step]
    calib_files = picked[:num_calib]
    unseen_crop_files = picked[num_calib : num_calib + num_unseen_crops]
    print(f"T04 Calibration set: {len(calib_files)} real 640x640 leaf crops (from {len(all_rois)} ROIs)", flush=True)
    print(f"T04 Unseen crops:    {len(unseen_crop_files)} disjoint leaf crops + 4 golden fixture tiles + 988x988 whole-leaf", flush=True)

    calib_tensors: List[np.ndarray] = []
    for p in calib_files:
        rgb = cv2.cvtColor(imread_unicode(p), cv2.COLOR_BGR2RGB)
        calib_tensors.append(preprocess_t04(extract_center_640(rgb)))

    unseen_tensors: List[np.ndarray] = []
    for p in unseen_crop_files:
        rgb = cv2.cvtColor(imread_unicode(p), cv2.COLOR_BGR2RGB)
        unseen_tensors.append(preprocess_t04(extract_center_640(rgb)))

    # Golden 4 tiles with PyTorch ref
    golden_tiles: List[Dict[str, Any]] = []
    for idx in range(1, 5):
        z = np.load(fixture_dir / "tile_parity" / f"tile_0{idx}.npz")
        golden_tiles.append(
            {
                "name": f"tile_0{idx}",
                "inp": preprocess_t04(z["rgb"]),
                "ref_seg": z["seg_logits"].astype(np.float32),
                "ref_mask": np.argmax(z["seg_logits"], axis=0).astype(np.uint8),
                "ref_den": z["density"].astype(np.float32),
            }
        )

    leaf_z = np.load(fixture_dir / "same_leaf" / "whole_leaf_outputs.npz")
    whole_leaf_rgb = leaf_z["input_rgb"].copy()
    whole_leaf_ref_mask = leaf_z["seg_raw"].astype(np.uint8)
    whole_leaf_ref_den = leaf_z["density"].astype(np.float32)
    whole_leaf_ref_count = count_from_density(whole_leaf_ref_den)

    # Quant pre-process
    prep_path = out_dir / "t04_prep.onnx"
    t0 = time.perf_counter()
    quant_pre_process(str(t04_model_fp32), str(prep_path), skip_symbolic_shape=False)
    print(f"T04 quant_pre_process done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Sensitive head / cross-task interaction nodes for Mixed-Precision PTQ
    head_prefixes = [
        "/cgam_model/stage1_attention",
        "/cgam_model/co_attention",
        "/cgam_model/refiner_sd",
        "/cgam_model/fuse",
        "/cgam_model/seg_head",
        "/cgam_model/d2s_output",
        "/cgam_model/output.0",
        "/If",
    ]
    head_exclude = collect_nodes_by_prefixes(prep_path, head_prefixes)
    print(f"T04 sensitive head/CGAM nodes excluded in mixed-precision variant: {len(head_exclude)}", flush=True)

    q_dyn = out_dir / "t04_int8_dynamic.onnx"
    q_static_full = out_dir / "t04_int8_qdq_full_minmax.onnx"
    q_static_mixed = out_dir / "t04_int8_qdq_mixed_headfp32_minmax.onnx"
    q_static_mixed_ent = out_dir / "t04_int8_qdq_mixed_headfp32_entropy.onnx"

    if not q_dyn.exists() or q_dyn.stat().st_size == 0:
        print("Quantizing T04: Dynamic INT8 (Weight Quantization)...", flush=True)
        t0 = time.perf_counter()
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(q_dyn),
            weight_type=QuantType.QUInt8,
            per_channel=True,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_dyn.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_dyn.name} ({q_dyn.stat().st_size/1e6:.2f} MB)", flush=True)

    if not q_static_full.exists() or q_static_full.stat().st_size == 0:
        print("Quantizing T04: Static QDQ Full (MinMax, Conv+MatMul)...", flush=True)
        t0 = time.perf_counter()
        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_static_full),
            calibration_data_reader=ArrayDataReader("input", calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            calibrate_method=CalibrationMethod.MinMax,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_static_full.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_static_full.name} ({q_static_full.stat().st_size/1e6:.2f} MB)", flush=True)

    if not q_static_mixed.exists() or q_static_mixed.stat().st_size == 0:
        print("Quantizing T04: Static QDQ Mixed-Precision Head-FP32 (MinMax)...", flush=True)
        t0 = time.perf_counter()
        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_static_mixed),
            calibration_data_reader=ArrayDataReader("input", calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=head_exclude,
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s ({q_static_mixed.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Reusing existing {q_static_mixed.name} ({q_static_mixed.stat().st_size/1e6:.2f} MB)", flush=True)

    # Note: Entropy histogram calibration on 640x640 ConvNeXt V2 + Cross-Attention
    # triggers high peak RAM (observed BFCArena 655 MB OOM at /cgam_model/co_attention/Softmax
    # on 50 crops) and >8 min CPU KL-search overhead; skip unless explicitly requested.
    t04_errors: List[Dict[str, str]] = [
        {
            "variant": "INT8 Static QDQ (Mixed Head-FP32, Entropy)",
            "error": "Skipped by default: observed BFCArena OOM (655 MB buffer at /cgam_model/co_attention/Softmax on 50 crops) and >8 min KL-histogram stall on 16 crops for 640x640 cross-attention features.",
        }
    ]
    variants = [
        ("FP32 Baseline", t04_model_fp32),
        ("INT8 Dynamic (Weights)", q_dyn),
        ("INT8 Static QDQ (Full, MinMax)", q_static_full),
        ("INT8 Static QDQ (Mixed Head-FP32, MinMax)", q_static_mixed),
    ]

    fp32_size = t04_model_fp32.stat().st_size
    fp32_p50_8t = None
    fp32_unseen_outputs: List[Tuple[np.ndarray, np.ndarray, int]] = []
    results: List[Dict[str, Any]] = []

    for vname, mpath in variants:
        print(f"\nEvaluating T04 variant: {vname} ...", flush=True)
        size_bytes = mpath.stat().st_size
        sess, load_ms = make_cpu_session(mpath, intra_threads=8)
        in_name = sess.get_inputs()[0].name

        # Warmup
        for _ in range(warmups):
            sess.run(None, {in_name: golden_tiles[0]["inp"]})

        # Pure 640x640 tile latency (4 tiles x repeats = 16 runs) + golden parity
        tile_times: List[float] = []
        pred_masks_all: List[np.ndarray] = []
        ref_masks_all: List[np.ndarray] = []
        den_max_aes: List[float] = []
        den_maes: List[float] = []
        seg_max_aes: List[float] = []

        for gt in golden_tiles:
            out_seg, out_den = None, None
            for rep in range(repeats):
                t0 = time.perf_counter()
                outs = sess.run(None, {in_name: gt["inp"]})
                tile_times.append((time.perf_counter() - t0) * 1000.0)
                if rep == 0:
                    out_seg = outs[0][0].astype(np.float32)
                    out_den = outs[1][0].astype(np.float32)
            pred_masks_all.append(np.argmax(out_seg, axis=0).astype(np.uint8))
            ref_masks_all.append(gt["ref_mask"])
            seg_max_aes.append(float(np.max(np.abs(out_seg - gt["ref_seg"]))))
            den_max_aes.append(float(np.max(np.abs(out_den - gt["ref_den"]))))
            den_maes.append(float(np.mean(np.abs(out_den - gt["ref_den"]))))

        lat_stats = summarize_ms(tile_times)
        if vname == "FP32 Baseline":
            fp32_p50_8t = lat_stats["p50_ms"]

        cat_pred = np.concatenate([m.ravel() for m in pred_masks_all])
        cat_ref = np.concatenate([m.ravel() for m in ref_masks_all])
        golden_miou, golden_per_cls = compute_miou(cat_pred, cat_ref, 5)
        golden_pix_acc = round(float(np.mean(cat_pred == cat_ref)) * 100.0, 4)

        # Whole-leaf 988x988
        leaf_mask, leaf_den, leaf_cnt = predict_whole_leaf(sess, in_name, whole_leaf_rgb)
        leaf_miou, _ = compute_miou(leaf_mask, whole_leaf_ref_mask, 5)
        leaf_pix_acc = round(float(np.mean(leaf_mask == whole_leaf_ref_mask)) * 100.0, 4)
        leaf_den_mae = float(np.mean(np.abs(leaf_den - whole_leaf_ref_den)))

        # Unseen 12 leaf crops vs FP32 ORT
        cur_unseen: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for ut in unseen_tensors:
            outs = sess.run(None, {in_name: ut})
            pm = np.argmax(outs[0][0], axis=0).astype(np.uint8)
            dm = outs[1][0].astype(np.float32)
            cur_unseen.append((pm, dm, count_from_density(dm)))

        if vname == "FP32 Baseline":
            fp32_unseen_outputs = cur_unseen

        u_pred_cat = np.concatenate([x[0].ravel() for x in cur_unseen])
        u_ref_cat = np.concatenate([x[0].ravel() for x in fp32_unseen_outputs])
        unseen_miou, _ = compute_miou(u_pred_cat, u_ref_cat, 5)
        unseen_pix_acc = round(float(np.mean(u_pred_cat == u_ref_cat)) * 100.0, 4)
        unseen_cnt_errs = [abs(a[2] - b[2]) for a, b in zip(cur_unseen, fp32_unseen_outputs)]
        unseen_cnt_mae = round(float(np.mean(unseen_cnt_errs)), 3)
        unseen_den_mae = float(np.mean([float(np.mean(np.abs(a[1] - b[1]))) for a, b in zip(cur_unseen, fp32_unseen_outputs)]))

        del sess
        gc.collect()

        row = {
            "variant": vname,
            "file": mpath.name,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1e6, 2),
            "size_mib": round(size_bytes / (1024 * 1024), 2),
            "size_reduction_pct": round((1.0 - size_bytes / fp32_size) * 100.0, 2),
            "cpu_8t_cold_load_ms": round(load_ms, 2),
            "cpu_8t_tile_640": lat_stats,
            "speedup_cpu_8t": round(fp32_p50_8t / lat_stats["p50_ms"], 3) if fp32_p50_8t else 1.0,
            "golden_4tiles_vs_pytorch": {
                "miou_pct": golden_miou,
                "pixel_match_pct": golden_pix_acc,
                "seg_logits_max_ae": round(max(seg_max_aes), 6),
                "density_max_ae": round(max(den_max_aes), 6),
                "density_mae": round(float(np.mean(den_maes)), 6),
                "per_class_iou_pct": golden_per_cls,
            },
            "whole_leaf_988_vs_pytorch": {
                "miou_pct": leaf_miou,
                "pixel_match_pct": leaf_pix_acc,
                "density_mae": round(leaf_den_mae, 6),
                "count_pred": leaf_cnt,
                "count_ref": whole_leaf_ref_count,
                "count_abs_err": abs(leaf_cnt - whole_leaf_ref_count),
            },
            "unseen_12crops_vs_fp32": {
                "miou_pct": unseen_miou,
                "pixel_match_pct": unseen_pix_acc,
                "density_mae": round(unseen_den_mae, 6),
                "count_mae": unseen_cnt_mae,
                "counts_pred": [x[2] for x in cur_unseen],
                "counts_ref": [x[2] for x in fp32_unseen_outputs],
            },
        }
        results.append(row)
        print(
            f"  size={row['size_mb']} MB (-{row['size_reduction_pct']}%), "
            f"CPU8T={lat_stats['p50_ms']:.1f} ms ({row['speedup_cpu_8t']:.2f}x), "
            f"Golden mIoU={golden_miou:.2f}%, Leaf cnt={leaf_cnt}/{whole_leaf_ref_count}, "
            f"Unseen12 mIoU={unseen_miou:.2f}% / cntMAE={unseen_cnt_mae}",
            flush=True,
        )

    return {
        "calibration_crops": len(calib_files),
        "unseen_eval_crops": len(unseen_crop_files),
        "excluded_head_nodes": len(head_exclude),
        "variants": results,
        "errors": t04_errors,
    }


def format_markdown(report: Dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# Experiment 4: ONNX Runtime INT8 PTQ Trade-off Report (STB-Diastudio)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **CPU**: `{env['cpu_name']}` ({env['cpu_physical_cores']}P / {env['cpu_logical_cores']}L cores, RAM {env['ram_total_gb']} GB)",
        f"- **Runtime**: Python `{env['python']}` | ONNX Runtime `{env['onnxruntime']}` | ONNX `{env['onnx']}`",
        "- **Evaluation Thread Baseline**: `CPU 8 threads` (`inter_op=1`, optimal P-core baseline established in Exp 3)",
        "",
        "## 1. QR Detector ONNX (YOLOv8s-seg, 47.38 MB FP32) — INT8 Static QDQ",
        "",
        f"- **Calibration**: `{report['qr_ptq']['calibration_images']}` unseen tray scan images (deduplicated against holdout)",
        f"- **Holdout Test**: `{report['qr_ptq']['holdout_images']}` unseen `sample-data` images (with end-to-end `pyzbar` QR decode)",
        "",
        "| Variant | Size (MB) | Size Drop | CPU 8T P50 (ms) | Speedup (8T) | CPU 4T P50 (ms) | Box Recall@0.5 | Mean IoU | Conf MAE | pyzbar Exact Decode |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["qr_ptq"]["variants"]:
        a = r["holdout_accuracy_vs_fp32"]
        l8 = r["latency"]["cpu_8t"]
        l4 = r["latency"]["cpu_4t"]
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.2f} | -{r['size_reduction_pct']:.1f}% | "
            f"**{l8['p50_ms']:.2f}** | **{r['speedup_cpu_8t']:.2f}x** | {l4['p50_ms']:.2f} | "
            f"{a['box_recall_pct']:.2f}% | {a['mean_matched_iou']:.4f} | {a['confidence_mae']:.4f} | "
            f"{a['pyzbar_exact_match_imgs']}/{a['pyzbar_ref_decoded_imgs']} ({a['pyzbar_agreement_pct']:.1f}%) |"
        )

    lines += [
        "",
        "## 2. BioNet T04 (ConvNeXt V2-Tiny Multi-Task, 121.22 MB FP32) — Dynamic vs Static QDQ vs Mixed-Precision",
        "",
        f"- **Calibration**: `{report['t04_ptq']['calibration_crops']}` real 640×640 leaf ROI crops (disjoint from evaluation)",
        f"- **Evaluation**: 4 golden PyTorch-ref tiles + 988×988 whole-leaf (ref count = `59`) + `{report['t04_ptq']['unseen_eval_crops']}` disjoint unseen leaf crops",
        "",
        "| Variant | Size (MB) | Size Drop | CPU 8T Tile P50 (ms) | Speedup (8T) | Golden 4-Tile mIoU | Golden Pix Match | Whole-Leaf Count (Ref=59) | Unseen 12-Crop mIoU | Unseen Count MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["t04_ptq"]["variants"]:
        g = r["golden_4tiles_vs_pytorch"]
        w = r["whole_leaf_988_vs_pytorch"]
        u = r["unseen_12crops_vs_fp32"]
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.2f} | -{r['size_reduction_pct']:.1f}% | "
            f"**{r['cpu_8t_tile_640']['p50_ms']:.1f}** | **{r['speedup_cpu_8t']:.2f}x** | "
            f"{g['miou_pct']:.2f}% | {g['pixel_match_pct']:.2f}% | "
            f"{w['count_pred']} (err={w['count_abs_err']}) | {u['miou_pct']:.2f}% | {u['count_mae']:.2f} |"
        )

    return "\n".join(lines) + "\n"


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import subprocess
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: STB-Diastudio ORT INT8 PTQ Benchmark")
    parser.add_argument("--qr-model", type=Path, default=Path(r"models/qr_detector.onnx"))
    parser.add_argument("--t04-model", type=Path, default=Path(r"models/stb_t04_fp32.onnx"))
    parser.add_argument("--qr-calib-dir", type=Path, default=Path(r"data/qr_calib"))
    parser.add_argument("--qr-holdout-dir", type=Path, default=Path(r"data/qr_holdout"))
    parser.add_argument("--t04-roi-dir", type=Path, default=Path(r"data/leaf_roi"))
    parser.add_argument("--fixture-dir", type=Path, default=Path(r"fixtures/t04"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"results"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.out_dir / "quantized_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    qr_res = benchmark_qr_suite(args.qr_model, args.qr_calib_dir, args.qr_holdout_dir, models_dir)
    gc.collect()
    t04_res = benchmark_t04_suite(args.t04_model, args.t04_roi_dir, args.fixture_dir, models_dir)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_name": get_cpu_name(),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "onnx": onnx.__version__,
        },
        "qr_ptq": qr_res,
        "t04_ptq": t04_res,
    }

    json_path = args.out_dir / "stb_int8_ptq_report.json"
    md_path = args.out_dir / "stb_int8_ptq_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    print(f"\nSaved JSON: {json_path}", flush=True)
    print(f"Saved MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
