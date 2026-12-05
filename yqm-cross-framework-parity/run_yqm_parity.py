# -*- coding: utf-8 -*-
"""Reproduce the YQM weight audit and controlled FP32/FP16 comparison."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, __version__ as pillow_version
from scipy.optimize import linear_sum_assignment
import torch


OUTPUT = Path(__file__).resolve().parent
ROOT = Path("./yqm_workspace")
ANDROID = Path("./android_app/app/src/main")
NCNN_BRIDGE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cpu.h"
#include "net.h"

namespace {
bool write_tensor(const ncnn::Mat& tensor)
{
    if (tensor.dims != 3 || tensor.elemsize != sizeof(float) || tensor.elempack != 1)
        return false;
    for (int channel = 0; channel < tensor.c; ++channel)
    {
        const float* data = tensor.channel(channel);
        const size_t size = size_t(tensor.w) * tensor.h;
        if (std::fwrite(data, sizeof(float), size, stdout) != size)
            return false;
    }
    return true;
}
}

int main(int argc, char** argv)
{
    if (argc == 2)
    {
        std::printf("ncnn %s, x86 AVX2=%d, F16C=%d, AVX512 FP16=%d\n",
                    NCNN_VERSION_STRING, ncnn::cpu_support_x86_avx2(),
                    ncnn::cpu_support_x86_f16c(), ncnn::cpu_support_x86_avx512_fp16());
        return 0;
    }
    if (argc != 4 && argc != 5)
    {
        std::fprintf(stderr, "Usage: yqm_ncnn_bridge model.param model.bin input_size\n");
        return 1;
    }
    const int input_size = std::atoi(argv[3]);
    if (input_size != 640 && input_size != 800)
        return 1;
    ncnn::UnlockedPoolAllocator blob_allocator;
    ncnn::PoolAllocator workspace_allocator;
    ncnn::Net model;
    model.opt.num_threads = 4;
    model.opt.lightmode = true;
    model.opt.use_vulkan_compute = false;
    model.opt.blob_allocator = &blob_allocator;
    model.opt.workspace_allocator = &workspace_allocator;
    if (model.load_param(argv[1]) != 0 || model.load_model(argv[2]) != 0)
        return 2;

    if (argc == 5)
    {
        ncnn::Mat input(input_size, input_size, 3);
        input.fill(114.f / 255.f);
        ncnn::Extractor extractor = model.create_extractor();
        ncnn::Mat before_attention_reshape;
        if (extractor.input("in0", input) != 0
            || extractor.extract(argv[4], before_attention_reshape) != 0)
            return 12;
        std::printf("%d %d %d\n", before_attention_reshape.w,
                    before_attention_reshape.h, before_attention_reshape.c);
        return 0;
    }

    // Each request starts with bitmap width and height followed by RGBA8888 bytes.
    // Each response carries resized dimensions, normalized CHW, and three HWC heads.
    std::uint32_t size[2];
    while (std::fread(size, sizeof(size[0]), 2, stdin) == 2)
    {
        const int original_width = int(size[0]);
        const int original_height = int(size[1]);
        if (original_width <= 0 || original_height <= 0)
            return 3;
        std::vector<unsigned char> rgba(size_t(original_width) * original_height * 4);
        if (std::fread(rgba.data(), 1, rgba.size(), stdin) != rgba.size())
            return 4;

        const bool landscape = original_width > original_height;
        const int longest = landscape ? original_width : original_height;
        const float scale = float(input_size) / longest;
        const int width = landscape ? input_size : int(original_width * scale);
        const int height = landscape ? int(original_height * scale) : input_size;
        if (width <= 0 || height <= 0)
            return 5;
        ncnn::Mat pixels = ncnn::Mat::from_pixels_resize(
            rgba.data(), ncnn::Mat::PIXEL_RGBA2RGB,
            original_width, original_height, width, height);
        ncnn::Mat input;
        const int wpad = input_size - width;
        const int hpad = input_size - height;
        ncnn::copy_make_border(pixels, input, hpad / 2, hpad - hpad / 2,
                               wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);
        const float norms[] = {1.f / 255.f, 1.f / 255.f, 1.f / 255.f};
        input.substract_mean_normalize(nullptr, norms);

        ncnn::Extractor extractor = model.create_extractor();
        if (extractor.input("in0", input) != 0)
            return 6;
        const char* names[] = {"out0", "out1", "out2"};
        const int strides[] = {8, 16, 32};
        ncnn::Mat outputs[3];
        for (int i = 0; i < 3; ++i)
        {
            const auto grid = input_size / strides[i];
            if (extractor.extract(names[i], outputs[i]) != 0
                || outputs[i].c != grid || outputs[i].h != grid || outputs[i].w != 65)
            {
                std::fprintf(stderr, "Failed to extract %s as %d x %d x 65\n", names[i], grid, grid);
                return 7;
            }
        }
        const std::uint32_t resized[] = {std::uint32_t(width), std::uint32_t(height)};
        if (std::fwrite(resized, sizeof(resized[0]), 2, stdout) != 2 || !write_tensor(input))
            return 8;
        for (const ncnn::Mat& output : outputs)
        {
            if (!write_tensor(output))
                return 9;
        }
        if (std::fflush(stdout) != 0)
            return 10;
    }
    return std::feof(stdin) ? 0 : 11;
}
"""

STRIDES = (8, 16, 32)
MODELS = ("PyTorch", "ONNX Runtime", "ncnn")
IOU_THRESHOLDS = np.arange(50, 100, 5) / 100
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def artifact(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    size = path.stat().st_size
    return {"path": str(path), "bytes": size, "MB": size / 10**6,
            "MiB": size / 2**20, "sha256": sha.hexdigest()}


def linux(path):
    resolved = path.resolve()
    return "/mnt/" + resolved.drive[0].lower() + resolved.as_posix()[2:]


def images(directory):
    return sorted(item for item in directory.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)


def yolo_split(base, split):
    image_dir, label_dir = base / "images" / split, base / "labels" / split
    image_files = images(image_dir) if image_dir.is_dir() else []
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    pairs = [(path, labels[path.stem]) for path in image_files if path.stem in labels]
    return pairs, {"images": len(image_files), "labels": len(labels), "paired": len(pairs)}


def dataset(root):
    repo = root / "yolov10-main"
    wheat = repo / "yolo_dataset"
    voc = repo / "dataset"
    mirror = root / "YQM Deep/yolov10-main/dataset"
    data = {}
    train_hashes = set()
    for base in (wheat, voc, mirror):
        data[str(base)] = {}
        for split in ("train", "val", "test"):
            pairs, inventory = yolo_split(base, split)
            data[str(base)][split] = inventory
            if split == "train":
                train_hashes.update(artifact(p)["sha256"] for p, _ in pairs)
        voc_root = base / "VOCdevkit"
        if voc_root.is_dir():
            photos = {p.stem for p in images(voc_root / "JPEGImages")}
            xml_files = list((voc_root / "Annotations").glob("*.xml"))
            labels = {p.stem for p in xml_files}
            class_counts = Counter(name.text.strip() for file in xml_files
                                   for name in ET.parse(file).findall("./object/name") if name.text)
            data[str(base)]["VOCdevkit"] = {
                "images": len(photos), "xml_labels": len(labels), "paired": len(photos & labels),
                "annotated_objects_by_class": dict(class_counts)}
    review = root / "YQMTestData"
    reviews = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(review.glob("*.json"))]
    data[str(review)] = {
        "images": len(images(review)), "json_labels": len(reviews),
        "files_with_numeric_shape_scores": sum(
            any(isinstance(s.get("score"), (float, int)) for s in doc.get("shapes", [])) for doc in reviews),
    }
    chosen = []
    excluded = []
    seen = set()
    wheat_train, _ = yolo_split(wheat, "train")
    train_parents = {p.stem.split("_crop", 1)[0].removesuffix("_train") for p, _ in wheat_train}
    parent_overlaps = set()
    for cohort, base in (("variety_val", wheat), ("voc_val", voc)):
        pairs, _ = yolo_split(base, "val")
        for image, label in pairs:
            if cohort == "voc_val":
                xml = base / "VOCdevkit/Annotations" / f"{image.stem}.xml"
                if not xml.is_file():
                    excluded.append({"image": str(image), "reason": "VOC class provenance unavailable"})
                    continue
                classes = {node.text.strip() for node in ET.parse(xml).findall("./object/name") if node.text}
                if classes != {"spike"}:
                    excluded.append({"image": str(image), "reason": "VOC object class differs from wheat spike",
                                     "source_annotation": artifact(xml), "classes": sorted(classes)})
                    continue
            sha = artifact(image)["sha256"]
            if sha in train_hashes or sha in seen:
                excluded.append({"image": str(image), "reason": "duplicate image in known train or selected cohort"})
                continue
            parent = image.stem.split("_crop", 1)[0].removesuffix("_val")
            if cohort == "variety_val" and parent in train_parents:
                parent_overlaps.add(parent)
            chosen.append((cohort, image, label))
            seen.add(sha)
    return chosen, {
        "inventory": data,
        "finetuning_yaml": artifact(voc / "variaty_AI_finetuning.yaml"),
        "cohort_policy": "Use local spike validation. Exclude VOC non-wheat classes, exact train duplicates and scored JSON of unclear manual provenance.",
        "exact_duplicates_excluded": sum(entry["reason"].startswith("duplicate") for entry in excluded),
        "excluded": excluded,
        "variety_validation_parent_names": sorted({
            image.stem.split("_crop", 1)[0].removesuffix("_val")
            for cohort, image, _ in chosen if cohort == "variety_val"}),
        "variety_train_val_shared_parent_names": sorted(parent_overlaps),
    }


def ground_truth(label, width, height):
    rows = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        category, x, y, w, h = map(float, line.split())
        if category != 0 or not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
            raise ValueError(f"Invalid single-class YOLO annotation: {label} {line}")
        rows.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 4)
    maxima = np.array([width, height, width, height], dtype=np.float32)
    return np.clip(boxes * maxima, 0, maxima)


class Ncnn:
    def __init__(self, distro, binary, param, weights, size):
        self.cmd = ["wsl.exe", "-d", distro, "--exec", linux(binary),
                    linux(param), linux(weights), str(size)]
        self.size = size

    def __enter__(self):
        self.log = (OUTPUT / f"ncnn_{self.size}.stderr.log").open("wb")
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type:
            self.proc.kill()
        self.proc.stdin.close()
        self.proc.stdout.close()
        code = self.proc.wait(timeout=30)
        self.log.close()
        if code or (OUTPUT / f"ncnn_{self.size}.stderr.log").stat().st_size:
            if exc_type is None:
                raise RuntimeError(f"ncnn exit={code}. Review ncnn_{self.size}.stderr.log")

    def read(self, size):
        raw = self.proc.stdout.read(size)
        if len(raw) != size:
            raise RuntimeError(f"ncnn returned {len(raw)} of {size} expected bytes. Review bridge stderr log.")
        return raw

    def forward(self, rgba):
        width, height = rgba.size
        self.proc.stdin.write(struct.pack("<II", width, height))
        self.proc.stdin.write(rgba.tobytes())
        self.proc.stdin.flush()
        resized = struct.unpack("<II", self.read(8))
        size = self.size
        tensor = np.frombuffer(self.read(size * size * 3 * 4), dtype="<f4").reshape(1, 3, size, size).copy()
        heads = []
        for stride in STRIDES:
            grid = size // stride
            heads.append(np.frombuffer(self.read(grid * grid * 65 * 4), dtype="<f4").reshape(grid, grid, 65))
        return tensor, heads, resized


def load_pt(path):
    from ultralytics.nn.tasks import torch_safe_load

    checkpoint, _ = torch_safe_load(str(path))
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    return model.fuse(verbose=False)


def raw_pt(model, tensor, device):
    model.model[-1].export = True
    with torch.inference_mode():
        return [part[0].cpu().numpy() for part in model(torch.from_numpy(tensor).to(device))]


def conv_record(weight, bias, groups):
    return (len(bias), weight.size, groups), weight.astype(np.float32).ravel(), bias.astype(np.float32)


def ncnn_weights(param, binary):
    data = binary.read_bytes()
    offset = 0
    records = []
    tags = Counter()
    for line in param.read_text(encoding="utf-8").splitlines()[2:]:
        fields = line.split()
        if not fields or fields[0] not in {"Convolution", "ConvolutionDepthWise"}:
            continue
        props = dict(p.split("=", 1) for p in fields[4 + int(fields[2]) + int(fields[3]):])
        channels, size, groups = int(props["0"]), int(props["6"]), int(props.get("7", 1))
        if props.get("5") != "1":
            raise ValueError(f"Expected packed bias for {fields[1]}")
        tag = struct.unpack_from("<I", data, offset)[0]
        tags[f"0x{tag:08x}"] += 1
        dtype = {0x01306B47: "<f2", 0: "<f4"}[tag]
        offset += 4
        weight = np.frombuffer(data, dtype=dtype, count=size, offset=offset)
        offset = (offset + weight.nbytes + 3) // 4 * 4
        bias = np.frombuffer(data, dtype="<f4", count=channels, offset=offset)
        offset += bias.nbytes
        records.append(conv_record(weight, bias, groups))
    if offset != len(data):
        raise ValueError(f"ncnn conv parser consumed {offset} of {len(data)} bytes")
    return records, dict(tags)


def onnx_weights(model):
    initializers = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    records = []
    for node in model.graph.node:
        if node.op_type != "Conv" or "/dfl/" in node.name:
            continue
        weight, bias = (initializers[key] for key in node.input[1:])
        attributes = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
        records.append(conv_record(weight, bias, attributes.get("group", 1)))
    return records


def pt_weights(model):
    return [conv_record(layer.weight.detach().numpy(), layer.bias.detach().numpy(), layer.groups)
            for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.Conv2d)
            and (not name.startswith("model.23.") or ".one2one_" in name)]


def weight_compare(reference, candidate, half):
    first, second = defaultdict(list), defaultdict(list)
    for key, weight, bias in reference:
        first[key].append((weight, bias))
    for key, weight, bias in candidate:
        second[key].append((weight, bias))
    if Counter({key: len(val) for key, val in first.items()}) != Counter(
        {key: len(val) for key, val in second.items()}
    ):
        return {"status": "different convolution structure", "reference_layers": len(reference),
                "candidate_layers": len(candidate)}
    exact_layers = 0
    unequal_weights = 0
    unequal_biases = 0
    weight_sum = 0.
    bias_sum = 0.
    max_weight = 0.
    max_bias = 0.
    total_weights = 0
    total_biases = 0
    truncated_exact_layers = 0
    truncated_unequal_weights = 0
    for key, items in first.items():
        stride = max(1, key[1] // 257)
        options = second[key]
        costs = [[np.mean(np.abs(w[::stride] - v[::stride])) + np.mean(np.abs(b - c))
                  for v, c in options] for w, b in items]
        rows, cols = linear_sum_assignment(costs)
        for row, col in zip(rows, cols):
            target_w, target_b = items[row]
            weight, bias = options[col]
            if half:
                # ncnn float32_to_float16 truncates normal mantissas and
                # flushes values below the smallest normal FP16 to signed zero.
                bits = weight.view(np.uint32)
                exponent = ((bits >> 23) & 255).astype(np.int16) - 112
                normal = (exponent > 0) & (exponent < 31)
                payload = np.where(normal, (exponent.astype(np.uint32) << 10) | ((bits >> 13) & 1023),
                                   np.where(exponent >= 31, 0x7C00, 0))
                truncated = (((bits >> 16) & 0x8000) | payload).astype(np.uint16)
                target_bits = target_w.astype(np.float16).view(np.uint16)
                truncated_mismatches = int(np.count_nonzero(target_bits != truncated))
                truncated_unequal_weights += truncated_mismatches
                truncated_exact_layers += int(truncated_mismatches == 0)
                weight = weight.astype(np.float16).astype(np.float32)
            wd, bd = np.abs(target_w - weight), np.abs(target_b - bias)
            mismatch_w, mismatch_b = int(np.count_nonzero(wd)), int(np.count_nonzero(bd))
            exact_layers += int(mismatch_w == 0 and mismatch_b == 0)
            unequal_weights += mismatch_w
            unequal_biases += mismatch_b
            total_weights += wd.size
            total_biases += bd.size
            weight_sum += wd.sum(dtype=np.float64)
            bias_sum += bd.sum(dtype=np.float64)
            max_weight = max(max_weight, float(wd.max()))
            max_bias = max(max_bias, float(bd.max()))
    result = {
        "status": "same convolution structure", "layers": len(reference),
        "exact_layers_after_fp16_rne_when_applicable": exact_layers,
        "weights": total_weights, "biases": total_biases,
        "weight_exact_fraction": 1 - unequal_weights / total_weights,
        "bias_exact_fraction": 1 - unequal_biases / total_biases,
        "weight_mean_ae": weight_sum / total_weights, "weight_max_ae": max_weight,
        "bias_mean_ae": bias_sum / total_biases, "bias_max_ae": max_bias,
    }
    if half:
        result["exact_weight_layers_after_ncnn_fp16_conversion"] = truncated_exact_layers
        result["weight_bit_exact_fraction_after_ncnn_fp16_conversion"] = 1 - truncated_unequal_weights / total_weights
    return result


def decode(heads, width, height, resized, size, threshold):
    rows = []
    for head, stride in zip(heads, STRIDES):
        if head.shape != (size // stride, size // stride, 65):
            raise ValueError(f"Unexpected head shape for stride {stride}: {head.shape}")
        if not np.isfinite(head).all():
            raise ValueError("Non-finite raw network output")
        y, x = np.nonzero(head[..., 0] >= threshold)
        selected = head[y, x]
        logits = selected[:, 1:].reshape(-1, 4, 16)
        scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
        distances = (scores / scores.sum(axis=-1, keepdims=True)) @ np.arange(16, dtype=np.float32)
        centers = np.column_stack((x, y)).astype(np.float32) + np.float32(0.5)
        xyxy = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:])) * stride
        rows.append(np.column_stack((xyxy, selected[:, 0])))
    return unpad(np.concatenate(rows), width, height, resized, size)


def unpad(boxes, width, height, resized, size):
    boxes = boxes.astype(np.float32, copy=True)
    left = (size - resized[0]) // 2
    top = (size - resized[1]) // 2
    scale = np.float32(size) / np.float32(max(width, height))
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, height)
    return boxes[np.argsort(-boxes[:, 4], kind="stable")]


def iou(a, b):
    common = np.maximum(np.minimum(a[:, None, 2:4], b[None, :, 2:4]) -
                        np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=-1)
    area_a = np.maximum(a[:, 2:4] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:4] - b[:, :2], 0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - common
    return np.divide(common, union, out=np.zeros_like(common), where=union > 0)


def match(a, b):
    similarities = iou(a, b)
    eligible = similarities >= 0.50
    costs = np.where(eligible, similarities + min(len(a), len(b)) + 1, 0)
    x, y = linear_sum_assignment(costs, maximize=True)
    valid = eligible[x, y]
    return x[valid], y[valid], similarities[x[valid], y[valid]]


def ratio(numerator, denominator, reason="denominator is zero"):
    return float(numerator / denominator) if denominator else f"NA ({reason})"


def pair_metrics(series_a, series_b):
    matches = 0
    iou_sum = 0.
    score_gap = 0.
    for a, b in zip(series_a, series_b):
        x, y, values = match(a, b)
        matches += len(x)
        iou_sum += float(values.sum(dtype=np.float64))
        score_gap += float(np.abs(a[x, 4] - b[y, 4]).sum(dtype=np.float64))
    count_a, count_b = sum(map(len, series_a)), sum(map(len, series_b))
    return {"a_count": count_a, "b_count": count_b, "matches_iou_ge_0_50": matches,
            "symmetric_match_rate": ratio(2 * matches, count_a + count_b),
            "a_coverage": ratio(matches, count_a), "b_coverage": ratio(matches, count_b),
            "mean_matched_iou": ratio(iou_sum, matches),
            "matched_confidence_mae": ratio(score_gap, matches)}


def detect_metrics(preds, targets):
    ranked = sorted(((float(score), image, j) for image, boxes in enumerate(preds)
                     for j, score in enumerate(boxes[:, 4])), key=lambda v: -v[0])
    total_gt = sum(map(len, targets))
    if not total_gt:
        raise ValueError("Evaluation cohort has no ground-truth objects")
    overlaps = [iou(boxes, gt) for boxes, gt in zip(preds, targets)]
    aps = []
    for threshold in IOU_THRESHOLDS:
        used = [np.zeros(len(gt), dtype=bool) for gt in targets]
        true_positives = np.zeros(len(ranked))
        for i, (_, image, detection) in enumerate(ranked):
            candidates = np.where(used[image], -1, overlaps[image][detection])
            if candidates.size:
                best = candidates.argmax()
                if candidates[best] >= threshold:
                    used[image][best] = True
                    true_positives[i] = 1
        tp = true_positives.cumsum()
        recall = tp / total_gt
        precision = tp / np.arange(1, len(ranked) + 1)
        aps.append(float(np.mean([precision[recall >= r].max(initial=0) for r in np.linspace(0, 1, 101)])))
        if threshold == 0.50:
            count_tp = int(true_positives.sum())
    return {"mAP50": aps[0], "mAP50_95": float(np.mean(aps)),
            "precision_at_iou50": ratio(count_tp, len(ranked)), "recall_at_iou50": ratio(count_tp, total_gt),
            "predictions": len(ranked), "ground_truth": total_gt, "true_positives_at_iou50": count_tp,
            "AP_by_IoU": dict(zip([f"{x:.2f}" for x in IOU_THRESHOLDS], aps))}


def count_metrics(pred, ref):
    pred_counts, ref_counts = np.array(list(map(len, pred))), np.array(list(map(len, ref)))
    error = pred_counts - ref_counts
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "relative_total_error": ratio(int(error.sum()), int(ref_counts.sum())),
            "predicted_total": int(pred_counts.sum()), "reference_total": int(ref_counts.sum())}


class TensorComparison:
    def __init__(self):
        self.n = 0
        self.absolute = self.max_ae = self.dot = self.square_a = self.square_b = 0.

    def add(self, a, b):
        a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
        delta = np.abs(a - b)
        self.n += delta.size
        self.absolute += delta.sum()
        self.max_ae = max(self.max_ae, delta.max())
        self.dot += a @ b
        self.square_a += a @ a
        self.square_b += b @ b

    def summary(self):
        return {"elements": self.n, "max_ae": float(self.max_ae),
                "mean_ae": ratio(self.absolute, self.n),
                "cosine": ratio(self.dot, np.sqrt(self.square_a * self.square_b))}


def make_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def ort_predictions(session, tensor, width, height, resized, threshold):
    results = session.run(None, {session.get_inputs()[0].name: tensor})
    size = tensor.shape[-1]
    if len(results) == 1 and results[0].shape == (1, 300, 6):
        flat = results[0][0]
        if not np.isfinite(flat).all() or np.any(flat[:, 5] != 0):
            raise ValueError("Unexpected packed YOLOv10 predictions")
        return unpad(flat[flat[:, 4] >= threshold, :5], width, height, resized, size)
    return decode([out[0] for out in results], width, height, resized, size, threshold)


def candidates(root, extension, app_root):
    matches = sorted(root.rglob(f"*.{extension}")) + sorted(app_root.rglob(f"*.{extension}"))
    return [path for path in matches if "sam2" not in path.parts
            and "ncnn-android-yolov8-main" not in path.parts and ".git" not in path.parts]


def compare_candidates(args, native, chosen, binary, param, weights):
    pt_items = {}
    ort_items = {}
    probe_images = [chosen[i][1] for i in sorted({0, len(chosen) // 2, len(chosen) - 1})]
    probes = []
    with Ncnn(args.distro, binary, param, weights, args.ncnn_export_size) as bridge:
        for path in probe_images:
            with Image.open(path) as image:
                rgba = image.convert("RGBA")
            tensor, heads, resized = bridge.forward(rgba)
            if not np.all(np.asarray(rgba.getchannel("A")) == 255):
                raise ValueError(f"Unexpected translucent probe image: {path}")
            boxes = decode(heads, *rgba.size, resized, args.ncnn_export_size, args.threshold)
            probes.append((tensor, heads, resized, rgba.size, boxes))
    native_boxes = [probe[4] for probe in probes]

    for path in candidates(args.root, "pt", args.android.parents[3]):
        info = artifact(path)
        sha = info["sha256"]
        if sha in pt_items:
            pt_items[sha]["aliases"].append(str(path))
            continue
        print(f"Audit PyTorch {path}", flush=True)
        model = load_pt(path)
        item = pt_items[sha] = {"file": info, "aliases": [], "classes": int(model.model[-1].nc),
                                "reg_max": int(model.model[-1].reg_max)}
        if item["classes"] != 1 or item["reg_max"] != 16:
            item["weight_check"] = {"status": "incompatible task head"}
            continue
        item["weight_check"] = weight_compare(native, pt_weights(model), half=True)
        if item["weight_check"]["status"] != "same convolution structure":
            continue
        model.to(args.device)
        model_boxes = []
        raw_comparison = TensorComparison()
        for tensor, heads, resized, (w, h), _ in probes:
            candidate_heads = raw_pt(model, tensor, args.device)
            model_boxes.append(decode(candidate_heads, w, h, resized, args.ncnn_export_size, args.threshold))
            for a, b in zip(heads, candidate_heads):
                raw_comparison.add(a, b)
        item["forward_box_check"] = pair_metrics(native_boxes, model_boxes)
        item["forward_raw_output_check"] = raw_comparison.summary()

    for path in candidates(args.root, "onnx", args.android.parents[3]):
        info = artifact(path)
        sha = info["sha256"]
        if sha in ort_items:
            ort_items[sha]["aliases"].append(str(path))
            continue
        print(f"Audit ONNX {path}", flush=True)
        model = onnx.load(str(path))
        def graph_shape(value):
            return [d.dim_value if d.HasField("dim_value") else d.dim_param
                    for d in value.type.tensor_type.shape.dim]
        item = ort_items[sha] = {"file": info, "aliases": [], "inputs": {
            x.name: graph_shape(x) for x in model.graph.input}, "outputs": {
            x.name: graph_shape(x) for x in model.graph.output}}
        if not any(shape[-1:] in ([65], [6]) for shape in item["outputs"].values()):
            item["weight_check"] = {"status": "incompatible task head"}
            continue
        item["weight_check"] = weight_compare(native, onnx_weights(model), half=True)
        if item["weight_check"]["status"] != "same convolution structure":
            continue
        if list(item["inputs"].values())[0] != [1, 3, args.ncnn_export_size, args.ncnn_export_size]:
            item["forward_box_check"] = {"status": "source input size differs from native ncnn graph"}
            continue
        session = make_session(path)
        ort_boxes = [ort_predictions(session, tensor, w, h, resized, args.threshold)
                     for tensor, _, resized, (w, h), _ in probes]
        item["forward_box_check"] = pair_metrics(native_boxes, ort_boxes)
        if len(item["outputs"]) == 3:
            raw_comparison = TensorComparison()
            name = session.get_inputs()[0].name
            for tensor, heads, _, _, _ in probes:
                for actual, output in zip(heads, session.run(None, {name: tensor})):
                    raw_comparison.add(actual, output[0])
            item["forward_raw_output_check"] = raw_comparison.summary()

    def score(item):
        check = item["weight_check"]
        return check.get("weight_mean_ae", float("inf")) + check.get("bias_mean_ae", 0)

    ordered_pt = sorted(pt_items.values(), key=score)
    ordered_ort = sorted(ort_items.values(), key=score)
    return ordered_pt, ordered_ort, list(map(str, probe_images))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def patch_param_640(param, path):
    replacements = {
        "Reshape reshape_158 1 1 119 120 0=625 1=128 2=4": ("0=625", "0=400"),
        "Reshape reshape_159 1 1 130 131 0=25 1=25 2=256": ("0=25 1=25", "0=20 1=20"),
        "Reshape reshape_160 1 1 124 132 0=25 1=25 2=256": ("0=25 1=25", "0=20 1=20"),
    }
    fixes = []
    lines = param.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        normalized = " ".join(line.split())
        if normalized in replacements:
            old, new = replacements[normalized]
            fixed = line.replace(old, new)
            fixes.append({"line": index + 1, "before": normalized, "after": " ".join(fixed.split())})
            lines[index] = fixed
    if len(fixes) != 3:
        raise ValueError("The expected three 800-pixel PSA reshapes were not all found")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return fixes


def export_640(model, path):
    model.cpu().model[-1].export = True
    dummy = torch.zeros(1, 3, 640, 640, dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(path), input_names=["images"],
                          output_names=["out0", "out1", "out2"], opset_version=12,
                          do_constant_folding=True)
    onnx.checker.check_model(str(path))


def experiment(args, selected, pt, onnx_path, params, weights, binary, size):
    session = make_session(onnx_path)
    raw = {f"{a} vs {b}": {f"{s}/{k}": TensorComparison() for s in STRIDES
                           for k in ("all", "confidence", "DFL")} for a, b in combinations(MODELS, 2)}
    targets, rows = [], []
    predictions = {framework: [] for framework in MODELS}
    pt.to(args.device)
    with Ncnn(args.distro, binary, params, weights, size) as bridge:
        for index, (cohort, path, label) in enumerate(selected, 1):
            print(f"{size}px {index}/{len(selected)} {path.name}", flush=True)
            with Image.open(path) as image:
                exif_orientation = int(image.getexif().get(274, 1))
                rgba = image.convert("RGBA")
            if rgba.getchannel("A").getextrema() != (255, 255):
                raise ValueError(f"Android premultiplied alpha is not supported for {path}")
            w, h = rgba.size
            tensor, nc_heads, resized = bridge.forward(rgba)
            inp = session.get_inputs()[0]
            op_heads = [output[0] for output in session.run(None, {inp.name: tensor})]
            heads = dict(zip(MODELS, (raw_pt(pt, tensor, args.device), op_heads, nc_heads)))
            gt = ground_truth(label, w, h)
            targets.append(gt)
            for name, model_heads in heads.items():
                predictions[name].append(decode(model_heads, w, h, resized, size, args.threshold))
            for a, b in combinations(MODELS, 2):
                comparison = raw[f"{a} vs {b}"]
                for stride, v, u in zip(STRIDES, heads[a], heads[b]):
                    for key, group in (("all", slice(None)), ("confidence", slice(0, 1)), ("DFL", slice(1, 65))):
                        comparison[f"{stride}/{key}"].add(v[..., group], u[..., group])
            counts = {name: len(result[-1]) for name, result in predictions.items()}
            rows.append({"image": artifact(path), "annotation": artifact(label), "cohort": cohort,
                         "original_wh": [w, h], "resized_wh": list(resized),
                         "exif_orientation": exif_orientation, "gt_count": len(gt), "counts": counts,
                         "ground_truth_xyxy": gt.tolist(),
                         "predictions_xyxy_score": {name: result[-1].tolist()
                                                    for name, result in predictions.items()},
                         "errors_vs_gt": {key: count - len(gt) for key, count in counts.items()},
                         "errors_vs_pt": {key: count - counts["PyTorch"] for key, count in counts.items()}})

    def summarize(indices):
        gt = [targets[i] for i in indices]
        boxes = {name: [predictions[name][i] for i in indices] for name in MODELS}
        metrics = {}
        for name, pred in boxes.items():
            metrics[name] = {"detection": detect_metrics(pred, gt),
                             "count_vs_ground_truth": count_metrics(pred, gt),
                             "count_vs_pytorch": count_metrics(pred, boxes["PyTorch"])}
        ref_ap = metrics["PyTorch"]["detection"]["mAP50"]
        for metrics_row in metrics.values():
            metrics_row["detection"]["delta_mAP50_vs_pytorch"] = metrics_row["detection"]["mAP50"] - ref_ap
        return {"images": len(indices), "frameworks": metrics,
                "box_pair_metrics": {f"{a} vs {b}": pair_metrics(boxes[a], boxes[b])
                                     for a, b in combinations(MODELS, 2)}}

    return {"input_size": size, "input_confidence_threshold": args.threshold,
            "parameter_file": artifact(params), "onnx_file": artifact(onnx_path),
            "head_shapes_hwc": [[size // s, size // s, 65] for s in STRIDES],
            "all": summarize(list(range(len(rows)))),
            "cohorts": {cohort: summarize([i for i, row in enumerate(rows) if row["cohort"] == cohort])
                        for cohort in sorted({row["cohort"] for row in rows})},
            "raw_tensor_parity": {pair: {k: stats.summary() for k, stats in comparisons.items()}
                                  for pair, comparisons in raw.items()},
            "per_image": rows}


def percent(number):
    return f"{number:.4%}" if isinstance(number, (float, int)) else number


def decimal(number):
    return f"{number:.6g}" if isinstance(number, (float, int)) else number


def report_markdown(report):
    m = report["models"]
    data = report["dataset"]
    lines = [
        "# YQM 实验 2 · 跨框架精度对齐",
        "",
        "生产 ncnn 权重与选中的 PyTorch 检查点及 ONNX 导出共源。生产 `.param` 的注意力层固定为 800 像素导出尺寸，而 Android JNI 实际传入 640×640。两种口径分别实测。保留生产 `.param` 的 800 像素运行用于验证原资产，640 像素运行仅在输出目录修正三个 Reshape，二者使用同一个生产 `.bin`。",
        "",
        "## 模型和同源性",
        "",
        "| 文件 | bytes | MB | MiB | SHA-256 |",
        "|---|---:|---:|---:|---|",
    ]
    for description, file in m.items():
        lines.append(f"| {description} · `{Path(file['path']).name}` | {file['bytes']:,} | {file['MB']:.6f} | {file['MiB']:.6f} | `{file['sha256']}` |")
    lines.extend(["", f"PyTorch 检查点位于 `{m['PyTorch']['path']}`。800 像素 ONNX 位于 `{m['ONNX 原始导出']['path']}`。",
                  "", "使用三张真实麦穗图，在原 ncnn 图的有效 800 像素输入尺寸比较全部结构兼容候选。ncnn 文件的卷积权重按 `.param` 逐层解析。卷积核按 ncnn FP32→FP16 规则逐位核对，正常数尾数截断，低于最小 FP16 正规数的值归零。Bias 保持 FP32。ONNX 中整合了 TopK 的 `[1,300,6]` 候选比较解码框和权重，三尺度原始头另做逐元素比较。",
                  "", "| 候选 | 卷积核 FP16 位一致率 | FP32 bias 一致率 | 框匹配率 | 匹配框平均 IoU |",
                  "|---|---:|---:|---:|---:|"])
    for group in ("pytorch_candidates", "onnx_candidates"):
        for item in report["lineage"][group]:
            check = item["weight_check"]
            box = item.get("forward_box_check", {})
            if check["status"] != "same convolution structure":
                lines.append(f"| `{item['file']['path']}` | {check['status']} | — | — | — |")
                continue
            lines.append(f"| `{item['file']['path']}` | {percent(check['weight_bit_exact_fraction_after_ncnn_fp16_conversion'])} | {percent(check['bias_exact_fraction'])} | {percent(box.get('symmetric_match_rate', '—'))} | {decimal(box.get('mean_matched_iou', '—'))} |")
    direct = report["lineage"]["selected_pytorch_vs_source_onnx_fp32_weights"]
    lines.extend(["", f"选中 PT 与选中 ONNX 的 {direct['layers']} 层熔合卷积包含 {direct['weights']:,} 个核元素和 {direct['biases']:,} 个 bias。FP32 核和 bias 逐值一致率分别为 {percent(direct['weight_exact_fraction'])} 和 {percent(direct['bias_exact_fraction'])}。生产 ncnn 核按 ncnn 编码转换后逐位一致，bias 数值逐一一致。候选 SHA-256、镜像路径、逐头前向指标和三个 Reshape 的替换见 JSON。",
                  "", "## 测试图集",
                  "", f"统一使用 `<YQM_ROOT>/yolo_dataset/images/val` 的 {data['images']} 张图和 `labels\\val` 的 {data['gt_objects']} 个麦穗框。该验证集由项目说明与品系微调配置索引。按 SHA-256 检查可见训练图和重复图片，剔除 {data['exact_duplicates_excluded']} 张。按文件名归并，{len(data['variety_validation_parent_names'])} 个原图组中有 {len(data['variety_train_val_shared_parent_names'])} 个也出现在品系微调 train 中。指标描述这组裁片上的框架一致性和对既有标签的准确率。历史生产模型的训练集归档路径当前不可访问，独立照片留出和标签人工复核过程无法核验。",
                  "", f"两份 `dataset` 镜像的 VOC 标注原类别为 `ship`，即使 YOLO 转换后的类别索引是 0，也不能作为麦穗真值。`dataset/images/test` 的图名与 `labels/test` 无同名配对。`YQMTestData` 中 {data['inventory'][str(Path(report['paths']['yqm_root']) / 'YQMTestData')]['files_with_numeric_shape_scores']} 份 JSON 含检测分数，缺少独立人工校验来源。",
                  "", "## 预处理、解码和指标",
                  "", "每张图用 Pillow 解码为不透明 RGBA8888，忽略 EXIF 自动旋转，与 BitmapFactory 的像素方向口径一致。复用 ncnn RGBA→RGB resize，按长边缩放，短边按 C++ float 乘法截断，居中补 114，逐通道乘 1/255。Windows 两端直接接收 ncnn bridge 输出的同一 FP32 NCHW。生产 JNI `PIXEL_BGR2RGB` 调用中的转换目标由 ncnn 根据位图格式解释为 RGB。此实验使用 Android 单块 `count=1`。",
                  "", f"各尺度头依次为 `out0/out1/out2`，步长 8/16/32，每格先 1 个 sigmoid 概率，再 64 个 DFL logits。按 `score ≥ {report['runs']['controlled_640']['input_confidence_threshold']:.2f}` 选框，16 个 bins 做 softmax 期望，使用半格中心坐标，减 padding、按原比例还原并裁边，最后按得分排序。关闭 NMS，无 TopK 上限。mAP 使用固定阈值下剩余框的 101 点插值 AP，按 IoU 0.50–0.95 逐级计算。计数为输出框数。跨框架配对先最大化 IoU≥0.50 的一对一匹配数，再最大化总 IoU。匹配率使用 `2×匹配数/(A框数+B框数)`。总计数偏差使用带符号的 `(预测总数−参考总数)/参考总数`。"])

    for key, title in (("controlled_640", "640 像素 · 修正图，复用生产权重"),
                       ("as_exported_800", "800 像素 · 原始 Android 资产和原 ONNX")):
        run = report["runs"][key]
        summary = run["all"]
        lines.extend(["", f"## {title}", "",
                      "| 框架 | mAP@.50 | mAP@.50:.95 | Precision | Recall | ΔmAP@.50 vs PT | 计数 | MAE vs 真值 | RMSE vs 真值 | 总偏差 vs 真值 | MAE vs PT | RMSE vs PT | 总偏差 vs PT |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for framework, values in summary["frameworks"].items():
            ap, gt, pt = (values[k] for k in ("detection", "count_vs_ground_truth", "count_vs_pytorch"))
            entries = [framework] + [percent(ap[k]) for k in
                                      ("mAP50", "mAP50_95", "precision_at_iou50", "recall_at_iou50", "delta_mAP50_vs_pytorch")]
            entries += [str(gt["predicted_total"]), decimal(gt["mae"]), decimal(gt["rmse"]), percent(gt["relative_total_error"]),
                        decimal(pt["mae"]), decimal(pt["rmse"]), percent(pt["relative_total_error"])]
            lines.append("| " + " | ".join(entries) + " |")
        lines.extend(["", "| 框对齐 | 匹配框数 | 匹配率 | 平均 IoU | 置信度 MAE |",
                      "|---|---:|---:|---:|---:|"])
        for pair, stats in summary["box_pair_metrics"].items():
            lines.append(f"| {pair} | {stats['matches_iou_ge_0_50']} | {percent(stats['symmetric_match_rate'])} | {decimal(stats['mean_matched_iou'])} | {decimal(stats['matched_confidence_mae'])} |")
        lines.extend(["", "| 张量对齐 | 步长 | Max AE | Mean AE | Cosine |", "|---|---:|---:|---:|---:|"])
        for pair, stats in run["raw_tensor_parity"].items():
            for stride in STRIDES:
                raw = stats[f"{stride}/all"]
                lines.append(f"| {pair} | {stride} | {decimal(raw['max_ae'])} | {decimal(raw['mean_ae'])} | {raw['cosine']:.10f} |")
    lines.extend(["", "## 复现和边界", "",
                  "生产图的注意力层 `reshape_158` 固定为 `625×128×4`，`reshape_159/160` 固定为 `25×25×256`。在原图上只前向到 `reshape_158` 的输入 blob `119`，实测 640 输入为 `20×20×512`（204,800 元素），800 输入为 `25×25×512`（320,000 元素）。原图的 640 全图前向存在形状失配，实验结果仅使用有效的 800 原图及 640 修正图。",
                  "", f"运行于 `{report['environment']['python']}`，PyTorch {report['environment']['torch']}（{report['environment']['device']}，禁用 TF32），ONNX Runtime {report['environment']['onnxruntime']}（CPU），WSL `{report['environment']['distro']}` 中 {report['environment']['ncnn']}（CPU，4 线程）。FP16 指生产卷积核的存储格式，ncnn bias 保留 FP32。本机 x86 数值不能替代 Android ARM 内核和 Bitmap 解码的设备测试。",
                  "", "复现命令", "", "```powershell",
                  "& 'python' -B 'run_yqm_parity.py'",
                  "```", "", "脚本生成同目录的 `yqm_ncnn_bridge.cpp`，从原项目只读链接已有 Linux 静态库。640 派生 `.param` 和 ONNX 均写入同一输出目录。默认先执行同源性筛选，只有权重和前向双重证据达标时才评测。JSON 包含逐图输入与标注哈希、原图坐标下的预测框、参考框和计数误差。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--android", type=Path, default=ANDROID)
    parser.add_argument("--distro", help="WSL distribution name (uses the host default if omitted)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=["cpu", "cuda"])
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    args.ncnn_export_size = 800
    os.chdir(OUTPUT)
    os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "ultralytics_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_config")
    os.environ["TORCH_HOME"] = str(OUTPUT / "torch_cache")
    sys.path.insert(0, str(args.root / "yolov10-main"))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    library = args.root / "YQM Deep/ncnn-android-yolov8-main/yolov10-ncnn-main"
    wsl = ["wsl.exe"]
    if args.distro:
        wsl.extend(["-d", args.distro])
    wsl.append("--exec")
    binary = OUTPUT / "yqm_ncnn_bridge"
    source = OUTPUT / "yqm_ncnn_bridge.cpp"
    source.write_text(NCNN_BRIDGE_CPP, encoding="utf-8")
    archive = library / "lib/libncnn.a"
    subprocess.run(wsl + ["g++", "-std=c++11", "-O2", "-fopenmp", "-pthread",
                          "-I", linux(library / "include/ncnn"), linux(source), linux(archive),
                          "-o", linux(binary)], check=True)
    runtime = subprocess.check_output(wsl + [linux(binary), "--version"], text=True).strip()
    selected, dataset_info = dataset(args.root)
    param = args.android / "assets/yolov10.ncnn.param"
    weights = args.android / "assets/yolov10.ncnn.bin"
    detect_source = args.android / "cpp/detect.cpp"
    protected = {p: artifact(p) for p in (param, weights, archive, detect_source)}
    reference, tags = ncnn_weights(param, weights)
    attention_input_shapes = {
        str(size): [int(value) for value in subprocess.check_output(
            wsl + [linux(binary), linux(param), linux(weights), str(size), "119"], text=True).split()]
        for size in (640, 800)
    }
    if attention_input_shapes != {"640": [20, 20, 512], "800": [25, 25, 512]}:
        raise ValueError(f"Unexpected original ncnn attention input shapes: {attention_input_shapes}")
    pt_candidates, onnx_candidates, probes = compare_candidates(args, reference, selected, binary, param, weights)
    lineage = {"ncnn_convolutions": len(reference), "ncnn_weight_storage_tags": tags, "probe_images": probes,
               "pytorch_candidates": pt_candidates, "onnx_candidates": onnx_candidates}
    write_json(OUTPUT / "yqm_lineage_audit.json", lineage)
    if args.audit_only:
        return

    pt_item = pt_candidates[0]
    # The baseline uses a source ONNX with native-scale raw heads and no top-K.
    ort_item = next(item for item in onnx_candidates if len(item["outputs"]) == 3
                    and item["weight_check"]["status"] == "same convolution structure"
                    and "forward_raw_output_check" in item)
    for item in (pt_item, ort_item):
        fingerprint = item["weight_check"]
        forward = item["forward_box_check"]
        if fingerprint["weight_bit_exact_fraction_after_ncnn_fp16_conversion"] != 1 \
                or fingerprint["bias_exact_fraction"] != 1 \
                or forward["symmetric_match_rate"] < 0.95 or forward["mean_matched_iou"] < 0.95 \
                or item["forward_raw_output_check"]["cosine"] < 0.999:
            raise ValueError(f"Cannot confirm lineage for {item['file']['path']}. Review yqm_lineage_audit.json.")
    pt_file, ort_file = Path(pt_item["file"]["path"]), Path(ort_item["file"]["path"])
    pt = load_pt(pt_file)
    pt_onnx_check = weight_compare(pt_weights(pt), onnx_weights(onnx.load(str(ort_file))), half=False)
    if pt_onnx_check["weight_exact_fraction"] != 1 or pt_onnx_check["bias_exact_fraction"] != 1:
        raise ValueError("PT and source ONNX fused weights differ")
    lineage["selected_pytorch_vs_source_onnx_fp32_weights"] = pt_onnx_check
    lineage["decision"] = "Same training weights, 800-pixel source export, Android JNI requests 640 pixels."
    param_640 = OUTPUT / "yolov10.android_shape_640.ncnn.param"
    ort_640 = OUTPUT / "yolov10.one2one_640.fp32.onnx"
    lineage["ncnn_param_shape_patch"] = patch_param_640(param, param_640)
    export_640(pt, ort_640)
    ort_640_check = weight_compare(onnx_weights(onnx.load(str(ort_file))),
                                  onnx_weights(onnx.load(str(ort_640))), half=False)
    lineage["source_800_vs_generated_640_onnx_fp32_weights"] = ort_640_check
    if ort_640_check["weight_exact_fraction"] != 1 or ort_640_check["bias_exact_fraction"] != 1:
        raise ValueError("640 ONNX and 800 ONNX hashes/weights require inspection")

    run_640 = experiment(args, selected, pt, ort_640, param_640, weights, binary, 640)
    run_800 = experiment(args, selected, pt, ort_file, param, weights, binary, 800)
    dataset_info["images"] = len(selected)
    dataset_info["gt_objects"] = sum(row["gt_count"] for row in run_640["per_image"])
    dataset_info["cohort_image_counts"] = dict(Counter(row["cohort"] for row in run_640["per_image"]))
    unchanged = [file for path, file in protected.items() if artifact(path) == file]
    if len(unchanged) != len(protected):
        raise RuntimeError("A protected input changed during benchmark")
    if artifact(pt_file) != pt_item["file"] or artifact(ort_file) != ort_item["file"]:
        raise RuntimeError("PT or ONNX source changed during benchmark")
    for row in run_640["per_image"] + run_800["per_image"]:
        for key in ("image", "annotation"):
            if artifact(Path(row[key]["path"])) != row[key]:
                raise RuntimeError(f"Protected dataset artifact changed: {row[key]['path']}")
    report = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paths": {"yqm_root": str(args.root), "android_main": str(args.android)},
        "environment": {"python": sys.executable, "python_version": platform.python_version(),
                        "device": args.device, "torch": str(torch.__version__), "onnx": onnx.__version__,
                        "onnxruntime": ort.__version__, "pillow": pillow_version,
                        "numpy": np.__version__, "host": platform.platform(),
                        "distro": args.distro, "ncnn": runtime,
                        "ncnn_library": protected[archive], "ncnn_bridge_source": artifact(source),
                        "cuda_gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU only",
                        "wsl_compiler": subprocess.check_output(wsl + ["g++", "--version"], text=True).splitlines()[0]},
        "models": {"PyTorch": pt_item["file"], "ONNX 原始导出": ort_item["file"],
                   "ncnn 生产 param": protected[param], "ncnn 生产 bin": protected[weights],
                   "ONNX 640 派生": artifact(ort_640), "ncnn 640 派生 param": artifact(param_640)},
        "production_contract": {"status": "800-built attention graph conflicts with JNI input 640",
                                "source": protected[detect_source],
                                "android_ncnn_version": "20240820", "jni_input_size": 640,
                                "ncnn_asset_static_size": 800, "valid_640_uses_derivative_param": True,
                                "original_ncnn_attention_blob119_whc_by_input": attention_input_shapes,
                                "original_ncnn_reshape158_target_elements": 625 * 128 * 4,
                                "channel_mapping": "RGBA8888 -> RGB",
                                "upstream_bitmap_source": "Tencent/ncnn tag 20240820 src/mat_pixel_android.cpp",
                                "production_confidence_threshold": 0.30, "padding": 114, "reg_max": 16,
                                "strides": list(STRIDES), "nms": False},
        "lineage": lineage,
        "dataset": dataset_info,
        "protected_core_inputs_verified": unchanged,
        "runs": {"controlled_640": run_640, "as_exported_800": run_800},
    }
    write_json(OUTPUT / "yqm_parity_report.json", report)
    (OUTPUT / "yqm_parity_report.md").write_text(report_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
