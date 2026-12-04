# STB-Diastudio ONNX Runtime INT8 PTQ Trade-off Study

在 **i7-14700KF（CPU 8 线程最优基线）** 上，对 STB-Diastudio 两个核心生产模型（**YOLOv8s-seg QR 检测器 47.4 MB** 与 **ConvNeXt V2-Tiny 多任务网络 121.2 MB**）开展系统性 INT8 静态/动态后训练量化（PTQ）权衡实验，完整复盘 **opset 兼容排障、敏感层数学根因定位、混合精度回退与硬件选型决策**。

## 1. 实测对比汇总（CPU 8 线程，`inter_op=1`）

### 1.1 QR Detector（YOLOv8s-seg, `47.38 MB` FP32）
- 校准集：50 张与测试集去重隔离的原始托盘扫描图（文件与 640×640 像素 SHA-256 零交集）
- 评估集：43 张独立样图（共检出 60 框，简化裁框 `pyzbar` 链路在 FP32 下解出 15 张非空文本）

| 量化方案 | 文件体积 | 压缩率 | CPU 8T P50 | 加速比 | Box Recall@0.5 | Mean Matched IoU | Conf MAE | 简化 `pyzbar` 一致率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 Baseline（opset 12） | 47.38 MB | — | 120.75 ms | 1.00× | 100.00% (60/60) | 1.0000 | 0.0000 | 15/15 (100.0%) |
| INT8 Static QDQ（Full, MinMax） | 12.35 MB | -73.9% | 80.85 ms | 1.49× | **0.00% (0/60)** | N/A | N/A | **0/15 (0.0%)** |
| **INT8 Static QDQ（Head-FP32，排除 `/model.22/` 101 节点）** | **20.61 MB** | **-56.5%** | **107.02 ms** | **1.13×** | **100.00% (60/60)** | **0.9965** | **0.0010** | **14/15 (93.3%)** |

### 1.2 BioNet T04（ConvNeXt V2-Tiny 多任务, `121.22 MB` FP32）
- 校准集：50 个与评估集不重叠的真实 640×640 叶片 ROI 裁块
- 评估集：4 张黄金图块（含 PyTorch 参考）+ 988×988 整叶（参考计数 `59`）+ 12 个独立叶片裁块

| 量化方案 | 文件体积 | 压缩率 | CPU 8T Tile P50 | 加速比 | Golden 4-Tile mIoU | Golden 像素一致 | 整叶计数 (Ref=59) | Unseen 12-Crop mIoU | Unseen 计数 MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 Baseline（opset 17） | 121.22 MB | — | **615.08 ms** | 1.00× | 100.00% | 100.00% | 59 (err=0) | 100.00% | 0.00 |
| **INT8 Dynamic（权重量化）** | **31.22 MB** | **-74.2%** | 732.36 ms | **0.84×** | **92.89%** | **98.57%** | **60 (err=1)** | **92.27%** | 0.33 |
| INT8 Static QDQ（Full, MinMax） | 31.68 MB | -73.9% | 800.67 ms | **0.77×** | 76.59% | 96.56% | 63 (err=4) | 91.66% | 1.00 |
| INT8 Static QDQ（Mixed Head-FP32，排除 124 节点） | 32.77 MB | -73.0% | 766.04 ms | **0.80×** | 77.79% | 97.28% | **60 (err=1)** | 92.18% | **0.25** |

## 2. 四个高价值工程排障与根因发现

1. **ONNX Opset 12 → 13 规范排障**：QR 原模型为 opset 12，启用 `per_channel=True` QDQ 后插入带 `axis` 属性的 `DequantizeLinear` 触发 `INVALID_GRAPH`（per-axis 属性自 opset 13 引入），自动升级至 opset 13 并经 `quant_pre_process` 后解决。
2. **QR 全量化 Recall 归零的图级数学根因**：检查落盘全量图发现，出口 `/model.22/Concat_6` 将 `[0,640]` 坐标、Sigmoid `[0,1]` 置信度与 mask 系数拼入同一 per-tensor Q/DQ 张量（`scale = 2.5391674, zp = 4`）。半步长 `1.2696 > 1.0` 导致所有 `[0,1]` 置信度反量化恒为 `0.0`，被 `0.5` 阈值全部滤空。排除 `/model.22/` 后立刻恢复 `60/60`（IoU `0.9965`）。
3. **T04 Golden mIoU 看似骤降（76.59%）的真实机制**：4 张重叠 Golden 图块中 `class_3`（无菌坏死）仅占 `1.05%` 像素，静态量化在该稀有类 IoU 塌到 `14.41%`（Dynamic 为 `79.82%`），被 5 类等权宏平均拉低了 `15.55 pp`（其余 4 类均值达 `92.14%`）。保留 CGAM/输出头为 FP32 成功把整叶计数误差从 `+4` 压回 `+1`、Unseen MAE 从 `1.00` 降至 `0.25`。
4. **桌面 CPU INT8 反慢与 Entropy OOM 工程决策**：
   - `i7-14700KF` 支持 AVX2 与 128/256-bit AVX-VNNI，但不支持 AVX-512 VNNI；T04 含 18 个 7×7 Depthwise 卷积、22 个 LayerNorm、18 个 GRN `ReduceL2` 及 Attention，大量 Q/DQ 往返与低算术强度算子使 INT8 反而变慢 `19%–30%`；
   - 对 640×640 的 `/cgam_model/co_attention/Softmax`（`[1,4,6400,6400]` FP32，单张即 `655,360,000 B` = `625 MiB`），ORT 1.23.2 `Entropy` 校准器跨样本缓存原始激活触发 `BFCArena` 溢出；
   - **落地选型**：BioNet T04 生产环境明确**保留 FP32**（仅在极端分发体积约束下评估 Dynamic INT8）；QR 检测器可将 **Head-FP32 混合精度静态 INT8** 作为轻量化候选方案。

## 3. 复现用法

```bash
python run_int8_ptq_benchmark.py \
  --qr-model /path/to/qr_detector.onnx \
  --t04-model /path/to/stb_t04_fp32.onnx \
  --qr-calib-dir /path/to/qr_calib_images \
  --qr-holdout-dir /path/to/qr_holdout_images \
  --t04-roi-dir /path/to/leaf_roi_images \
  --fixture-dir /path/to/t04_fixtures \
  --out-dir ./results
```
