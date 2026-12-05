# STB-Diastudio ONNX Runtime Multi-EP Benchmark

面向双任务视觉模型（**ConvNeXt V2-Tiny 病斑分割 + 孢子壳密度图回归，121.2 MB FP32 ONNX**）与二维码检测模型（**YOLOv8s-seg，47.4 MB FP32 ONNX**）的推理基准。本报告记录 **CUDA / CPU** 实测。应用支持 DirectML 选型，脚本可在适用环境探测 DirectML / CoreML。

## 1. 测试环境与协议

- **硬件**：Intel Core i7-14700KF（20 物理核 = 8P+12E，28 线程，31.8 GB RAM）+ NVIDIA GeForce RTX 4080 SUPER（16376 MiB，驱动 `610.88`）
- **运行时**：Windows 11 · Python `3.12.7` · ONNX Runtime `1.23.2` · `ORT_ENABLE_ALL` 图优化
- **评测协议**：
  - 纯推理 640×640 图块：`Warmup=3`，4 张真实图块各重复 5 次（`n=20`）；
  - 988×988 整叶滑窗（名义 20% 重叠、高斯加权融合 + 峰值计数）：`Warmup=2`，重复 5 次（`n=5`），拆解 `preprocess` / `ort_forward` / `fusion_post` 三阶段。

## 2. BioNet T04（121.22 MB / 115.60 MiB）多后端实测结果

| 执行配置 | 单次冷加载 | 640×640 图块 P50 | 640×640 图块 P95 | 吞吐 (tiles/s) | 988×988 整叶 P50（前处理 / ORT / 融合） | 相对最优 CPU 8T 加速 | 数值对齐（vs PyTorch） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CUDA (RTX 4080 SUPER)** | 1.32 s | **24.94 ms** | 26.57 ms | **40.10** | **231.3 ms**（57.8 / 99.1 / 73.7 ms） | **图块 25.1× / 整叶 11.3×** | logits Max AE `7.27e-3`，4 图块 46 px 差异（99.9972% 一致），整叶计数 **59 vs 59** |
| **CPU 8 线程（最优 CPU 基线）** | **0.42 s** | **625.21 ms** | 654.68 ms | 1.60 | **2.61 s**（56.3 / 2479.0 / 71.8 ms） | 1.00×（较默认快 **2.39×**） | density/logits Max AE `1.25e-5 / 2.18e-4`，**0 px 差异** |
| CPU 4 线程 | 0.43 s | 1060.50 ms | 1085.73 ms | 0.94 | 4.36 s | 0.59× / 0.60× | 0 px 差异 |
| CPU 16 线程 | 0.57 s | 1231.92 ms | 1324.47 ms | 0.81 | 5.29 s | 0.51× / 0.49× | 0 px 差异 |
| CPU ORT 默认（`intra=0`） | 0.61 s | 1492.15 ms | 1541.73 ms | 0.67 | 6.23 s | 0.42× / 0.42× | 0 px 差异 |

> 附：`qr_detector.onnx`（`47.38 MB` / `45.18 MiB`）640×640 单帧 P50：CUDA **`9.41 ms`**，CPU 4T **`203.36 ms`**，CPU 默认 **`434.39 ms`**。

## 3. 核心工程洞察

1. **混合架构 CPU 线程扩展倒挂（8P+12E）**：4T→8T 吃满性能核近似线性提速 `1.70×`，超过 8 线程后性能急剧倒退（16T 变慢 `1.97×`，默认配置变慢 `2.39×`），甚至连单线程前后处理也同步翻倍变慢。公允报告 GPU 加速比必须以调优后的最优 `CPU 8T` 为基线（`25.1× / 11.3×`），而非拿弱默认配置虚标 `59.8×`。
2. **Amdahl 定律量化端到端瓶颈**：CUDA 纯前向 4 tiles 共 `99.1 ms`（正好 `25.0×`），仅占整叶总耗时 `231.3 ms` 的 `42.9%`；剩余 `131.5 ms` 被单线程 CPU 前后处理占据，直接限制端到端上限为 `~11.5×`（实测 `11.27×`）。进一步提速路径为动态 batch 重导出（`Batch=4`）+ `IOBinding` + GPU 前后处理 / TensorRT FP16。
3. **口径边界透明声明**：Windows WDDM 下 `nvidia-smi` 未返回进程显存（记录为 `null`）；同进程串行多配置导致 `rss_after_run_mb` 存在内存池累积，不作为独立峰值内存宣称；冷加载为单次会话创建耗时，与稳态 P50 严格区分。

## 4. 复现用法

```bash
python run_stb_benchmark.py \
  --t04-model /path/to/stb_t04_fp32.onnx \
  --qr-model /path/to/qr_detector.onnx \
  --fixture-dir /path/to/t04_fixtures \
  --qr-sample /path/to/sample.jpg \
  --out-dir ./results \
  --tag custom_run
```
