# Edge Vision Inference Benchmarks

面向 **Android 端侧部署（C++/JNI + `ncnn`）** 与 **跨平台视觉推理优化（ONNX Runtime Multi-EP / INT8 PTQ / 多教师蒸馏）** 的 7 组可复现工程评测与源码证据库。

![C++](https://img.shields.io/badge/C%2B%2B-334155?style=flat-square&logo=cplusplus&logoColor=white)
![Android NDK](https://img.shields.io/badge/Android%20NDK-334155?style=flat-square&logo=android&logoColor=white)
![ncnn](https://img.shields.io/badge/ncnn-334155?style=flat-square)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-334155?style=flat-square&logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-334155?style=flat-square&logo=pytorch&logoColor=white)

> **隐私与复现说明**：本仓库仅公开脱敏评测脚本、C++ JNI 桥接源码、结构化汇总 JSON 与工程分析报告，不含任何模型权重（`.pt / .onnx / .bin / .tflite / .apk`）或科研原图；全部脚本通过 CLI 参数接收外部模型与数据路径。

---

## 核心实测总览（7 组基准直达）

| 所属系统 | 基准模块 | 评测硬件与框架 | 核心实测结论（前后对比） |
| :--- | :--- | :--- | :--- |
| **YieldQuant-M** | [`yqm-android-ncnn-benchmark`](./yqm-android-ncnn-benchmark/) | 骁龙 8 至尊版（ARM64）<br>C++/JNI + `ncnn` FP16 | 640 单图 `1T→8T` P50 **`163.6 → 48.3 ms`（3.39×）**；4T 推理外耗时仅 **`2.1 ms`（2.7%）**；实锤 800 静态图强跑 640 静默退化 |
| **YieldQuant-M** | [`yqm-old-tflite-vs-new-ncnn`](./yqm-old-tflite-vs-new-ncnn/) | 骁龙 8 至尊版（同机 4T）<br>旧 TFLite vs 新 `ncnn` | 分辨率 `300²→800²`（7× 像素）下 C++ 预处理反快 **`2.7–5.1×`**；无 NMS 解码快 **`23–53×`**；Java 堆 PSS **`50.7 → 2.2 MiB`（>95%）**；模型资产 **`-34.4%`** |
| **YieldQuant-M** | [`yqm-cross-framework-parity`](./yqm-cross-framework-parity/) | PyTorch ↔ ORT ↔ `ncnn` | 85 层卷积 FP16 逐位一致；`28.94 MB` FP32 ONNX → **`14.47 MB`** `ncnn` FP16（**`-50%`**）；三端框匹配 **`99.78%`**、计数偏差 **`-0.45%`** |
| **STB-Diastudio** | [`stb-dual-vs-single-task`](./stb-dual-vs-single-task/) | i7-14700KF + RTX 4080S<br>ConvNeXt V2-Tiny ONNX | 双任务联合 vs 同骨干双单任务串行：参数与体积 **`-49.7%`**（`241.1 → 121.2 MB`）；单块提速 **`1.69–1.78×`**（延迟降 **`41%–44%`**）；整叶 **`1.50–1.70×`** |
| **STB-Diastudio** | [`stb-ort-multi-ep`](./stb-ort-multi-ep/) | i7-14700KF + RTX 4080S<br>ONNX Runtime 1.23.2 | 定位 8P+12E 超 8 线程倒挂，CPU 8T 较默认快 **`2.39×`**；以 8T 为公允基线，CUDA 单块 **`24.94 ms`（25.1×）**、整叶 **`0.23 s`（11.3×）** |
| **STB-Diastudio** | [`stb-ort-int8-ptq`](./stb-ort-int8-ptq/) | i7-14700KF (AVX2/VNNI)<br>ORT Static/Mixed INT8 | 排除 YOLOv8 输出头 `/model.22/` 后 QR 召回 **`0% → 100%`**（`60/60`、体积 **`-56.5%`**、CPU **`1.13×`**）；双任务主模型 INT8 反慢 `19%–30%`，生产留存 FP32 |
| **WHT-ViT** | [`wht-student-vs-teacher`](./wht-student-vs-teacher/) | RTX 4080S + i7-14700KF<br>双视角 DeiT-B vs 教师链路 | GPU 单样本 P50 **`7.57 ms`**，较 6 教师串行提速 **`2.06×`**（延迟 **`-51.5%`**）、较分割+6 教师全链路提速 **`5.17×`**（延迟 **`-80.7%`**） |

---

## 分项目工程要点

### Android · YieldQuant-M
- **[实验 1 · Android 真机分段基准](./yqm-android-ncnn-benchmark/)**：全部内存预解码 `ARGB_8888 Bitmap`，全程 `thermal=0` 零降频；含 C++ JNI 源码与 800 静态 `Reshape` 失配静默退化排查。
- **[实验 2 · 跨框架位级核查与数值对齐](./yqm-cross-framework-parity/)**：85 层卷积核与 bias 逐层同源验证，附 C++ `ncnn` 桥接源码与三端对齐脚本。
- **[实验 A · 同机旧 TFLite vs 新 ncnn 对照](./yqm-old-tflite-vs-new-ncnn/)**：同一台骁龙 8 至尊版手机独立进程实测预处理、后处理、单帧总耗时与 `dumpsys meminfo` 内存快照（注明三张对照图缺少人工真值，不外推误检率）。

### 桌面端 · STB-Diastudio
- **[多执行后端与线程调优](./stb-ort-multi-ep/)**：公开 8P+12E 线程扩展倒挂实测与 Amdahl 定律整叶瓶颈拆解（本次计时覆盖 CUDA 与 CPU）。
- **[INT8 PTQ 敏感层分析与量化取舍](./stb-ort-int8-ptq/)**：解决 `opset 12→13` per-channel 规范报错，定位异质量纲 `Concat` 导致置信度归零的数学根因，给出数据驱动的 FP32 留存决策。
- **[实验 B · 双任务联合 vs 双单任务串行](./stb-dual-vs-single-task/)**：基于同源模型门控前拆分两张独立部署图，验证参数、体积、冷加载与单块/整叶推理延迟收益。

### 双视角蒸馏 · WHT-ViT
- **[实验 C · 单学生 vs 六教师及分割全链路](./wht-student-vs-teacher/)**：同机实测 GPU（`7.57 ms`）与 CPU 8T（学生 `230.09 ms` vs 6 教师 `141.66 ms` vs 全链路 `422.74 ms`），明确区分设备适用边界。

---

## 评测方法学原则

1. **公允基线**：不使用未调优的默认 CPU 配置虚标 GPU 加速比（如坚持以最优 `CPU 8T` 为基线报告 `25.1× / 11.3×`，而非拿默认配置宣称 `59.8×`）。
2. **口径边界透明**：严格区分冷加载与稳态 P50、明确标注无真值样本边界与同进程内存限制，不把非加速结果隐藏在报告之外（完整保留“主模型 INT8 实测反慢而留存 FP32”“CPU 8T 下 88M ViT 慢于 6×ResNet-18”等工程权衡）。

---

[作者主页与软件实跑演示](https://github.com/HZYO-0) · [MIT License](./LICENSE)
