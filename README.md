# Edge Vision Inference Benchmarks

面向 **端侧视觉部署（Android C++/JNI + ncnn）** 与 **跨平台推理引擎优化（ONNX Runtime Multi-EP / INT8 PTQ）** 的可复现基准套件与工程实测证据库。

> **隐私与科研边界说明**：本仓库仅公开脱敏后的纯工程评测脚本、C++ 桥接源码、结构化汇总数据与技术复盘报告；不包含任何在投论文的原始训练代码、模型权重文件（`.pt / .onnx / .bin`）或科研图像数据。所有脚本均通过命令行参数接收外部模型与样本路径。

---

## 目录总览与核心实测结论

| 模块 | 目标架构与框架 | 核心工程问题与实测结论 |
| :--- | :--- | :--- |
| [`stb-ort-multi-ep/`](./stb-ort-multi-ep/) | ConvNeXt V2-Tiny 多任务分割+密度回归（`121.2 MB`）+ YOLOv8s-seg QR（`47.4 MB`）<br>`ONNX Runtime 1.23.2`（CUDA / CPU / CoreML / DirectML） | - 在 `i7-14700KF (8P+12E)` 实测超 8 线程性能倒挂，调优 `intra_op=8` 较 ORT 默认提速 **2.39×**（`1492.2 → 625.2 ms`）<br>- 以最优 CPU 8T 为公允基线，RTX 4080 SUPER 实测 640×640 图块 P50 **24.94 ms（25.1×）**、988×988 整叶 P50 **231.3 ms（11.3×，计数 59 vs 59 一致）**<br>- CPU 后端与 PyTorch 4 图块 `argmax` 逐像素一致（`0 px`）；CUDA 存在 `46 px`（`99.9972%` 一致）差异 |
| [`stb-ort-int8-ptq/`](./stb-ort-int8-ptq/) | YOLOv8s-seg QR（`47.4 MB`）+ ConvNeXt V2-Tiny T04（`121.2 MB`）<br>`ONNX Runtime INT8 PTQ`（Static QDQ / Dynamic / Mixed-Precision） | - 解决 QR `opset 12 → 13` per-channel `DequantizeLinear(axis)` 规范报错<br>- 定位 QR 全量化零召回的图级根因（`/model.22/Concat_6` 异质量纲共用 `scale=2.539, zp=4`，置信度反量化恒为 `0`）；排除 `/model.22/`（101 节点）后 Recall 从 **0% 恢复至 100%**（`60/60`，均值 IoU **0.9965**，体积 **-56.5%**，CPU 8T **1.13×**）<br>- 实测 T04 在 `i7-14700KF`（支持 AVX2 + AVX-VNNI，无 AVX-512 VNNI）上所有 INT8 变体反而减速 **19%–30%**（`0.77×–0.84×`），且静态量化导致 1.05% 稀有类塌陷；基于实测明确生产端保留 FP32 |
| [`yqm-cross-framework-parity/`](./yqm-cross-framework-parity/) | 单类 YOLOv10s 麦穗检测<br>`PyTorch FP32 ↔ ONNX Runtime FP32 ↔ ncnn FP16` | - 编写 C++ ncnn 桥接与 85 层卷积（`7,200,480` 核元素 + `17,891` bias）逐位核验脚本，**100.0000%** 锁定移动端 `14.47 MB` FP16 权重的上游同源血统（较同源 `28.94 MB` FP32 ONNX 恰好压缩 50.0%）<br>- 定位 Android 生产图 PSA Attention `reshape_158/159/160`（`800` 静态导出）与 JNI `target_size=640` 尺寸失配<br>- 9 张高密度大田俯拍样图（897 穗）三端对齐：`PT 897` vs `ORT 897` vs `ncnn FP16 893`，框匹配率 **99.78%**，平均 IoU **0.9995**，总计数偏差 **-0.45%**，Raw Tensor Cosine **>0.99999** |
| [`yqm-android-ncnn-benchmark/`](./yqm-android-ncnn-benchmark/) | Android `arm64-v8a` C++/JNI + `ncnn` + `opencv-mobile`<br>realme GT 7 Pro（`SM8750` 骁龙 8 至尊版） | - 全部输入预解码为内存 `ARGB_8888 Bitmap`，全程 `thermal=0` 零降频，11 组 × 30 轮稳态实测<br>- 640 修正图 `1T→2T→4T→6T→8T` P50：`163.6 → 94.4 → 76.2 → 65.2 → 48.3 ms`（**3.39×**）；冷加载 `21 ms`<br>- `4T` 四段拆解：前处理 `1.96 ms` + 推理 `74.11 ms`（97.2%）+ 无 NMS DFL 解码 `0.07 ms` + JNI `0.03 ms`；活进程 Total PSS **`226.3 MiB`**（Native Heap `177.7 MiB`）<br>- 实锤原 800 `.param` 强跑 640 不崩溃但触发 `unlocked pool allocator` 告警与静默精度退化（匹配率 `94.12%`、IoU `0.9008`）；800 原资产真机检出 `32` 穗与桌面端四端 100% 一致 |

---

## 实验方法学原则

1. **公允基线**：不使用未调优的弱 CPU 默认配置虚标 GPU 加速比（如实验 3 拒绝拿 `ORT default` 宣称 `59.8×`，坚持以最优 `CPU 8T` 作为 `25.1× / 11.3×` 基线）。
2. **口径边界透明**：明确区分单次冷加载与稳态 P50、明确标注 WDDM 进程显存不可得（`null`）与同进程 RSS 限制、明确标注 x86 交叉数值验证不能替代 ARM 真机实测。
3. **结论驱动工程决策**：不仅报告正向加速案例，同样保留“INT8 实测减速/稀有类掉点而放弃上线”“静态 Reshape 尺寸失配排障”等真实工程权衡记录。

---

## License

MIT License — 详见 [`LICENSE`](./LICENSE)。
