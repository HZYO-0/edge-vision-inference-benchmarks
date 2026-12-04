# YQM Android On-Device ncnn Benchmark (ARM64 · Snapdragon 8 Elite)

在真机 **realme GT 7 Pro（`RMX5010` · 骁龙 8 至尊版 `SM8750` · `arm64-v8a` · Android 17）** 上，通过独立 Release ARM64 基准 APK 实测单类 YOLOv10s（`14.47 MB` FP16 ncnn 权重）的 **线程扩展性、四段原生延迟拆解、活进程内存占用（PSS / Native Heap / VmHWM）以及 `800 .param` 强跑 `640` 静默退化排障**。

## 1. 测试协议与公平性保障

- **全部内存预解码**：所有输入模式（`center640` / `whole1024` / `grid2x2`）在计时前全部预解码为内存 `ARGB_8888 Bitmap`，彻底剥离 PNG 磁盘 I/O 与解码耗时。
- **统计与温控**：每组 `Warmup=5`、`Repeats=30`（共 11 组、330 次稳态样本），全程记录 `PowerManager.getCurrentThermalStatus()`（实测 `0 → 0`，**全程零热降频**）。
- **真机原生路径**：完整覆盖 `Java → JNI → AndroidBitmap 锁定与缩放 → ncnn FP16 CPU 推理 → 三尺度 DFL (reg_max=16) 无 NMS 解码 → JNI 缓存引用回传 Obj[]`。

## 2. 线程扩展性与四段耗时拆解（`640×640` 修正图 · `whole1024` · P50）

| 线程数 | 模型冷加载 | 端到端 `wall` P50 | `wall` P95 | `native_pre` | `ncnn_forward` | `native_post` | `jni_output` | 相对 1T 加速 | 检出数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T** | 31.9 ms | 163.64 ms | 221.11 ms | 1.60 ms | 162.42 ms | 0.04 ms | 0.03 ms | 1.00× | 35–35 |
| **2T** | 14.1 ms | 94.42 ms | 119.83 ms | 1.61 ms | 92.53 ms | 0.04 ms | 0.03 ms | **1.73×** | 35–35 |
| **4T（生产默认）** | 21.1 ms | **76.24 ms** | **78.91 ms** | **1.96 ms** | **74.11 ms** | **0.07 ms** | **0.03 ms** | **2.15×** | 35–35 |
| **6T** | 25.2 ms | 65.17 ms | 67.19 ms | 1.97 ms | 62.74 ms | 0.06 ms | 0.03 ms | **2.51×** | 35–35 |
| **8T（全核最优）** | 26.1 ms | **48.26 ms** | 64.55 ms | 1.96 ms | **45.80 ms** | 0.06 ms | 0.03 ms | **3.39×** | 35–35 |

### 多模式与双分辨率对照（4T / 8T）

| 模式与尺寸 | `wall` P50 (4T / 8T) | `ncnn_forward` P50 (4T / 8T) | 检出麦穗数 | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `640` · `center640` | 72.36 / 45.40 ms | 71.84 / 44.38 ms | 14–14 | 无缩放中心裁块基线 |
| `640` · `whole1024` | **76.24 / 48.26 ms** | 74.11 / 45.80 ms | 35–35 | 整图缩放推理 |
| `640` · `grid2x2` (4 tiles) | **300.60 / 190.92 ms** | 292.69 / 182.78 ms | **38–38** | 分块多召回 +3 个小目标麦穗 |
| `800` · `whole1024`（原资产） | 119.04 / 74.96 ms | 116.34 / 71.86 ms | **32–32** | 与桌面端 PyTorch/ONNX/ncnn 四端 100% 一致 |

## 3. 核心工程洞察

1. **原生预处理 + 无 NMS 解码 + JNI 桥接仅占 `2.7%`**：以生产 `4T` 为例，`native_pre (1.96 ms) + native_post (0.07 ms) + jni_output (0.03 ms) = 2.06 ms`，证明 JNI 全局引用缓存与 C++ 原生流水线已将非推理开销压至极限，97.2% 耗时归属纯 `ncnn` 算力。
2. **ARM 全大核（SM8750）vs x86 大小核（14700KF）扩展性对比**：SM8750 为 `2×Prime + 6×Performance` 全大核，1T→8T 单调提速至 **`3.39×`**；其中 `4T` P50/P95 抖动仅 `2.7 ms`，在功耗稳定性与实时性之间最均衡。
3. **真机实锤静态 `Reshape` 失配引发“不崩溃的静默精度退化”**：独立进程用原 `800 .param` 强跑 `640` 时，`out0/out1/out2` 全部返回 `rc=0` 未闪退，但退出时 Logcat 触发 `FATAL ERROR! unlocked pool allocator destroyed too early`，检出降至 `33` 框；对比健康修正图（`35` 框）对称匹配率跌至 **`94.12%`**、匹配框平均 IoU 大跌至 **`0.9008`**（漏检 3 穗、错漂 1 框）。
4. **活进程真实内存**：`dumpsys meminfo` 实测 **Total PSS `226.3 MiB`**（其中 `Native Heap PSS 177.7 MiB`，`Dalvik Heap 2.6 MiB`）；`/proc/self/status` 首组 640 1T `VmHWM` 为 `277.3 MiB`（串行跑完含 800 全部 11 组后峰值 `359.2 MiB`）。

## 4. 文件说明

- `bench_native.cpp`：C++ JNI 原生推理与四段纳秒级打点源码
- `results_rmx5010_sm8750_summary.json`：脱敏后的真机 11 组汇总指标与内存数据
