# YQM · TFLite Java vs ncnn C++ on Android

在同一台 realme GT 7 Pro（RMX5010 · Snapdragon 8 Elite / SM8750 · Android 17 · `arm64-v8a`）上，对照旧版 Java/TFLite 与新版 C++/JNI/ncnn 检测链路。三张无标注图，每张覆盖四种配置。每组独立进程，预热 5 次，记录 30 次，合计 **360 帧**，另有 **120 次**稳态模型加载。

## 同图同机结果

- **预处理 2.7–5.1×**。对比 SSD 300×300 的 Java 逐像素预处理和 ncnn 800×800 的 C++ 预处理，输入像素数约为旧版的 7 倍。
- **后处理约 23–53×**。对比相同图像、4 线程下旧 YOLOv5 Java NMS 与新版无 NMS 解码，按下表两位小数的 P50 计算。用 [JSON](./results_rmx5010_sm8750.json) 中的未舍入 P50 计算，范围为 **22.36–56.99×**。SSD 的图内 NMS 计入前向。
- **Java 堆 PSS −95.6%**。在 3159×3159 图上，SSD 至 ncnn 为 **50.7 → 2.2 MiB**。同组总 PSS 为 **201.6 → 230.6 MiB**，新版 Native Heap PSS 较高。
- **模型资产 −34.4%**。旧默认 SSD 为 22,079,808 B，新 ncnn 的权重与图合计 14,493,143 B。14.47 MB 是 ncnn 权重文件本身，同源 FP32 ONNX → FP16 权重的 50% 压缩另见[实验 2](../yqm-cross-framework-parity/)。

| 图像 | 方案（线程） | 预处理 P50 | 前向 P50 | 后处理 P50 | 单帧 P50 | 检出框 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 · 1024² | SSD 300 / 4T | 5.99 | 29.40 | 0.04 | 35.42 | 17 |
| 1 | YOLOv5 320 / 1T | 6.34 | 53.48 | 1.86 | 61.66 | 40 |
| 1 | YOLOv5 320 / 4T | 6.35 | 53.45 | 1.86 | 61.66 | 40 |
| 1 | ncnn 800 / 4T | 2.25 | 102.51 | 0.08 | 105.45 | 32 |
| 2 · 1024² | SSD 300 / 4T | 6.15 | 29.39 | 0.10 | 35.63 | 65 |
| 2 | YOLOv5 320 / 1T | 6.32 | 53.54 | 3.17 | 63.01 | 67 |
| 2 | YOLOv5 320 / 4T | 6.38 | 53.53 | 3.19 | 63.10 | 67 |
| 2 | ncnn 800 / 4T | 1.20 | 96.77 | 0.06 | 99.72 | 66 |
| 3 · 3159² | SSD 300 / 4T | 6.24 | 29.41 | 0.09 | 35.75 | 56 |
| 3 | YOLOv5 320 / 1T | 6.46 | 53.53 | 3.71 | 63.71 | 89 |
| 3 | YOLOv5 320 / 4T | 6.47 | 53.51 | 3.42 | 63.49 | 89 |
| 3 | ncnn 800 / 4T | 1.57 | 100.47 | 0.08 | 102.29 | 147 |

延迟单位为 ms，ncnn 单帧计入 JNI 回传。图像在计时前解码为内存 `ARGB_8888 Bitmap`，渲染和磁盘读写在计时范围之外。旧工程声明 TFLite 2.8.0，实验核对的 ARM64 CPU JNI 库为 2.13.0。各组采样到的 Android thermal status 均为 0。

800 单帧总耗时高于两条旧链路。模型、尺寸、阈值与后处理策略均有差异。三张图缺少人工真值，输出框数量用于说明运行行为，精确率、召回率与漏检改进无法据此估计。[640 真机线程扩展基准](../yqm-android-ncnn-benchmark/)使用另一个协议和修正图。

## 复现

[汇总 JSON](./results_rmx5010_sm8750.json)覆盖全部 12 组检测和 4 组加载，含 P50、最近秩 P95、均值、样本标准差以及每组活进程内存。图像使用编号，原文件名、设备标识和框坐标未收录。

使用 Python 3.11+ 从外部采集文件和按组 `dumpsys meminfo` 归档重建汇总。

```bash
python run_android_comparison.py replay \
  --capture ../benchmark-inputs/android_capture.json \
  --meminfo ../benchmark-inputs/meminfo.txt \
  --out ../benchmark-results/yqm_summary.json
```

重跑真机需要 `adb`、ARM64 测试机及外部准备的同协议可调试基准 APK（`local.yqm.oldbench/.OldBenchActivity`，组结果写入 `files/group.json`）。在测试机安装该 APK 后，显式传入原始模型、标签及 APK 中三个图像资产名与外部图片的映射。运行器核对安装包及输入字节，然后逐组测量和汇总。将下列 APK 资产名替换为实际成员名，结果目录须先创建。

```bash
python run_android_comparison.py collect --serial DEVICE_SELECTOR \
  --apk ../benchmark-inputs/yqm-benchmark.apk \
  --ssd-model ../benchmark-inputs/ssd.tflite \
  --yolov5-model ../benchmark-inputs/yolov5.tflite \
  --ncnn-param ../benchmark-inputs/yolov10.param \
  --ncnn-weights ../benchmark-inputs/yolov10.bin \
  --labels ../benchmark-inputs/labels.txt \
  --image frame1.png=../benchmark-inputs/image_1.png \
  --image frame2.png=../benchmark-inputs/image_2.png \
  --image frame3.png=../benchmark-inputs/image_3.png \
  --out ../benchmark-results/yqm_summary.json
```
