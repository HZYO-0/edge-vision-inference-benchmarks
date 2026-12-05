# WHT-ViT · 单学生 vs 六教师串行

同一工作站、同一对田间视图、batch 1。用双视角 DeiT-B 学生对照六个 ResNet-18 教师串行，以及加一遍 YOLO11n-seg 的串行成本参考。

| 链路 | GPU P50 / P95（ms） | CPU 8T P50 / P95（ms） |
| --- | ---: | ---: |
| A · 双视角学生 | **7.570 / 9.963** | 230.086 / 236.226 |
| B1 · 六教师串行 | 15.621 / 20.674 | **141.663 / 145.542** |
| B2 · 分割 + 六教师串行 | 39.149 / 46.420 | 422.737 / 435.566 |

**GPU** 上学生相对 B1 和 B2 分别提速 **2.06× / 5.17×**，P50 降 **51.5% / 80.7%**（简历取 **7.6 ms / 2.1× / 5.2×**）。**CPU 8T** 上学生比 B1 延迟高 **62.4%**，相对 B2 提速 **1.84×**。学生参数量 **88.355 M**，B1 **67.063 M**，B2 **69.905 M**。原检查点体积分别为 **353.499 / 268.739 / 274.894 MB**。

## 计时范围

- **A** 使用 38 类学生检查点。两个 224×224 张量宽向拼接为 224×448，设备驻留后计时。前向输出分类、五个标量回归、芒状态和六个原实现保留的蒸馏投影。
- **B1** 输入为已预处理、设备驻留的同一 224×224 侧视块。六个教师各前向一次。
- **B2** 先对已解码的同一张侧视整图做一遍 YOLO11n-seg 预测（`imgsz=1280`，实际 960×1280），计入图像预处理、传输、推理、NMS 和掩膜后处理。其后六教师仍处理 B1 的侧视块。分割掩膜用于离线人工质控和性状真值构建，这里的串行链路用于估算两步计算成本。人工质控、真值描述符计算、聚合与磁盘 I/O 在计时外。
- i7-14700KF（8T、inter-op 1）、RTX 4080 SUPER、PyTorch 2.6.0+cu118、Ultralytics 8.4.2。使用 FP32，关闭 TF32 和 AMP，GPU 计时边界同步。每组预热 10 次，GPU 测 50 次、CPU 测 20 次，轮换顺序。检查点磁盘精度与运行精度分别记录。

简历中的 80 类 **90.55% Top-1**、回归 RMSE 降 **59.9%**，以及 38 类跨传感器轻量微调后 **75.13% Top-1 / Pearson r 0.73–0.95** 属于模型效果评估。本基准测量单样本推理成本。

## 复现

[汇总 JSON](./results_win_rtx4080s_i714700kf.json)覆盖三条链路在 GPU 与 CPU 的 P50、P95、均值、总体标准差、吞吐及 B2 阶段计时。复现需要 Python 3.10+、PyTorch / Torchvision、timm、OpenCV、Pillow、NumPy、Ultralytics 和仓库外的可信模型、图像及模型工厂。工厂提供 `build_deit_multi_distilled(classes, traits, model_name)`、`build_resnet18_teacher(trait)` 和 `build_transforms(augment="v2", img_size=224)`，返回结构需兼容所用检查点。仅选择 `--device cpu` 时可在无 CUDA 环境运行。请先创建输出目录。

```bash
python run_wht_student_vs_teacher.py \
  --model-source ../benchmark-inputs/wht_model_factory.py \
  --student-weights ../benchmark-inputs/student.pth \
  --teacher-weights ../benchmark-inputs/ratio.pth ../benchmark-inputs/density.pth \
    ../benchmark-inputs/texture.pth ../benchmark-inputs/compactness.pth \
    ../benchmark-inputs/yellowness.pth ../benchmark-inputs/awn.pth \
  --yolo-weights ../benchmark-inputs/yolo11n-seg.pt \
  --top ../benchmark-inputs/top.jpg --side ../benchmark-inputs/side.jpg \
  --classes 38 --device both \
  --out ../benchmark-results/wht_chains.json
```
