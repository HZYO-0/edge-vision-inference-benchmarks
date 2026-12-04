# YQM Android On-Device ncnn Benchmark (Planned)

> 状态：独立 Android `arm64-v8a` 真机基准模块占位，待完成骁龙真机实测后补充完整源码与报告。

## 规划测试协议

1. **公平预解码口径**：全部测试样本在计时循环前预解码为内存 `Bitmap`，彻底剥离 PNG/JPEG 磁盘 I/O 与解码耗时，确保单图与分块模式口径完全对等。
2. **分段延迟拆解**：独立计时 `Bitmap 预处理 (letterbox + 归一化)`、`ncnn 前向推理`、`三尺度 DFL 无 NMS 解码 + 逆映射` 与端到端总耗时（Warmup + P50 / P95）。
3. **线程扩展性与峰值内存**：实测骁龙真机（ARM64）`1 线程` vs `2 线程` vs `4 线程` 加速比，并同步记录 Native PSS / RSS 峰值内存。
4. **静态形状失配真机回归**：对照验证 `800×800` 原 `.param` 与修正 PSA `Reshape` 后的 `640×640` 在真机上的延迟与检出表现。
