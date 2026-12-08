# E3 量化质量对比表（summer2winter：生成批 n=309 / winter 参照批 n=238）

| 维度 | 指标 | 数值 | 说明 |
|---|---|---|---|
| 转换保真 | LPIPS(a,b) | 0.0000 | 运行时转换差异，≈0 即转换无损 |
| 量化保真 | LPIPS(b,c) | 0.0867 | 量化本身引入的感知差异（核心） |
| 总差异 | LPIPS(a,c) | 0.0867 | 原版到终版 |
| 逐像素 | SSIM(b,c) / PSNR(b,c) | 0.9202 / 29.73 dB | 均值 |
| 结构（边缘） | Canny 边缘 SSIM(b,c) | 0.7282 | 方案 §4 指定 Canny 版 |
| 迁移质量 | FID(B vs 真实winter) | 72.65 | FP32 批 |
| 迁移质量 | FID(C vs 真实winter) | 76.23 | INT8 批 |
| 迁移质量 | KID(B) | 0.0051 ± 0.0044（subset 50×100） | FP32 批 |
| 迁移质量 | KID(C) | 0.0087 ± 0.0048（subset 50×100） | INT8 批 |
| 结构（前景/背景） | 掩码 IoU / Dice / 背景 SSIM | 不适用 | Mask R-CNN 无 summer/winter 类别，掩码不可得 |
| 任务保真 | 类别判别 | 不适用 | 类别判别不适用：ImageNet 无 winter 类，判别无意义 |
| 异常登记 | SSIM(b,c)<0.80 | 0 例 | 无异常，未生成拼图 |

记号：a=PyTorch FP32，b=OV FP32，c=OV INT8；`metrics_source=real`。
