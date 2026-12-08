# E3 量化质量对比表（style_monet：生成批 n=751 / monet 参照批 n=121）

| 维度 | 指标 | 数值 | 说明 |
|---|---|---|---|
| 转换保真 | LPIPS(a,b) | 0.0000 | 运行时转换差异，≈0 即转换无损 |
| 量化保真 | LPIPS(b,c) | 0.2910 | 量化本身引入的感知差异（核心） |
| 总差异 | LPIPS(a,c) | 0.2910 | 原版到终版 |
| 逐像素 | SSIM(b,c) / PSNR(b,c) | 0.7027 / 21.00 dB | 均值 |
| 结构（边缘） | Canny 边缘 SSIM(b,c) | 0.3976 | 方案 §4 指定 Canny 版 |
| 迁移质量 | FID(B vs 真实monet) | 113.78 | FP32 批 |
| 迁移质量 | FID(C vs 真实monet) | 129.73 | INT8 批 |
| 迁移质量 | KID(B) | 0.0039 ± 0.0023（subset 50×100） | FP32 批 |
| 迁移质量 | KID(C) | 0.0233 ± 0.0053（subset 50×100） | INT8 批 |
| 结构（前景/背景） | 掩码 IoU / Dice / 背景 SSIM | 不适用 | 目标域为油画，Mask R-CNN 检不出可对齐实例 |
| 任务保真 | 类别判别 | 不适用 | 类别判别不适用：ImageNet 无画作类别，判别无意义 |
| 异常登记 | SSIM(b,c)<0.80 | 710 例 | 清单见 `results/anomalies/anomalies.json`；拼图体积过大，仓库不收录 |

记号：a=PyTorch FP32，b=OV FP32，c=OV INT8；`metrics_source=real`。
