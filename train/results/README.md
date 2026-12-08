# 20 epoch 训练结果

来源：免费 Colab Tesla T4，2026-12-07，horse2zebra 20 epoch / 26,680 iter。
最终权重与 OpenVINO IR 不入库，交付包单独提供；本目录只保留可复现的**小文件证据**。

| 文件 | 内容 |
|---|---|
| `train_losses.csv` | 20 行逐 epoch 损失（G/D/循环一致/身份/lr） |
| `fid_kid_curve.csv` | ep14 / ep17 / ep20 三个 FID/KID 点 |
| `train.log` | 最终 ep13→20 续训日志（不是完整 20 epoch 日志） |
| `demo_ep20.png` | ep20 样例输出 |
| `figures/loss_curve.png` | 损失曲线（循环一致/身份 + 对抗） |
| `figures/fid_curve.png` | FID 随 epoch 变化 |
| `figures/self_vs_official.png` | 输入 / 官方 / 自训 ep20 的 3×3 对比 |
| `figures/horse01_3way.png` | 输入 / 自训 ep20 / 官方 三格对比 |

口径与边界见上一级 `train/README.md`。**自训权重不进 A/B/C 主对照。**
