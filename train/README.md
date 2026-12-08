# 训练复现（独立环节，issue #8）

小规模复现 CycleGAN 训练流程，检验对方法本身的理解。**不进 A/B/C 三组对照，不共用模型文件名。**

## 硬边界（开题三节，勿越）

1. **自训权重不进 A/B/C**：训练引入超参、轮数、数据划分等新变量，会破坏
   「同源权重、只变运行环境与数值精度」的干净对照。主对照回答「运行环境与数值精度的
   影响」，训练复现回答「我们能否复现这套方法」，两张表分开。
2. **训练结论单独成表**：与官方权重对比时如实报告差距，不做美化的并排展示；
   `.pth` 权重不入库（`.gitignore` 已挡），README/报告写获取方式即可。

## 文件

| 文件 | 说明 |
|---|---|
| `train.py` | CycleGAN 训练（G=7 resblock，D=70×70 PatchGAN，LSGAN+循环+身份，Adam 2e-4，100+100 线性衰减，图像池 50） |
| `evaluate.py` | 按 E3 口径算 FID/KID（生成批=testA 输出、真实批=testB，复用 `impl/core/metrics_deep`） |
| `config.json` | 超参（batch=1、lr=2e-4、λ_cycle=10、λ_identity=0.5、seed=20261123） |
| `CycleGAN_smoke.ipynb` | Colab 笔记本：先 20 iter 冒烟，再决定跑量 |
| `results/` | 20 epoch 实测结果：损失/FID-KID CSV、曲线、样例图、原始日志 |

## 数据

`horse2zebra.zip`（**116.9 MB**，Berkeley CycleGAN 数据集）：解压出
`horse2zebra/{trainA,trainB,testA,testB}`。仓库 `impl/artifacts/horse2zebra.zip`
可能已有本地副本；Colab 直接下载：

```text
http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip
```

> 旧地址 `people.eecs.berkeley.edu/~taesung_park/...` 已返回 404，勿再用；
> README 以前写的 126 MB 是 summer2winter 的尺寸，horse2zebra 实际 116.9 MB。

## 跑法

```bash
# CPU 冒烟（验证损失链与 CSV 落盘）
python train.py --data-root /path/to/horse2zebra --out runs/smoke \
    --n-epochs 1 --max-iters 20 --device cpu --no-amp --num-workers 0

# Colab T4：20 epoch 小规模复现（恒定 lr）
python train.py --data-root /content/horse2zebra --out /content/runs/exp20 \
    --n-epochs 20 --n-epochs-decay 0 --amp --num-workers 2

# 断点续训（自动读取 <out>/last.pth，也可显式 --resume）
python train.py --data-root /content/horse2zebra --out /content/runs/exp20 \
    --n-epochs 20 --n-epochs-decay 0 --amp --num-workers 2 \
    --resume /content/runs/exp20/last.pth

# 每 10 epoch 评一次 FID/KID（正式口径 120 张）
python evaluate.py --data-root /path/to/horse2zebra \
    --ckpt runs/exp20/G_AB_final.pth \
    --curve runs/exp20/fid_kid_curve.csv --limit 120
```

## 20 epoch 实测结果

免费 Colab T4，26,680 iter，最终权重与 OpenVINO IR 已单独交付（`.pth` 不入库）。

| 指标 | 自训 ep20（7 残差块） | 官方权重（9 块，同口径） | 差距 |
|---|---|---|---|
| FID（testA 120 生成 vs testB 140 真实） | **96.114** | 80.70 | +15.41（+19.1%） |
| KID | **0.038273** | 0.0225 | 约 1.70× |

| checkpoint | FID | KID |
|---|---:|---:|
| ep14 | 142.2381 | 0.080958 |
| ep17 | 168.3491 | 0.108240 |
| **ep20（最终）** | **96.114** | **0.038273** |

**不要写成「单调下降」**：ep17 比 ep14 差，ep20 才明显改善。小样本（120/140）
与 GAN 训练波动都会造成这种反弹；报告写「整体向好、中途有波动，ep20 最低」。

## 记录表

| 项 | 值 |
|---|---|
| 免费 GPU 机型 | **Tesla T4**（15.36 GB VRAM，compute capability 7.5；系统内存 12.9 GB） |
| 单 epoch 耗时 | **264–300 秒**（1334 iter，0.20–0.22 s/iter，AMP 开启，batch=1）；最终续训 7 epoch 用时 1980 s，约 283 s/epoch |
| 总训练时长 | **约 88 分钟有效训练时间**（20 epoch；不含 Colab 回收、排队与重试等待） |
| 与官方权重差距 | FID 96.114 vs 80.70（+19.1%）；KID 0.038273 vs 0.0225（约 1.70×） |

## 损失曲线

| epoch | 循环一致 A | 循环一致 B | G_AB 对抗 | D_A | D_B |
|---|---:|---:|---:|---:|---:|
| 1 | 0.251 | 0.275 | 0.402 | 0.229 | 0.212 |
| 5 | 0.180 | 0.186 | 0.506 | 0.188 | 0.155 |
| 10 | 0.158 | 0.161 | 0.521 | 0.178 | 0.149 |
| 14 | 0.147 | 0.151 | 0.531 | 0.173 | 0.144 |
| 17 | 0.143 | 0.146 | 0.543 | 0.166 | 0.138 |
| **20** | **0.134** | **0.141** | **0.543** | **0.167** | **0.139** |

循环一致性从 0.25 降到 0.13，对抗损失缓慢上升、判别器损失缓慢下降并保持稳定；
没有崩溃或震荡。完整数值见 `results/train_losses.csv`，曲线见
`results/figures/loss_curve.png`。

## 视觉对比

`results/figures/self_vs_official.png` 是 3 张 testA 的 **输入 / 官方 / 自训 ep20**
3×3 对比；`results/figures/horse01_3way.png` 是 **输入 / 自训 ep20 / 官方** 三格对比。

自训模型已经能生成可辨识的黑白条纹，方向与官方一致；但条纹更细、更密，覆盖躯体
区域更大，边缘略显生硬。与官方权重的 FID 差距主要来自欠训练与容量/稳定性差异
（自训 7 块 vs 官方 9 块），不能归因于单一因素。

## 为跑通 20 epoch 补的能力

| 补丁 | 作用 |
|---|---|
| `--amp` / `--no-amp` | T4 上约 1.7× 加速；CPU 冒烟显式 `--no-amp` |
| `--resume` + 每 epoch 完整状态 | 存 G/D/优化器/缩放器/图像池，断线可续 |
| `G_AB_every_N.pth` 每 epoch 快照 | 35 MB 小文件可立即回传，避免完整 checkpoint 丢失 |
| `--num-workers` + `pin_memory` | 数据加载不卡主线程 |
| `evaluate.py` KID 字典修复 | `kid()` 返回 `{"mean","std",...}`，不能按浮点数格式化 |

## 已知限制

- 自训模型只作训练流程与收敛趋势证据，**不进 A/B/C 主对照**；
- FID/KID 为 120 张生成 vs 140 张真实，样本量有限；ep17 的反弹不要隐去；
- 本地 `horse2zebra.zip` 曾出现 CRC 损坏（trainB 只解出 309/1334 张），
  本次评测使用 Colab 内重新下载的数据；
- `results/train.log` 是最终 ep13→20 续训日志，不是完整 20 epoch 日志；
- 36 MB 权重与 IR 不入库，需从训练交付包获取。
