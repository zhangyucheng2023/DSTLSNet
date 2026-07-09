# DSTLSNet — Deformable Spatio-Temporal Learned Sensing Network

触觉图像压缩感知重建网络。混合架构：浅层 3D 卷积 Token 化 + DST 可变形时空注意力 + 长程时序注意力 + 深度展开梯度去噪。

## 项目结构

```
DSTLSNet/
├── model/
│   ├── __init__.py
│   └── model_3d.py          # LSDUNet, AdaptiveSModule, ConvTokenizer3D, DSTLayer
├── data_processor.py         # 数据集加载与预处理
├── trainer.py                # 训练/验证循环（自动 bf16/fp16 AMP）
├── train.py                  # 训练入口（DDP 支持）
├── eval.py                   # 标准评估脚本
├── eval_noise.py             # 动态视频抗噪评估
├── eval_mechanism.py         # Attention 可视化/机制分析
├── metrics.py                # PSNR/SSIM/LPIPS/Edge/ROI 评估指标
├── utils.py                  # DDP 初始化、随机种子、设备设置
├── requirements.txt
└── LICENSE
```

## 核心思路

### 1. 自适应 CS 采样 — 多基矩阵动态组合

触觉图像分块压缩采样，K=4 个基矩阵由 meta-network 动态组合，正交正则化鼓励多样性，重要性预测器实现 variable-rate CS。

### 2. 浅层 3D 卷积 Token 化 (ConvTokenizer3D)

三层渐进式 3D 卷积 + 边缘增强分支 (Sobel + 帧间差分)，GroupNorm 替代 BatchNorm3d 实现跨传感器域泛化。

### 3. DST 时空注意力 + 长程时序 (DSTLayer)

时间 → 空间 → 长程时序 → FFN，LayerScale 残差权重稳定训练。

| 组件 | 机制 |
|------|------|
| DSTTimeBlock | 多尺度时间卷积 + Sigmoid 门控 |
| DSTSpaceBlock | 可变形注意力 + grid_sample |
| LongRangeTemporalAttention | 3 个可学习查询跨注意力到全部 T 帧 |
| FFN3D | 3D 卷积 + 时空深度可分离卷积增强 |

### 4. 梯度去噪块 (GDB3D) — 深度展开

8 轮迭代交替执行梯度修正 (GRAD3D) 与多尺度去噪 (DENO3D)，DST 隐式学习低秩时序结构 + 稀疏空间结构。

### 5. 损失函数

MSE 重建损失 + 正交正则化 (0.01 权重) 鼓励多基矩阵学习不同采样模式。

## 训练

```bash
# 单卡
python train.py

# 4x GPU DDP
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 train.py
```

依次训练 5 个压缩比：`[0.01, 0.04, 0.10, 0.25, 0.50]`，每轮 150 epoch。

### 主要超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 150 | 训练轮数 |
| `--batch_size` | 12 | 单卡批次大小 |
| `--grad_accum` | 1 | 梯度累积步数 (effective batch = 12×1×4GPUs = 48) |
| `--image-size` | 224 | 训练分辨率 (需为 patch=32 的倍数) |
| `--num_frames` | 8 | 3D 体积帧数 |
| `--patch` | 32 | CS 采样分块 |
| `--iter_num` | 8 | 深度展开迭代次数 |
| `--model_dim` | 64 | 特征维度 |
| `--num_heads` | 8 | DST 注意力头数 |
| `--lr` | 3e-4 | 初始学习率 (对应 effective batch=48) |
| `--flr` | 1e-5 | 终点学习率 (余弦退火) |
| `--warm_epochs` | 10 | 线性 warmup 轮数 |
| `--wd` | 0.05 | AdamW 权重衰减 |
| `--grad_clip` | 1.0 | 梯度裁剪 |
| `--val_interval` | 1 | 验证间隔 (epoch) |
| `--no_ckpt` | False | 关闭 gradient checkpointing（更快但更吃显存） |
| `--resume` | False | 从 checkpoint.pth 恢复训练 |

## GPU 需求

8 轮深度展开 + 3D DST 注意力显存占用较高。默认开启 gradient checkpointing + bf16 混合精度。

| GPU | 显存 | batch_size | 峰值显存 | 备注 |
|-----|------|-----------|---------|------|
| **A100 / H100** | 80 GB | 16+ | ~30GB | 最佳选择，可关 grad_ckpt |
| RTX 4090 | 24 GB | 12 | ~21GB | 4× DDP，开 grad_ckpt |
| RTX 3090 | 24 GB | 8 | ~20GB | 开 grad_ckpt |
| RTX 5080 | 16 GB | 4 | ~15GB | 开 grad_ckpt + 可能需调低 num_frames |

bf16 在 Ampere/Ada/Blackwell (sm_80+) 上自动启用，fp16+GradScaler 在旧卡上回退。

## 评估

```bash
python eval.py                      # 标准评估（PSNR/SSIM/LPIPS/Edge/ROI）
python eval_noise.py                # 动态视频抗噪
python eval_noise.py --full         # 完整消融对比
python eval_mechanism.py            # Attention 可视化/机制分析
```

## 安装

```bash
pip install -r requirements.txt
```

## 依赖

- Python >= 3.12
- PyTorch >= 2.0
- torchvision, scikit-image, scipy, lpips, tqdm, tensorboard, matplotlib

## 许可证

MIT License — 详见 [LICENSE](LICENSE)
