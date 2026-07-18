# DSTLSNet — Deep Spatiotemporal Low-rank Sparse Network

基于压缩感知 (CS) + 低秩稀疏分解 + 深度展开的触觉图像时空重建网络。核心架构：自适应多基 CS 采样 → 3D 卷积 Token 化 (Bayesian 融合) → DST 时空注意力 + Mamba 历史压缩 → CS 梯度展开 (L+S 分解) → 不确定性量化。2.640M 参数，支持 4×5090 DDP 训练 (batch=12, grad_accum=2, effective=96)。

## 项目结构

```
DSTLSNet/
├── model/
│   ├── __init__.py
│   └── model_3d.py            # 全部模型组件 (LSDUNet + 17 个子模块)
├── data_processor.py           # 数据集加载、序列采样、DDP DistributedSampler
├── trainer.py                  # 训练/验证循环、EMA、AMP、多损失、DDP 基础设施 (含原 utils.py)
├── train.py                    # 训练入口、超参数定义
├── eval.py                     # 统一评估入口 (--mode standard|cross-domain|noise|interpret)
├── eval_touchd.py              # LSDU-COMP 统一对比框架接入
├── metrics.py                  # PSNR/SSIM/LPIPS/Edge_PSNR/ROI/ECE/Brier + 效率指标
├── run_4x5090.sh               # 4×5090 DDP 启动脚本 (BATCH/GRAD_ACCUM 环境变量可覆盖)
├── requirements.txt
└── LICENSE
```

## 核心架构

### 1. 自适应 CS 采样 — AdaptiveSModule

触觉图像分块压缩采样，K=4 个基矩阵由 meta-network 根据图像统计 (均值 + 标准差 + 梯度幅值) 动态组合。正交正则化鼓励基矩阵多样性，重要性预测器实现 variable-rate CS。

### 2. 3D 卷积 Token 化 — ConvTokenizer3D

三层渐进式 3D 卷积 (stride-2 比例下采样) + 边缘增强分支 (空间 Sobel + 时域差分)。使用 **BayesianFusion** (CMLF 启发) 进行逆方差加权融合，替代暴力拼接。GroupNorm 替代 BatchNorm3d 实现跨传感器域泛化。

### 3. DST 时空注意力层 — DSTLayer

每层依次执行：时间 → 空间 → 历史压缩 → FFN，LayerScale 残差权重 (1e-5) 稳定训练。

| 组件 | 机制 |
|------|------|
| DSTTimeBlock | 多尺度时间卷积 (3/5/7) + Sigmoid 门控 |
| DeformableSpatialBlock | DeformConv2d (局部可变形) + 多尺度膨胀深度卷积 (全局上下文) |
| TactileHistoryCompressor | Mamba SSM 时序压缩，3 个可学习查询跨注意力到全部 T 帧 |
| FFN3D | 3D 卷积 + 时空深度可分离卷积增强 |

### 4. CS 梯度展开 — CSGradientStep + LSDecomposition

6 轮迭代交替执行：特征级 CS 梯度修正 (`R_feat(y_feat - S_feat(x))`) + 低秩稀疏分解 (L+S)。AdaptiveFeatCS 使用自适应池化生成固定 7x7 测量网格，无需强制通道转换。

### 5. 不确定性量化 — UncertaintyHead

预测逐像素重建方差，使用负对数似然损失 `0.5 * (log(sigma^2) + (x-mu)^2 / sigma^2)` 训练。提供置信度图用于机器人部署，最终 epoch 计算 ECE 和 Brier Score 评估校准质量。

### 6. 损失函数

多损失组合，辅助损失在 warmup 阶段线性增长以避免训练初期不稳定：

| 损失项 | 参数 | 默认 | 公式 |
|--------|------|------|------|
| MSE 重建 | — (主损失) | 1.0 | `MSE(output, target)` |
| Sobel 边缘 | `--w_edge` | 0.1 | `MSE(Sobel(output), Sobel(target))` |
| Haar 小波 | `--w_freq` | 0.01 | 3 级 DWT 多尺度频域 L1 损失 (替代 FFT，支持 bf16) |
| 可微 SSIM | `--w_ssim` | 0.1 | `1 - SSIM(output, target)` (可微) |
| 不确定性 NLL | `--w_nll` | 0.01 | `0.5·(log(σ²) + (x-μ)²/σ²)` (训练不确定性头) |
| 正交正则化 | `--w_ortho` | 0.01 | `ortho_loss()` (基矩阵之间) |
| L+S 低秩 | `--w_lowrank` | 0.01 | Schatten-0.5 范数 `Σσ^0.5` (池化 SVD, 精确促进低秩) |
| L+S 稀疏 | `--w_sparse` | 0.01 | `‖S‖_1` (鼓励稀疏残差) |

DWT 小波损失替代 FFT：多尺度局部时频、边缘保持、O(N) 复杂度、支持 bf16。

### L+S 时空分离分解

L+S 在每次迭代中分解为低秩 + 稀疏两部分 (近端算子)：

```
L = t_up(t_down(x_t)) + s_up(s_down(x))   ← 时序低秩 + 空间低秩 (静态接触结构)
S = sign(x-L) · max(|x-L| - τ, 0)         ← 通道相关软阈值稀疏化 (动态变形)
x = L + S
```

- 时序低秩 L_t (T→rank→T 瓶颈) 捕获帧间一致的静态接触
- 空间低秩 L_s (通道瓶颈) 捕获背景均匀区域
- 稀疏 S (通道相关软阈值) 捕获空间稀疏的动态变形/滑动
- 用 1×1×1 卷积瓶颈替代 SVD，避免 O(n²) 开销
- Schatten-0.5 范数比核范数更精确促进低秩 (借鉴红外图像 NRIU 非凸秩近似)

**双重 L+S**：显式 LSDecomposition (5D `[B,C,T,H,W]`) + 隐式 Kalman (3D `[B,T,C]`，L=平滑状态, S=innovation)。

### 损失计算与 gradient checkpointing

L+S 正则化损失在 `_iter_forward` (checkpoint 边界内) 计算，只返回标量损失作为 checkpoint 输出。L/S 作为局部变量由 checkpoint 正常管理 (forward 后释放, backward 时重算) — 既可微又不破坏 checkpoint (避免副作用缓存方案的两难: detach 断梯度 / 不 detach 强制保留所有中间激活 ≈ 禁用 checkpoint)。

## 数据流

```
输入 [B, 8, 3, 224, 224]
  │
  ├─ AdaptiveSModule: 分组卷积 S·x → [B, cs_dim, 7, 7]
  │                   meta_net(均值+标准差+梯度) → 4组基矩阵动态组合
  │
  ├─ RModule: S^T·y → [B, 3, 8, 224, 224]
  │
  ├─ ConvTokenizer3D + BayesianFusion → [B, 64, 8, 112, 112]
  │
  ├─ AdaptiveFeatCS: x_tok → adaptive_pool(7×7) → [B, 1, 8, 7, 7]  (只算一次)
  │
  ├─ 深度展开循环 ×6:
  │   ├─ CSGradientStep: 梯度修正 + 卡尔曼更新 + 门控
  │   │   └─ LSDecomposition: L(低秩) + S(稀疏) 分解 + Schatten-0.5 正则
  │   └─ DSTLayer: DSTTimeBlock + DeformableSpatial + TactileHistoryCompressor
  │
  ├─ 跳跃连接: x += skip_proj(x_tok)
  ├─ UncertaintyHead → [B, 8, 1, 224, 224]
  └─ proj_out + trilinear upsample → [B, 8, 3, 224, 224]
```

## 训练

```bash
# 单卡
python train.py

# 4x GPU DDP (推荐)
torchrun --nproc_per_node=4 train.py

# 指定压缩比和验证间隔
torchrun --nproc_per_node=4 train.py --ratios 0.01,0.04,0.10,0.25,0.50 --val_interval 5
```

依次训练 3 个关键压缩比：`[0.01, 0.10, 0.50]`（低/中/高，覆盖完整 CS 范围），每轮 150 epoch。训练结果保存在 `trained_model/` 下按压缩比分目录，包含 `best.pth`、`checkpoint.pth`、`train_log.csv` 和 TensorBoard 事件文件。

### 主要超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 150 | 训练轮数 |
| `--batch_size` | 8 | 单卡批次大小 |
| `--grad_accum` | 2 | 梯度累积步数 (effective batch = 8 x 2 x 4 GPUs = 64) |
| `--image_size` | 224 | 训练分辨率 (16x14) |
| `--num_frames` | 8 | 3D 体积帧数 |
| `--patch` | 32 | CS 采样分块大小 |
| `--iter_num` | 6 | 深度展开迭代次数 |
| `--model_dim` | 64 | 特征维度 |
| `--ls_rank` | 4 | L+S 分解瓶颈秩 |
| `--lr` | 2e-4 | 初始学习率 |
| `--flr` | 1e-5 | 终点学习率 (余弦退火) |
| `--warm_epochs` | 5 | 线性 warmup 轮数 |
| `--wd` | 0.05 | AdamW 权重衰减 |
| `--grad_clip` | 1.0 | 梯度裁剪 |
| `--val_dir` | '' | 验证集路径 (空=同域 80/20 自动划分) |
| `--val_split_ratio` | 0.2 | 同域验证集划分比例 |
| `--val_interval` | 5 | 验证间隔 (epoch) |
| `--ema_decay` | 0.999 | EMA 衰减率 (warmup 从 0.9 线性增长) |
| `--ratios` | 0.01,0.04,0.10,0.25,0.50 | CS 采样率 |
| `--resume` | False | 从 checkpoint.pth 恢复训练 |

### 学习率分组

不同模块使用差异化学习率，避免 CS 采样矩阵剧烈变化：

| 模块 | 学习率倍率 | 说明 |
|------|-----------|------|
| CS 采样矩阵 (AdaptiveSModule) | 0.1x | 小 lr 保证采样稳定性 |
| 特征 CS (AdaptiveFeatCS) | 0.5x | 中 lr |
| L+S 分解 (LSDecomposition) | 0.5x | 中 lr |
| 其他 (DST、FFN、Tokenizer 等) | 1.0x | 标准 lr |

### 数据集

通过 `dataset/` 目录下的软链接配置 (见 `.gitignore`，不上传数据)：

| 数据集 | 用途 | 路径 |
|-------|------|------|
| toucHD (GelSight) | 训练 | `dataset/toucHD/train` (142 序列) |
| Touch and Go | 验证 | `dataset/touch_and_go` (142 序列) |

## GPU 需求

模型内置梯度检查点 (`torch.utils.checkpoint`)，自动启用 bf16 混合精度 (Ampere/Ada/Blackwell，compute capability >= 8.0)，旧卡回退 fp16 + GradScaler。

| GPU | 显存 | 推荐配置 | 备注 |
|-----|------|---------|------|
| A100 / H100 | 80 GB | batch=8, grad_accum=1 | 最佳选择 |
| RTX PRO 6000 (Blackwell) | 96 GB | batch=16, grad_accum=1 | 显存充裕 |
| RTX 4090 / 3090 | 24 GB | batch=8, grad_accum=2 | 4 卡 DDP, 峰值 ~21GB |
| RTX 5080 (Blackwell) | 16 GB | batch=4, grad_accum=4 | 需 DDP |

DDP 训练时 EMA 使用扁平化 all-reduce 同步 (1 次 NCCL 调用)，LPIPS 仅在 rank 0 初始化。

## 评估

```bash
python eval.py                                          # 标准评估 (PSNR/SSIM/LPIPS/Edge/ROI)
python eval.py --mode cross-domain --image_size 448     # 跨域泛化 + ECE/Brier
python eval.py --mode noise --full                      # 抗噪评估 + Tokenizer 消融
python eval.py --mode interpret --submode all           # 注意力可视化与机制分析
```

### 评估指标

| 指标 | 说明 |
|------|------|
| PSNR | 峰值信噪比 (全局) |
| SSIM | 结构相似性 |
| LPIPS | 感知相似性 (AlexNet) |
| Edge_PSNR | Laplacian 边缘域 PSNR |
| ROI_PSNR / ROI_SSIM | 接触区域 (Otsu 阈值分割) 指标 |
| ECE / Brier Score | 不确定性校准 (仅最终 epoch) |
| FLOPs / FPS | 效率指标 (fvcore) |

## 安装

```bash
pip install -r requirements.txt
```

### 数据集软链接

训练脚本默认从 `dataset/` 目录读取数据。clone 后请创建软链接指向本地数据集根目录（包含 `toucHD/train/`、`touch_and_go/` 等子目录）：

```bash
ln -s /path/to/your/dataset dataset
```

若未创建软链接，训练启动时会因找不到数据集而失败。

## 依赖

- Python >= 3.12
- PyTorch >= 2.0
- torchvision, scikit-image, scipy, lpips, tqdm, tensorboard, matplotlib
- fvcore (可选，效率测量)
