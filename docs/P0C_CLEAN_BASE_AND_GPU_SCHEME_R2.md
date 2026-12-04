# P1 干净初始化与单/双卡工程条件核查（R2）

状态：只读核查和轻量工程验证，不启动 P1/P2/P3，不修改冻结定义。

## 1. 干净 AlphaFlow base/B0 候选

旧服务器 `/home/xyds25/qiangchen/AFP/snapshots/` 找到以下候选：

| 文件 | 大小 | SHA256 | 内容键 | 状态 |
|---|---:|---|---|---|
| `alphaflow-B-2.pt` | 860015279 | `061b89090bfdc966cd94d2716354bf6762a1f13ca0a02e12c190a18b97ba115d` | `ema, cfg` | 官方 AlphaFlow B/2 EMA checkpoint |
| `alphaflow-B-2-finetune-init.pt` | 860015469 | `9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89` | `net, ema, cfg` | 由官方 base 构造的 fine-tune 初始化，clean |
| `alphaflow-B-2-cfg.pt` | 860038867 | `d7cc0b5e27af6f0c6fc69e66926a9d1789fc84288b19c74f92c14e66e4d351ea` | `ema, cfg` | CFG 版本，不是同一 P1 配置 |
| `meanflow-B-2-cfg.pt` | 860038474 | — | `ema, cfg` | MeanFlow 版本，不是 AlphaFlow P1 base |

### `alphaflow-B-2.pt` 的配置证据

```text
cfg.git_hash: 430b4dc
cfg.desc: alphaflow-sigmoid-latentspace-B-2
cfg.experiment_id_str: 0004
cfg.num_gpus: 8
cfg.training.max_steps: 400000
model.arch: dit
model.dim: 768
model.num_blocks: 12
model.num_heads: 12
model.tokenizer.resolution: [1, 2, 2]
model.sigma_data: 1.0
```

### 是否含 BGC 状态

```text
alphaflow-B-2.pt:
  keys = ema, cfg
  stats/optimizer/rng_protocol_state/budget_state 均不存在

alphaflow-B-2-finetune-init.pt:
  keys = net, ema, cfg
  stats/optimizer/rng_protocol_state/budget_state 均不存在
  net/ema 与 alphaflow-B-2.pt 的 ema 逐 tensor 完全相等
```

结论：

```text
两个文件都是干净模型权重，没有 BGC 参数、没有 BGC optimizer、没有 BGC stats。
可以作为 P1 共同初始化的候选。
```

### 0012 source checkpoint 不是 base

0012 checkpoint：

```text
sha256 06173b9e3c59a1098d7ae8a73a0e74966020f08cf719c92867494090707980e4
source_checkpoint_id null
cur_step 1
delta_d/delta_i 0.1
```

与 `alphaflow-B-2.pt` 的 EMA 比较：

```text
387 个 tensor 全部存在
max_abs_diff_max 4.166095733642578
max_abs_diff_mean 0.19949731983615024
relative_l2_mean 0.3726716501594976
```

结论：

```text
0012 与官方 base 差异很大
不是从官方 base 做 1 步 fine-tune 的 checkpoint
更符合随机初始化后执行 1 次 BGC smoke 的状态
因此不能把 0012 当作干净 base/B0
```

### 推荐

```text
优先候选：alphaflow-B-2-finetune-init.pt
理由：net/ema 与官方 base 完全一致，且同时含 net/ema，适合作为新训练初始化。
备选：alphaflow-B-2.pt（只有 ema）
最终选哪个必须由用户确认，本文件不自行决定。
```

### 来源证据

旧服务器 AFP 仓库文档和脚本明确记录：

```text
官方发布来源：
  snap-research/alphaflow
  https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-B-2.pt

AFP/README.md:
  alphaflow-B-2.pt 对应 α-Flow-B/2

AFP/scripts/make_finetune_snapshot.py:
  从 alphaflow-B-2.pt 生成 alphaflow-B-2-finetune-init.pt

AFP/docs/STAGE3_RESULTS_3K.md:
  起点：snapshots/alphaflow-B-2-finetune-init.pt
  （released B/2 velocity checkpoint，统一初始化）

AFP/docs/STAGE3_FORMAL_TRAINING_PLAN.md、LATENT_VALIDATION_PLAN.md 等：
  使用 training.resume.on_start_ckpt_path="$PWD/snapshots/alphaflow-B-2-finetune-init.pt"
```

因此：

```text
alphaflow-B-2.pt 是官方 released AlphaFlow B/2 checkpoint
alphaflow-B-2-finetune-init.pt 是官方 checkpoint 的 fine-tune 初始化副本
二者都不含 BGC 状态
```

## 2. 单卡 / 双卡执行条件

### 2.1 已实测事实

```text
2 卡训练：成功
  0005：2 × 4090，5000 成功更新，47m42s，iter/sec 约 1.76

1 卡 source checkpoint 续训：成功
  0014：1 × 4090，从 CPU-era source checkpoint 恢复到 5001，23m51s，iter/sec 约 3.49
```

### 2.2 新的 resume 阻断

2 卡和 1 卡分别从 0005 CUDA-era checkpoint 恢复，均失败：

```text
RuntimeError: Expected a CPUGeneratorImplState of size 5056 but found the input RNG state size to be 16
```

2 卡额外出现：

```text
RNGProtocolError: Checkpoint RNG rank 0 does not match 1
```

检查 checkpoint 内部：

```text
0005 CUDA-era:
  rng_protocol_state.stream_states.data
  type torch.Tensor
  device cpu
  shape [16]

0014 CPU-era:
  rng_protocol_state.stream_states.data
  type torch.Tensor
  device cpu
  shape [5056]
```

根因：

```text
CUDA generator 的状态在保存时变成 CPU tensor，尺寸为 16
恢复时 train.py 根据 tensor.device=cpu 创建 CPU generator
CPU generator 期望 5056 大小的状态，收到 16 -> 失败
```

因此当前代码：

```text
只能恢复 CPU-era RNG checkpoint（如 source checkpoint）
不能恢复新服务器训练产生的 CUDA-era checkpoint
```

这与 GPU 数量无关，单卡也会失败。

### 2.3 单卡方案

```text
world_size = 1
RNG rank = 0
无 NCCL 集合通信
I1/I2 分支 rank 结构简单
```

条件：

```text
必须修复 CUDA-era RNG checkpoint 序列化
或保证整个 P1/P2/P3 不中断、不使用 checkpoint resume
```

不建议“不中断”作为正式实验条件。

### 2.4 双卡方案

```text
world_size = 2
RNG 每 rank 独立
训练可用
resume 当前不可用：
  - 单 rank RNG state
  - CUDA-era state 尺寸错误
I1/I2 分支同样被阻断
```

结论：

```text
在修复 RNG checkpoint schema 之前，双卡不能作为正式 P1/P3 的可恢复执行方案。
```

### 2.5 batch 配置

默认配置：

```text
batch_size 256
batch_gpu 32
dp.strategy ddp
```

当前 4090 24GB 实测：

```text
0014 用 batch_gpu=1、batch_size=2、accum=1，gpumem 约 19.6GB
0005 用 batch_gpu=1、batch_size=2、accum=1，gpumem 约 8.4GB
```

因此：

```text
batch_gpu=32 在 24GB 4090 上是否可行未验证，不能直接假定可运行
P1 batch_size、batch_gpu、num_accum_rounds、world_size 均未冻结
```

## 3. 推荐

```text
1. 先确认 alphaflow-B-2-finetune-init.pt 为 P1 共同初始化；
2. 修复 RNG checkpoint：
   - 显式保存/恢复 generator device
   - 保存 world_size 与 per-rank state
   - 或固定所有 generator 在 CPU 上产生随机数
3. 在修复和回归测试前，不启动正式 P1/P2/P3；
4. 单卡/双卡方案由用户选择，本文件不选定。
```
