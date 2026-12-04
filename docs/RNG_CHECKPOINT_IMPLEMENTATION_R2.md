# CUDA-era RNG checkpoint 修复实现与验证（R2）

状态：本地 CPU 测试和 Linux/GPU 验证已完成；未启动正式 P1/P2/P3。

> 数据层更新：`src/data/__init__.py` 已恢复原版 DataLoader。
> `data_policy=restore` 的严格数据位置恢复不再保证；
> deterministic sampler / StatefulInfiniteDataloader 仍保留为未使用的工程模块。
>
> 评估层更新：`scripts/evaluate.py`、`configs/evaluate.yaml`、
> `src/metrics/metric_main.py`、`src/metrics/metrics.py` 已恢复原版；
> FID guard 不在 active evaluation 路径。

## 1. 修复目标

```text
固定 world_size 下严格恢复
显式保存 generator_device，不用 state tensor 的 .device 推断设备
保存 world_size
保存每 rank 独立五流 RNG 状态
rank0 写 checkpoint 前收集所有 rank
每个 rank 只恢复自己的状态
world_size 不一致显式失败
不改变五流名称、语义、坐标
不把所有 generator 改为 CPU
```

## 2. 代码修改

### `src/experiment/rng_protocol.py`

新增 `_current_world_size()`、`aggregate_rank_states()`。

`state_dict()` 保存：

```text
protocol_version, seed, rank, world_size,
generator_device, attempt, microbatch, stream_states
```

`load_state_dict()`：

```text
aggregate -> 校验 world_size，读取 states_by_rank[current_rank]
local state -> 保留 version/seed/rank 校验
任何设备/世界大小不匹配 -> RNGProtocolError
```

### `src/train.py`

恢复时优先使用 checkpoint 保存的 `generator_device`：

```python
saved_device = stats.rng_protocol_state.get('generator_device')
protocol_device = torch.device(saved_device)
```

仅 legacy checkpoint 没有设备字段时才走旧回退。

### `src/training/resume_policy.py`

新增：

```text
collect_rank_rng_protocol_states()
```

流程：

```text
每 rank local state
all_gather_object
rank0 构造 aggregate
```

### `src/training/network_utils.py`

`save_snapshot()` 在 rank0 写文件前把 `stats.rng_protocol_state` 替换为完整 aggregate。

## 3. 设备元数据语义

`[源码已确认]`

```text
local state: 保存该 rank 的 generator_device
aggregate 顶层: 第一个 rank 的 generator_device
aggregate 要求所有 rank 的 generator_device 相同
restore: 选择 states_by_rank[current_rank]，再校验设备
```

当前训练入口 `device=torch.device('cuda')` 是泛化设备，每个进程使用自己的当前 CUDA device，所以当前训练路径可用。

限制：

```text
如果各 rank 显式保存 cuda:0 / cuda:1，
aggregate_rank_states 会在保存前显式报错，不会静默错误恢复。
```

该限制尚未修改，等待确认是否要求支持不同显式设备字符串。

## 4. 本地 CPU 测试

`[本地 CPU 测试已通过]`

```text
tests/test_rng_protocol.py
tests/test_bgc_resume_policy.py
tests/test_distributed_state.py
tests/test_deterministic_data.py
tests/test_training_state.py

37 passed, 2 skipped

全量 tests:
146 passed, 2 skipped
```

覆盖：

```text
generator_device/world_size
local state
aggregate per-rank
world_size 不一致拒绝
rank0 不能替代 rank1
无 distributed 单 rank collect
五流下一段随机数连续
```

## 5. Linux/GPU 验证

### 5.1 CUDA RNG 单卡/双卡

`[Linux/GPU 实测已通过]`

脚本：

```text
scripts/bgc/validate_rng_gpu.py
```

命令：

```bash
torchrun --standalone --nproc-per-node=1 scripts/bgc/validate_rng_gpu.py
torchrun --standalone --nproc-per-node=2 scripts/bgc/validate_rng_gpu.py
```

结果：

```text
RNG_GPU_CHECK_OK rank=0 world_size=1
RNG_GPU_CHECK_OK rank=0 world_size=2
RNG_GPU_CHECK_OK rank=1 world_size=2
```

覆盖：

```text
CUDA generator 保存/恢复
五流逐元素连续
每 rank 独立 local state
rank0/rank1 状态不同
world_size 不一致失败
```

### 5.2 单卡严格断点续训

`[Linux/GPU 实测已通过]`

修复后 baseline：

```text
experiments/0017-.../output/snapshot-00000002.pt
```

修复后 strict resume：

```text
experiments/0030-.../output/snapshot-00000002.pt
```

恢复参数：

```text
resume_policy=legacy
data_policy=restore
rng_policy=restore
progress_policy=restore
whole_state=true
```

比较结果：

```text
net True
ema True
optimizer True
data_states True
data_state True
rng_states True
rng_protocol aggregate True
五流 data/class/noise/time/augmentation True
attempts 2 / 2
successful_updates 2 / 2
ema_updates 2 / 2
cur_step 2 / 2
```

结论：

```text
legacy global CPU/CUDA RNG 在修复后已经端到端严格一致
```

### 5.3 双卡严格断点续训

`[Linux/GPU 实测已通过]`

baseline：

```text
experiments/0026-.../output/snapshot-00000002.pt
```

修复后 strict resume：

```text
experiments/0031-.../output/snapshot-00000002.pt
```

比较结果：

```text
net True
ema True
optimizer True
data_states True
data_state True
rng_states True
rng_protocol True
world_size 2 / 2
rank0 五流 True
rank1 五流 True
attempts 2 / 2
successful_updates 2 / 2
ema_updates 2 / 2
cur_step 2 / 2
```

结论：

```text
双卡 per-rank RNG、legacy global RNG 和训练状态严格一致
```

### 5.4 I1/I2 分支

`[Linux/GPU 实测已通过]`

preflight：

```text
BRANCH_PREFLIGHT_OK
```

真实一步分支 checkpoint：

```text
I1 Adam step：1.0
I2 Adam step：2.0
```

结论：

```text
I1 确实重置 Adam 历史
I2 确实恢复 Adam 历史
```

### 5.5 官方 finetune-init raw initialization

`[Linux/GPU 实测已通过]`

checkpoint：

```text
snapshots/alphaflow-B-2-finetune-init.pt
sha256 9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89
```

配置：

```text
whole_state=false
allow_missing_extra_state_on_start=true
resume_policy=legacy
```

日志：

```text
Loaded net. Num missing keys: 0. Num unexpected keys: 0.
Loaded ema. Num missing keys: 0. Num unexpected keys: 0.
Training for 1 iterations...
step 1 loss 0.999
```

结论：

```text
官方 finetune-init 可作为训练初始化
net/ema 分别加载
optimizer 按 fresh init 处理
```

## 6. 严格续训状态清单

| 状态 | 保存 | 恢复 | 实测 |
|---|---|---|---|
| 模型参数 net | snapshot['net'] | load_states | 通过 |
| EMA 参数 | snapshot['ema'] | load_states | 通过 |
| EMA 更新次数 | stats.ema_updates | TrainingStats | 通过 |
| optimizer | snapshot['optimizer'] | whole_state | 通过 |
| 五流 RNG | aggregate per-rank | load_state_dict | 通过 |
| legacy global RNG | rng_states per-rank | rng_policy=restore | 即时恢复通过，端到端 CUDA 状态未通过 |
| data position | data_states per-rank | data_policy=restore | 历史验证基于旧 deterministic 数据层；当前原版 DataLoader 不再支持严格 data position 恢复 |
| attempt | stats.attempts | TrainingStats | 通过 |
| successful_updates | stats.successful_updates | TrainingStats | 通过 |
| budget/EMA 计数 | budget_state/ema_updates | TrainingStats | 通过 |

## 7. data_policy / rng_policy 条件

`[源码已确认]`

严格续训最低配置：

```text
world_size 固定
data_policy=restore
rng_policy=restore
checkpoint 在成功 update 边界保存
per-rank RNG protocol 完整
```

`data_policy=restore` 条件：

```text
data 对象存在
data_states 非空
rank 索引存在
```

当前数据层已恢复原版 DataLoader：

```text
data.dataloader 没有 state_dict
data.iterator 是 inf_loop_dataloader
因此 data_policy=restore 会显式失败/不保证严格位置恢复
```

本轮为保持“除第五层外与原版一致”接受该取舍。

`rng_policy=restore` 条件：

```text
rng_states 存在
rank state 完整
```

当前默认仍为 legacy；本轮未修改默认策略。

### 5.6 skip 后恢复

`[Linux/GPU 实测已通过]`

使用有界测试参数：

```text
BGC_DEBUG_SKIP_MAX_ATTEMPTS=1
training.max_steps=1
```

baseline：

```text
experiments/0032-.../
```

resume：

```text
experiments/0033-.../
```

结果：

```text
attempts            2 / 2
successful_updates  1 / 1
ema_updates         1 / 1
skipped_updates     1 / 1
next_attempt_id     2 / 2
budget_state        完全一致
net/ema/optimizer/data/rng_states/rng_protocol  全部一致
```

说明：

```text
第一个 attempt 被 skip
skip 不增加 successful_updates，不更新 EMA
resume 后 attempt 计数、RNG、data position 和 budget 状态连续
```

`BGC_DEBUG_SKIP_MAX_ATTEMPTS` 是仅用于有界测试的调试参数，不改变正式训练语义。

### 5.7 DataLoader worker RNG 审查

`[源码已确认；worker 级确定性仍需单独验证]`

当前 deterministic 数据管线：

```text
src/data/deterministic.py
  DeterministicBatchSampler:
    数据顺序是 (seed, epoch, rank, dataset) 的纯函数
  DeterministicAugmentationDataset:
    每个样本的 augmentation seed 由稳定坐标派生
    临时设置/恢复 Python/NumPy/Torch RNG
```

源码事实：

```text
build_deterministic_dataloader 没有显式 DataLoader generator
build_deterministic_dataloader 没有 worker_init_fn
build_deterministic_dataloader 默认 persistent_workers/prefetch 由调用方传入
configs/dataset/base.yaml:
  num_workers=6
  prefetch_factor=3
  persistent_workers=true
```

因此：

```text
worker 自身 RNG 不参与样本内容和 batch 顺序
worker 内部随机数会被 per-sample seed 覆盖并恢复
DataLoader 没有显式 generator/worker_init_fn 需要额外保存
```

但：

```text
src/data/stateful.py 明确说明
multi-worker/persistent DataLoader 的 worker 级确定性
仍属于 P0-C/后续验证范围
```

影响范围：

```text
确定性 sampler 下，数据顺序和样本 augmentation 应由坐标决定
但 worker 内部若存在未覆盖的全局随机操作，仍可能受 worker 初始 RNG 影响
prefetch/persistent 可能改变 worker 生命周期，但不改变确定性坐标
```

最小修复方案（未实施）：

```text
1. 为 build_deterministic_dataloader 增加显式 worker_init_fn，
   用 worker id + seed 派生 worker RNG；
2. 在 checkpoint 中保存 worker 初始化规格（不是保存每个 worker RNG）；
3. 增加 num_workers>0、persistent_workers=true 的端到端恢复测试；
4. 若 worker 内存在非确定性操作，改为 per-sample seed 覆盖。
```

当前 checkpoint 数据状态：

```text
保存 epoch、position、epoch_start_rng_state、sampler_state、loader signature
```

结论：

```text
确定性数据管线下，worker RNG 不是 P1 的独立恢复对象
但尚未做 multi-worker 端到端恢复测试
```

## 8. 未解决问题

`[尚未验证/待确认]`

```text
1. multi-worker / persistent DataLoader 的 worker 级端到端确定性
2. 不同显式 CUDA device 字符串（cuda:0/cuda:1）的 per-rank 设备恢复
3. 官方 alphaflow-B-2.pt 的 Dev FID 尚未运行
4. P1 初始化、δ、预算、batch/GPU/world_size 尚未冻结
```

legacy global CUDA RNG 端到端问题已经通过：

```text
network_utils.restore_loaded_rank_rng_state()
```

在 `src/train.py` 的后置初始化之后、训练循环之前再次恢复解决。  
单卡/双卡 strict-resume 实测均已一致。

## 9. 验证脚本

```text
scripts/bgc/validate_rng_gpu.py
```

运行：

```bash
torchrun --standalone --nproc-per-node=1 scripts/bgc/validate_rng_gpu.py
torchrun --standalone --nproc-per-node=2 scripts/bgc/validate_rng_gpu.py
```

正式 strict-resume 对比命令已在服务器执行；需要 GPU/Linux 环境。
