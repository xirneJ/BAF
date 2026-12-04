# CUDA-era RNG checkpoint 修复实现与验证（R2）

状态：本地 CPU 测试和 Linux/GPU 验证已完成；未启动正式 P1/P2/P3。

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

`[Linux/GPU 实测部分通过]`

baseline：

```text
experiments/0017-.../output/snapshot-00000002.pt
```

strict resume：

```text
experiments/0018-.../output/snapshot-00000002.pt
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
rng_protocol aggregate True
五流 data/class/noise/time/augmentation True
attempts 2 / 2
successful_updates 2 / 2
ema_updates 2 / 2
cur_step 2 / 2
```

legacy global RNG：

```text
rng_states False
差异字段：rng_states/0/torch_cuda/0
```

但恢复后立即捕获的状态（BGC_BRANCH_PREFLIGHT）：

```text
rng_states_equal True
data_states_equal True
rng_protocol_equal True
```

结论：

```text
checkpoint 中 global RNG 的保存和即时恢复是正确的
从 load 到下一次 update 之间的后置初始化代码消费了 CUDA RNG
导致 step2 结束时的 global CUDA RNG 状态不同
五流 RNG（训练实际使用的协议）严格连续
```

### 5.3 双卡严格断点续训

`[Linux/GPU 实测部分通过]`

baseline：

```text
experiments/0026-.../output/snapshot-00000002.pt
```

strict resume：

```text
experiments/0027-.../output/snapshot-00000002.pt
```

比较结果：

```text
net True
ema True
optimizer True
data_states True
data_state True
rng aggregate True
world_size 2 / 2
rank0 五流 True
rank1 五流 True
attempts 2 / 2
successful_updates 2 / 2
ema_updates 2 / 2
```

legacy global RNG：

```text
rng_states False
```

与单卡一样，只差 global CUDA RNG。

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
| data position | data_states per-rank | data_policy=restore | 通过 |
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

`rng_policy=restore` 条件：

```text
rng_states 存在
rank state 完整
```

当前默认仍为 legacy；本轮未修改默认策略。

## 8. 未解决问题

`[尚未验证/待确认]`

```text
1. legacy global CUDA RNG 端到端严格连续
   已实现后置初始化后的二次恢复：
     network_utils.restore_loaded_rank_rng_state()
   调用位置：train.py 中 log_real_samples / init_ldm_autoencoder_stats 之后
   本地 CPU 测试通过
   尚未在 GPU 上重新执行 strict-resume 对比
2. skip 后恢复连续性
3. data loader worker RNG 捕获
4. 不同显式 CUDA device 字符串（cuda:0/cuda:1）的 per-rank 设备恢复
5. 官方 alphaflow-B-2.pt 的 Dev FID 尚未运行
6. P1 初始化、δ、预算、batch/GPU/world_size 尚未冻结
```

实现说明：

```text
src/training/network_utils.py
  _LAST_LOADED_RNG_STATES
  restore_loaded_rank_rng_state()

src/train.py
  在后置初始化之后、训练循环之前再次恢复 legacy rank RNG
```

当前状态：

```text
[本地 CPU 测试已通过] 新增后置恢复测试
[尚未验证] GPU 端到端 strict resume 对比
```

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
