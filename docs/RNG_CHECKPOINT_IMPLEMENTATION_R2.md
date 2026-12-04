# CUDA-era RNG checkpoint 修复实现（R2）

状态：本地代码和 CPU 测试完成。未在 GPU 上验证，未启动训练，未访问训练服务器。

## 1. 修复目标

```text
固定 world_size 下严格恢复
保存 generator_device，停止用 state tensor .device 推断 generator 设备
保存 world_size
保存每 rank 独立五流 RNG state
rank0 写 checkpoint 前收集所有 rank
每个 rank 只恢复自己的 state
world_size 不一致明确失败
不改变五流名称、语义和坐标
不把所有 generator 改为 CPU
```

## 2. 代码修改

### `src/experiment/rng_protocol.py`

新增：

```text
_current_world_size()
aggregate_rank_states()
```

`state_dict()` 现在保存：

```text
protocol_version
seed
rank
world_size
generator_device
attempt
microbatch
stream_states
```

`load_state_dict()`：

```text
若输入是 aggregate：
  校验 world_size
  只取 states_by_rank[current_rank]
  禁止 rank0 替代 rank1

若输入是 legacy/local state：
  保留原有 version/seed/rank 校验
  若有 world_size，也校验
  若有 generator_device，校验 device
```

### `src/train.py`

恢复时优先使用：

```python
saved_device = stats.rng_protocol_state.get('generator_device')
protocol_device = torch.device(saved_device)
```

不再用 `first_state.device` 推断 CUDA generator 设备。  
只有 legacy checkpoint 没有 `generator_device` 时才走旧回退。

### `src/training/resume_policy.py`

新增：

```text
collect_rank_rng_protocol_states()
```

保存时：

```text
每个 rank 生成自己的 local state
all_gather_object 收集
rank0 用 aggregate_rank_states 形成完整 aggregate
```

若已有 aggregate（例如 raw init 后再保存），直接保留，不重复 gather。

### `src/training/network_utils.py`

`save_snapshot()` 中：

```text
asdict(stats)
替换 stats.rng_protocol_state 为
checkpoint_utils.collect_rank_rng_protocol_states(...)
```

保证 rank0 写 checkpoint 前所有 rank 的协议状态已收集。

## 3. 本地 CPU 测试

测试文件：

```text
tests/test_rng_protocol.py
```

新增覆盖：

```text
state 记录 generator_device / world_size
aggregate 保存 rank0/rank1 独立状态
每个 rank 恢复后五流下一段随机数逐元素一致
aggregate 拒绝不完整 rank 覆盖
aggregate 拒绝 world_size 不一致
rank0 state 不能替代 rank1
无 distributed 时 collect 返回单 rank aggregate
```

本地结果：

```text
37 passed, 2 skipped
```

全量本地测试：

```text
146 passed, 2 skipped
```

## 4. 尚未验证

```text
[尚未验证] 单卡 CUDA generator checkpoint 保存/恢复
[尚未验证] 双卡每 rank 独立保存/恢复
[尚未验证] 恢复后训练状态连续性
[尚未验证] skip 后恢复连续性
[尚未验证] attempt/successful_updates/EMA/data position 连续
```

这些必须在 Linux/GPU 上进行，本轮禁止。

## 5. data_policy / rng_policy 恢复条件

`src/training/network_utils.py` 的 `load_states()` 当前行为：

```text
data_policy=restore -> 恢复 data_states
data_policy=legacy  -> 不恢复 data state
rng_policy=restore  -> 恢复 legacy rank RNG states
rng_policy=legacy   -> 不恢复 legacy global RNG
```

五流 `rng_protocol_state` 独立于 `rng_policy`，但仍需上述新 schema 修复。

正式严格续训的最低条件：

```text
固定 world_size
data_policy=restore
rng_policy=restore
每 rank RNG protocol state 完整
checkpoint 在成功 update 边界保存
```

本轮没有修改这些默认策略，也没有替用户决定正式训练使用哪个策略。

## 6. 测试计划（GPU/Linux）

```text
1. 单卡 CUDA：
   训练若干步，保存，记录五流下一次 spawn 的固定 shape 序列，
   恢复后逐元素比较。

2. 双卡：
   保存后检查 states_by_rank 包含 rank0/rank1；
   恢复后每 rank 只加载自己的 state；
   检查 rank0/rank1 序列不同且各自连续。

3. successful update：
   记录 successful_updates、attempt、EMA、data position；
   恢复后下一次 update 的值一致。

4. skip：
   强制 skip，保存/恢复；
   attempts 增加，successful_updates 不增加，EMA 不更新；
   RNG 五流下一次序列连续。

5. world_size 不一致：
   1 卡 checkpoint -> 2 卡恢复必须报 RNGProtocolError。
   2 卡 checkpoint -> 1 卡恢复必须报 RNGProtocolError。

6. RNG pairing：
   运行 scripts/bgc/verify_rng_pairing.py，
   确认 RNG_PAIRING_OK，五流语义未变。
```

## 7. 源码审查发现的设备元数据限制

`[源码已确认，待确认是否要求修复]`

当前实现：

```text
local state 保存各自的 generator_device
aggregate 顶层 generator_device = 第一个 rank 的设备
aggregate 要求所有 rank 的 generator_device 完全相同
train.py 用 aggregate 顶层 generator_device 构造 protocol
load_state_dict 选择 states_by_rank[current_rank] 后校验设备
```

因此：

```text
如果所有 rank 都使用泛化的 "cuda"（当前训练入口的 device 是 torch.device('cuda')），
则每个进程的 torch.Generator(device='cuda') 使用自己的当前 CUDA device，
当前设计可以工作。

如果各 rank 显式保存不同设备字符串（例如 cuda:0 / cuda:1），
aggregate_rank_states 会在保存前因 generator_device 不一致而报错。
```

这不是静默错误恢复，而是显式失败。  
但如果要求“不同 CUDA device 字符串各 rank 独立保存/恢复”，当前设计不支持，需要最小修改：

```text
1. aggregate 不要求所有 rank 的 generator_device 相同；
2. 增加按 rank 取 local state 的 helper；
3. train.py 构造 protocol 时使用当前 rank 的 local state 的 generator_device，
   而不是 aggregate 顶层 generator_device；
4. load_state_dict 继续只使用 states_by_rank[current_rank]。
```

本轮按要求不修改代码，等待确认。

## 8. 严格续训状态核查

`[源码已确认]`

### 五流 RNG protocol

```text
保存：stats.rng_protocol_state -> aggregate per rank
恢复：IndependentRNGProtocol.load_state_dict
```

### legacy global RNG

```text
保存：rng_states = collect_rank_rng_states()
恢复：仅 resume_cfg.rng_policy == "restore"
```

### data loader / data position

```text
保存：data_states = collect_rank_data_states(data)
恢复：仅 resume_cfg.data_policy == "restore"
legacy 分支会尝试 dataloader.load_state_dict，失败只 warning
```

### optimizer / EMA

```text
optimizer：save_snapshot 保存，主进程写；whole_state 恢复
EMA：save_snapshot 保存 ema；load_states 加载 ema
attempt/successful_updates/ema_updates：TrainingStats 从 snapshot['stats'] 恢复
budget_state：TrainingStats 恢复
```

正式严格续训最低配置：

```text
world_size 固定
data_policy=restore
rng_policy=restore
checkpoint 在成功 update 边界保存
per-rank RNG protocol 完整
```

本轮未修改默认策略。

## 9. 本地 CPU 测试

```text
146 passed, 2 skipped
```

GPU/Linux 测试仍未执行。
