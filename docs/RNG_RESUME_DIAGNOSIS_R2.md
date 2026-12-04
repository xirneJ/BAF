# 两卡 checkpoint RNG 恢复问题定位（R2）

状态：只定位，不修改训练配置，不修改源码。

## 1. 现象

两卡续训命令：

```text
resume from 0012/snapshot-00000001.pt
world_size=2
```

报错：

```text
src.experiment.rng_protocol.RNGProtocolError:
Checkpoint RNG rank 0 does not match 1.
```

同一 checkpoint 改为单卡续训可以成功：

```text
0014 实验：1 × 4090，成功恢复并训练到 step 5001
```

## 2. checkpoint 证据

source checkpoint：

```text
snapshot-00000001.pt
sha256 06173b9e3c59a1098d7ae8a73a0e74966020f08cf719c92867494090707980e4
world_size 1
rank state 只有 1 份
attempts 1
successful_updates 1
seed 1
```

0014 checkpoint：

```text
snapshot-00005001.pt
world_size 1
successful_updates 5001
```

## 3. 源码定位

`src/train.py`：

```python
protocol_device = device
...
rng_protocol = IndependentRNGProtocol(
    seed=seed,
    rank=dist.get_rank(),
    attempt=int(stats.attempts),
    microbatch=0,
    device=protocol_device,
)
if stats.rng_protocol_state is not None:
    rng_protocol.load_state_dict(stats.rng_protocol_state)
```

`src/experiment/rng_protocol.py`：

```python
def load_state_dict(self, state):
    ...
    if int(state["rank"]) != self.rank:
        raise RNGProtocolError(
            f"Checkpoint RNG rank {state['rank']!r} does not match {self.rank!r}."
        )
```

`state_dict()` 保存：

```text
protocol_version
seed
rank           # 单个 rank
attempt
microbatch
stream_states  # 单 rank 的 5 个 stream generator state
```

## 4. 根因

当前实现把 RNG protocol 当成**单 rank 状态**保存：

```text
checkpoint.rng_protocol_state = state(rank=0)
```

恢复时每个 rank 都用自己的 `dist.get_rank()` 去匹配：

```text
rank0 加载 rank0 state -> 匹配
rank1 加载 rank0 state -> rank mismatch
```

所以不是 NCCL 本身损坏，也不是 checkpoint 文件损坏，而是：

```text
checkpoint 没有保存 world_size / 每 rank RNG 状态
load_state_dict 要求 rank 精确相等
```

## 5. 补充事实

### 5.1 CUDA-era checkpoint 也无法恢复

实测从 0005 的 2 卡 CUDA-era checkpoint 恢复：

```text
2 卡恢复：RNG rank 0 vs 1 失败
1 卡恢复：CPUGeneratorImplState size 5056 vs input 16 失败
```

checkpoint 内部：

```text
0005 rng_protocol_state.stream_states.data
  type torch.Tensor
  device cpu
  shape [16]

0014 rng_protocol_state.stream_states.data
  type torch.Tensor
  device cpu
  shape [5056]
```

根因：

```text
CUDA generator 状态保存后是 16 长度的 CPU tensor
train.py 根据 tensor.device=cpu 创建 CPU generator
CPU generator 期望 5056
所以恢复失败
```

因此当前 resume 只对 CPU-era RNG checkpoint 可用。  
这与 world_size 无关，单卡也无法恢复 CUDA-era checkpoint。

### 5.2 RNG 逻辑坐标包含 rank

```text
(seed, stream, attempt, rank, microbatch, sub_index)
```

因此真正的随机序列是 rank-dependent 的。
当前 checkpoint 只保存了一个 rank 的 generator state，无法唯一恢复另一个 rank 的序列。

## 6. 修复方案（尚未实施）

### 方案 A：P1/P3 固定 world_size（最低风险）

在 resume 前显式检查：

```text
checkpoint.world_size == current world_size
```

不等则立即报错，要求使用相同 GPU 数恢复。
优点：不改变 P1 协议，不引入未定义 rank 映射。
缺点：不能从 1 卡 checkpoint 扩展到多卡。

### 方案 B：保存每 rank RNG 状态（完整方案）

checkpoint 增加：

```text
rng_protocol.world_size
rng_protocol.per_rank_states[rank]
```

恢复规则：

```text
same world_size -> 按 rank 加载
larger/smaller world_size -> 必须显式选择映射策略，默认拒绝
```

优点：支持同 world size 的严格恢复和后续多卡。
缺点：改变 checkpoint schema，需要新版本和迁移测试。

### 方案 C：只保存逻辑坐标并从 seed 重建

如果 checkpoint 总在成功 update 边界保存，且 microbatch 已回到 0，则理论上可只保存：

```text
seed, attempt, microbatch, world_size
```

每个 rank 用逻辑坐标重新构造 generator。
该方案必须证明：

```text
保存点没有未完成的 microbatch 采样
checkpoint 后第一次采样从相同逻辑坐标开始
```

在未验证前不能采用。

## 7. 建议

P1/P3 当前建议采用方案 A：

```text
P1/P2/P3 冻结同一个 world_size
I1/I2 分支从相同 world_size 的 U checkpoint 恢复
若需要跨 world size，单独做 P0 工程验证并升级 checkpoint schema
```

不自动把 rank0 RNG 广播给所有 rank，因为这会改变其他 rank 的采样序列，破坏配对。

## 8. 本轮未做

```text
未修改训练配置
未修改 RNG 源码
未修改 checkpoint schema
未启动正式 P1
```
