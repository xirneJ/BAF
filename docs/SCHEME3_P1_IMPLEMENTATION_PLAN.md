# 方案三 P1 实现依赖与验收计划

状态：**核心 CPU 组件已实现；训练入口集成与 GPU 验证未完成。**
本轮不启动训练，不宣称完整训练入口已实现。

## 新版 AlphaFlow + BGC 六层架构

### 第 1 层：数据与采样

```text
SD-VAE latent 数据、原版 DataLoader、原版数据分布
```

### 第 2 层：特征提取骨干网络

```text
原版 Latent SiT / DiT
```

### 第 3 层：输出头与重参数化

```text
原版 latent velocity 预测、AlphaFlow preconditioning
```

### 第 4 层：Flow 路径与速度目标构造

```text
原版 Flow 插值、TFM/TC 目标构造、JVP/有限差分
```

### 核心创新板块

### 第 5 层：目标函数与优化器层

```text
原版 AlphaFlow 目标梯度 g_0

BGC 补偿网络
  Δg_phi = F_phi(X)

补偿后的生成模型梯度
  g_main = g_0 + Δg_phi

原版 Adam + 梯度处理
```

### 第 6 层：评估与生成

```text
原版 recflow + SD-VAE decode + FID 等评价
```

## 修改边界

```text
第 1～4、6 层保持原版 AlphaFlow 代码。
第 5 层是唯一核心创新板块。
BGC 补偿路径已实现。
scheme3 CPU 组件已实现。
真实 AlphaFlow 训练循环接线尚未完成。
```

数据与采样层已恢复：

```text
src/data/__init__.py
  原版 DataLoader
  inf_loop_dataloader
  不再使用 deterministic sampler / StatefulInfiniteDataloader
```

评估与生成层已恢复：

```text
scripts/evaluate.py
configs/evaluate.yaml
src/metrics/metric_main.py
src/metrics/metrics.py
恢复为原版
```

代价：

```text
data_policy=restore 的严格数据位置恢复不再保证
FID guard / precomputed reference 不在 active evaluation 路径
```

当前新增代码只位于：

```text
src/experiment/scheme3/
src/training/scheme3_trainer.py
src/training/scheme3_loop.py
scripts/scheme3/
```

未修改：

```text
src/data/
src/training/dit.py
src/training/networks.py
src/training/diffusers_ae.py
src/training/loss.py
src/inference.py
scripts/generate.py
scripts/evaluate.py
```

真实 AlphaFlow 训练回路接线仍未完成。

## 0. 当前实现状态（本轮更新）

已实现并通过 CPU 测试：

```text
src/experiment/scheme3/inputs.py
  I1
  I4-G

src/experiment/scheme3/countsketch.py
  per-layer K=min(8,d_l)
  cs-sha256-v1
  encode/decode
  mapping hash

src/experiment/scheme3/compensation.py
  V1-a
  V1-b
  rho=0.1 fixed norm
  isolated init seed

src/experiment/scheme3/t1.py
  functional Adam direction
  T1-g-b H-rel loss

src/experiment/scheme3/t2.py
  T2 EMA beta=0.999
  J2-A loss

src/experiment/scheme3/metadata.py
  config_id/init_seed/init checkpoint hash/state hash/CountSketch hash

src/experiment/scheme3/entry.py
  八配置 run-plan 构建
src/training/scheme3_trainer.py
  梯度合成 / fixed-norm / optimizer step
src/training/scheme3_loop.py
  通用 step loop / budget / skip / T2 EMA
scripts/scheme3/run_p1.py
  八配置 plan dry-run 入口

tests/test_scheme3_components.py
tests/test_scheme3_trainer.py
tests/test_scheme3_loop.py
```

仍未实现：

```text
AlphaFlow 训练循环接线
实际八配置训练启动
真实 checkpoint 保存/恢复接入
GPU smoke
```

## 1. 已实现部分

```text
src/experiment/scheme3_p1.py
src/experiment/scheme3/inputs.py
src/experiment/scheme3/countsketch.py
src/experiment/scheme3/compensation.py
src/experiment/scheme3/t1.py
src/experiment/scheme3/t2.py
src/experiment/scheme3/metadata.py
src/experiment/scheme3/entry.py

tests/test_scheme3_p1.py
tests/test_scheme3_components.py
```

已实现：

```text
八配置注册表
I1 / I4-G 输入
V1-a / V1-b
per-layer CountSketch K=min(8,d_l)
rho=0.1 fixed norm
T1 functional Adam + H-rel
T2 EMA beta=0.999 + J2-A loss
checkpoint metadata/hash
八配置 run-plan
```

仍未实现：

```text
AlphaFlow 真实训练循环接线
真实 checkpoint 保存/恢复接入
GPU smoke
正式训练
```

## 2. 依赖关系

```text
共同初始化 checkpoint (finetune-init)
        |
        v
生成模型 + EMA（官方 EMA 权重）
        |
        +--> I4 补偿输入特征
        |        |
        |        +--> V1-a / V1-b 补偿网络
        |                 |
        |                 +--> rho=0.1 固定范数补偿
        |                          |
        +--------------------------+--> T1-g-b / T2-J2-A 目标
                                            |
                                            v
                                    optimizer update
                                            |
                                            v
                             checkpoint / budget / RNG
```

任何一步不能把 BGC 实现直接复用为方案三实现。

## 3. 文件规划

### 已有

```text
src/experiment/scheme3_p1.py
tests/test_scheme3_p1.py
```

### 新增候选

```text
src/experiment/scheme3_inputs.py
  I1/I4 输入特征定义

src/experiment/scheme3_compensation.py
  V1-a 共享 MLP
  V1-b per-layer CountSketch K=min(8,d_l)
  rho=0.1 固定范数补偿

src/training/scheme3_objectives.py
  T1-g-b
  T2-J2-A

src/training/scheme3_trainer.py
  方案三 optimizer update 入口
  skip/partial/unknown 语义
  EMA beta=0.999
  budget 计数

scripts/scheme3/run_p1.py
  八配置启动入口

tests/test_scheme3_inputs.py
tests/test_scheme3_compensation.py
tests/test_scheme3_objectives.py
tests/test_scheme3_checkpoint.py
```

命名只是规划，不代表已实现。

## 4. 关键约束

### I1/I4

```text
方案三 I1：每参数元素 2 维
方案三 I4-G：每参数元素 5 维
不能复用 BGC 的 I1/I2 路径
```

### V1-b

```text
per-layer CountSketch
K = min(8, d_l)
所有层/所有 bucket 共享 V1-a 同款 MLP
禁止使用未冻结的 Global K / Per-group 变体
```

### T2 EMA

```text
T2 EMA beta=0.999
不能沿用 AlphaFlow 当前 ema_halflife_steps=6931（约 beta=0.9999）
```

### rho

```text
rho=0.1
Δg_phi = rho * ||g_0|| * n_phi
不得改变已冻结定义
```

## 5. CPU 测试规划

### 输入

```text
I1 输出维度 = 2|theta|
I4-G 输出维度 = 5|theta|
非有限梯度/未定义输入显式失败
```

### 补偿网络

```text
V1-a 输出形状 = 参数空间形状
V1-b 每层 K=min(8,d_l)
V1-b bucket/sign 映射确定性
V1-b 相同参数/相同 seed 输出一致
```

### rho

```text
Δg_phi 范数 = rho * ||g_0||
rho=0.1 精确断言
```

### T2 EMA

```text
beta=0.999
成功更新才更新 EMA
skip/partial/unknown 不更新
```

### checkpoint

```text
config_id
init_seed
补偿网络初始 state hash
V1-b CountSketch mapping hash
恢复时逐项核对
```

### budget

```text
成功更新计数
skip/partial/unknown 不计
八配置 N_main=5000
N_total=40000
```

## 6. CPU 验收标准

```text
1. 所有新增单元测试通过
2. 八配置注册表测试通过
3. I1/I4 维度测试通过
4. V1-b CountSketch 确定性测试通过
5. rho 范数测试通过
6. T2 EMA beta=0.999 测试通过
7. checkpoint metadata 往返测试通过
8. 不修改 BGC 冻结数学定义
```

## 7. GPU 验收（后续，不在本轮）

```text
1. 八配置初始化模型参数逐 tensor 一致
2. batch/GPU 组合实测
3. 单卡/双卡 strict resume
4. skip/partial/unknown 恢复
5. Dev FID 协议一致性
```

## 8. 当前阻塞

```text
1. 方案三算法实现未授权
2. sigma_noise 未冻结
3. batch_gpu/world_size/num_accum_rounds 未实测
4. T1/T2 共享 init_seed 仅注册表规则
5. checkpoint metadata 扩展未实现
```

## 9. Global batch=256 工程验证计划

### 9.1 必须验证的等式

```text
declared batch_size == batch_gpu × world_size × num_accum_rounds
```

源码入口：

```text
src/data/utils.py:212  infer_batch_info
src/data/__init__.py:87  build Data
```

### 9.2 显存与 OOM 测试

候选组合不要预先冻结，逐个实测：

```text
world_size=1:
  batch_gpu=1,2,4,8,16,32
  num_accum_rounds=256/batch_gpu

world_size=2:
  batch_gpu=1,2,4,8,16,32
  num_accum_rounds=256/(2*batch_gpu)
```

每个组合记录：

```text
peak allocated
peak reserved
是否 OOM
实际 batch_size
实际 global batch
```

### 9.3 梯度累积正确性

```text
同一 batch 数据、同一 seed
accum=1 vs accum=2/4
比较有效 gradient / optimizer update
```

要求：

```text
optimizer step 次数由 successful updates 决定
microbatch 不增加成功更新计数
gradient scaling 与 DDP 平均口径一致
```

### 9.4 DDP 梯度语义

```text
world_size=1 的 global batch 与 world_size=2 的同一 global batch
比较 gradient 均值/范数
检查 DDP 是否按 world_size 平均
```

### 9.5 checkpoint/resume 计数

```text
保存点：成功 update 边界
恢复后：
  successful_updates 连续
  next_attempt_id 连续
  budget_state 连续
  data position 连续
  RNG 连续
```

### 9.6 服务器命令模板

```bash
# 只做 smoke，不做正式 P1
cd /home/sliu/qiangchen/BAF
source /home/sliu/meanflow/bin/activate
export PYTHONPATH="$PWD"

# 示例：先记录配置解析后的 batch 信息
python - <<'PY'
from src.data.utils import infer_batch_info
print(infer_batch_info(batch_size=256, batch_gpu=None, num_accum_rounds=None))
PY
```

正式训练命令必须等方案三训练入口实现后再给出，不能拿 BGC 配置冒充方案三 P1。

## 10. Seed 与 checkpoint metadata 缺口

### 当前注册表

```text
I1/V1-a 1001
I1/V1-b 1002
I4/V1-a 1003
I4/V1-b 1004
T1/T2 在相同 I/A 下共享 init_seed
training_seed=0
```

当前只是注册表设计规则，不代表补偿网络初始化已实现。

### 源码现状

```text
src/train.py:58
  init_random_seed(cfg) -> cfg.training.seed

src/utils/distributed.py:46-47
  np.random.seed(...)
  torch.manual_seed(...)

src/training/network_utils.py:455-460
  checkpoint_meta:
    checkpoint_id
    source_checkpoint_id
    source_checkpoint_sha256
    seed
    experiment_config_id
    config_hash
```

未记录：

```text
scheme3 config_id
init_seed
补偿网络初始 state hash
V1-b CountSketch mapping hash
初始化 checkpoint path
初始化 checkpoint sha256
初始化 checkpoint cfg hash
```

### 实现位置规划

```text
src/experiment/scheme3_p1.py
  注册表与 config_id

src/experiment/scheme3_compensation.py
  compensation network init
  初始 state hash

src/training/network_utils.py
  checkpoint_meta 扩展

src/training/scheme3_trainer.py
  恢复时校验 metadata
```

### 必须新增的测试

```text
1. init_seed 只影响补偿网络
2. init_seed 不影响生成模型初始化
3. init_seed 不影响 data/noise/time/augmentation RNG
4. checkpoint 记录 config_id/init_seed
5. checkpoint 记录补偿网络初始 state hash
6. V1-b CountSketch mapping hash 往返一致
7. 恢复时 metadata 不匹配显式失败
```
