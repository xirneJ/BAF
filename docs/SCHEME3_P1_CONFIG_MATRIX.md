# 方案三 P1 配置矩阵（候选）

状态：设计候选矩阵，不是正式冻结配置表。不得据此启动训练。

## 1. 八配置

共同初始化：

```text
alphaflow-B-2-finetune-init.pt
（用户正式确认为共同初始化）
```

固定：

```text
rho = 0.1
P1 训练 seed = 0（计划记录）
```

| # | config_id | I | T | A | init_seed | 状态 |
|---:|---|---|---|---|---:|---|
| 1 | I1-T1g-V1a | I1 | T1-g-b | V1-a | 1001 | 设计候选 |
| 2 | I1-T1g-V1b | I1 | T1-g-b | V1-b | 1002 | 设计候选 |
| 3 | I1-T2J2A-V1a | I1 | T2-J2-A | V1-a | 1001 | 设计候选 |
| 4 | I1-T2J2A-V1b | I1 | T2-J2-A | V1-b | 1002 | 设计候选 |
| 5 | I4-T1g-V1a | I4 | T1-g-b | V1-a | 1003 | 设计候选 |
| 6 | I4-T1g-V1b | I4 | T1-g-b | V1-b | 1004 | 设计候选 |
| 7 | I4-T2J2A-V1a | I4 | T2-J2-A | V1-a | 1003 | 设计候选 |
| 8 | I4-T2J2A-V1b | I4 | T2-J2-A | V1-b | 1004 | 设计候选 |

seed 规则来自：

```text
方案三计划 §2.4.3:
  I1/V1-a 1001
  I1/V1-b 1002
  I4/V1-a 1003
  I4/V1-b 1004
```

T1/T2 在相同 I/A 下共享 init_seed：

```text
[建议] 共享
[待源码/配置实现确认]
```

## 2. 初始化语义

```text
生成模型 net：官方 EMA 权重
生成模型 ema：官方 EMA 权重
补偿网络：由 init_seed 控制初始化
init_seed 不控制生成模型、不控制数据采样 RNG
```

`init_seed` 与 `seed=0` 必须分离记录。

## 3. 配置参数核查表

| 项目 | 当前文档/配置值 | 源码位置 | 状态 |
|---|---|---|---|
| optimizer | Adam, betas [0.9,0.95], wd=0, lr=1e-4 | `infra/experiments/experiments-alphaflow.yaml` model.optim | 源码已确认（AlphaFlow 基础配置） |
| GradScaler | use_autocast_grad_scaler=false | `configs/model/base.yaml` | 源码已确认 |
| loss_scaling | 1.0 | `configs/model/base.yaml` | 源码已确认 |
| grad_nan_to_num | true | `configs/training/base.yaml` | 源码已确认 |
| grad clip | 16 | `configs/model/dit.yaml` | 源码已确认 |
| EMA | T2 β=0.999 | 方案三 T2 定义 | 文档已确认；方案三实现未确认 |
| ρ | 0.1 | 方案三计划 | 文档已确认；方案三实现未确认 |
| δ | BGC {0.05,0.1,0.2,0.5} | BGC 计划/矩阵 | 不属于方案三 P1 |
| P1 seed | 0 | 方案三计划 | 文档记录；源码实现待确认 |
| init_seed | 1001-1004 | 方案三计划 §2.4.3 | 文档记录；源码实现待确认 |
| sigma_noise | 1.0（正式评价协议） | 用户正式确认；官方 NFE=1 协议 | 已冻结 |
| time_shifting | 1.0 | `configs/sampling/recflow.yaml` | 源码已确认 |
| cfg.scale | 1.0 | `configs/sampling/recflow.yaml` | 源码已确认 |
| batch_size | 256（最终目标；需由 batch_gpu×world_size×accum 实现） | `infra/experiments/experiments-alphaflow.yaml` | 用户正式确认目标；具体实现待实测 |
| batch_gpu | 32（AlphaFlow 默认） | 同上 | 未验证 |
| num_accum_rounds | 未冻结 | 数据配置 | 待验证 |
| world_size | 未冻结 | 启动参数 | 待验证 |
| N_main | 5000 成功更新 | 用户正式确认 | 已确认 |
| N_total | 40000 成功更新 | 用户正式确认 | 已确认 |

补充源码事实：

```text
configs/model/dit.yaml:
  grad_clip: {norm: 16}
  ema_halflife_steps: 6931   # 约 beta=0.9999，不是 0.999
  ema_rampup_ratio: 0.05

configs/model/base.yaml:
  use_ema: true
  use_autocast_grad_scaler: false
  loss_scaling: 1.0

configs/training/base.yaml:
  grad_nan_to_num: true

configs/sampling/recflow.yaml:
  num_steps: 80
  eps: 0.0
  sigma_noise: 2.0
  time_shifting: 1.0
  cfg.scale: 1.0
```

因此：

```text
方案三 T2 β=0.999 不能直接从当前 AlphaFlow EMA 配置推断
当前 AlphaFlow 配置是 ema_halflife_steps=6931（约 β=0.9999）
方案三 T2 实现和参数必须另行确认
```

## 4. 源码实现状态

`[源码已确认]`

已新增纯注册模块：

```text
src/experiment/scheme3_p1.py
  SCHEME3_P1_VERSION
  INIT_SEEDS
  Scheme3P1Config
  8 配置注册表
  T1/T2 共享 init_seed 的显式校验
```

该注册表只做：

```text
配置 ID / I / T / A
init_seed
training_seed=0
rho=0.1
N_main=5000
N_total=40000
global_batch=256
status=frozen（设计冻结；算法未实现）
pending parameters
```

已新增 CPU 组件：

```text
src/experiment/scheme3/inputs.py        I1 / I4-G
src/experiment/scheme3/countsketch.py   cs-sha256-v1
src/experiment/scheme3/compensation.py  V1-a / V1-b / rho=0.1
src/experiment/scheme3/t1.py            functional Adam + H-rel
src/experiment/scheme3/t2.py            T2 EMA beta=0.999 + J2-A loss
src/experiment/scheme3/metadata.py      checkpoint metadata/hash
src/experiment/scheme3/entry.py         八配置 run-plan
```

仍未实现：

```text
AlphaFlow 真实训练循环接线
真实 checkpoint 保存/恢复接入
GPU smoke
正式 P1 训练
```

仓库当前还保留：

```text
BGC 53 配置矩阵
  src/experiment/config_matrix.py
  C0 / U / I0 / I1 / I2 是 BGC 训练路径
```

方案三组件与 BGC I1/I2 路径分离。

### checkpoint metadata 源码事实

`src/training/network_utils.py` 的 `save_snapshot` 记录：

```text
checkpoint_id
source_checkpoint_id
source_checkpoint_sha256
seed
experiment_config_id
config_hash
code_version
world_size
...
```

不记录：

```text
方案三 init_seed
方案三 config_id
补偿网络初始参数 state hash
CountSketch mapping hash
```

因此当前 checkpoint 格式不能证明：

```text
八配置使用了同一个生成模型初始化
八个 init_seed 被正确记录和恢复
方案三补偿网络初始 state hash 被记录
```

这属于正式 P1 前的工程缺口，不是本文档自行补写的定义。

## 5. 训练拓扑

用户正式确认：

```text
方案三 P1：8 个配置从共同初始化独立开始
每个配置 N_main = 5000 成功生成模型 optimizer updates
八配置总预算 N_total = 8 × 5000 = 40000
方案三 P1 不使用 BGC 的 N_pilot/N_pre/N_post 预算结构
没有方案三 P1 的 Unprotected 预训练或分支 checkpoint
```

计数口径：

```text
只计成功生成模型 optimizer updates
不计 skip / partial / unknown / φ 更新 / 反事实 Adam / microbatch
```

## 6. Batch/GPU

用户正式确认：

```text
B_global = 256
B_global = batch_gpu × world_size × num_accum_rounds
```

仍未冻结：

```text
batch_gpu
num_accum_rounds
world_size
GPU 数量
单卡/双卡
```

任何具体组合必须实测，不能仅凭显存估算。

## 7. Dev 评价

```text
Dev 5000
新服务器 Dev reference
FID guard
NFE1 主指标；NFE2/4 辅助
eval seed=0
frame seed=1
```

评价协议已冻结：

```text
sampling=recflow
num_steps=1
eps=0.0
sigma_noise=1.0
time_shifting=1.0
cfg.scale=1.0
NFE=1
```

来源：官方 AlphaFlow NFE=1 评价协议。  
recflow 默认 sigma_noise=2.0 不覆盖官方显式值 1.0。

不得使用 Final 进行 P1 选择。

## 8. 明确禁止

```text
不得因为本矩阵中出现数字就视为正式冻结
不得把 δ 加入方案三 P1
不得用 BGC I1/I2 替代方案三 I1/I4
不得启动正式训练
```
