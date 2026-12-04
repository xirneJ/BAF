# 方案三 P1 实验设计（文档候选）

状态：**方案三 P1 设计文档候选；不是正式冻结文档；不授权训练。**

本文件只整理方案三 P1 的已明确决策、推荐值、待验证值和待用户确认值。
不修改已冻结的数学定义、实验矩阵或数据角色。

## 1. 与 BGC P1 的边界

本项目存在两套独立实验体系：

```text
BGC 原实验矩阵
  文档：docs/P1_FREEZE_CANDIDATE_R2.md
  包含 C0、Unprotected、I0/I1/I2、δ、LB/PG/Gate

方案三 P1
  文档：本文件
  I ∈ {I1, I4}
  T ∈ {T1-g-b, T2-J2-A}
  A ∈ {V1-a, V1-b}
  共 8 配置
```

关键术语：

```text
方案三 I1/I4：补偿网络输入定义
BGC I1/I2：Adam reset/restore 训练路径
```

两者不是同一概念，不能混用。

## 1.1 新版 AlphaFlow + BGC 六层架构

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

### 当前状态

```text
第 1～4、6 层保持原版 AlphaFlow
第 5 层是唯一核心创新层
BGC 补偿路径已实现
真实 AlphaFlow 训练循环接线尚未完成
```

数据与采样层已恢复为原版 DataLoader。  
评估与生成层已恢复为原版 evaluate/metrics。  
代价是 `data_policy=restore` 的严格数据位置恢复不再保证，FID guard 不在 active 路径。

新增代码只位于：

```text
src/experiment/scheme3/
src/training/scheme3_trainer.py
src/training/scheme3_loop.py
scripts/scheme3/
```

真实 AlphaFlow 训练回路接线仍未完成。

```text
方案三固定 ρ = 0.1
δ = {0.05,0.1,0.2,0.5} 属于 BGC 矩阵
δ 不加入方案三 P1
ρ 不替代 δ
```

## 2. P1 配置

```text
I ∈ {I1, I4}
T ∈ {T1-g-b, T2-J2-A}
A ∈ {V1-a, V1-b}
2 × 2 × 2 = 8 配置
```

八个配置从一个共同初始化模型开始。

## 3. 初始化 checkpoint

推荐候选：

```text
alphaflow-B-2-finetune-init.pt
sha256 9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89
```

已确认事实：

```text
net == 官方 alphaflow-B-2.pt 的 ema
ema   == 官方 alphaflow-B-2.pt 的 ema
官方文件只有 ema/cfg
finetune-init 额外提供 net
两文件 cfg 逐字段 diff = 0
```

初始化原则：

```text
所有 8 个配置的 net 从相同官方 EMA 权重开始
所有 8 个配置的 ema 从相同官方 EMA 权重开始
禁止使用 0012 smoke checkpoint
禁止不同配置使用不同历史 checkpoint
```

状态：

```text
[用户正式确认] finetune-init 作为共同初始化
[已通过 Linux/GPU 工程验证] whole_state=false + allow_missing_extra_state_on_start=true 加载 net/ema
[已通过 Linux/GPU 工程验证] optimizer 按 fresh initialization 处理
[待实现] 八配置从该 checkpoint 独立初始化的运行时验证
[待实现] checkpoint 记录初始化文件 path/hash/cfg hash
```

### 3.1 共同初始化核对状态

| 核对项 | 结论 | 证据/状态 |
|---|---|---|
| 八配置使用同一初始化文件 | 注册表均指向 finetune-init | 源码已注册；运行时未验证 |
| 不继承 BGC optimizer/history | `whole_state=false` 不加载 optimizer/stats | 源码 + 单次 raw init 已验证 |
| 八配置模型参数一致 | 尚无八配置实例化对比 | 待实现/测试 |
| path/hash/cfg hash 写入记录 | 当前 checkpoint meta 只有 config_hash/experiment_id | 缺口 |
| 无原始官方文件时记录来源 | 需要显式 provenance 字段 | 缺口 |

`whole_state=false` 的实际行为：

```text
只加载 net/ema
不加载 optimizer
不加载 attempts/successful_updates/EMA counts
不加载 data/RNG
```

原始官方文件区别：

```text
当前新服务器只有 finetune-init
本基线是 weight-equivalent
不能声明原始 alphaflow-B-2.pt 已在新服务器直接实测
```

## 4. 固定系数与 seed

```text
rho = 0.1
P1 训练 seed = 0（方案三计划记录）
补偿网络 init_seed：见配置矩阵
```

区分：

```text
init_seed 只用于补偿网络初始化
init_seed 不用于生成模型初始化
init_seed 不用于数据采样 RNG
```

当前 seed 表来源：

```text
方案三计划 §2.4.3:
  I1/V1-a 1001
  I1/V1-b 1002
  I4/V1-a 1003
  I4/V1-b 1004
```

T 维度是否共享同一 I/A 的 init_seed：

```text
[建议] T1/T2 在相同 I/A 下共享
[待源码/配置实现确认]
```

## 5. 训练预算

用户正式确认：

```text
每个配置 N_main = 5000 成功生成模型 optimizer updates
八配置总预算 N_total = 8 × 5000 = 40000
```

计数单位：

```text
成功的生成模型 optimizer updates
```

不计入：

```text
skip / partial / unknown
φ 更新
反事实 Adam 更新
microbatch
```

P1 训练拓扑：

```text
8 个配置从共同初始化独立开始
每个配置训练到 N_main=5000
方案三 P1 不使用 BGC 的 N_pilot/N_pre/N_post 预算结构
不存在方案三 P1 的 Unprotected 预训练或分支 checkpoint
```

状态：

```text
[用户正式确认] N_main=5000
[用户正式确认] N_total=40000
[用户正式确认] 不使用 BGC N_pilot/N_pre/N_post
```

## 6. Batch 与 GPU

用户正式确认：

```text
B_global = 256
B_global = batch_gpu × world_size × num_accum_rounds
```

状态：

```text
[用户正式确认] B_global=256
[未冻结] batch_gpu
[未冻结] world_size
[未冻结] num_accum_rounds
[待实测] 24GB RTX 4090 上的具体组合
```

不得把示例组合写成已冻结值。

## 7. 训练配置核查项

```text
优化器：torch.optim.Adam，betas [0.9,0.95]，wd=0，lr=1e-4
GradScaler：use_autocast_grad_scaler=false
loss_scaling：1.0
grad_nan_to_num：true
global clip：16
EMA：T2 β=0.999；成功生成更新后更新；skip/partial/unknown 不更新
```

这些值的源码证据见 `docs/SCHEME3_P1_CONFIG_MATRIX.md` 的核查表。

## 8. Dev 评价

已明确：

```text
Dev 5000
新服务器 Dev reference
统一 FID guard
统一评价频率
统一 checkpoint 选择规则
不得使用 Final 进行 P1 选择或调参
Final canonical 不阻塞 P1
```

评价生成配置按 R3 冻结：

```text
sampling=recflow
num_steps=1
eps=0.0
sigma_noise=1.0
time_shifting=1.0
CFG scale=1.0
```

sigma_noise=1.0 来源：

```text
官方 AlphaFlow README
官方评价命令
infra/experiments/experiments-alphaflow.yaml
  sampling.sigma_noise: 1.0
```

recflow YAML 默认：

```text
configs/sampling/recflow.yaml
  sigma_noise: 2.0
```

该默认值不能覆盖官方显式命令中的 1.0。

状态：

```text
[用户正式确认] sigma_noise=1.0
[已确认] time_shifting=1.0
[已确认] cfg.scale=1.0
[已确认] eps=0.0
```

## 9. 状态标记

```text
[用户正式确认] 方案三 P1 八配置维度
[用户正式确认] N_main=5000
[用户正式确认] N_total=40000
[用户正式确认] global batch=256
[用户正式确认] 不使用 BGC N_pilot/N_pre/N_post
[已确认] rho=0.1 仅属于方案三
[已确认] δ 不进入方案三 P1
[已通过工程验证] finetune-init raw init
[用户正式确认] finetune-init 作为共同初始化
[已冻结] sigma_noise=1.0
[待实测] batch_gpu/world_size/num_accum_rounds
[待源码实现确认] 八配置与 seed 映射
```

`N_main`、`N_total`、`B_global`、sigma_noise=1.0 和不采用 BGC 预算结构已由用户正式确认，不再列为待确认。
