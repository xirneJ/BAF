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
[推荐] finetune-init
[已通过 Linux/GPU 工程验证] whole_state=false + allow_missing_extra_state_on_start=true 加载 net/ema
[待用户确认] 是否正式冻结为共同初始化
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

方案三 P1 计划记录：

```text
5k 成功生成模型 optimizer updates
```

状态：

```text
[推荐] N_main = 5000
[非正式冻结]
```

预算计数：

```text
只计成功的生成模型 optimizer updates
不计 skip / partial / unknown / φ 更新 / 反事实 Adam / microbatch
```

P1 训练拓扑：

```text
8 个配置从共同初始化独立开始
方案三计划没有 BGC Unprotected 分支拓扑
因此不直接套用 BGC 的 N_pilot/N_pre/N_post
```

`N_pilot/N_pre/N_post` 是否适用于方案三 P1：

```text
[待用户确认]
当前计划只记录 5k 主预算，没有定义方案三 P1 的分支预算。
```

## 6. Batch 与 GPU

推荐目标：

```text
B_global = 256
B_global = B_gpu × N_GPU × N_accum
```

状态：

```text
[推荐目标] 256
[未冻结] batch_size
[未冻结] batch_gpu
[未冻结] num_accum_rounds
[未冻结] world_size
[待实测] 24GB 4090 上的 batch_gpu 组合
```

不得凭显存估算冻结。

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

评价生成配置存在待确认冲突：

```text
方案三设计记录：sigma_noise=0
此前官方基线命令：sampling.sigma_noise=1
源码 recflow 默认：sigma_noise=2.0
```

```text
[待用户确认] 正式 Dev 评价使用哪个 sigma_noise
[已确认] time_shifting=1.0
[已确认] cfg.scale=1.0（当前配置不改变输出）
```

## 9. 状态标记

```text
[已确认] 方案三 P1 八配置维度
[已确认] rho=0.1 仅属于方案三
[已确认] δ 不进入方案三 P1
[推荐] N_main=5000
[推荐] global batch=256
[已通过工程验证] finetune-init raw init
[待用户确认] P1 初始化冻结
[待用户确认] N_main/N_pilot/N_pre
[待用户确认] batch/GPU 组合
[待用户确认] sigma_noise
[待源码实现确认] 八配置与 seed 映射
```
