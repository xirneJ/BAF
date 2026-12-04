# BGC P1 冻结候选材料（R2）

状态：**候选材料，尚未正式冻结**。本文件不授予训练或评估执行权限。

依据：`方案三_v2.0-R2_实验设计与执行计划.md`（v2.7）以及项目负责人已确认的 P1 范围。
本文件只整理定义和待确认项，不重新设计 P1，不修改已有冻结研究定义。

## 1. P1 范围

P1 共 5 个唯一配置：

| 配置 ID | 策略 | δ | 说明 |
|---|---|---:|---|
| C0 | No-BGC | — | 原始生成模型训练方式，不启用 BGC 补偿 |
| U-0.05 | Unprotected | 0.05 | 无额外效果保护 |
| U-0.10 | Unprotected | 0.10 | 无额外效果保护 |
| U-0.20 | Unprotected | 0.20 | 无额外效果保护 |
| U-0.50 | Unprotected | 0.50 | 无额外效果保护 |

计数关系：

```text
P1 = 1 (C0) + 4 (U) = 5
53 = C0(1) + U(4) + I0(16) + I1(16) + I2(16)
```

### Unprotected 定义

```text
a = ||g_D||^2
b = ||g_I||^2
c = <g_D, g_I>

无冲突：g = g_D + g_I
冲突：
  lambda_D0 = -c / b
  lambda_I0 = -c / a
  lambda_D_raw = (1 + delta) * lambda_D0
  lambda_I_raw = (1 + delta) * lambda_I0
  g_U = (1 + lambda_I_raw) g_D + (1 + lambda_D_raw) g_I
```

约束：

```text
delta_D = delta_I = delta
保留非有限值、零梯度、除零和必要数值安全检查
Unprotected 不施加额外效果保护约束
不得把 midpoint 或 lower_bound 改名为 Unprotected
```

## 2. 已确认定义

| 项目 | 已确认内容 | 状态 |
|---|---|---|
| P1 配置数 | C0 + 4 个 Unprotected | 已确认 |
| Unprotected 公式 | 上节公式 | 已确认 |
| seed | 0 | 已确认 |
| 训练预算计数 | 成功的生成模型 optimizer updates | 已确认 |
| P1 四个 U 的用途 | Unprotected 完整基线；同时作为 P3 的 I1/I2 checkpoint 来源 | 已确认 |
| Dev 评估集 | Dev 5k | 已确认 |
| 每配置每 NFE 生成数 | 5k | 已确认 |
| 主指标 | Dev FID @ NFE1 | 已确认 |
| 辅助指标 | NFE2/NFE4 | 已确认 |
| 评估 RNG | 噪声/类别 seed=0，帧选择 seed=1，独立于训练 RNG | 已确认 |
| 自动晋级阈值 | 不设 | 已确认 |
| 候选选择 | 输出全部有效配置排序，用户人工审查 shortlist | 已确认 |
| 单 seed 解释 | 不将单 seed 微小差异解释为显著 | 已确认 |
| Final 使用 | 不得参与候选选择；最终一次性评估 | 已确认 |

## 3. 待确认项（不得自行决定）

| 项目 | 当前材料 | 待确认原因 |
|---|---|---|
| 四个 δ 数值 | 计划中候选为 `{0.05, 0.1, 0.2, 0.5}` | 计划明确写“候选值，尚未正式冻结”；需用户最终确认 |
| `N_main` | 计划决策记录写 5k 成功更新 | 计划另一处明确写 `N_pilot/N_pre/N_post/N_main` 数值未定；需确认 `N_main=5000` 是否为 P1 冻结值 |
| `N_pre` | 计划关系 `N_main = N_pre + N_post` | 数值未定；P1 U 自身只需 `N_main`，但 P3 依赖 `N_pre` |
| `N_post` | 计划关系 `N_main = N_pre + N_post` | 数值未定；影响 P3 预算 |
| `N_pilot` | 计划关系 `N_pilot <= N_pre < N_main` | 数值未定；只是中间检查点，不是终止预算 |
| 初始化 checkpoint | 候选 `0012/snapshot-00000001.pt`，SHA256 `06173b9e...` | 该 checkpoint 是 P0-B 的 **1-step BGC smoke**（δ=0.1，1 次成功更新，world_size=1），不是干净的 B0/base；是否作为 P1 共同初始状态需用户确认 |
| batch size | 默认配置为 `batch_size=256`、`batch_gpu=32` | 实际 P1 override 未冻结 |
| batch_gpu | 默认配置为 32 | 实际 P1 override 未冻结；RTX 4090 24GB 需单独确认 |
| accumulation | `num_accum_rounds` 未冻结 | 需与 global batch 定义一起确认 |
| GPU 数量 / world_size | 当前环境 2×4090 | P1 使用 1 卡还是 2 卡未冻结 |
| 训练终点 | `N_main` 成功更新 | 数值待确认 |
| P1 比较规则细节 | 按 Dev FID@NFE1 排序，NFE2/4 辅助，不设阈值 | 已确认原则；具体 shortlist 人工规则需用户确认 |

## 4. P1 预算关系

```text
N_pilot <= N_pre < N_main
N_main = N_pre + N_post
```

P1 执行：

```text
C0：从共同初始模型训练到 N_main
U：从共同初始模型训练到 N_pilot（中间检查）
   继续到 N_pre，保存 Unprotected checkpoint
   继续到 N_main
```

P1 的四个 U checkpoint 是 P3 I1/I2 的唯一来源；不得重复训练或重复计算预训练预算。

预算只计：

```text
成功生成模型 optimizer updates
```

不计：

```text
skip / partial / unknown
phi 更新
反事实 Adam 更新
microbatch
```

## 5. 评估协议

```text
Dev 5k，每配置每 NFE 生成 5k
NFE1 主指标
NFE2/NFE4 辅助指标
评估噪声/类别 seed=0
帧选择 seed=1
评估 RNG 与训练 RNG 隔离
每配置每 NFE 只评估一次
不设自动晋级阈值
```

P1 只输出有效配置的 Dev FID 排序和 NFE2/4 辅助指标，不自动选择候选。

## 6. 与 P2/P3 的 checkpoint 依赖

```text
P2：I0 从共同初始模型训练到 N_main
P3：I1/I2 从对应 δ 的 U checkpoint 在 N_pre 处分支
I1：恢复模型权重，重置 Adam 历史
I2：恢复模型权重和 Adam 历史
每条分支新增 N_post
N_pre + N_post = N_main
```

I1/I2 的预训练 checkpoint 必须与对应候选具有相同 δ、seed、训练配置和初始条件。
checkpoint 必须记录 checkpoint hash、配置、代码版本和参数组定义。

## 7. 阻塞项

在用户和 ChatGPT 审核以下事项前，不启动正式 P1：

1. 确认四个 δ 的最终数值；
2. 确认 `N_main=5000` 及 `N_pre/N_post/N_pilot` 数值；
3. 确认 P1 初始化 checkpoint（当前候选是 1-step BGC smoke，不是干净 base）；
4. 确认 batch_size、batch_gpu、num_accum_rounds、GPU 数量；
5. 确认 P1 的 shortlist 人工审查规则；
6. 解决或明确接受两卡 checkpoint RNG 恢复限制；
7. 确认使用新服务器生成的 reference，不混用旧 reference。

## 8. 明确禁止

```text
本文件不授权启动正式 P1
不授权启动 53 组正式训练
不授权运行 P2/P3
不授权使用 Final 进行候选选择
不授权修改冻结 delta、预算或评价标准
```
