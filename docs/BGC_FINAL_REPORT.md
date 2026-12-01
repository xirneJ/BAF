# BGC 最终技术报告（截至 2026-12-01）

本报告记录 **Bidirectional Gradient Compensation (BGC)** 在 AlphaFlow（α-Flow）代码基线上的
实现、实验验证、已得到的结论与后续计划。所有数字均由本仓库
`scripts/bgc/*` 工具链在该用户服务器（单卡 RTX 5090 32GB，共享）上跑出，命令可复现。
过程数据见 [BGC_RESULTS_PILOT5K.md](BGC_RESULTS_PILOT5K.md)，实验手册见
[BGC_EXPERIMENTS.md](BGC_EXPERIMENTS.md)，数学推导见 [BGC.md](BGC.md)。

---

## 1. 目标与假设

BGC 把官方 alpha-Flow 目标拆成

```text
L_D = w ||p - v||^2          (direction / TFM)
L_I = 2 w (v - u)^T p        (interval / TC，有符号)
L_total = L_D + L_I + C,     dC/dtheta = 0（当前 autograd pass）
```

用两个共享参数梯度 `g_D = grad L_D`、`g_I = grad L_I` 构造更新方向，目标是缓解 TFM 与 TC
之间的梯度冲突。验证分三层：

- **H1 实现正确**：BGC 关闭时与官方一致；`joint` 模式（`g_D+g_I`）与 `original_total` 数值等价。
- **H2 机制有效**：真实训练中两梯度冲突；补偿可行且被触发；Adam 实际更新同时下降两目标的
  比例提高。
- **H3 质量不差/更好**：匹配步数、匹配 NFE 下 FID 等指标不劣于 baseline。

---

## 2. 实现摘要

核心文件：`src/training/gradient_compensation.py`（累加器 / 统计 / 组合）、
`src/training/loss.py`（两目标拆分）、`src/train.py`（双梯度累加、写回 `.grad`、监控）。

策略（`loss.gradient_compensation.strategy`）：

| 策略 | 说明 |
|---|---|
| `joint` 模式 | 只计算并记录 `g_D,g_I`，更新用原始 `g_D+g_I`（等价性/机制对照） |
| `lower_bound`（默认） | `λ_D=(-c/b)(1+δ_D)`、`λ_I=(-c/a)(1+δ_I)`；不可行/反向时回退原梯度 |
| `midpoint` | 可行区间中点（旧策略，接近正交时 λ 过大） |
| `max_abs_cosine`（门控，默认关） | 只在 `|cos|` 低于阈值时补偿，近反向步回退 |
| `progress_guard`（默认关） | 只在存在 λ 使两目标都保留 ≥κ 比例一阶下降时补偿，否则回退 |

监控（无需 wandb，写 `<experiment>/output/metrics.jsonl`）：
冲突率、补偿触发/成功/回退/不可行率、λ、`g_D·d_total`、`g_I·d_total`、Adam 实际更新
`both_negative_rate`、同 batch 更新前后 loss 变化等。

---

## 3. 实验设置

- 模型：**DiT-S/2**（12 blocks、dim 384、6 heads），latent 32×32×4（SD-VAE）。
- 数据：ImageNet-1K 的 **10 万张子集**（1000 类 × 100 张）已抽成 latents；FID 参考集同样是
  这 10 万训练图（无单独 val 划分，所有 arm 一致，仅作相对比较）。
- 训练：单卡 batch 8（无梯度累积）、Adam 1e-4、EMA 默认、`alpha=0.5` 常数调度、
  `ratio_fm=0.5`（让 `L_I` 从第 0 步就有量级；默认 sigmoid 调度在 5k/400k 时 α≈1，`L_I≈0`，
  BGC 会作用在噪声上）。
- 评估：每 arm 生成 10k 样本（NFE1/2，recflow，sigma_noise=1），FID10k（Inception）。
- 时长：5k 步约 1.5–3h/arm，20k 步约 3–6h/arm（GPU 与他人共享，波动大）。

---

## 4. 结果

### 4.1 H1 实现正确 ✅

`joint` 与 `original_total` 的未加权 loss 曲线几乎重合（5k 平均）：

| 指标 | original_total | joint |
|---|---:|---:|
| `trajectory_FM` | 1.4713 | 1.4714 |
| `trajectory_consistency` | 0.027842 | 0.027842 |
| `trajectory_sum` | 1.4992 | 1.4992 |

### 4.2 H2 机制有效 ✅

5k 步：

| arm | conflict_rate | 补偿触发率 | 回退率 | Adam `both_negative_rate` |
|---|---:|---:|---:|---:|
| joint（未补偿） | 0.997 | 0.839 | 0.158 | **0.053** |
| bgc δ=0.1 | 1.000 | 0.806 | 0.194 | **0.193** |
| bgc δ=0.01 | 1.000 | 0.995 | 0.005 | **0.304** |

20k 步（δ=0.1）：`both_negative_rate` 均值 **0.215**（仍远高于 joint），
`fallback_rate` 从 0 涨到末期 **0.435**（越训越接近反向 → 补偿越常回退）。

即：BGC 确实把“两目标冲突、Adam 无法同时下降”的更新，改造成更常同时下降的更新。

### 4.3 H3 质量：目前不支持 ❌

FID10k（越低越好）：

| 步数 | arm | NFE1 | NFE2 |
|---:|---|---:|---:|
| 5k | baseline | 275.35 | 275.44 |
| 5k | joint | 274.70 | — |
| 5k | bgc δ=0.1 | **272.97** | **228.56** |
| 5k | bgc δ=0.01 | 368.59 | — |
| 20k | baseline | 247.04 | **220.38** |
| 20k | bgc δ=0.1 | **246.63** | 223.15 |

解读：

- 5k 时 BGC 在 NFE2 上看似大幅领先（−47），但 **20k 时优势消失并小幅反转**（+2.77）——
  这更像短训练/单 seed 波动，而非稳定收益。
- 20k NFE1 上 BGC 仅好 0.41，属噪声量级。
- δ=0.01 在 5k 就把 FID 拉到 368（补偿贴着可行区间下界、放大近反向方向），说明补偿强度
  存在明显的“过犹不及”。
- 训练量上，BGC 的未加权 `trajectory_FM` 明显更差（20k 平均差 0.065 / 5.3%），
  `trajectory_consistency` 略好（+0.020），**净未加权目标更差**。

---

## 5. 为什么会这样：理论分析

BGC（Scheme A）的更新为

```text
d_total = (1+λ_I) g_D + (1+λ_D) g_I
P_D = g_D·d_total = a + c + λ_I a + λ_D c
P_I = g_I·d_total = b + c + λ_I c + λ_D b        (a=||g_D||², b=||g_I||², c=g_D·g_I<0)
```

可行的 λ 区间由“各自下降”条件给出：
`-c/b < λ_D < a/(-c)`，`-c/a < λ_I < b/(-c)`。

当 `|cos| = |c|/√(ab) → 1` 时，两个区间同时收窄到一点：
`-c/b → a/(-c)`。此时任何同时下降的线性组合都几乎无法在主目标上前进：
在矩形上最大化 `P_D/a`，可得（a=b=1 为例）：

| |cos| | max P_D/a | 含义 |
|---:|---:|---|
| 0.5 | 2.25 | 温和冲突时补偿可以“两全” |
| 0.9 | 0.401 | 主目标只剩 ~40% 进度 |
| 0.99 | 0.06 | 几乎不能前进 |

低训练早期 `g_I` 很小但仍有方向时，下界规则会把微小的 `g_I` 放大到与 `g_D` 同量级
（`λ_D ~ |g_D|/|g_I|`），实际效果是“整体放弃了主目标的一大块进度”。
这解释了：**H2 指标变好（两目标同时下降的比例提高）但 H3 不升反降**——它优化的是
“同时性”，牺牲的是“总进度”。

结论：**无差别地强制同时下降过于保守**。需要按冲突强度自适应：
- `max_abs_cosine` 门控：近反向直接回退；
- `progress_guard`：只在存在 λ 使两目标都保留 ≥κ 比例进度时才补偿（数学上同时完成门控与
  强度自适应，κ=0.5 时在 |cos|≈0.9 附近自动回退、在温和冲突时补偿）。

### 5.1 固定梯度下的策略对比（`scripts/bgc/fixed_gradient_tradeoff.py`）

在单个梯度对上直接比较各策略的归一化一阶进度（`P_D/a`、`P_I/b`，正值=下降；oracle 为
任何 λ 能达到的最好瓶颈）。节选（|g_D|/|g_I|=1，即两梯度量级相当）：

| \|cos\| | 策略 | P_D/a | P_I/b | 瓶颈 | oracle |
|---:|---|---:|---:|---:|---:|
| 0.2 | lower_bound | 0.976 | 0.976 | 0.976 | 4.800 |
| 0.2 | progress_guard κ=0.5 | **4.416** | **4.416** | **4.416** | 4.800 |
| 0.5 | lower_bound | 0.775 | 0.775 | 0.775 | 1.500 |
| 0.5 | progress_guard κ=0.5 | **1.425** | **1.425** | **1.425** | 1.500 |
| 0.8 | lower_bound | 0.376 | 0.376 | 0.376 | 0.450 |
| 0.8 | gate 0.7（回退） | 0.200 | 0.200 | 0.200 | 0.450 |
| 0.9 | lower_bound | 0.199 | 0.199 | 0.199 | 0.211 |
| 0.9 | gate 0.7（回退） | 0.100 | 0.100 | 0.100 | 0.211 |

另一个极端（|g_D|/|g_I|=10，主梯度占优）：

| \|cos\| | 策略 | P_D/a | P_I/b | 瓶颈 | oracle |
|---:|---|---:|---:|---:|---:|
| 0.90 | lower_bound | 0.118 | 1.009 | 0.118 | 0.190 |
| 0.90 | gate 0.7（回退） | 0.910 | −8.000 | −8.000 | 0.190 |
| 0.99 | lower_bound（回退） | 0.901 | −8.900 | −8.900 | 0.020 |

**关键结论（直接影响实验优先级）**：

1. **λ 选取策略比“是否补偿”更重要**：温和冲突且两梯度量级相当时，progress_guard 的瓶颈
   进度可达 lower_bound 的 3–5 倍，接近 oracle —— 这是最值得跑的实验变体。
2. **门控反而可能更差**：它把本可大幅补偿的步（如 |cos|=0.8、量级相当）也回退到原梯度，
   瓶颈 0.376→0.200，低于 lower_bound。因此 **gating 不应作为首选**，只适合作为对照。
3. **主梯度占优时有根本限制**：|g_D|/|g_I|=10 且 |cos|≥0.9 时任何 λ 的瓶颈都 ≤0.19，
   而回退原梯度会让 TC 目标大幅变差（P_I/b≈−8）。这与训练后期 `fallback_rate` 上升、
   质量不提升一致——问题不只是“补偿方式”，还有“冲突本身不可调和”。

（数据：`runs/bgc_synthetic/fixed_gradient_tradeoff.csv`。）

### 5.2 真实 20k 训练梯度分布上的分析（`scripts/bgc/analyze_gradient_tradeoff.py`）

用 0009（20k、δ=0.1）记录的逐 step `g_D,g_I` 统计（2000 步）：

| 策略 | 实际补偿比例 | P_D/a | P_I/b | 瓶颈 |
|---|---:|---:|---:|---:|
| lower_bound | 0.550 | 0.296 | −0.059 | −0.114 |
| gate 0.7 | 0.067 | 0.398 | −0.483 | −0.514 |
| gate 0.5 | 0.029 | 0.391 | −0.501 | −0.535 |
| progress_guard κ=0.5 | 0.077 | 0.462 | −0.388 | −0.471 |
| oracle（任何 λ 的最好瓶颈） | — | — | — | **0.220** |

平均 \|cos\| = **0.899**。三点含义：

1. **这些状态已经“不可调和”**：连 oracle 平均瓶颈也只有 0.22 —— 不存在能让两个目标都明显
   下降的 λ，任何补偿都必须在某个目标上让步。
2. **progress_guard/gate 在这种数据上几乎全程回退**（补偿比例 3–8%），实际更新 ≈ 原梯度
   `g_D+g_I`；而原梯度本身会让 TC 变差（P_I/b≈−0.4）。所以若用 κ=0.5/0.2 跑 20k，预期
   结果接近 baseline，而不是显著超越。
3. **真正的改进空间在“降低冲突强度”本身**：例如更温和的 α（让 `g_I` 量级更大、|cos| 更小）、
   或在训练早期冲突尚温和时就补偿、或改用论文的 sigmoid 调度（冲突只在中期出现）。

这也是当前实验的边界：**在 |cos|≈0.9、|g_D|≫|g_I| 的强冲突区，任何逐 step 梯度补偿都
难以显著改善质量**；BGC 的机制成立，但适用区间比预期窄。

---

## 6. 结论

1. **实现正确（H1）**：BGC 的拆分、双梯度、`joint` 等价路径、监控与单卡/DDP 兼容性均验证通过
   （44 个单测 + 两种规模真实训练）。
2. **机制成立（H2）**：冲突普遍存在（|cos|≈0.8–0.99），补偿确实提高 Adam 更新同时下降两目标的
   比例（5%→19–30%），无 NaN/跳过。
3. **质量未提升（H3）**：在 α=0.5、S/2、10 万图、20k 步设置下，原始 BGC 相对 baseline
   NFE1 持平、NFE2 略差；δ 过小会显著崩坏。**当前形式的 BGC 不足以作为质量改进方法**。
4. **失败机制已定位**：下界 λ 规则在温和冲突时远低于最优，在近反向时牺牲主目标；
   固定梯度分析表明 **progress_guard 是理论上限内的最优候选**，而 gating 只适合作对照。
   但真实 20k 数据上平均 |cos|=0.899、oracle 瓶颈仅 0.22 → 该训练区间的冲突本身不可调和，
   progress_guard 预期会大部分回退（实测模拟补偿比例仅 3–8%），因此质量提升空间主要取决于
   **降低冲突强度**（α 调度、训练阶段），而不是继续调 λ。

---

## 7. 后续计划（按优先级）

1. **进度保护消融（最高优先级；固定梯度分析表明它是理论上限内最优候选）**：
   ```bash
   # 全局状态一条命令看清
   bash scripts/bgc/report_status.sh

   # 离线判断（无需 GPU）：现有 20k BGC 运行下各策略的一阶进度对比
   python scripts/bgc/analyze_gradient_tradeoff.py experiments/0009-*/output/metrics.jsonl
   # 固定梯度理论表（证明 λ 策略的重要性、gating 为何不是首选）
   python scripts/bgc/fixed_gradient_tradeoff.py

   # 进度保护（推荐；内部取值按可行区间宽度比例，窄区间不再误回退）
   nohup bash scripts/bgc/run_ablation_arm.sh pg05 20000 \
     loss.gradient_compensation.strategy=progress_guard \
     loss.gradient_compensation.progress_floor=0.5 > data/logs/pg05.log 2>&1 &
   # 可再加 κ=0.2（更激进，温和冲突时进度更高）
   nohup bash scripts/bgc/run_ablation_arm.sh pg02 20000 \
     loss.gradient_compensation.strategy=progress_guard \
     loss.gradient_compensation.progress_floor=0.2 > data/logs/pg02.log 2>&1 &
   # 门控只作为对照（理论表明它可能比 lower_bound 更差）
   nohup bash scripts/bgc/run_gated_ablation.sh 0.7 > data/logs/gated07.log 2>&1 &
   ```
   判定：若 20k FID 明显优于 baseline（NFE1/NFE2 至少一个显著、另一个不劣）→ 进入 50k/100k；
   否则以本报告结论收尾。
2. **第二 seed**：baseline 与最优 arm 各 20k，估计 FID 噪声（当前单 seed，2–3 点差异不可靠）。
3. **更长训练**（50k–100k）：如进度保护有效，用 10 万图跑 50k–100k 确认趋势。
4. **DiT-B/2 复现**（需 GPU 空闲 ≥14GB）：`model.dim=768 model.num_heads=12`，与论文 B/2 对齐；
   在 10 万子集上跑 20k 作为规模外推检查，而非论文级结论。
5. **论文式调度**：`alpha` 用 sigmoid 1→0、400k 步时，冲突在中期出现、BGC 只在少数阶段生效；
   需要更长训练才有意义，当前资源下优先级最低。

---

## 8. 复现命令索引

```bash
# 单元测试
python -m pytest tests/test_gradient_compensation.py tests/test_gradient_compensation_distributed.py -q

# 数据（10 万张扁平视图，软链 + meta）
python scripts/bgc/prepare_flat_imagenet.py --raw /mnt/win/data/imagenet --out data/imagenet_flat --per-class 100

# 抽 latents（示例，train-only）
PYTHONPATH=$PWD torchrun --max-restarts=0 --nproc_per_node=1 scripts/data_scripts/extract_latents.py \
  alphaflow-256x256-b256-ditb2-sdvae-base-folder \
  dst=$PWD/data/imagenet_folder_1x256x256_sd_vae_fixed \
  dataset.src=$PWD/data/imagenet_flat/train/ dataset.src_val=null subset=train \
  dataset.resolution=[1,256,256] dataset.batch_gpu=16 dataset.random_offset=false dataset.shuffle=false \
  dataset.print_exceptions=true dataset.print_traceback=true save_metadata=true tmp_dir=/tmp \
  hydra.run.dir=/tmp/hydra_extract hydra.output_subdir=null \
  hydra/job_logging=disabled hydra/hydra_logging=disabled

# 5k / 20k 主对照（示例）
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh alphaflow-original-total-latentspace-B-2 1 20000 \
  training.dp.strategy=null dataset.batch_size=8 dataset.batch_gpu=8 dataset.src_val=null \
  model.dim=384 model.num_heads=6 model.num_samples_to_estimate_stats=256 \
  training.freqs.snapshot=null training.freqs.snapshot_latest=null \
  loss.alpha.initial_value=0.5 loss.ratio_fm.initial_value=0.5 ignore_uncommited_changes=true

# 评估（生成 10k + FID@NFE1/2）与汇总
SKIP_IF_EXISTS=1 GEN_BATCH=4 METRICS='[fid10k_full]' OUT_ROOT=$PWD/data/generate/eval \
  bash scripts/bgc/eval_arm.sh <snapshot.pt> <tag> 10000 1
python scripts/bgc/collect_fid.py --root data
```

## 9. 工具与文档

| 路径 | 用途 |
|---|---|
| `src/training/gradient_compensation.py` | BGC 数学、累加器、监控、门控/进度保护策略 |
| `scripts/bgc/run_arm.sh` | 单 arm 启动器（自动关 expensive 评估） |
| `scripts/bgc/eval_arm.sh` | 生成 + FID/DINO-FID/FCD 评估，结果另存 `data/results/` |
| `scripts/bgc/run_gated_ablation.sh` | 门控消融批量脚本 |
| `scripts/bgc/run_ablation_arm.sh` | 通用单 arm 消融（任意 override）+ 自动评估 |
| `scripts/bgc/collect_fid.py` | 汇总所有 metrics.json；`--markdown` 输出 arm×NFE 对比表 |
| `scripts/bgc/analyze_gradient_tradeoff.py` | 离线分析：用记录的梯度统计模拟 lower_bound / gate / progress_guard 的一阶进度 |
| `scripts/bgc/fixed_gradient_tradeoff.py` | 固定梯度理论表：量化不同 \|cos\|、梯度量级比下各策略的一阶进度与 oracle 上界 |
| `scripts/bgc/run_b2_stage.sh` | DiT-B/2 阶段（GPU ≥14GB 时自动等待并跑） |
| `scripts/bgc/report_status.sh` | 一条命令打印 GPU/磁盘/实验/BGC 机制/梯度权衡/FID 全局状态 |
| `scripts/bgc/compare_snapshots.py` | snapshot 数值对比（等价性 gate） |
| `scripts/bgc/prepare_flat_imagenet.py` | 由 class-folder 原始数据生成扁平视图 |
| `docs/BGC.md` / `BGC_FINAL_DELIVERY.md` | 数学与实现细节 |
| `docs/BGC_EXPERIMENTS.md` | 实验手册（服务器执行版） |
| `docs/BGC_RESULTS_PILOT5K.md` | 过程数据与逐轮结论 |
