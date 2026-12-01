# BGC Pilot 5k 结果记录（2026-11-30）

单卡（RTX 5090 32GB，共享）、DiT-S/2、10 万 ImageNet 子集、α=0.5 常数调度、batch 8、
**5000 步**、4 个 arm。目的：先验证实现正确性（H1）与补偿机制（H2），并拿到质量信号起点（H3）。

复现命令（服务器，仓库根目录）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
COMMON=(
  training.dp.strategy=null
  dataset.batch_size=8 dataset.batch_gpu=8 dataset.src_val=null
  model.dim=384 model.num_heads=6 model.num_samples_to_estimate_stats=256
  training.freqs.snapshot=null training.freqs.snapshot_latest=null
  loss.alpha.initial_value=0.5 loss.ratio_fm.initial_value=0.5
)
for EXP in alphaflow-original-total-latentspace-B-2 \
           alphaflow-joint-latentspace-B-2 \
           alphaflow-bgc-delta-01-latentspace-B-2 \
           alphaflow-bgc-delta-001-latentspace-B-2; do
  SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$EXP" 1 5000 "${COMMON[@]}"
done
```

| arm | 实验目录 |
|---|---|
| `original_total`（BGC 关闭） | `experiments/0004-*original-total*` |
| `joint`（`g_D+g_I`，未补偿对照） | `experiments/0005-*joint*` |
| `bgc δ=0.1` | `experiments/0006-*bgc-delta-01*` |
| `bgc δ=0.01` | `experiments/0007-*bgc-delta-001*` |

## H1 实现正确 ✅

`joint` 与 `original_total` 的 loss 曲线几乎完全重合（unweighted）：

| 指标（5k 平均） | original_total | joint |
|---|---:|---:|
| `Loss/train_trajectory_FM` | 1.4713 | 1.4714 |
| `Loss/train_trajectory_consistency` | 0.027842 | 0.027842 |
| `Loss/train_trajectory_sum` | 1.4992 | 1.4992 |

## H2 补偿机制 ✅

| 指标（5k） | joint | bgc δ=0.1 | bgc δ=0.01 |
|---|---:|---:|---:|
| `conflict_rate` | 0.997 | 1.000 | 1.000 |
| `compensation_trigger_rate` | 0.839 | 0.806 | 0.995 |
| `fallback_rate` | 0.158 | 0.194 | 0.005 |
| `nonfinite_rate` / `update_skipped_rate` | 0 | 0 | 0 |
| `gradient_cosine`（mean） | −0.831 | −0.911 | −0.935 |
| Adam `both_negative_rate` | **0.053** | **0.193** | **0.304** |
| `StepLoss/both_decreased` | 0.06 | 0.10 | 0.16 |
| `StepLoss/direction_decreased` | 0.88 | 0.62 | 0.62 |
| `StepLoss/interval_decreased` | 0.18 | 0.48 | 0.54 |

结论：在 α=0.5（TFM 与 TC 强冲突，cos≈−0.9）设置下，BGC 把 Adam 实际更新**同时下降两个目标**
的比例从 ~5%（未补偿）提升到 19–30%，且无 NaN、无更新跳过。δ 越小补偿触发越充分、
回退越少。

## 训练量（unweighted）⚠️

| 指标（5k 平均） | original_total | joint | bgc δ=0.1 | bgc δ=0.01 |
|---|---:|---:|---:|---:|
| `trajectory_FM` ↓ | **1.4713** | 1.4714 | 1.6621 | 1.8359 |
| `trajectory_consistency` ↓ | 0.0278 | 0.0278 | −0.0163 | −0.0787 |
| `trajectory_sum` ≈ 未加权总 MSE ↓ | **1.4992** | 1.4992 | 1.6457 | 1.7572 |

BGC 以 **TFM 拟合变慢**为代价换取了 TC 项下降。理论上与“近反向时可行区间极窄”一致：
当 cos≈−0.9 时下界补偿给出的 `g_D·d_total ≈ 0.11·a`，主目标几乎不前进。
（注意 `Loss/train_total` 被 adaptive weight 归一化，跨 arm 不可比，上表用 `trajectory_*`。）

## H3 质量（进行中）

| arm | NFE | FID10k ↓ |
|---|---:|---:|
| original_total | 1 | **275.35** |
| joint | 1 | 274.70 |
| bgc δ=0.1 | 1 | **272.97** |
| bgc δ=0.01 | 1 | 368.59（明显变差） |
| original_total | 2 | **275.44** |
| bgc δ=0.1 | 2 | **228.56** |
| bgc δ=0.01 | 2 | TBD |

初步解读：

- NFE1：`bgc δ=0.1` 比 baseline 低 2.4；`joint` 与 baseline 几乎重合（差 0.65，噪声量级），
  说明改善来自补偿本身。
- **NFE2：`bgc δ=0.1` = 228.56，比 baseline 的 275.44 低 46.9（−17%）**，而 baseline 自身
  NFE1→NFE2 几乎不变。这与 H2 的机制吻合：BGC 明显改善了 TC/少步一致性项。
- δ 不是越小越好：δ=0.01 的 NFE1 FID 崩到 368.59（补偿长期贴着可行区间下界，放大近反向
  方向的更新），δ=0.1 是当前甜点。后续应补测 δ=0.5（更保守，靠 fallback 规避近反向）。

单 seed、10k 样本，但 δ=0.01 与 δ=0.1 的差距远大于噪声，方向性结论可采信；仍需 20k 步
和第二个 seed 确认幅度。

## 20k 步确认（同设置，baseline vs δ=0.1）

| arm（20k 步） | NFE1 FID10k | NFE2 FID10k |
|---|---:|---:|
| baseline（0008） | 247.04 | **220.38** |
| bgc δ=0.1（0009） | **246.63** | 223.15 |

结论修正：

- NFE1：BGC 略好 0.41，属噪声量级（约 ±0.5–1），不构成有效差异。
- NFE2：**baseline 反超 2.77**，5k 时 BGC 的 −47 优势在 20k 消失并小幅反转。
- Baseline NFE2 从 5k 的 275.44 提升到 220.38，而 BGC 只从 228.56 → 223.15；
  **BGC 的少步优势无法随训练保持**。

20k 机制指标（0008/0009 的 metrics.jsonl）：

- `both_negative_rate` 均值 **0.215**（joint 在 5k 时约 0.05）→ 补偿在 20k 仍在工作（H2 成立）。
- **`fallback_rate` 从 0 升到末期 0.435（均值 0.31）** → 训练后期 `g_D,g_I` 越来越接近反向，
  补偿越来越频繁地回退到原梯度，实际生效步数减少。
- 未加权 `trajectory_FM`：BGC 平均比 baseline 差 **0.065（5.3%）**；`trajectory_consistency`
  只好 0.020；`trajectory_sum` 1.321 vs 1.270 → 净训练目标更差。

当前诚实结论：

- **H1（实现）通过**；**H2（机制）通过**（补偿确实提高了 Adam 更新同时下降两目标的比例）。
- **H3（质量）暂不成立**：在 α=0.5 常数、S/2、10 万图、20k 步设置下，BGC 相对 baseline
  没有稳定质量优势（NFE1 持平，NFE2 略差）。5k 时的 NFE2 大胜应视为短跑/单 seed 波动。
- 数据支持“**近反向区间补偿有害**”的假说：需要冲突门控/进度保护，而不是无差别补偿。

评估命令：

```bash
SNAP=$(ls -t experiments/0004-*/output/snapshot-*.pt | head -1)
SKIP_IF_EXISTS=1 ONLY_NFE=1 GEN_BATCH=4 METRICS='[fid10k_full]' \
  OUT_ROOT=$PWD/data/generate/pilot5k \
  bash scripts/bgc/eval_arm.sh "$SNAP" pilot5k-orig 10000 1
# 其他 arm 同理（0005 joint / 0006 bgc-d01 / 0007 bgc-d001）
```

## 下一步（进行中）

已实现并自动化的实验工具：

- `scripts/bgc/run_gated_ablation.sh`：跑 gated 20k（默认 gate 0.7 / 0.5）+ 自动评估 NFE1/2。
- `scripts/bgc/run_ablation_arm.sh`：通用单 arm 脚本（训练 + NFE1/2 评估 + 汇总），可传入任意
  BGC override（如 `strategy=progress_guard progress_floor=0.5`）。
- `scripts/bgc/collect_fid.py`：把 `data/` 下所有 `metrics.json` 汇总成一张表（`--markdown` 输出
  arm×NFE 对比表）。
- `scripts/bgc/analyze_gradient_tradeoff.py`：**离线**（无需 GPU）用 20k 运行记录的
  `gd_norm/gi_norm/gd_dot_gi` 模拟各策略的一阶进度，先判断变体值不值得跑。
- `scripts/bgc/report_status.sh`：一条命令打印 GPU/磁盘/实验/BGC 机制/梯度权衡/FID 全局状态。
- `eval_arm.sh` 现在会把结果另存为 `data/results/<tag>-<nfe>NFE-metrics.json`，删除生成图也不丢。

新增的 **progress_guard** 策略（默认关闭）：只在存在 λ 使两个目标都保留 ≥κ 比例一阶下降时
补偿，否则回退原梯度；从构造上同时避免“近反向时牺牲主目标”。内部取值按可行区间**宽度**
比例取点（修复了窄区间下误判不可行的问题），44 个单测已覆盖。

判定标准：

1. **progress_guard / gated 20k 明显优于 baseline**（NFE1/NFE2 至少一个显著改善、另一个不劣）
   → 进入 50k–100k 确认，再考虑等 GPU 空出 ≥14GB 时上 DiT-B/2。
2. **仍然持平/略差** → 以“机制有效、质量中性/负向”收尾，在论文/报告中如实记录为限制。
3. gated 优于原 BGC 但仍不及 baseline → 说明方向对、强度不对，继续调 κ / gate 阈值。

> 固定梯度理论分析（`fixed_gradient_tradeoff.py`，见最终报告 §5.1）表明：**λ 选取策略比
> “是否补偿”更重要**，progress_guard 可达 lower_bound 的 3–5 倍一阶进度；而 gating 会把可补偿
> 的步也回退，可能比 lower_bound 更差。因此优先级：**pg κ=0.5 / 0.2 优先，gating 只作对照**。

## 已知限制

- 单 seed、5k 步、S/2、10 万图子集、α=0.5 常数（不是论文的 sigmoid 1→0 调度）；
  结论仅用于机制验证，不能对标论文 FID 表。
- GPU 与他人共享，生成/评估会 OOM（需 `GEN_BATCH=4` 并等空闲）。
- FID 参考集是 10 万训练图（无 val 划分），所有 arm 一致，仅作相对比较。
