# P0-B / P0-C Linux 验证手册

本文档不启动正式实验，只给出由用户在 Linux 训练服务器执行的工程验证命令。
本地 Windows CPU 已验证的部分不自动等同于 Linux/GPU/NCCL 运行时验证。

## 0. 环境约定

```bash
cd /path/to/BAF
source .venv/bin/activate        # 或项目约定的 conda 环境
export PYTHONPATH="$PWD"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果项目使用其他虚拟环境，请把下文 `python` 替换为对应解释器。

## 1. 全量 CPU 测试

```bash
python -m pytest -q tests p0/tests
```

预期（干净 checkout 的已跟踪测试）：

```text
250 passed
```

本地开发目录若额外存在未跟踪的 P0-A 测试文件，数量会更高；不要把未跟踪测试计入
仓库正式测试基线。Linux 上 multi-worker 测试不应 skip。
失败时收集：

```bash
python -m pytest -q tests p0/tests > /tmp/bgc-pytest.log 2>&1
tail -n 200 /tmp/bgc-pytest.log
```

## 2. 真实多 worker + persistent DataLoader 恢复

```bash
python scripts/verify_p0c_multiwr_data.py --workers 6 --persistent
```

预期：

```text
MULTIWORKER_DATA_OK workers=6 persistent=True batches=8
```

验证内容：

- 随机增强后的实际 tensor/噪声值；
- 样本 ID 与 batch 边界；
- 恢复后的连续 8 个 batch；
- epoch 内位置；
- worker 顺序无关。

失败时输出 `MULTIWORKER_DATA_MISMATCH`，不要继续正式实验。

## 3. CUDA RNG

```bash
python scripts/verify_p0c_cuda_rng.py
```

预期：

```text
CUDA_RNG_OK devices=N
```

如果无 GPU，脚本返回 2 和 `CUDA unavailable`，这不是通过。

## 4. DDP 多 rank RNG

有至少 2 张可见 GPU：

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/verify_p0c_ddp_rng.py --backend nccl
```

只有 1 张 GPU（本项目当前测试机情况）时，NCCL 会因两个 rank 共用 GPU 报错；
改用 gloo CPU DDP 验证 rank-local 状态协议：

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/verify_p0c_ddp_rng.py --backend gloo
```

预期两行：

```text
DDP_RNG_OK rank=0/2 backend=<nccl|gloo>
DDP_RNG_OK rank=1/2 backend=<nccl|gloo>
```

NCCL 报 `Multiple Ranks are using the same GPU/Partition` 表示可见 GPU 数少于
rank 数，不是 rank RNG 逻辑失败。真实 NCCL 需要每 rank 至少一张 GPU。

失败时收集 `/tmp` 下 torchrun 日志和每个 rank 的 traceback。

## 5. 一键验证

```bash
bash scripts/verify_p0c_linux.sh
```

该脚本运行测试、多 worker、CUDA（有 GPU 时）、DDP 和 53 配置 manifest；
会根据可见 GPU 数自动选择 NCCL 或 gloo。不会启动正式训练。

## 6. 训练入口短时工程验证（由用户决定是否执行）

这不是正式实验，不要用于 P1 结论。训练入口是 hydra launcher，不能直接
`torchrun src/train.py`；必须使用项目的 launcher 脚本：

```bash
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh \
  alphaflow-bgc-latentspace-B-2 1 3 \
  training.save_init=true \
  training.freqs.snapshot=1
```

成功判据：

- launcher exit code 0；
- 实验目录存在 snapshot 和同名 `.manifest.json`；
- 执行：

```bash
python scripts/verify_p0c_p0b_artifact.py --snapshot <实验目录>/snapshot-*.pt
```

输出 `CHECKPOINT_OK`，并包含 `checkpoint_meta`、`rng_states`、`data_states`、`stats`。

失败时收集：

```bash
find <实验目录> -maxdepth 3 -type f -print
tail -n 200 <实验目录>/*.log 2>/dev/null || true
```

## 7. I1/I2 真实训练入口恢复验证

先准备 source checkpoint（由 P1 短流程或已有 Unprotected checkpoint 产生）：

```bash
mkdir -p /tmp/bgc-i12
# 将 source checkpoint 放到该目录，并记录其 checkpoint_id / SHA256
```

然后按训练配置使用 I1/I2 policy 启动短流程。当前仓库的 resume policy 在
`configs/training/base.yaml` 下；I1 需要：

```yaml
resume:
  resume_policy: i1
  optimizer_state_policy: reset_adam
  progress_policy: restore
  data_policy: restore
  rng_policy: restore
  on_start_ckpt_path: /tmp/bgc-i12/source.pt
  checkpoint_id: i1-smoke
  source_checkpoint_id: <source-checkpoint-id>
  source_checkpoint_sha256: <source-sha256>
```

I2 将 `resume_policy` 改为 `i2`、`optimizer_state_policy` 改为 `restore`。
两条分支必须加载同一个 `on_start_ckpt_path`。

预期：

- 两条分支启动成功；
- I1 的首个 optimizer state 为空，首次 step 后 step=1；
- I2 恢复 source 的 Adam step 并继续；
- `network_utils.load_i1_i2_branch_pair` 在正式分支构造时自动执行非 Adam 一致性检查。

## 8. 需要人工审查的边界

- attempt 级 class/noise/time 采样：协议模块已接入真实 loss 的 time/noise/class-dropout 采样点；
- FID Dev/Final guard 已接入 `scripts/evaluate.py` 的可选 `fid_guard` 配置；
- CUDA/NCCL/DDP 运行时结果不能由本地 Windows CPU 测试替代。

## 9. 53 配置调度 dry-run

```bash
python scripts/bgc/scheduler.py \
  --n-pilot 100 --n-pre 1000 --n-main 5000 --n-post 4000 --n-confirm 1000
```

预期：

```text
unique_configs=53
{"P1": 5, "P2": 16, "P3": 32}
P1/P2/P3/P4 dry-run only; no experiments launched.
```

该命令只生成计划，不启动训练。P4 候选必须显式给出，不存在自动 Dev FID 阈值。

真实 launcher 使用显式 JSON command map：

```bash
python scripts/bgc/launch_scheduler.py \
  --command-map /path/to/commands.json \
  --state /path/to/launcher-state.json \
  --n-pilot 100 --n-pre 1000 --n-main 5000 --n-post 4000 --n-confirm 1000
```

默认只打印计划；只有 `--execute` 才真正执行用户提供的命令。已完成配置不会重复启动，
failed/interrupted 配置可从 state JSON 恢复。不要在未审查 command map 时使用 `--execute`。

## 10. FID Dev/Final guard

在 `configs/evaluate.yaml` 中启用（路径按服务器实际 reference 文件填写）：

```yaml
fid_guard:
  enabled: true
  split: dev
  config_id: U-d0.1
  nfe: 1
  detector_id: inception
  preprocess_id: rearrange_videos_v1
  dev_reference: /path/to/dev-reference-stats.pkl
  final_reference: /path/to/final-reference-stats.pkl
  manifest_path: /path/to/fid-guard-manifest.json
```

然后执行正常 evaluation：

```bash
python scripts/evaluate.py \
  ckpt.path=/path/to/snapshot.pt \
  metrics=[fid50k_full] \
  save_path=/tmp/fid-result.json
```

预期：

- reference hash 不匹配时立即失败；
- Final 同一 config/checkpoint/NFE 第二次评价被 manifest guard 拒绝；
- 结果 manifest 记录 checkpoint、NFE、reference hash 和代码版本。

不得用 Final 结果做候选选择。

## 11. I1/I2 分支构造器

真实训练入口支持 branch-start preflight。先分别用 I1/I2 的完整训练命令加载分支，
但不执行 optimizer update：

```bash
export BGC_BRANCH_PREFLIGHT=/tmp/bgc-branch-preflight/i1.pt
<真实 I1 训练命令>
unset BGC_BRANCH_PREFLIGHT

export BGC_BRANCH_PREFLIGHT=/tmp/bgc-branch-preflight/i2.pt
<真实 I2 训练命令>
unset BGC_BRANCH_PREFLIGHT

python scripts/bgc/compare_branch_preflight.py \
  --i1 /tmp/bgc-branch-preflight/i1.pt \
  --i2 /tmp/bgc-branch-preflight/i2.pt
```

也可以把两条命令交给自动 launcher：

```bash
python scripts/bgc/launch_p3_pair.py \
  --i1-cmd '<真实 I1 训练命令>' \
  --i2-cmd '<真实 I2 训练命令>' \
  --workdir "$PWD"
```

预期：

```text
BRANCH_PREFLIGHT_OK
```

该检查实际调用训练入口的 `load_states`，比较 Student、EMA、Scheduler、
GradScaler、stats、data state、RNG、optimizer 类型和参数组；I1/I2 只允许 Adam
历史不同。

## 11.5 单卡真实采样 RNG 配对报告

```bash
python scripts/bgc/verify_rng_pairing.py
```

预期：

```text
RNG_PAIRING_OK A/B
HASH_TIME ...
HASH_NOISE ...
HASH_CLASS ...
RNG_PAIRING_CHECKPOINT_SKIP_OK
```

该脚本使用真实 loss 采样函数，验证两个不同配置、额外 noise 消耗、skip 和
checkpoint 恢复下的配对。

## 12. 53 配置调度 dry-run

## 13. Dev/Final data read-only audit

```bash
python scripts/bgc/audit_dev_final_data.py \
  --data-root data \
  --stats-root data/stats \
  --hash-files \
  --output /tmp/dev-final-data-audit.json
```

The audit is read-only. It does not create, move, delete or select Dev/Final samples.
Train/val/50k statistics must not be treated as Dev 5k or Final 30k without
research-owner confirmation.

## 14. Budget status smoke

The training loop supports an engineering-only status override for short smokes:

```bash
BGC_DEBUG_FORCE_UPDATE_STATUS=skip <short training command>
```

This does not create formal results. Check that successful_updates does not advance
and EMA does not advance for `skip`, and that attempt count does advance.

## 15. Final test command

```bash
python -m pytest -q tests p0/tests
```

## 16. Approved Dev/Final split and reference generation

The split rule was explicitly approved: per class, sort the 50 val files by
filename and assign 0-9 meta_train, 10-14 meta_holdout, 15-19 dev, 20-49 final.

Dry-run:

```bash
python scripts/bgc/create_p0_splits.py \
  --flat-dir data/imagenet_afp_broken/val \
  --out-dir p0_splits
```

Write once (refuses to overwrite without --force):

```bash
python scripts/bgc/create_p0_splits.py \
  --flat-dir data/imagenet_afp_broken/val \
  --out-dir p0_splits \
  --write
```

Build references from the approved split files only:

```bash
python scripts/bgc/build_fid_reference.py \
  --split-file p0_splits/dev.txt \
  --image-dir data/imagenet_afp_broken/val \
  --count 5000 \
  --out data/stats/bgc-dev-5k-inception-2015-12-05-stat-mean_cov.pkl

python scripts/bgc/build_fid_reference.py \
  --split-file p0_splits/final.txt \
  --image-dir data/imagenet_afp_broken/val \
  --count 30000 \
  --out data/stats/bgc-final-30k-inception-2015-12-05-stat-mean_cov.pkl
```

Each output has a sidecar `*.manifest.json` with split hash, reference hash,
count, detector and resize settings.
