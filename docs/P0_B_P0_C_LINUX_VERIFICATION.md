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

预期：

```text
226 passed, 2 skipped
```

2 个 skipped 是 Windows 专用 multi-worker 测试，在 Linux 上应当执行而不是跳过。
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

## 4. DDP/NCCL 多 rank RNG

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/verify_p0c_ddp_rng.py --backend nccl
```

预期两行：

```text
DDP_RNG_OK rank=0/2 backend=nccl
DDP_RNG_OK rank=1/2 backend=nccl
```

失败时收集 `/tmp` 下 torchrun 日志和每个 rank 的 traceback。

## 5. 一键验证

```bash
bash scripts/verify_p0c_linux.sh
```

该脚本运行测试、多 worker、CUDA（有 GPU 时）、DDP 和 53 配置 manifest；
不会启动正式训练。

## 6. 训练入口短时工程验证（由用户决定是否执行）

这不是正式实验，不要用于 P1 结论。

```bash
torchrun --standalone --nproc_per_node=2 src/train.py \
  +experiment=alphaflow-bgc-latentspace-B-2 \
  training.max_steps=3 \
  training.freqs.snapshot=1 \
  training.save_init=true \
  output_dir=/tmp/bgc-smoke
```

成功判据：

- 进程 exit code 0；
- `/tmp/bgc-smoke/snapshot-00000003.pt` 存在；
- 同名 `.manifest.json` 存在；
- 执行：

```bash
python scripts/verify_p0c_p0b_artifact.py \
  --snapshot /tmp/bgc-smoke/snapshot-00000003.pt
```

输出 `CHECKPOINT_OK`，并包含 `checkpoint_meta`、`rng_states`、`data_states`、`stats`。

失败时收集：

```bash
find /tmp/bgc-smoke -maxdepth 2 -type f -print
tail -n 200 /tmp/bgc-smoke/*.log 2>/dev/null || true
```

## 7. I1/I2 真实训练入口恢复验证

先准备 source checkpoint：

```bash
mkdir -p /tmp/bgc-i12
# 由 P1 短流程或已有 Unprotected checkpoint 提供 source.pt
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

- attempt 级 class/noise/time 采样：当前协议模块已提供独立流和状态，但真实 loss
  采样调用点的注入仍需用户在服务器上以短流程核验；
- FID Dev/Final guard 已提供程序级保护，真实 detector/reference stats 的生成和
  哈希验证仍需服务器执行；
- CUDA/NCCL/DDP 运行时结果不能由本地 Windows CPU 测试替代。
