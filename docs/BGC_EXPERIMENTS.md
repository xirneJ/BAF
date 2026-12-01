# BGC 实验方案（服务器执行版）

本文档是 **Bidirectional Gradient Compensation (BGC)** 的实验执行手册：假设、实验矩阵、
服务器前置条件、逐步命令、成功判据和分析方法。数学与实现见
[BGC.md](BGC.md)、[BGC_FINAL_DELIVERY.md](BGC_FINAL_DELIVERY.md)。

所有训练都在你自己的 GPU 服务器上执行；仓库本地只做代码级验证（单元测试 / 静态检查）。

**已完成的第一轮 pilot 结果**（5k 步、S/2、α=0.5）：见
[BGC_RESULTS_PILOT5K.md](BGC_RESULTS_PILOT5K.md)（H1/H2 已通过，H3 FID 进行中）。

---

## 0. 要验证什么

BGC 把官方 alpha-Flow 目标拆成

```text
L_D = w ||p - v||^2          (direction / TFM)
L_I = 2 w (v - u)^T p        (interval / TC, 有符号)
L_total = L_D + L_I + C,     dC/dtheta = 0
```

并用两个共享参数梯度 `g_D = grad L_D`、`g_I = grad L_I` 构造更新方向。实验要回答三个问题：

| 假设 | 内容 | 证据 |
|---|---|---|
| **H1 实现正确** | BGC 关闭时与官方一致；`joint` 模式（`g_D+g_I`）与 `original_total` 数值等价；BGC 打开不产生 NaN / 崩溃 | 单元测试、`joint` vs `original` 短跑对比、metrics.jsonl |
| **H2 机制有效** | 真实训练中 `g_D` 与 `g_I` 确实冲突；补偿可行且被触发；Adam 实际更新方向对两个目标同时下降的比例升高 | bias 监控指标 `BGC*`、`joint` vs `bgc` 对比 |
| **H3 质量不差/更好** | 在匹配步数、匹配 NFE 下，BGC 的 FID / DINO-FID(FDD) / FCD 不劣于（最好优于）baseline | 离线生成 + evaluate.py |

核心对照是 **`original_total`（BGC 关闭，科学 baseline）** 与 **`bgc δ=0.1`**；`joint` 既是
等价性控制，也是 H2 的“未补偿”对照（它同样计算并记录 `g_D/g_I`，但更新方向仍是 `g_D+g_I`）。

---

## 0.5 只有 1 张卡时怎么跑（RTX 5090 32GB 等）

如果服务器只有 1 张 GPU，**不要用 8 卡命令**；按本节缩放：

- 单设备模式：`num_gpus=1 training.dp.strategy=null`（不用 DDP/FSDP；FSDP 本就不支持 BGC）。
- 全局 batch 用 32：`dataset.batch_size=32 dataset.batch_gpu=32`。不要留 registry 默认的
  `batch_size=256`，否则单卡会变成 8 次梯度累积，一步耗时 ×8。
- 先跑 5k 步看机制/趋势（BGC 每步约 2× baseline），再决定是否加长；单卡 10k 步通常几小时量级。
- 单卡生成/评估：`bash scripts/bgc/eval_arm.sh <snap> <tag> 10000 1`。
- 启动器默认用 `${project_path}/env/bin/python`，若你的 venv 不在 `project_path/env`，建软链：
  `ln -s ../venv env`。

单卡冒烟（先决条件：raw ImageNet + `snapshots/sd_vae_ft_ema.pt` + 已抽 latents，抽取见 §1.3）：

```bash
bash scripts/bgc/run_arm.sh alphaflow-bgc-delta-01-latentspace-B-2 1 300 \
  training.dp.strategy=null dataset.batch_size=32 dataset.batch_gpu=32 \
  training.freqs.snapshot=300
```

如果 batch 32 在 32GB 卡上 OOM，降为 `dataset.batch_gpu=16 dataset.batch_size=32`
（会自动变成 2 次梯度累积，BGC 的 accumulator 支持累积）。

单卡下的结论定位：**arm 间相对比较有效，但不要拿短跑 FID 直接对标论文表格**（论文是
batch 256、400k 步）。机制结论（H2）和早期质量趋势（H3）是第一目标。

---

## 1. 服务器前置条件

### 1.1 代码与环境

```bash
git clone https://github.com/xirneJ/BAF.git BAF   # 或在你已有仓库里 git pull
cd BAF
git log --oneline -1                              # 应为实验方案对应的提交

conda env create -f environment.yml -p ./env      # 按 README；或使用你已配好的等效环境
conda activate ./env
python -c "import torch; print(torch.__version__, torch.cuda.device_count())"
```

国内服务器访问 HuggingFace 会超时，**必须设置镜像**（VAE/diffusers 的 config、后续指标检测器缓存都会走 HF）：

```bash
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$PWD/.cache/huggingface"
# 建议写进 ~/.bashrc，避免每次重开终端忘记
echo 'export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"' >> ~/.bashrc
```

要求：
- 8 卡单机（A100 / H100 均可；少于 8 卡见 §8 的缩放说明）。
- `torchrun`、`gpustat` 在 `PATH` 中（`configs/env/base.yaml` 的启动前命令会调用它们）。
- 服务器可访问外网，或 `TORCH_HOME` / `HF_HOME` 已缓存指标检测器（见 1.4）。

### 1.2 `configs/env/user.yaml`

`project_path` 必须是**本仓库根目录的绝对路径**（实验目录、输出、snapshot 都挂在这里）。
`configs/env/user.yaml` 已加入 `.gitignore`，创建它不会让 git 工作区变脏（启动器要求工作区干净）。

**所有数据/缓存都必须放在项目根目录下**（`/env`、`/.cache`、`/data`、`/snapshots`、
`/experiments`、`/wandb`、`/output` 已全部加入 `.gitignore`）。

> ⚠️ 不要手写“精简版” `user.yaml`：配置里有 `env.max_experiment_id`、`env.wandb_env_args`
> 等插值依赖，缺键会在 Hydra compose 阶段直接报 `InterpolationKeyError`。正确做法是从
> `user-example.yaml` 复制后只改路径：

```bash
cp configs/env/user-example.yaml configs/env/user.yaml
sed -i \
  -e 's#^user: .*#user: xyds25#' \
  -e 's#^project_path: .*#project_path: /home/xyds25/qiangchen/BAF#' \
  -e 's#^conda_init_bin_path: .*#conda_init_bin_path: ~#' \
  -e 's#^wandb_parent_dir: .*#wandb_parent_dir: ${env.project_path}/wandb#' \
  configs/env/user.yaml
cat configs/env/user.yaml
```

（`folder_datasets_path` / `cache_dir` / `dataset_stats_dir` / `latents_stats_dir` 在
`user-example.yaml` 里本来就默认落在 `${env.project_path}/...`，改完 `project_path` 即可。）

对应目录布局（`data/`、`snapshots/`、`env` 等都会被 git 忽略）：

```text
BAF/
├── data/
│   ├── imagenet/{train,val}/                     # ImageNet-1K raw
│   ├── imagenet_folder_1x256x256_sd_vae_fixed/          # 抽好的 SD-VAE latents
│   └── stats/                                    # FID/DINO/CLIP 参考统计缓存
├── snapshots/sd_vae_ft_ema.pt                    # VAE checkpoint
├── .cache/                                       # HF/TORCH_HOME 等缓存
├── experiments/                                  # 每次实验的独立目录（自动生成）
└── env -> ../venv                                # venv 软链（启动器默认 python_bin）
```

```bash
cd ~/qiangchen/BAF
mkdir -p data snapshots .cache experiments
ln -sfn ../venv env && ls env/bin/python

# 如果 ImageNet 已在别处，移到项目内（推荐，注意磁盘）：
# mv /path/to/imagenet data/imagenet
# 或者外部盘空间更大时用软链（.gitignore 已按无斜杠匹配，软链不会弄脏工作区）：
# ln -sfn /bigdisk/imagenet data/imagenet
```

磁盘需求（单卡全量）：raw ImageNet ≈ 150 GB，全量 latents ≈ 60–100 GB，加 checkpoint/缓存
建议项目根目录所在磁盘至少留 **300 GB**（`df -h ~`）。

### 1.3 数据

- ImageNet-1K 原始数据（`.../folder_datasets_path/imagenet/{train,val}`）：若还没有，
  `python scripts/data_scripts/prepare_imagenet.py --target_directory data/imagenet`
  （ImageNet 官方下载需人工授权，通常你已有现成数据）。
- 如果服务器上的 ImageNet 是 **class-folder 结构**（`train/<wnid>/*.JPEG`，例如只读挂载盘），
  而你的项目盘放不下 150G 原始数据，可以用脚本生成一份“扁平视图”（图片软链 + 同名
  `.meta.json`，不复制图片）：

  ```bash
  python scripts/bgc/prepare_flat_imagenet.py \
    --raw /mnt/win/data/imagenet --out data/imagenet_flat --per-class 100
  # data/imagenet_flat/train/ 下会得到 100k 图片软链 + 100k meta（约几百 MB）
  ```

  之后抽 latents / 训练时把 `dataset.src` 指向 `data/imagenet_flat/train/`；不需要 val 时
  用 `subset=train dataset.src_val=null`。
- **注意**：有些现成数据集的“扁平文件”其实是指向原始目录的软链，原始目录被删后就是坏链
  （`find <dir> -xtype l` 可查）。坏链会导致抽 latents 时每个 batch 读图失败、最终没有输出，
  必须换成真实可读的数据源。
- VAE checkpoint：把 `sd_vae_ft_ema.pt` 放到 `${project_path}/snapshots/sd_vae_ft_ema.pt`
  （与原仓库 README 一致，可从 HF `snap-research/alphaflow` 下载）。
- **SD-VAE latents**：第一次 launch 会自动执行 pre-extraction（把 ImageNet 编码成
  `.../imagenet_folder_1x256x256_sd_vae_fixed/`，耗时较长）。完成一次后，之后所有 arm 都加
  `SKIP_LATENTS=1`（或手动 `pre_extract_latents.cmd.ignore=true`）跳过。

  注意：抽取脚本的默认 `tmp_dir=/lssd/tmp`，若该目录不存在/不可写会失败。自动抽取时加
  override：`+pre_extract_latents.cmd.kwargs.tmp_dir=/tmp`。也可以手动抽取，便于观察进度：

  ```bash
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  torchrun --max-restarts=1 --nproc_per_node=1 scripts/data_scripts/extract_latents.py \
    alphaflow-256x256-b256-ditb2-sdvae-base-folder \
    dst=${folder_datasets_path}/imagenet_folder_1x256x256_sd_vae_fixed \
    dataset.resolution=[1,256,256] dataset.batch_gpu=32 \
    dataset.random_offset=false dataset.shuffle=false \
    dataset.print_exceptions=true dataset.print_traceback=true \
    save_metadata=true tmp_dir=/tmp \
    hydra.run.dir=/tmp/hydra_extract hydra.output_subdir=null \
    hydra/job_logging=disabled hydra/hydra_logging=disabled
  ```

  1×RTX 5090 上全量 ImageNet（128 万训练图）约数小时（视 VAE 编码吞吐，通常 5–10 小时）；
  之后训练都加 `SKIP_LATENTS=1`。若只想先跑小规模 pilot、不想等全量抽取：可以先用
  10% 子集（约 10 万图，1 小时左右）单独抽到一个**不同的 dst**（例如
  `imagenet_sub100k_1x256x256_sd_vae_fixed`，避免 `.done` 标记污染全量目录），训练时同时
  override `dataset.src=<subset_dst>/train/ dataset.src_val=<subset_dst>/val/`。
  subset 目录可用软链构造（图片 + 对应 `.meta.json` 一起链）。

### 1.4 指标检测器与参考统计

`evaluate.py` 首次运行会自动下载：
- FID: `nvlabs-fi-cdn.nvidia.com/.../inception-2015-12-05.pt`
- DINO-FID(FDD): `torch.hub` 的 `dinov2_vitl14`
- FCD: OpenAI CLIP `ViT-B/32`

若服务器无外网，请提前在可联网机器预热 `TORCH_HOME`、`HF_HOME`（即 `env.cache_dir`）后拷贝。
ImageNet 参考特征统计每次评估时从 `dataset_stats_dir` 读取/计算（首次较慢，之后有缓存）。

### 1.5 快速自检（不训练）

> 直接跑仓库里的 `scripts/*.py`、`infra/launch.py` 时，Python 的 `sys.path[0]` 是脚本所在目录，
> 因此需要把仓库根目录加进 `PYTHONPATH`，否则会报 `ModuleNotFoundError: No module named 'src'`。
> `scripts/bgc/run_arm.sh`、`eval_arm.sh` 已经内置该设置；手动执行其他脚本时先 `export PYTHONPATH=$PWD`。

```bash
# 1) BGC 单元测试：应为 36 passed（35 个单测 + 1 个两进程 Gloo 测试）
python -m pytest tests/test_gradient_compensation.py tests/test_gradient_compensation_distributed.py -q

# 2) Hydra 配置组合自检：只打印训练命令，不占卡、不写实验目录
python infra/launch.py alphaflow-bgc-delta-01-latentspace-B-2 print_only=true \
  num_gpus=8 training.max_steps=10000 wandb.enabled=false

# 3) GPU 可见性
python -c "import torch; print(torch.cuda.device_count())"
nvidia-smi
```

启动器的硬性要求：**git 工作区必须干净**（否则 `create_project_dir` 拒绝创建实验目录）。
如需强制忽略：加 `ignore_uncommited_changes=true`（不建议用于正式实验）。

---

## 2. 实验矩阵

registry 中已存在的 arm（`infra/experiments/experiments-alphaflow.yaml`）：

| 用途 | 实验名 | 说明 |
|---|---|---|
| 科学 baseline | `alphaflow-original-total-latentspace-B-2` | BGC 关闭，原始 `L_total` backward |
| 等价性/机制对照 | `alphaflow-joint-latentspace-B-2` | BGC 打开但 `mode=joint`，更新方向 `g_D+g_I` |
| **主实验** | `alphaflow-bgc-delta-01-latentspace-B-2` | `lower_bound`，δ=0.1 |
| δ 敏感性 | `alphaflow-bgc-delta-001-latentspace-B-2` | δ=0.01 |
| δ 敏感性 | `alphaflow-bgc-delta-05-latentspace-B-2` | δ=0.5 |
| 旧策略消融 | `alphaflow-bgc-midpoint-latentspace-B-2` | midpoint 补偿 |

所有 arm 共享：DiT-B/2（12 blocks, dim 768, 12 heads）、SD-VAE latent 256²、batch 256
（32/GPU×8）、Adam lr 1e-4 / betas(0.9,0.95) / wd 0、grad clip 16、EMA、sigmoid alpha
schedule（1→0 over 400k）、`ratio_fm=0.5`、`dropout=0`、`sync_ddp=true`、
`monitor_actual_update=true`、`actual_update_freq=100`。

### 分阶段执行（按算力预算从低到高）

| 阶段 | 目的 | arm | 步数 | 评估 | 估算耗时（8×GPU） |
|---|---|---|---|---|---|
| **S0** 冒烟+等价性 | 管线/代码/数值正确 | `bgc-d01`, `original_total`, `joint` | 300–500 | 不生成，只对比 snapshot | 首次含 latents 抽取 + ~1h |
| **S1** 机制信号 | H2 + 早期质量信号 | `original_total`, `joint`, `bgc-d001`, `bgc-d01` | 10k | 10k: FID10k @ NFE1/2 | ~1–2 天 |
| **S2** 确认 | H3 | `original_total`, `bgc-d01`（可选 + `joint`） | 50k | 25k/50k: FID/DINO-FID/FCD 50k @ NFE1/2 | ~3–5 天 |
| **S3** 论文尺度 | 最终结论 | `original_total` vs 最优 δ | 400k（registry 默认） | 200k/400k 全套指标 | ~2–4 周 |

S1 若预算紧张可只跑 `original_total` + `bgc-d01` + 可选 `joint`；H2 的机制结论依赖 `joint` 作为
“未补偿对照”，建议保留。

耗时估算方法：S0 的 300 步 run 会打印 `iter/sec`。BGC 每步约 **2.0–2.3×** baseline
（两次 backward + 每参数 all-reduce + 每 100 步一次额外 forward）。用
`总耗时 ≈ 步数 × baseline_秒/步 × 2.2` 估算 BGC arm。

### 可选补充实验（有卡再加）

- δ 扫描：`bgc-delta-001` / `bgc-delta-05` 与 δ=0.1 同设 10k，比较冲突解决率与 FID。
- `midpoint` vs `lower_bound`：验证 lower_bound 在近正交区域更稳（BGC.md §2）。
- **冲突门控**（新选项，默认关闭）：`loss.gradient_compensation.max_abs_cosine=0.7`，
  只在 `|cos(g_D,g_I)| < 0.7` 的温和冲突时补偿，近反向步回退 `g_D+g_I`。动机见
  [BGC_RESULTS_PILOT5K.md](BGC_RESULTS_PILOT5K.md) 的强冲突代价分析。
  一键脚本：`bash scripts/bgc/run_gated_ablation.sh 0.7 0.5`
- **进度保护补偿**（新策略，默认关闭）：
  `loss.gradient_compensation.strategy=progress_guard` +
  `loss.gradient_compensation.progress_floor=0.5`。它只在存在 λ 使
  `g_D·d_total ≥ κ·||g_D||²` 且 `g_I·d_total ≥ κ·||g_I||²` 时才补偿，否则回退
  `g_D+g_I`；从构造上同时避免“近反向时牺牲主目标”和“无差别补偿”。
  通用单 arm 脚本（训练 + NFE1/2 评估 + 汇总一气呵成）：
  ```bash
  nohup bash scripts/bgc/run_ablation_arm.sh pg05 20000 \
    loss.gradient_compensation.strategy=progress_guard \
    loss.gradient_compensation.progress_floor=0.5 \
    > data/logs/pg05.log 2>&1 &
  ```
- 2-NFE consistency sampling 数字：`eval_arm.sh` 默认是 2-step ODE；如需和论文
  `enable_consistency_sampling=true` 对表，可在生成命令里追加该 override。

---

## 3. 逐步命令

以下命令都假设在仓库根目录、`configs/env/user.yaml` 已配置、conda env 已激活。
`scripts/bgc/run_arm.sh` 会把实验放进 `${env.project_path}/experiments/<id>-<desc>/`，
并在其中保存代码副本、合并后的 `experiment_config.yaml` 和 `training_cmd.sh`。

### S0a：第一次运行（8 卡，抽取 latents + BGC 冒烟 300 步）

```bash
bash scripts/bgc/run_arm.sh alphaflow-bgc-delta-01-latentspace-B-2 8 300 \
  training.freqs.snapshot=300
```

检查：
- 不报错、显存稳定（`nvidia-smi`；BGC 显存约为 baseline 的 1.1–1.3×）；
- `experiments/<id>-.../output/metrics.jsonl` 中存在 `Loss/train_BGC/*`；
- `experiments/<id>-.../output/snapshot-00000300.pt` 存在；
- 日志中 `update_skipped`、`nonfinite` 为 0（或接近 0）。

### S0b：等价性 gate（8 卡，500 步 × 2 arm）

```bash
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh alphaflow-original-total-latentspace-B-2 8 500 \
  training.freqs.snapshot=500
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh alphaflow-joint-latentspace-B-2 8 500 \
  training.freqs.snapshot=500
```

用各自实验目录里的 snapshot 对比（第二个脚本参数换成实际路径）：

```bash
python scripts/bgc/compare_snapshots.py \
  experiments/<idA>-.../output/snapshot-00000500.pt \
  experiments/<idB>-.../output/snapshot-00000500.pt \
  --state both --atol 1e-5 --rtol 1e-4
```

期望输出 `EQUIVALENCE PASS`。若只是接近但略超阈值（浮点求和顺序不同导致），先看 loss 曲线
是否一致（`summarize_metrics.py --compare`），再适当放宽容差；数量级异常（>1e-2）则视为 bug。

### S1：机制信号（8 卡，10k 步 × 4 arm）

```bash
for EXP in alphaflow-original-total-latentspace-B-2 \
           alphaflow-joint-latentspace-B-2 \
           alphaflow-bgc-delta-001-latentspace-B-2 \
           alphaflow-bgc-delta-01-latentspace-B-2; do
  SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$EXP" 8 10000 \
    training.freqs.snapshot=5000
done
```

10k 步后离线评估（10k 样本，NFE1/2）：

```bash
for EXP in original-total joint bgc-d001 bgc-d01; do
  SNAP=$(ls -t experiments/*${EXP}*/output/snapshot-00010000.pt | head -1)
  SKIP_IF_EXISTS=1 bash scripts/bgc/eval_arm.sh "$SNAP" "s1-${EXP}-10k" 10000 8
done
```

分析机制指标：

```bash
python scripts/bgc/summarize_metrics.py \
  experiments/*bgc-d01*/output/metrics.jsonl \
  experiments/*joint*/output/metrics.jsonl \
  --keys 'BGC|Progress' --tail 3
```

### S2：确认（8 卡，50k 步 × 2 arm，评估 25k/50k）

```bash
for EXP in alphaflow-original-total-latentspace-B-2 alphaflow-bgc-delta-01-latentspace-B-2; do
  SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$EXP" 8 50000 \
    training.freqs.snapshot=25000
done

# 50k 步 done-snapshot 与 25k snapshot 都评估（50k 样本）
for EXP in original-total bgc-d01; do
  for STEP in 00025000 00050000; do
    SNAP=$(ls -t experiments/*${EXP}*/output/snapshot-${STEP}.pt | head -1)
    SKIP_IF_EXISTS=1 bash scripts/bgc/eval_arm.sh "$SNAP" "s2-${EXP}-${STEP}" 50000 8
  done
done
```

> 生成 50k 样本 × 2 NFE × 每个 arm 需要一定时间；先用 10k 样本（`fid10k_full`）看趋势，
> 确认有信号再跑 50k。

### S3：论文尺度（400k）

```bash
# baseline
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh alphaflow-original-total-latentspace-B-2 8 400000
# 最优 BGC arm（由 S1/S2 决定，默认 δ=0.1）
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh alphaflow-bgc-delta-01-latentspace-B-2 8 400000

# 最终评估：done snapshot（400k），50k 样本，NFE1/NFE2
SNAP=$(ls -t experiments/*bgc-d01*/output/snapshot-*.pt | head -1)
SKIP_IF_EXISTS=1 OUT_ROOT=data/generate/bgc-final bash scripts/bgc/eval_arm.sh "$SNAP" bgc-d01-400k 50000 8
```

与官方 B/2 表格对照可验证管线：`alphaflow-B-2`（NFE1 FID 40.2、NFE2 FID 37.1）。
你复现出的 baseline 应接近这些数量级；BGC 与 baseline 的相对差异才是本分支的结论。

---

## 4. 复现性与续跑

- 每个 arm 的运行目录是 `experiments/<4位id>-<dataset>-<desc>-<git>[-dirty]/`，其中：
  - `experiment_config.yaml`：本次运行的完整合并配置（含所有 override）；
  - `training_cmd.sh`：可原样重跑/续跑的训练命令；
  - `output/`：`metrics.jsonl`、`log.txt`、`snapshot-*.pt`、`metric-*.jsonl`。
- **续跑**：进入原实验目录执行保存的命令即可（`ResumeConfig` 会自动找最新 snapshot）：

  ```bash
  cd experiments/<id>-...
  bash training_cmd.sh
  ```

  不要用同名 experiment 重新 `run_arm.sh`：启动器会给新 id、建新目录、从头训练。
- 记录每个 arm 的 `experiments/<id>` 路径和 git commit（`experiment_config.yaml` 里的
  `git_hash`），写进结果表。

---

## 5. 指标与日志

### 5.1 训练期本地指标（无需 wandb）

每次 `training.freqs.loss_train_commit`（默认 10）追加一行到
`<experiment>/output/metrics.jsonl`（由本次提交新增的
`logging_utils.maybe_log_metrics_local` 写入），关键字段：

| 字段 | 含义 |
|---|---|
| `Loss/train_total`, `Loss/train_trajectory_FM`, `Loss/train_trajectory_consistency` | 原始目标与分解项 |
| `Loss/train_direction_consistency`, `Loss/train_interval_consistency` | `L_D`、`L_I`（与 BGC 梯度严格对应） |
| `Loss/train_BGC/gd_dot_gi`, `gradient_cosine` | 冲突强度/方向 |
| `Loss/train_BGC/lambda_d`, `lambda_i` | 实际使用的补偿系数（应落在可行区间） |
| `Loss/train_BGC/conflict`, `coefficients_feasible`, `compensation_applied`, `compensation_infeasible`, `fallback_to_original`, `nonfinite`, `update_skipped` | 单步事件 |
| `Loss/train_BGC_monitor/*_rate` | 累计比例：冲突率、触发率、成功率、回退率、跳过率 |
| `Loss/train_BGC_Adam/gd_dot_delta_theta`, `gi_dot_delta_theta`, `both_negative`, `both_negative_rate` | Adam 真实更新是否同时下降两个目标（每 100 步） |
| `Loss/train_BGC_StepLoss/pre_*`, `post_*`, `*_delta`, `both_decreased` | 同 batch 上更新前后目标变化 |
| `Progress/lr`, `Progress/alpha`, `Progress/ratio_fm` | 训练进度 |

baseline arm 没有 `BGC*` 字段（不计算 `g_D/g_I`），因此 H2 的对比用 `joint` vs `bgc`。
如需 wandb，`wandb.enabled=true` 即可，本地 JSONL 仍会写入。

### 5.2 离线评估指标

`scripts/bgc/eval_arm.sh` 对每个 checkpoint 生成 10k/50k 样本并调用 `evaluate.py`：
- `fid*_full`：FID（Inception）；
- `dinofid*_full`：DINOv2 FID，即论文的 FDD；
- `fcd*_full`：CLIP FCD；
- NFE1 / NFE2 分别计算，结果写入 `<gen_dir>/metrics.json` 与 stdout JSONL。

默认用 EMA 权重（`ckpt.use_ema=true`），两个 arm 必须一致。

---

## 6. 成功判据

### H1（必须通过，否则先修代码）

- `pytest tests/test_gradient_compensation*.py -q`：36 passed。
- S0 冒烟：无异常、无 NaN、`metrics.jsonl` 有 BGC 字段、snapshot 正常保存。
- `compare_snapshots.py` 对 `joint` vs `original_total`：`EQUIVALENCE PASS`
  （或 loss 曲线逐点一致且差异仅为浮点量级）。

### H2（机制可行性）

- `conflict_rate > 0` 且可报告（说明 `g_D,g_I` 确实冲突，BGC 不是空转）。
- `compensation_success_rate`（= applied / conflict）高；`fallback_rate` 低；
  可行性失败集中在 |cos|→1 的极少数步（与 BGC.md §4 的阈值表一致）。
- `update_skipped_rate`（nonfinite）≈ 0。
- **`bgc` 的 `both_negative_rate` 显著高于 `joint`**（同一步数窗口、同 8 卡、同 seed）；
  同理 `BGC_StepLoss/both_decreased` 更高。这是“补偿让 Adam 真实更新更常同时下降两个目标”的直接证据。

### H3（质量可行性）

在匹配步数、匹配 NFE 下（单 seed 时，50k 样本的 FID 波动约 ±0.2–0.5，短跑更大）：

- NFE1 FID：`bgc ≤ original_total`（至少不劣化，方向改善）；
- NFE2 FID：`bgc ≤ original_total + 0.2`；
- DINO-FID(FDD)、FCD 方向一致，无系统性退化；
- 训练稳定性指标不劣化：没有 `update_skipped` 尖峰、grad norm/参数更新范数在 baseline 量级。

若 S1/S2 显示不满足 H2，或 H3 明显退化，则本版本 BGC 在该设置下**不可行**；应报告负结果，
并按 BGC.md §8 的方向迭代（例如：补偿只作用于部分层/时间步、改 δ、去掉 adaptive weight 的耦合、
检查 Adam 归一化后的方向等），而不是直接跑 400k。

---

## 7. 结果表模板

```
| arm | steps | NFE | FID↓ | DINO-FID(FDD)↓ | FCD↓ | conflict_rate | comp_success | both_neg_rate | 备注 |
|-----|------:|----:|-----:|---------------:|-----:|--------------:|-------------:|--------------:|------|
| original_total | 10000 | 1 | | | | - | - | - | |
| joint          | 10000 | 1 | | | | | - | | |
| bgc δ=0.01     | 10000 | 1 | | | | | | | |
| bgc δ=0.1      | 10000 | 1 | | | | | | | |
...
```

---

## 8. 算力缩放与注意事项

- **GPU 数不是 8**：`run_arm.sh` 的 `num_gpus` 会同时改变全局 batch（`batch_gpu=32` 不变，
  因此 batch_size = 32×num_gpus）和 `batch_size` 配置。同一对比内所有 arm 用**相同** GPU 数。
  若显存不足（BGC 双 backward + 全部梯度保留）：把 `dataset.batch_gpu=16` 并相应
  `dataset.batch_size=16×num_gpus` 传入 override，`num_accum_rounds=1`。
- **BGC 与 FSDP 不兼容**（代码显式拒绝）。必须用 DDP（8 卡默认）或单卡。
- **耗时**：BGC ≈ 2.0–2.3× baseline；每个 monitor 步多一个 forward（`actual_update_freq=100`，
  可用 `loss.gradient_compensation.actual_update_freq=...` 调整；设为 0 可关闭 monitor 开销）。
- **磁盘**：每个 snapshot 约 2GB（net+ema+optimizer），`snapshot_latest` 默认已改为每 2000 步
  （脚本内 override）；正式 400k 运行可设为 5000 并确保剩余空间。
- **不要改动**：数据、batch、seed、alpha schedule、优化器、EMA、评测 NFE/sigma_noise。
  这些是 arm 间唯一可比的前提。
- **单 seed**：结论按“方向 + 幅度”解读；若差异接近噪声，补第二个 seed（seed 通过
  `training.seed=<x>` override）。
- 训练期不跑 in-training FID（脚本默认关闭），避免和训练抢卡/污染时间线；全部离线评估。

---

## 9. 本次提交新增的实验工具

| 文件 | 作用 |
|---|---|
| `src/utils/logging_utils.py` | `maybe_log_metrics_local`：无 wandb 时写 `metrics.jsonl` |
| `src/train.py` | 每个 logging step 调用本地 JSONL 日志（含 BGC 诊断） |
| `scripts/bgc/run_arm.sh` | 单 arm 启动器（自动关闭昂贵 in-training 评估、支持 `SKIP_LATENTS`） |
| `scripts/bgc/eval_arm.sh` | 单 checkpoint 的 1/2-NFE 生成 + FID/DINO-FID/FCD 评估；结果另存 `data/results/` |
| `scripts/bgc/compare_snapshots.py` | snapshot 数值对比（joint vs original 等价性 gate） |
| `scripts/bgc/summarize_metrics.py` | metrics.jsonl 汇总/跨 run 对比（BGC 比例、loss 曲线） |
| `scripts/bgc/prepare_flat_imagenet.py` | 由 class-folder 原始数据生成扁平视图（软链 + `.meta.json`） |
| `scripts/bgc/run_gated_ablation.sh` | 冲突门控消融（默认 gate 0.7 / 0.5，自动训练+评估） |
| `scripts/bgc/run_ablation_arm.sh` | 通用单 arm 消融（任意 override）+ 自动评估 + 汇总 |
| `scripts/bgc/run_b2_stage.sh` | DiT-B/2 阶段（需 GPU ≥14GB，自动等待） |
| `scripts/bgc/collect_fid.py` | 汇总所有 metrics.json；`--markdown` 输出 arm×NFE 对比表 |
| `scripts/bgc/analyze_gradient_tradeoff.py` | **离线**分析：用记录的 gd/gi/dot 模拟 lower_bound / gate / progress_guard 的一阶进度 |
| `scripts/bgc/report_status.sh` | 一条命令打印 GPU/磁盘/实验/BGC 机制/梯度权衡/FID 全局状态 |
