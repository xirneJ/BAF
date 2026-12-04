# Official α-Flow 基线核查（R2）

> 当前状态更新：评估与生成层已恢复为原版 `scripts/evaluate.py` / metrics。
> `fid_guard` 相关代码仍保留，但不在 active evaluation 路径。
> 本文件中的 FID guard 命令属于旧工程记录，不能直接用于当前原版评估层。

状态：只读核查和命令准备。本轮未访问训练服务器，未启动训练，未占用 GPU。

## 1. 结论

找到真正的官方 α-Flow B/2 checkpoint：

```text
旧服务器：
/home/xyds25/qiangchen/AFP/snapshots/alphaflow-B-2.pt

新服务器：
当前没有该文件，需要后续授权传输
```

## 2. checkpoint 信息

```text
文件：alphaflow-B-2.pt
大小：860,015,279 bytes
SHA256：061b89090bfdc966cd94d2716354bf6762a1f13ca0a02e12c190a18b97ba115d
内容键：ema, cfg
```

模型配置：

```text
cfg.git_hash: 430b4dc
cfg.desc: alphaflow-sigmoid-latentspace-B-2
cfg.experiment_id_str: 0004
cfg.num_gpus: 8
cfg.training.max_steps: 400000

model.arch: dit
model.dim: 768
model.num_blocks: 12
model.num_heads: 12
model.tokenizer.resolution: [1, 2, 2]
model.sigma_data: 1.0
```

来源证据：

```text
AFP/README.md
  alphaflow-B-2.pt 来自 snap-research/alphaflow

官方下载地址：
https://huggingface.co/snap-research/alphaflow/resolve/main/alphaflow-B-2.pt?download=true

AFP/scripts/make_finetune_snapshot.py
  从 alphaflow-B-2.pt 生成 alphaflow-B-2-finetune-init.pt

AFP/docs/STAGE3_RESULTS_3K.md
  “起点：snapshots/alphaflow-B-2-finetune-init.pt（released B/2 velocity checkpoint，统一初始化）”
```

训练状态：

```text
alphaflow-B-2.pt:
  keys = ema, cfg
  没有 stats
  没有 optimizer
  没有 rng_protocol_state
  没有 budget_state
  没有 BGC 参数/状态
```

结论：

```text
这是官方 released AlphaFlow B/2 checkpoint
不是 BGC 训练产物
不是 0012 source checkpoint
```

## 3. 与 0012 的区别

0012 source checkpoint：

```text
sha256 06173b9e...
source_checkpoint_id null
cur_step 1
delta_d/delta_i 0.1
```

它和官方 base 的 EMA 差异：

```text
relative_l2_mean 0.373
max_abs_diff_max 4.166
```

因此 0012 不是官方 base，不能作为 Official 基线。

## 4. 与当前 Dev FID guard 的兼容性

可以直接复用当前生成/评估链路，但需要两个工程前提：

```text
1. 把 alphaflow-B-2.pt 复制到新服务器
2. 生成时把 checkpoint 内嵌的旧 VAE 路径覆盖为新服务器路径
```

原因：

```text
官方 checkpoint 的 cfg.model.autoencoder_ckpt.snapshot_path
指向旧服务器的 snapshots/sd_vae_ft_ema.pt
```

生成使用：

```text
ckpt.cfg_overwrites.model.autoencoder_ckpt.snapshot_path
```

Dev FID guard 本身支持：

```text
- 已确定的 Dev 5000 split
- 固定的 Dev reference
- 相同 Inception detector
- NFE1
- 评估 seed=0 / frame seed=1
- 相同的 recflow 生成参数
```

## 5. 官方 checkpoint Dev FID 命令（本轮不执行）

假设官方 checkpoint 已复制到：

```text
/home/sliu/qiangchen/BAF/snapshots/alphaflow-B-2.pt
```

### 5.1 生成 5k Dev 样本

```bash
cd /home/sliu/qiangchen/BAF
source /home/sliu/meanflow/bin/activate
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1

CKPT="$PWD/snapshots/alphaflow-B-2.pt"
GEN_DIR="$PWD/data/generate/dev-official-B2-5k-nfe1"
VAE="$PWD/snapshots/sd_vae_ft_ema.pt"

rm -rf "$GEN_DIR"
mkdir -p "$GEN_DIR"

torchrun --max-restarts=0 --standalone --nproc-per-node=2 scripts/generate.py \
  ckpt.snapshot_path="$CKPT" \
  "+ckpt.cfg_overwrites.model.autoencoder_ckpt.snapshot_path=$VAE" \
  output_dir="$GEN_DIR" \
  seeds=0-4999 \
  batch_size=8 \
  sampling=recflow \
  sampling.sigma_noise=1 \
  sampling.num_steps=1 \
  sampling.enable_trajectory_sampling=true
```

### 5.2 计算 Dev FID

```bash
cd /home/sliu/qiangchen/BAF
source /home/sliu/meanflow/bin/activate
export PYTHONPATH="$PWD"

mkdir -p "$PWD/data/results"

CKPT="$PWD/snapshots/alphaflow-B-2.pt"
GEN_DIR="$PWD/data/generate/dev-official-B2-5k-nfe1"
SHA=$(sha256sum "$CKPT" | awk '{print $1}')
CODE=$(git rev-parse --short HEAD)

torchrun --max-restarts=0 --standalone --nproc-per-node=2 scripts/evaluate.py \
  ckpt.snapshot_path="$CKPT" \
  "metrics=[fid5k_full]" \
  "dataset.src=$PWD/data/imagenet_val_flat" \
  "dataset.src_val=null" \
  "dataset.resolution=[1,256,256]" \
  "gen_dataset.src=$GEN_DIR" \
  "gen_dataset.src_val=null" \
  "gen_dataset.resolution=[1,256,256]" \
  "gen_dataset.label_shape=[]" \
  fid_guard.enabled=true \
  fid_guard.split=dev \
  fid_guard.config_id=official-alphaflow-B2 \
  fid_guard.checkpoint_id=official-alphaflow-B2 \
  fid_guard.checkpoint_sha256="$SHA" \
  fid_guard.nfe=1 \
  fid_guard.eval_seed=0 \
  fid_guard.frame_seed=1 \
  fid_guard.detector_id=inception \
  fid_guard.preprocess_id=rearrange_videos_v1 \
  fid_guard.code_version="$CODE" \
  fid_guard.dev_reference="$PWD/data/stats/bgc-dev-5k-inception-2015-12-05-stat-mean_cov.pkl" \
  fid_guard.final_reference="$PWD/data/stats/bgc-final-30k-inception-2015-12-05-stat-mean_cov.pkl" \
  fid_guard.manifest_path="$PWD/data/results/dev-official-B2-fid-guard.json" \
  "save_path=$GEN_DIR/metrics.json"
```

## 6. 三组公平对照前置条件

### Official α-Flow

```text
使用 alphaflow-B-2.pt 直接评价，不训练
必须和 No-BGC/BGC 使用同一 Dev 5k、同一 reference、同一 detector、同一 NFE1/2/4、同一生成 seed
```

### No-BGC α-Flow

```text
从同一官方 checkpoint 初始化
使用原版 alphaflow 训练目标
关闭 gradient_compensation
与 BGC 使用相同数据、seed、batch、world_size、预算
```

仓库已有配置名：

```text
alphaflow-original-total-latentspace-B-2
  loss.gradient_compensation.enabled=false
```

### BGC α-Flow

```text
从同一官方 checkpoint 初始化
使用当前 BGC 研究定义
不改变冻结的 BGC 数学定义和实验矩阵
```

## 7. 仍缺的前置条件

```text
1. 官方 checkpoint 尚未复制到新服务器
2. BGC/No-BGC 训练尚未确定共同初始化方式
   从 raw base 初始化需要 whole_state=false
3. P1 delta、N_main/N_pre/N_post 未冻结
4. batch_size/batch_gpu/num_accum_rounds/world_size 未冻结
5. CUDA-era RNG checkpoint 无法 resume，P1/P2/P3 中断恢复前必须修复
6. 官方 checkpoint 的 Dev FID 本轮未执行
7. Final canonical 图片尚未最终确认
   注意：Final canonical 不是 P1 启动阻塞项；P1 使用 Dev。
   它只阻塞最终 Final 评价。
```

## 8. Final canonical 的阶段归属

```text
P1 使用 Dev，不使用 Final
Final canonical 不影响 P1 启动
Final canonical / Final reference 必须在最终 Final 评价前解决
```

## 9. cfg 逐字段 diff 的服务器命令

已在旧服务器实际执行，结果：

```text
NUM_DIFFERENCES 0
EMA_NET_EQUAL True
```

即：

```text
alphaflow-B-2.pt 与 alphaflow-B-2-finetune-init.pt 的 cfg 逐字段完全一致
两者 EMA 权重与 finetune-init 的 net 权重逐 tensor 一致
```

因此可确认：

```text
finetune-init 只增加了 net 副本
没有 cfg 差异导致训练/生成语义不同
```

该命令只读，不训练，不修改 checkpoint。  
本轮已在旧服务器执行一次；如需复现，命令如下：

```text
见上文 diff 脚本
```

## 10. 实际测得的官方 Dev FID（5k，NFE1）

`[official-weight-equivalent Dev FID, finetune-init checkpoint]`

新服务器没有 `alphaflow-B-2.pt` 原文件，只有权重等价的
`alphaflow-B-2-finetune-init.pt`；其 net/ema 与官方 EMA 逐 tensor 相等，
cfg diff 为 0。因此本轮使用 finetune-init 作为 **权重等价替代文件**完成实测。

生成：

```text
checkpoint: snapshots/alphaflow-B-2-finetune-init.pt
output: data/generate/dev-official-B2-5k-nfe1-finetune
samples: 5000
seeds: 0-4999
sampling: recflow
sigma_noise: 1
num_steps: 1
enable_trajectory_sampling: true
VAE: snapshots/sd_vae_ft_ema.pt
HF_HUB_OFFLINE=1
```

评价：

```text
metrics: [fid5k_full]
Dev reference: data/stats/bgc-dev-5k-inception-2015-12-05-stat-mean_cov.pkl
dataset: data/imagenet_val_flat
fid_guard: dev / nfe=1 / eval_seed=0 / frame_seed=1
```

结果：

```text
fid5k_full = 49.11650959616504
```

记录文件：

```text
data/generate/dev-official-B2-5k-nfe1-finetune/metrics.json
data/results/dev-official-B2-finetune-fid-guard.json
```

限制：

```text
本轮使用的是权重等价的 finetune-init 文件，不是 alphaflow-B-2.pt 原文件
sigma_noise=1 是此前官方命令的设置；sigma_noise=0 的正式冻结仍未决定
```

正式对照前仍应把原始 `alphaflow-B-2.pt` 放入新服务器，并用同一协议复跑一次。

```bash
cd /home/xyds25/qiangchen/BAF
/home/xyds25/qiangchen/BAF/env/bin/python - <<'PY'
import json
import torch
from omegaconf import OmegaConf

A = '/home/xyds25/qiangchen/AFP/snapshots/alphaflow-B-2.pt'
B = '/home/xyds25/qiangchen/AFP/snapshots/alphaflow-B-2-finetune-init.pt'

a = torch.load(A, map_location='cpu', weights_only=False)
b = torch.load(B, map_location='cpu', weights_only=False)
ca = OmegaConf.to_container(OmegaConf.create(a['cfg']), resolve=False)
cb = OmegaConf.to_container(OmegaConf.create(b['cfg']), resolve=False)

differences = []

def walk(x, y, path=''):
    if type(x) is not type(y):
        differences.append(('TYPE', path, type(x).__name__, type(y).__name__))
        return
    if isinstance(x, dict):
        for key in sorted(set(x) | set(y)):
            child = f'{path}/{key}'
            if key not in x:
                differences.append(('ONLY_B', child, None, y[key]))
            elif key not in y:
                differences.append(('ONLY_A', child, x[key], None))
            else:
                walk(x[key], y[key], child)
    elif isinstance(x, list):
        if len(x) != len(y):
            differences.append(('LEN', path, len(x), len(y)))
        for index, (xx, yy) in enumerate(zip(x, y)):
            walk(xx, yy, f'{path}/{index}')
    elif x != y:
        differences.append(('VALUE', path, x, y))

walk(ca, cb)
print('NUM_DIFFERENCES', len(differences))
for item in differences:
    print(json.dumps(item, ensure_ascii=False, default=str))

# 额外核对参数
if a.get('ema') is not None and b.get('net') is not None:
    print('NET_EQ_BASE_EMA', all(torch.equal(a['ema'][k], b['net'][k]) for k in a['ema'] if hasattr(a['ema'][k], 'shape') and k in b['net']))
PY
```
