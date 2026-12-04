# sigma_noise 专项审查（R2）

状态：**源码审查完成；数值选择仍待决策；不得把任何值冻结。**

## 1. 结论

当前存在三个不同来源：

```text
recflow 配置默认：       sigma_noise = 2.0
AlphaFlow 实验覆盖：     sigma_noise = 1.0
方案三文档曾记录：       sigma_noise = 0
```

源码支持：

```text
sigma_noise 是 recflow 初始 latent 的噪声尺度
NFE=1 时仍然影响生成结果
eps 是采样时间端点偏移，不是噪声尺度
```

因此：

```text
不能因为官方旧命令使用 1，就自动把方案三冻结为 1
不能因为 recflow 默认是 2.0，就推断 2.0 是官方协议
不能因为方案三文档写过 0，就认为 0 已由源码确认
```

---

## 2. 数学定义

### 2.1 recflow 初始 latent

源码：

```text
src/inference.py:259-268  init_traj_start_latent
```

```python
elif sampling_cfg.name == 'recflow':
    return (1.0 - t) * videos_init + sampling_cfg.sigma_noise * t * noise
```

当前生成配置：

```text
real_init = false
videos_init = 0
```

因此 NFE=1 时，t_steps 为：

```text
[1 - eps, 0]
```

初始 latent：

```text
x_start = sigma_noise * (1 - eps) * noise
```

结论：

```text
sigma_noise 直接缩放初始噪声
NFE=1 时仍然影响生成结果
eps 只改变初始 time 端点
```

### 2.2 eps 与 sigma_noise 的区别

源码：

```text
src/inference.py:230-235  compute_t_steps
```

```python
delta_t = (1 - sampling.eps) / num_steps
t_steps = step_numbers * delta_t
```

因此：

```text
eps: 采样时间端点偏移，默认 0.0
sigma_noise: 初始噪声尺度，默认 2.0
```

两者不能混用。

### 2.3 recflow 反向步

源码：

```text
src/inference.py:174-215  reverse_recflow_step
```

NFE=1 时 `enable_consistency_sampling=false`，反向步为：

```text
x_denoised = x_cur - t * velocity
x_next = x_cur - (t_cur - t_next) * velocity
```

没有额外随机噪声。  
所以 NFE=1 的随机性主要来自 `init_traj_start_latent` 中的 `sigma_noise * noise`。

---

## 3. 调用路径与覆盖关系

### 3.1 配置文件链

```text
configs/sampling/recflow.yaml
  sigma_noise: 2.0
  eps: 0.0
  time_shifting: 1.0
  cfg.scale: 1.0
```

```text
infra/experiments/experiments-alphaflow.yaml
  sampling: recflow
  sampling.num_steps: 1
  sampling.sigma_noise: 1.0
  enable_trajectory_sampling: true
```

因此：

```text
AlphaFlow 实验配置覆盖 recflow 默认 2.0 -> 1.0
```

### 3.2 生成脚本

`scripts/generate.py:50-54`：

```python
net, snapshot_path, experiment_cfg = load_snapshot(cfg.ckpt, ...)
if 'sampling' not in cfg:
    cfg.sampling = experiment_cfg.sampling
net.cfg.sampling = experiment_cfg.sampling
```

`scripts/generate.py:139`：

```python
samples = sample(net, cfg.sampling, ...)
```

关键点：

```text
生成时 init latent 使用 CLI/Hydra 的 cfg.sampling
模型 preconditioning 使用 checkpoint 内的 experiment_cfg.sampling
```

### 3.3 模型 preconditioning

`src/training/networks.py:181-185`：

```python
elif self.cfg.precond == 'recflow':
    c_out = ... sqrt(self.cfg.sampling.sigma_noise ** 2 + self.cfg.sigma_data ** 2)
    c_in = 1 / (... self.cfg.sampling.sigma_noise ** 2).sqrt()
```

结论：

```text
sigma_noise 同时影响模型输入/输出 preconditioning
如果 CLI 覆盖 sigma_noise 与 checkpoint cfg 不同，
生成端的初始噪声与网络 preconditioning 可能不一致
```

这是需要单独确认的协议风险，不是普通 CLI 参数覆盖。

---

## 4. 三次实际使用的值

### 4.1 recflow 默认

```text
configs/sampling/recflow.yaml
sigma_noise = 2.0
```

这是默认配置，不是已确认的官方评价协议。

### 4.2 官方旧评价命令

```text
scripts/bgc/eval_arm.sh
sampling.sigma_noise=1
```

且 `experiments-alphaflow.yaml` 训练配置也是：

```text
sampling.sigma_noise=1.0
```

因此旧官方命令使用 1，和 checkpoint 内 cfg 一致。

### 4.3 方案三文档

```text
docs/SCHEME3_P1_EXPERIMENT_DESIGN.md
曾写 sigma_noise=0
```

但源码和配置文件中没有找到 `sigma_noise=0` 的正式 AlphaFlow/recflow 配置。  
因此这个 0 属于文档记录值，尚未被源码证据确认。

---

## 5. 与官方 FID 实测的关系

本轮官方权重等价 Dev FID：

```text
fid5k_full = 49.11650959616504
```

实际使用：

```text
sigma_noise=1
num_steps=1
recflow
```

这是沿用旧官方命令，不代表方案三的 sigma_noise 已冻结为 1。

---

## 6. 可复核证据

```text
src/inference.py:230-235         t_steps / eps
src/inference.py:259-268         init_traj_start_latent / sigma_noise
src/inference.py:174-215         reverse_recflow_step
src/training/networks.py:181-185 recflow preconditioning
scripts/generate.py:50-54        checkpoint cfg -> net.cfg.sampling
scripts/generate.py:139          CLI cfg.sampling -> sample
configs/sampling/recflow.yaml:6-9
infra/experiments/experiments-alphaflow.yaml:26-29
```

---

## 7. 仍需决策

```text
方案三 P1 的正式 sigma_noise：
  0 / 1 / 其他

选择前必须确认：
  1. 训练时 checkpoint 内配置的 sigma_noise
  2. 生成时 CLI 覆盖是否与 checkpoint 一致
  3. 官方基线与方案三是否使用同一 sigma_noise
  4. NFE1 评价是否固定同一初始噪声尺度
```

当前状态：

```text
[源码已审查]
[数值未冻结]
[不作为正式 P1 启动条件之前，不能生成正式比较]
```
