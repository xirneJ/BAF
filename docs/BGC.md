# Bidirectional Gradient Compensation (BGC)

## 1. What the official alpha-Flow objective actually is

The analysis is based on the released code at commit `b0fef77` and
[arXiv:2510.20771](https://arxiv.org/abs/2510.20771).

Relevant implementation points:

- Training loop: `src/train.py`
- alpha-Flow objective: `src/training/loss.py`, class `AlphaFlowLoss`
- mean-velocity targets and JVP: `_compute_mean_velocity_c`, `_compute_mean_velocity_d`
- alpha and flow-matching schedules: `src/training/loss.py`, `sample_traj_params`
- alpha curriculum values: `configs/loss/alphaflow.yaml` and `infra/experiments/experiments-alphaflow.yaml`
- network parameterization: `src/training/networks.py`, `Diffusion._get_scaling_factors`
- optimizer and update: `src/training/network_utils.py` and `src/train.py`
- inference: `scripts/generate.py`

Let

- `z_t = (1 - t) x_0 + t epsilon`,
- `v_t = epsilon - x_0`,
- `p_theta = u_theta(z_t, r, t)` be the online network,
- `u_theta^target` be the alpha-Flow mean-velocity target computed from the
  trajectory and the stop-gradient/JVP target path.

The official loss code computes:

```text
L_TFM = mean ||p_theta - v_t||^2
L_TC  = mean 2 (v_t - u_theta^target)^T p_theta
```

and optimizes an adaptive-weighted target loss

```text
L_total = mean(w * ||p_theta - u_theta^target||^2),
w = m / (stopgrad(||p_theta - u_theta^target||^2) + c),
c = 1e-3,
m = 1 for r = t, otherwise m = alpha.
```

The paper proves the decomposition

```text
L_total = L_TFM + L_TC + C,
```

where `C` does not depend on the online network parameters. Therefore BGC uses
the following two gradients of the *same released objective*:

```text
L_D = mean(w * L_TFM)       (trajectory direction / flow-matching term)
L_I = mean(w * L_TC)        (trajectory interval / consistency term)
g_D = grad_theta L_D
g_I = grad_theta L_I
```

`L_I` is a signed consistency cross-term, not an artificially constructed
non-negative loss. The official adaptive weight and alpha-dependent multiplier
`m` are preserved in both terms. The alpha value is not reused as a BGC weight.

## 2. Compensation equations

For one logical training batch, both gradients are computed before any
parameter update:

```text
a = ||g_D||^2
b = ||g_I||^2
c = g_D^T g_I
s = c / (sqrt(a b) + eps)
```

For `c < 0` and `c^2 < a b`, the implementation uses the midpoint of each
one-step descent interval:

```text
lambda_D = 0.5 * (-c / b + a / (-c))
lambda_I = 0.5 * (-c / a + b / (-c))

d_D = g_D + lambda_D g_I
d_I = g_I + lambda_I g_D
d_total = 0.5 * (d_D + d_I)
```

For `c >= 0` or numerically orthogonal gradients, both lambdas are zero and the
joint direction is used. For exact or numerical opposition
(`c < 0` and `c^2 ~= a b`), no linear direction can strictly decrease both
objectives; the implementation emits an `opposed=True` diagnostic and uses a
zero BGC direction instead of arbitrarily favoring one objective.

The guarantee is first-order only. Adam preconditioning, momentum, weight decay,
and finite step sizes can change the actual update direction. The training code
therefore optionally measures the real update:

```text
g_D^T (theta_after - theta_before)
g_I^T (theta_after - theta_before)
```

## 3. Implementation

The reusable module is `src/training/gradient_compensation.py`.

It:

- computes both raw gradients with `torch.autograd.grad(..., create_graph=False)`;
- retains the graph for the first objective and frees it after the second;
- accumulates raw `g_D` and `g_I` separately across microbatches;
- combines them exactly once per logical batch;
- implements a DDP all-reduce path before combining; multi-GPU execution was not available for runtime validation;
- supports AMP gradient scaling and unscales logged statistics;
- writes the final direction to `.grad` without performing an extra update;
- can snapshot parameters on a configured frequency to log Adam's actual update
  projections.

`AlphaFlowLoss` now exposes `direction_consistency` and
`interval_consistency` entries, both weighted with the official detached adaptive
weight. The original `total` path remains unchanged when BGC is disabled.

FSDP is intentionally rejected in BGC mode until two-gradient passes are
validated for sharded parameters. Use single-device or DDP for this version.

## 4. Configuration and launch

The default in `configs/loss/alphaflow.yaml` is:

```yaml
gradient_compensation:
  enabled: false
  mode: bgc
  eps: 1.0e-12
  conflict_tol: 1.0e-8
  collinear_tol: 1.0e-6
  sync_ddp: true
  monitor_actual_update: true
  actual_update_freq: 100
```

Experiment entries:

- `alphaflow-meanflow-latentspace-B-2`: Baseline A
- `alphaflow-sigmoid-latentspace-B-2`: Baseline B
- `alphaflow-joint-latentspace-B-2`: Baseline C
- `alphaflow-bgc-latentspace-B-2`: BGC

A single-device smoke launch after preparing `configs/env/user.yaml`:

```bash
python infra/launch.py alphaflow-bgc-latentspace-B-2 \
  direct_launch=true num_gpus=1 training.dp.strategy=null wandb.enabled=false
```

A DDP launch with the same data, model, step count, optimizer, learning rate, and
sampling settings as the baselines:

```bash
torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-bgc-latentspace-B-2 direct_launch=true wandb.enabled=false
```

Generation remains unchanged:

```bash
torchrun --max-restarts=0 --standalone --nproc-per-node=8 scripts/generate.py \
  ckpt.snapshot_path=/path/to/bgc.pt output_dir=data/generate/bgc-1-NFE/ \
  seeds=0-49999 batch_size=32 sampling=recflow sampling.sigma_noise=1 \
  sampling.num_steps=1 sampling.enable_trajectory_sampling=true
```

## 5. Logged quantities

Training logs include:

- `Loss/train_direction_consistency`
- `Loss/train_interval_consistency`
- `Loss/train_BGC/gd_dot_gi`
- `Loss/train_BGC/gradient_cosine`
- `Loss/train_BGC/gd_norm`
- `Loss/train_BGC/gi_norm`
- `Loss/train_BGC/lambda_d`
- `Loss/train_BGC/lambda_i`
- `Loss/train_BGC/gd_dot_dtotal`
- `Loss/train_BGC/gi_dot_dtotal`
- `Loss/train_BGC/conflict`
- `Loss/train_BGC/opposed`
- `Loss/train_BGC_Adam/gd_dot_delta_theta`
- `Loss/train_BGC_Adam/gi_dot_delta_theta`

## 6. Verification performed

The focused test suite was run with CPU PyTorch 2.15:

```text
10 passed
```

It covers positive, orthogonal, conflicting, exactly opposed, zero, and random
multi-tensor gradients; feasible interval midpoints; simultaneous one-step
descent; microbatch accumulation; AMP scaling and metric unscaling; a single
finalize per logical batch; and actual Adam update projections.

A deterministic synthetic benchmark is provided at
`scripts/bgc_synthetic_benchmark.py`. Its recorded run used 250 Adam steps and
learning rate `0.05`. Final values were:

```text
            mode          L_D          L_I        cos     theta0     theta1
  original_total     0.640001     1.359999  -1.000000   0.600000   0.800001
       direction     0.000000     4.000000   0.447214   1.000000   0.000000
       interval     8.500001     0.000000   0.360992  -1.000000   1.000000
           joint     0.640001     1.359999  -1.000000   0.600000   0.800001
             bgc     0.418145     1.632687  -1.000000   0.719947   0.722891
```

These numbers only validate the local optimization machinery. They are not FID,
FDD, image quality, or alpha-Flow performance results.

## 7. Not yet executed

The full ImageNet-1K experiment was not run in this environment because it
requires the official Conda dependency stack, ImageNet/VAE-latent preprocessing,
the `sd_vae_ft_ema.pt` checkpoint, and substantially more GPU time than the
available 8 GiB laptop GPU. No FID/FDD/FCD numbers are claimed.

The second-stage vector compensation extension is intentionally not enabled.
The first-stage scalar BGC path remains independently reproducible.

## 8. Theoretical limitations

- The descent interval guarantees are local first-order statements.
- `L_I` is a signed decomposition term and can be negative.
- Both objectives are differentiated through the same online network, so BGC
  requires two backward traversals and approximately twice the gradient memory.
- Exact opposition has no strict simultaneous linear descent direction; the
  implementation records and skips that compensated direction.
- The DDP path is implemented but was not runtime-validated on multiple GPUs; FSDP requires further validation.
- Improved one-step descent does not imply better FID at every NFE. That must be
  measured with matched image experiments.
