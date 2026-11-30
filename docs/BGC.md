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

with the exact pointwise constant

```text
C = w * (||u_target||^2 - ||v_t||^2).
```

Here `u_target`, `v_t`, and the adaptive weight `w` are all detached/no-grad,
so `dC/dtheta = 0` for the current backward pass. `C` is nevertheless not a
universal constant across training states: it changes when the frozen targets
and weights change. Therefore BGC uses the following two gradients of the
*same released objective at the current parameter state*:

```text
L_D = mean(w * L_TFM)       (trajectory direction / flow-matching term)
L_I = mean(w * L_TC)        (trajectory interval / consistency term)
g_D = grad_theta L_D
g_I = grad_theta L_I
```

`L_I` is a signed consistency cross-term, not an artificially constructed
non-negative loss. The official adaptive weight and alpha-dependent multiplier
`m` are preserved in both terms. The alpha value is not reused as a BGC weight.

### Alpha=0 versus alpha>0

- At `alpha=0` and `r<t`, the target uses the MeanFlow JVP path. Since
  `u_target = v_t - (t-r) du/dt`, the interval term becomes
  `2w(t-r)(du/dt)^T p`, matching the paper's MeanFlow TFM/TC decomposition.
- At `0<alpha<=1`, `u_target` is the finite-interval target built from the
  intermediate stop-gradient network at `s=alpha*r+(1-alpha)*t`. The identity
  `L_total=L_D+L_I+C` still holds algebraically, but `L_I` is now a generalized
  finite-interval consistency cross-term. It should not be described as the
  paper's original continuous MeanFlow TC formula.

## 2. Compensation equations

For one logical training batch, both gradients are computed before any
parameter update:

```text
a = ||g_D||^2
b = ||g_I||^2
c = g_D^T g_I
s = c / (sqrt(a b) + eps)
```

For `c < 0` and `c^2 < a b`, the default implementation uses the lower-bound
strategy:

```text
lambda_D = (-c / b) * (1 + delta_D)
lambda_I = (-c / a) * (1 + delta_I)

d_D = g_D + lambda_D g_I
d_I = g_I + lambda_I g_D
d_total = d_D + d_I
```

The strict one-step descent intervals are

```text
-c/b < lambda_D < a/(-c)
-c/a < lambda_I < b/(-c)
```

and the lower-bound strategy is feasible iff both inequalities hold. The code
checks the actual computed coefficients after each step. It does not clamp a
coefficient to a maximum and then claim the theoretical guarantee still holds.
If the requested `delta` would leave the interval, compensation is not applied.
For finite gradients the code falls back to the original gradient `g_D + g_I`
and logs `coefficients_feasible=False`, `compensation_infeasible=True`,
`fallback_to_original=True`. Only non-finite gradients skip the update entirely.

Midpoint compensation remains available for ablation:

```text
lambda_D_mid = 0.5 * (-c/b + a/(-c))
lambda_I_mid = 0.5 * (-c/a + b/(-c))
```

It grows like `a/(2|c|)` and `b/(2|c|)` when `c` is slightly negative, so it is
much more sensitive near orthogonality. The lower-bound rule stays small in that
regime.

For `c >= 0` or numerically orthogonal gradients, both lambdas are zero and
`d_total=g_D+g_I`, exactly matching the original alpha-Flow decomposition
gradient. For exact/numerical opposition, no finite linear compensation can
make both objectives strictly decrease; the implementation records
`opposed=True` and falls back to `g_D+g_I`. Non-finite raw gradients and
non-finite combined directions are detected and skipped.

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
- all-reduces raw `g_D` and `g_I` before computing lambda; validated with a two-process Gloo simulation against a single-process global batch;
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
  strategy: lower_bound
  delta_d: 0.1
  delta_i: 0.1
  eps: 1.0e-12
  conflict_tol: 1.0e-8
  collinear_tol: 1.0e-6
  sync_ddp: true
  monitor_actual_update: true
  monitor_step_losses: true
  actual_update_freq: 100
```

Experiment entries:

- `alphaflow-meanflow-latentspace-B-2`: Baseline A
- `alphaflow-sigmoid-latentspace-B-2`: Baseline B
- `alphaflow-original-total-latentspace-B-2`: original total loss
- `alphaflow-joint-latentspace-B-2`: engineering equivalence control (`g_D+g_I`)
- `alphaflow-bgc-delta-001-latentspace-B-2`: delta=0.01
- `alphaflow-bgc-delta-01-latentspace-B-2`: delta=0.1
- `alphaflow-bgc-delta-05-latentspace-B-2`: delta=0.5
- `alphaflow-bgc-latentspace-B-2`: compatibility alias for delta=0.1
- `alphaflow-bgc-midpoint-latentspace-B-2`: midpoint ablation

`original_total` and `joint` are mathematically equivalent up to the
parameter-independent `C` term. `joint` is retained only as an engineering
equivalence check, not as an independent scientific baseline.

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
- `Loss/train_BGC/coefficients_feasible`
- `Loss/train_BGC/nonfinite`
- `Loss/train_BGC/update_skipped`
- `Loss/train_BGC_monitor/conflict_rate`
- `Loss/train_BGC_monitor/compensation_trigger_rate`
- `Loss/train_BGC_monitor/compensation_success_rate`
- `Loss/train_BGC_monitor/compensation_infeasible_rate`
- `Loss/train_BGC_monitor/fallback_rate`
- `Loss/train_BGC_monitor/nonfinite_rate`
- `Loss/train_BGC_monitor/update_skipped_rate`
- `Loss/train_BGC_Adam/gd_dot_delta_theta`
- `Loss/train_BGC_Adam/gi_dot_delta_theta`
- `Loss/train_BGC_Adam/parameter_update_norm`
- `Loss/train_BGC_Adam/parameter_update_max_abs`
- `Loss/train_BGC_Adam/both_negative`
- `Loss/train_BGC_Adam/both_negative_rate`
- `Loss/train_BGC_Adam/monitored_updates`
- `Loss/train_BGC_StepLoss/pre_direction`
- `Loss/train_BGC_StepLoss/post_direction`
- `Loss/train_BGC_StepLoss/direction_delta`
- `Loss/train_BGC_StepLoss/pre_interval`
- `Loss/train_BGC_StepLoss/post_interval`
- `Loss/train_BGC_StepLoss/interval_delta`
- `Loss/train_BGC_StepLoss/pre_total`
- `Loss/train_BGC_StepLoss/post_total`
- `Loss/train_BGC_StepLoss/total_delta`
- `Loss/train_BGC_StepLoss/both_decreased`

## 6. Verification performed

Current automated verification (36 total):

```text
35 focused BGC unit tests passed
1 two-process Gloo DDP simulation passed
```

The tests cover same-direction, orthogonal, slightly conflicting, strongly
conflicting, exactly opposed, near-zero, both-near-zero, extremely large finite,
and non-finite gradients; midpoint versus lower-bound coefficients; feasible
interval checks; delta feasibility thresholds; finite fallback and non-finite
skip behavior; original-gradient equivalence; AMP and explicit loss-scale
unscaling; multi-microbatch accumulation; gradient clipping; Adam/AdamW update
paths; optimizer step before/after losses; unchanged model state_dict; and
two-rank all-reduce ordering.

No model training was run in this review round. The synthetic benchmark script
has been updated for four modes (`original_total`, `joint`, `bgc_midpoint`,
`bgc_lower_bound`) but was intentionally not executed.

## 7. Not yet executed

The full ImageNet-1K experiment was not run. Per instruction, this round also
did not run any small model training. No optimizer-trajectory, FID/FDD/FCD,
or image-quality results are claimed from this review.

The second-stage vector compensation extension is intentionally not enabled.
The first-stage scalar BGC path remains independently reproducible.

## 8. Theoretical limitations

- The descent interval guarantees are local first-order statements.
- `L_I` is a signed decomposition term and can be negative.
- Both objectives are differentiated through the same online network, so BGC
  requires two backward traversals and approximately twice the gradient memory.
- Exact opposition has no strict simultaneous linear descent direction; the
  implementation records and falls back to `g_D+g_I` for finite inputs.
- DDP is validated by CPU/Gloo process simulation, not physical multi-GPU execution; FSDP remains unsupported for BGC.
- Improved one-step descent does not imply better FID at every NFE. That must be
  measured with matched image experiments.
