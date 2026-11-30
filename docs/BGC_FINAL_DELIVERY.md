# BGC Final Delivery: Code, Math, Monitoring, and Experiment Matrix

## 1. Scope and status

This delivery only modifies model-training code, review documentation, and
engineering tests.

Not performed:

- ImageNet training;
- 400k-step training;
- small model training;
- FID/FDD/FCD evaluation;
- access to an external training server;
- changes to the generation network or inference structure.

No generation-quality claim is made.

## 2. Final loss decomposition

Let

```text
p = u_theta(z_t, r, t)
v = velocity_cfg
u = u_target
w = adaptive_loss_weight
```

The two objectives are

```text
L_D = w ||p-v||^2
L_I = 2w (v-u)^T p
```

and pointwise

```text
L_total = w ||p-u||^2
        = L_D + L_I + C
C       = w (||u||^2 - ||v||^2).
```

For the current autograd pass:

```text
u_target, u_next, velocity_cfg are no-grad;
w uses a detached MSE denominator and is detached again when split into terms;
therefore dC/dtheta = 0 and
grad L_total = grad L_D + grad L_I.
```

`C` is a stop-gradient constant for the current step, not a universal constant
across training states.

At `alpha=0`, `r<t`:

```text
u = v - (t-r) du/dt
L_I = 2w(t-r)(du/dt)^T p.
```

This matches the paper's MeanFlow TFM/TC decomposition.

At `0<alpha<=1`, `u_target` is a finite-interval target built from the
intermediate stop-gradient network at `s=alpha*r+(1-alpha)*t`. The identity
`L_total=L_D+L_I+C` still holds, but `L_I` is a generalized finite-interval
consistency cross-term, not the original continuous MeanFlow TC formula.

## 3. Final gradient combination: Scheme A

The final rule is

```text
d_D = g_D + lambda_D g_I
d_I = g_I + lambda_I g_D
d_total = d_D + d_I.
```

Therefore when both lambdas are zero:

```text
d_total = g_D + g_I = g_original.
```

Scheme B, `0.5*(d_D+d_I)`, is rejected as the default because it halves the
original gradient magnitude.

### SGD

Scheme A preserves the original effective learning-rate scale. Scheme B acts as
an additional global learning-rate reduction.

### Adam and AdamW

Adam is not exactly scale invariant because of epsilon, moment warm-up,
gradient clipping, and decoupled weight decay. Scheme B can change the relative
effect of weight decay and the clipping threshold. Scheme A preserves the
original scale when compensation is inactive.

### Gradient clipping

A and B can cross the same max-norm threshold at different steps. Scheme A keeps
the original clipping semantics when lambdas are zero.

### Decision

Scheme A is adopted. When BGC is disabled, training still uses the original
single `losses.total.backward()` path unchanged. When BGC is enabled without
conflict, its gradient is exactly the intended original `g_D+g_I`.

## 4. Compensation coefficients and fallback behavior

Default:

```text
lambda_D = (-c/b)(1+delta_D)
lambda_I = (-c/a)(1+delta_I)
delta_D = delta_I = 0.1.
```

Feasible interval:

```text
-c/b < lambda_D < a/(-c)
-c/a < lambda_I < b/(-c).
```

The code checks the actual computed coefficients and requires both open intervals
to hold. Feasibility for a common delta is equivalent to

```text
1 + delta < a*b/c^2 = 1/cos^2.
```

Maximum feasible absolute cosine thresholds:

| delta | max feasible abs(cos) |
|---:|---:|
| 0.01 | 0.995037 |
| 0.10 | 0.953463 |
| 0.50 | 0.816497 |

Behavior:

- `c>=0` or numerically orthogonal: no compensation, use `g_D+g_I`.
- feasible conflict: use `d_D+d_I`.
- finite but infeasible delta or exact opposition: compensation is not applied;
  fall back to `g_D+g_I` and log the event.
- NaN/Inf raw gradients or non-finite combined direction: skip the update and
  never write NaN/Inf to `.grad`.
- near-zero `a` or `b`: treated as non-conflicting and safely returns to
  `g_D+g_I`.

Midpoint compensation remains available for ablation but is not the default
because it grows like `a/(2|c|)` and `b/(2|c|)` near `c=0^-`.

## 5. Distributed and accumulation behavior

### DDP

The code performs:

```text
local g_D, local g_I
-> accumulate microbatches locally
-> all-reduce g_D separately
-> all-reduce g_I separately
-> divide by world size
-> compute lambda from global g_D/g_I
-> combine once
```

It does not compute rank-local lambdas.

A CPU/Gloo two-process test matches the final gradient and both lambdas against a
single-process global batch.

### Gradient accumulation

Raw `g_D` and `g_I` are accumulated separately. `finalize()` runs once after the
complete logical batch and assigns `.grad` once. `optimizer.step()` runs once
outside `compute_gradients()`.

## 6. Optimizer and monitoring path

After BGC writes `.grad`:

- the existing AMP unscale path runs;
- the existing gradient clipping path runs;
- the existing Adam/AdamW optimizer step runs;
- EMA and LR scheduler behavior are unchanged.

After `optimizer.step()` the code computes:

```text
Delta theta_Adam = theta_after - theta_before
g_D^T Delta theta_Adam
g_I^T Delta theta_Adam
```

It also records the actual update norm and maximum absolute parameter change.

At a configurable monitoring frequency, it reuses the same `x_t`, `t`, `t_next`,
`velocity_cfg`, `mean_velocity`, condition, and detached weight, reruns only the
online prediction, and computes:

```text
before/after L_D
before/after L_I
before/after L_total
delta L_D
delta L_I
delta L_total
both_decreased
```

This monitor is forward-only under `torch.no_grad()` and does not change `.grad`,
optimizer state, model parameters, or the generation path.

The exact step-loss monitor assumes a deterministic forward pass. The reference
experiment uses dropout=0.

## 7. Logged metrics

Gradient statistics:

```text
BGC/gd_norm
BGC/gi_norm
BGC/gd_dot_gi
BGC/gradient_cosine
BGC/lambda_d
BGC/lambda_i
BGC/gd_dot_dtotal
BGC/gi_dot_dtotal
BGC/conflict
BGC/opposed
BGC/coefficients_feasible
BGC/nonfinite
BGC/update_skipped
BGC/compensation_applied
BGC/compensation_infeasible
BGC/fallback_to_original
```

Cumulative rates:

```text
BGC_monitor/conflict_rate
BGC_monitor/compensation_trigger_rate
BGC_monitor/compensation_success_rate
BGC_monitor/compensation_infeasible_rate
BGC_monitor/fallback_rate
BGC_monitor/nonfinite_rate
BGC_monitor/update_skipped_rate
```

Optimizer update:

```text
BGC_Adam/gd_dot_delta_theta
BGC_Adam/gi_dot_delta_theta
BGC_Adam/parameter_update_norm
BGC_Adam/parameter_update_max_abs
BGC_Adam/both_negative
BGC_Adam/both_negative_rate
BGC_Adam/monitored_updates
```

Step-loss changes:

```text
BGC_StepLoss/pre_direction
BGC_StepLoss/post_direction
BGC_StepLoss/direction_delta
BGC_StepLoss/pre_interval
BGC_StepLoss/post_interval
BGC_StepLoss/interval_delta
BGC_StepLoss/pre_total
BGC_StepLoss/post_total
BGC_StepLoss/total_delta
BGC_StepLoss/both_decreased
```

Cumulative rates restart from process launch; they are monitoring statistics, not
model checkpoint state.

## 8. Experiment matrix

| Requested arm | Experiment config |
|---|---|
| original_total | `alphaflow-original-total-latentspace-B-2` |
| joint | `alphaflow-joint-latentspace-B-2` |
| bgc_delta_001 | `alphaflow-bgc-delta-001-latentspace-B-2` |
| bgc_delta_01 | `alphaflow-bgc-delta-01-latentspace-B-2` |
| bgc_delta_05 | `alphaflow-bgc-delta-05-latentspace-B-2` |

Additional compatibility configs:

- `alphaflow-bgc-latentspace-B-2`: delta=0.1 alias;
- `alphaflow-bgc-midpoint-latentspace-B-2`: midpoint ablation.

`original_total` and `joint` are mathematically equivalent up to the
parameter-independent `C` term. `joint` is an engineering equivalence control,
not an independent scientific baseline. Use `original_total` for the scientific
baseline and `joint` only to validate the decomposition/gradient path.

## 9. Launch commands

Prepare `configs/env/user.yaml` and the official ImageNet/VAE-latent paths first.

Multi-GPU DDP, 8 processes:

```bash
torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-original-total-latentspace-B-2 direct_launch=true wandb.enabled=false

torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-joint-latentspace-B-2 direct_launch=true wandb.enabled=false

torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-bgc-delta-001-latentspace-B-2 direct_launch=true wandb.enabled=false

torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-bgc-delta-01-latentspace-B-2 direct_launch=true wandb.enabled=false

torchrun --max-restarts=0 --standalone --nproc-per-node=8 infra/launch.py \
  alphaflow-bgc-delta-05-latentspace-B-2 direct_launch=true wandb.enabled=false
```

Single-device smoke override:

```bash
python infra/launch.py alphaflow-bgc-delta-01-latentspace-B-2 \
  direct_launch=true num_gpus=1 training.dp.strategy=null wandb.enabled=false
```

Use identical data, batch size, model config, alpha schedule, optimizer, training
steps, random seeds, and evaluation/NFE settings across arms.

## 10. Tests completed

```text
35 focused BGC unit tests passed
1 two-process Gloo DDP simulation passed
36 total passed
Ruff: All checks passed
Python compilation: passed
YAML configuration parsing: passed
```

Coverage includes:

- same-direction, orthogonal, slight/strong conflict, exact opposition;
- near-zero and both-near-zero gradients;
- huge finite gradients, NaN, Inf, and combined overflow;
- midpoint versus lower-bound coefficients;
- delta=0.01/0.1/0.5 feasibility thresholds;
- first-order descent conditions;
- finite fallback and non-finite skip behavior;
- original `g_D+g_I` gradient equivalence;
- multi-microbatch accumulation;
- DDP global-lambda ordering;
- AMP and explicit loss scaling;
- gradient clipping;
- Adam and AdamW update paths;
- actual projection and step-loss helpers;
- unchanged model `state_dict` during gradient compensation.

## 11. Checkpoint compatibility

BGC adds no parameters or buffers to the generation network. It does not alter
the model state dict or inference input/output definitions. BGC accumulators and
monitors are ephemeral Python objects and are not checkpointed.

The checkpoint format remains compatible with the official model. Disabling BGC
restores the original total-loss backward path.

## 12. Remaining limitations

- All descent statements are local first-order statements.
- Adam/AdamW may still produce finite-step loss increases; the step-loss monitor
  exists to measure this.
- DDP was validated with Gloo process simulation, not physical multi-GPU hosts.
- FSDP with two-gradient compensation remains unsupported.
- Step-loss monitoring adds a forward pass on monitored steps and must remain
  frequency-limited.
- Exact-step loss comparison assumes deterministic forward behavior.
- No generation-quality or FID/FDD/FCD result is claimed.
