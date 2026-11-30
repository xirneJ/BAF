# BGC Second-Round Mathematical and Engineering Review

Date: 2026-11-30

Scope:

- Review the current scalar BGC implementation.
- Do not start 400k-step training.
- Do not run small model training in this round.
- Do not change the generation network or inference structure.

## 1. Loss decomposition audit

Let

```text
p       = u_theta(z_t, r, t)
v       = velocity_cfg
u       = u_target
w       = adaptive objective weight
```

The implementation uses

```text
L_D = w * ||p - v||^2
L_I = 2w * (v - u)^T p
L_total = w * ||p - u||^2
```

Pointwise algebra gives

```text
||p - u||^2
= ||p - v||^2
  + 2(v - u)^T p
  + ||u||^2
  - ||v||^2
```

so

```text
L_total = L_D + L_I + C
C = w * (||u||^2 - ||v||^2).
```

The gradient relation is therefore

```text
grad_theta L_total = grad_theta L_D + grad_theta L_I
```

provided `C` has no partial derivative with respect to the online parameters.

### Stop-gradient audit

The following are computed under `torch.no_grad()`:

- `velocity_cfg` in `_compute_velocity_cfg`;
- the JVP-based `u_target` in `_compute_mean_velocity_c`;
- the finite-interval `u_target` and `u_next` in `_compute_mean_velocity_d`.

The adaptive weight is

```text
w = m / (detach(||p-u||^2) + 1e-3).
```

The numerator `m` is a scalar (`1` or `alpha`) and the denominator is detached.
`AlphaFlowLoss` additionally uses `objective_weight = weight.detach()` when
forming `direction_consistency` and `interval_consistency`.

Therefore:

- `u`, `u_next`, `v`, and `w` are constants for the current autograd pass;
- `dC/dtheta = 0` at the current parameter state;
- `autograd.grad(L_D)` and `autograd.grad(L_I)` match the intended formulas.

`C` is not a universal constant across training steps because the frozen target
and weight values change when the network changes. It is constant only for the
current backward pass, which is exactly what the gradient identity requires.

### Alpha cases

At `alpha=0` and `r<t`, `_compute_mean_velocity_c` builds

```text
u = v - (t-r) du/dt
```

using a no-grad JVP. Thus

```text
L_I = 2w(t-r)(du/dt)^T p,
```

which is the paper's MeanFlow TFM/TC decomposition at `alpha=0`. If `r=t`, then
`u=v` and `L_I=0`.

At `0<alpha<=1`, `u_target` is the finite-interval target computed from the
intermediate stop-gradient network at

```text
s = alpha*r + (1-alpha)*t.
```

The identity `L_total=L_D+L_I+C` remains valid, but `L_I` is now a generalized
finite-interval consistency cross-term. It must not be called the paper's
original continuous MeanFlow TC formula. At `alpha=1`, the interval target is
constructed from the endpoint velocity and `L_I` becomes numerically zero.

## 2. Compensation strategy audit

Define

```text
a = ||g_D||^2
b = ||g_I||^2
c = g_D^T g_I
s = c / (sqrt(a*b) + eps)
```

For `c<0`, strict simultaneous one-step descent allows

```text
-c/b < lambda_D < a/(-c)
-c/a < lambda_I < b/(-c)
```

### Midpoint rule

```text
lambda_D = 0.5 * (-c/b + a/(-c))
lambda_I = 0.5 * (-c/a + b/(-c))
```

When `c` is slightly negative, these grow approximately as

```text
lambda_D ~ a / (2|c|)
lambda_I ~ b / (2|c|)
```

and therefore become very large near orthogonality.

### Lower-bound rule

The new default is

```text
lambda_D = (-c/b) * (1 + delta_D)
lambda_I = (-c/a) * (1 + delta_I)
delta_D, delta_I > 0.
```

The lower-bound rule is feasible iff the actual computed coefficients satisfy
both open-interval inequalities. Algebraically this requires

```text
1 + delta_D < a*b/c^2
1 + delta_I < a*b/c^2.
```

The implementation checks the actual values and never performs a max-value
clamp while claiming the theoretical guarantee. If either coefficient leaves
the interval, the code sets:

```text
coefficients_feasible = False
update_skipped = True
```

and skips the BGC update.

The initial default is `delta_D=delta_I=0.1`. Strong conflicts may require a
smaller delta or will be skipped. The configuration is explicit and checked.

## 3. DDP audit

The current flow is:

1. Each rank computes local raw `g_D` and `g_I`.
2. Raw gradients are accumulated locally over that rank's microbatches.
3. `_synchronize_raw_gradients()` all-reduces `g_D` and `g_I` separately.
4. Both are divided by world size.
5. Lambda is computed from the globally reduced gradients.
6. The combined gradient is written once to `.grad`.

The implementation does not compute rank-local lambdas and then average
compensated gradients.

A two-process CPU/Gloo test compares:

- two local batches, raw-gradient all-reduce, then global lambda;
- one process over the concatenated global batch.

The final combined parameter gradient and both lambdas match.

This validates the distributed ordering, but it is not a physical two-GPU
runtime test. FSDP remains unsupported for BGC.

## 4. Gradient accumulation audit

`GradientCompensationAccumulator` stores:

```text
grad_direction[p]
grad_interval[p]
```

Microbatches call `accumulate()` separately. `finalize()` is called only after
the accumulation loop and performs one lambda computation and one `.grad`
assignment. The training loop calls `optimizer.step()` once outside
`compute_gradients()`.

Tests cover two distinct microbatch gradients and verify that the final lambda is
computed from the accumulated `g_D/g_I`, not from an individual microbatch.

## 5. Adam update audit

An engineering defect was found and fixed: the previous code computed

```text
g_D^T (theta_after - theta_before)
g_I^T (theta_after - theta_before)
```

before `optimizer.step()`. That made both projections zero.

The projection calculation now runs after `optimizer.step()` and includes Adam
momentum, adaptive preconditioning, weight decay, gradient clipping, and AMP
unscaling. `AdamUpdateMonitor` records:

```text
gd_dot_delta_theta
gi_dot_delta_theta
both_negative
both_negative_rate
monitored_updates
```

The rate is cumulative over monitored updates. No real Adam trajectory data is
claimed in this round because training was intentionally not run.

## 6. Numerical safeguards

- Gradient statistics are accumulated in float64, while the final update keeps
  the parameter dtype.
- Near-zero norms are treated as non-conflicting.
- Non-finite raw gradients are flagged and skipped.
- A finite raw gradient that produces a non-finite combined direction is also
  detected, zeroed, and skipped.
- Exact/numerical opposition is flagged and skipped.
- Midpoint coefficient overflow is tested with float32 values near the dtype
  limit.
- AMP scale and explicit loss scale are both included in the unscale factor for
  logged statistics and update projections.

## 7. Test results

Commands:

```text
python -m pytest tests/test_gradient_compensation.py -q
python -m pytest tests/test_gradient_compensation_distributed.py -q
```

Results:

```text
25 focused BGC unit tests passed
1 two-process Gloo DDP simulation passed
```

Coverage includes:

- same direction;
- orthogonal;
- slightly conflicting;
- strongly conflicting;
- exactly opposed;
- one near-zero norm;
- both near-zero norms;
- extremely large finite gradients;
- NaN/Inf gradients;
- midpoint versus lower-bound coefficients;
- open-interval feasibility;
- finite update fallback;
- AMP and loss-scale unscaling;
- multi-microbatch accumulation;
- Adam update projections;
- distributed all-reduce before lambda.

## 8. Training status

No training was started in this round, including the synthetic benchmark and
small model runs. Per instruction, only code, configuration, and tests were
changed.

The synthetic benchmark script now supports:

- `original_total`
- `joint`
- `bgc_midpoint`
- `bgc_lower_bound`

It records lambda magnitudes, feasibility fraction, actual parameter-update norm,
and the fraction of monitored Adam updates where both projections are negative.
It has not been executed in this round.

## 9. Changed files

- `src/training/gradient_compensation.py`
- `src/train.py`
- `configs/loss/alphaflow.yaml`
- `infra/experiments/experiments-alphaflow.yaml`
- `scripts/bgc_synthetic_benchmark.py`
- `tests/test_gradient_compensation.py`
- `tests/test_gradient_compensation_distributed.py`
- `docs/BGC.md`
- `docs/BGC_REVIEW_ROUND2.md`

## 10. Remaining limitations

- First-order descent does not imply Adam descent; the monitor exists precisely
  to measure this.
- `L_I` is signed and should not be treated as a non-negative standalone loss.
- The lower-bound strategy can be infeasible near exact opposition and will
  explicitly skip rather than weaken the guarantee.
- DDP is validated by process simulation, not physical multi-GPU execution.
- FSDP is still rejected for BGC.
- No FID, FDD, FCD, checkpoint, or image-quality claim is made from this round.
Superseded historical note: the final implementation is documented in
`docs/BGC_FINAL_DELIVERY.md`. This file records the earlier round-2 review.
