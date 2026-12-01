# P0 CPU verification report (frozen theory v3.14)

Date: local CPU run, no GPU / no training / no dataset access / no server.
Environment: Python 3.12.10, torch 2.15.0+cpu, CUDA unavailable.

## Status: P0 CPU-side checks pass

```
python -m pytest p0 -q            -> 44 passed
python -m pytest tests -q         -> 44 passed (existing repo suite, unchanged)
ruff check p0 --select F          -> clean
```

Everything below ran as lightweight float64 CPU unit tests. No training step,
no FID computation, no experiment directory was created.

## Checklist coverage

| Frozen P0 item | Implementation | Result |
|---|---|---|
| Differentiable AdamW vs `torch.optim.AdamW` (bias correction, eps outside sqrt, decoupled wd, global clip, param groups, lr schedule, multi-step state) | `p0/adamw.py`, `test_adamw.py` | pass (atol 1e-12) |
| Meta-gradient finite difference | `p0/meta.py`, `test_meta.py` | pass (FD rel 1e-5) |
| T2 `(K_update,K_unroll)=(4,2)`: real trajectory == differentiable trajectory, truncation at segment start, phi updated once, independent truncated reference gradient | `p0/meta.py`, `test_meta.py` | pass (atol 1e-12) |
| LASSQ/DNRM2 stable norm; min-normal vs min-subnormal vs intermediate-underflow flags; overflow not silent | `p0/numerics.py`, `test_numerics.py` | pass |
| `fsum` reduces only summation error; cosine definition unchanged; compensated-sum cross-check | `p0/numerics.py`, `test_numerics.py` | pass |
| Scaled-space Gram with separate `tau_lambda` (`||g||^2`) and `tau_det` (`||g||^4`) | `p0/numerics.py`, `test_numerics.py` | pass |
| SVD/QR-primary classification with independent `absolute_near_rank_deficient`, `ratio_near_rank_deficient`, `precision_floor_flag`, `rank_deficient_below_precision_floor` | `p0/numerics.py`, `test_numerics.py` | pass |
| Hard-constraint active-set solve, exact collinear same/opposite analytics (gated behind `exact_collinear=True`), zero-gradient feasibility, KKT certificate, non-unique multipliers, `u=0` boundary | `p0/kkt.py`, `test_kkt.py` | pass |
| Five bound states and clipping re-verification (`clipped_infeasible`) | `p0/kkt.py`, `test_kkt.py` | pass |
| Global vs per-block projection (distinct settings), rank-1 fallback, tiny-but-nonzero gradients not treated as zero, Random-orth control | `p0/projection.py`, `test_projection.py` | pass |
| T1-A rel F1/F2/F3, align, fixed; wd cancellation in relative difference; zero-change smoothing and finite gradients | `p0/t1a.py`, `test_t1a.py` | pass |
| V1 24+2K feature dimensions and chunked MLP forward/backward equivalence | `p0/features.py`, `test_features.py` | pass |
| Data-split and 8+8 budget pre-registration (written rules, not executed) | `p0/preregistration/` | template committed |

## Notes / decisions made while implementing the frozen definitions

1. **Exact collinearity is caller-asserted.** `solve_hard_constraints` no longer
   infers "exact collinear" from a float `det == 0` check; real data always goes
   through SVD/QR classification. Constructed tests pass `exact_collinear=True`.
   This follows v3.14 ("构造性精确共线走解析分支；真实数据按 r 分类").
2. **F3 uses the lower-bound homogeneous form** `[-kappa*||g||*||du|| - <g,du>]_+^2`
   so that its `eps -> 0` feasible set matches F1 (`cos >= -kappa`), consistent
   with the frozen statement that F1/F3 have the same feasible set in the limit.
3. **Smoothing at `du=0`:** F1 uses `sqrt(||du||^2+eps^2)`; F3 uses
   `sqrt(||du||^2+eps^2)-eps` (zero at origin); align also uses the zero-at-origin
   smoothed norm so a zero step gives exactly zero loss.
4. **T1-g-b constant regularizers** (`||dg||^2`, `||dg_hat||^2`) are not given a
   pseudo-theoretical role in code; they stay experimental candidates only.

## Server-side P0 items still open (not executable here)

- extract Meta-Train / Meta-Holdout / Dev / Final latents from the ImageNet val
  split, hash the split files, assert disjointness and per-class coverage;
- training-scale profiler: T2 step time, per meta-update time, peak memory,
  tensor retention/release strategy with V1 feature buffers and backward
  gradient accumulation included;
- new 30k Final FID reference pipeline (Inception feature extraction) and the
  paired eval-seed protocol;
- BGC and scheme-three 8+8 launch scripts plus GPU-hour accounting;
- real-data statistics of the near-rank / precision-floor branches.

## Next step

If the server-side P0 checks above pass and no deterministic conflict with the
frozen v3.14 definitions is found, proceed to P1-P4. No further theory revision
is planned.
