# P0 implementation verification (frozen theory: v3.14)

CPU-only reference implementations and tests for the P0 checklist of the
frozen scheme-three theory (v3.14). **No training, no GPU, no dataset access,
no experiment launches.**

Run from the repository root:

```bash
python -m pytest p0 -q
```

## What is verified here (CPU, float64)

| v3.14 P0 item | Module / test |
|---|---|
| Differentiable AdamW equivalence (bias correction, eps placement, decoupled wd, global clip, param groups, lr schedule) | `p0/adamw.py`, `p0/tests/test_adamw.py` |
| Meta-gradient finite-difference check | `p0/meta.py`, `p0/tests/test_meta.py` |
| T2 `(K_update, K_unroll)=(4,2)` dry run: real == differentiable trajectory, truncation at window start, phi updated once | `p0/meta.py`, `p0/tests/test_meta.py` |
| Stable norm (LASSQ/DNRM2 style), min-normal / min-subnormal / intermediate-underflow flags | `p0/numerics.py`, `p0/tests/test_numerics.py` |
| Scaled-space Gram auxiliary with separate `tau_lambda` / `tau_det` | `p0/numerics.py` |
| SVD/QR-primary classification with independent flags (`absolute_near_rank_deficient`, `ratio_near_rank_deficient`, `precision_floor_flag`, `rank_deficient_below_precision_floor`) | `p0/numerics.py`, `p0/tests/test_numerics.py` |
| Hard-constraint active-set solve, exact collinear analytics, zero-gradient feasibility, KKT certificate, non-unique multipliers, `u=0` boundary | `p0/kkt.py`, `p0/tests/test_kkt.py` |
| Five bound states and clipping re-verification | `p0/kkt.py`, `p0/tests/test_kkt.py` |
| Stable global/per-block span projection and random-orthogonal control | `p0/projection.py`, `p0/tests/test_projection.py` |
| T1-A rel F1/F2/F3, align, fixed; relative wd cancellation; smoothing edge cases | `p0/t1a.py`, `p0/tests/test_t1a.py` |
| V1 24+2K feature dimensions and chunked MLP equivalence | `p0/features.py`, `p0/tests/test_features.py` |
| 99k/1k data split and 8+8 search budget rules (written pre-registration) | `p0/preregistration/` |

## What is NOT covered here (requires the server / P0 on real data)

- extraction of the Meta-Train / Meta-Holdout / Dev / Final latents from the
  ImageNet val split and disjointness audit;
- the actual training-scale profiler (T2 step time / peak memory / tensor
  retention and release strategy);
- the new 30k Final FID reference pipeline (Inception feature extraction);
- BGC / scheme-three 8+8 configuration launch scripts and GPU-hour accounting;
- real-data statistics of the near-rank / precision-floor branches.

These stay as server-side P0 items; nothing here asserts training results.

## Frozen constants (single source of truth)

- `EPS64`, `MIN_NORMAL64`, `MIN_SUBNORMAL64` (numerics.py)
- classification thresholds `eps_g_abs=1e-12`, `tau_rank=1e-8`,
  `tau_floor=10*eps64`, `tau_consistency=1e-6`, `c_neg=100`
- AdamW clip epsilon `1e-6` (matches `torch.nn.utils.clip_grad_norm_`)
