# P0 pre-registration — P1 search budget: 8+8 and shared baselines (v3.14 frozen)

Status: **template, not executed**. This file fixes the accounting rule so the
scheme-three search and the BGC search get equal budgets.

## Meaning of "8+8"

- **8+8 = the formal screening configurations only**: 8 scheme-three configs and
  8 BGC configs. It does **not** include shared baselines, evaluation runs, or
  the optional reference replicate.
- Both searches use the same 5k protocol, the same data (Train 100k), the same
  training seed list, the same Dev split, and the same evaluation seeds.
- Search budgets are aligned: `8 x 5k` for scheme three and `8 x 5k` for BGC
  (BGC uses a staged 4+4 design, still 8 runs total).
- The selected best config of each method is called
  **"best-tested under budget"**, not a global optimum.

## Scheme-three 8 configs (2^3 full factorial)

Factors: input `{I1, I4}`, target `{T1-g-b, T2-J2-A}`, architecture
`{V1-a, V1-b(K=8, CountSketch)}`; fixed `rho=0.1`, `K_update=K_unroll=1`,
project defaults, 5k steps, one seed.

| # | input | target | architecture | rho |
|---|---|---|---|---|
| C1 | I1 | T1-g-b | V1-a | 0.1 |
| C2 | I1 | T1-g-b | V1-b K=8 | 0.1 |
| C3 | I1 | T2-J2-A | V1-a | 0.1 |
| C4 | I1 | T2-J2-A | V1-b K=8 | 0.1 |
| C5 | I4 | T1-g-b | V1-a | 0.1 |
| C6 | I4 | T1-g-b | V1-b K=8 | 0.1 |
| C7 | I4 | T2-J2-A | V1-a | 0.1 |
| C8 | I4 | T2-J2-A | V1-b K=8 | 0.1 |

Estimable with 8 single-seed runs: main effects, all pairwise interactions, and
a (no-pure-error) 3-way interaction. Not estimable: I2/I3, T1-A, other J, V2/rank,
other K, other rho, K_unroll>1, pre/post-Adam, clip settings, spatial ablation,
seed variance. Single-seed 8 configs are **screening only**; no significance claim.

## BGC 8 configs (staged 4+4)

- Stage 1 (4 runs): `lower_bound` x `delta in {0.05, 0.1, 0.2, 0.5}` -> pick `delta*`.
- Stage 2 (4 runs): `delta*` x {`lower_bound` (reference), `progress_guard kappa=0.2`,
  `progress_guard kappa=0.5`, `gate 0.7`} -> pick the best.

## Shared baselines (counted separately, identical for both methods)

| Item | Runs | Notes |
|---|---|---|
| B0 (AlphaFlow) | 1 | fixed official config; shared reference |
| Reference scheme-three config C1 | 0 extra | already inside the 8 |
| BGC default (`delta=0.1`, lower_bound) | 0 extra | inside the staged 8 |
| Optional C1 second-seed replicate | 1 | only if budget allows; early seed-noise estimate |

## Accounting rule

- Report separately: scheme-three search GPU-hours, BGC search GPU-hours,
  shared-baseline GPU-hours, evaluation GPU-hours, total.
- `scheme-three search == BGC search`; baselines are common and do not favour
  either method.
- P2-P4 keep the same shared baselines and paired seed/eval-seed design; P4 uses
  3-5 seeds (2 seeds only preliminary).
