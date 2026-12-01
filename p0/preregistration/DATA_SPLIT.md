# P0 pre-registration — data roles and splits (v3.14 frozen)

Status: **template, not executed**. No data is downloaded or generated here.
This file fixes the roles and the disjointness rule before any P1 run.

## Roles

| Role | Source | Size targets | Used for | Must NOT be used for |
|---|---|---|---|---|
| Train | existing 100k train latents | 100k (100/class) | training all generator arms (B0 / BGC / scheme three) | J targets, FID evaluation |
| Meta-Train | new latents from ImageNet val split | 10k (10/class) | computing J and updating phi | generator training, Final |
| Meta-Holdout (optional) | val split, disjoint | 5k (5/class) | monitoring meta overfitting only (no phi update) | phi updates, Final |
| Dev | val split, disjoint | 5k (5/class) | hyperparameter/model selection, dev FID | phi updates, Final |
| Final | val split, disjoint | 30k (30/class) | final FID reference, evaluated once in P4 | any training / tuning |

ImageNet val has 50k images (50/class); 10k + 5k + 5k + 30k = 50k covers the
whole split with disjoint subsets. If Meta-Holdout is dropped, use 10k/5k/35k
and record the deviation in the run metadata.

## Disjointness rules (hard)

1. Split files (e.g. `p0_splits/{meta_train,meta_holdout,dev,final}.txt`) are
   generated once, hashed, committed, and never regenerated per run.
2. No file may appear in two roles; the audit script must assert empty
   intersections and report the class histogram per role.
3. Train and Meta-* / Dev / Final come from different ImageNet splits
   (train vs val), so the generator never sees evaluation data.
4. J2-B/J2-C real reference samples come only from Meta-Train. Final is strictly
   excluded from any J computation.
5. Final is touched only in P4 for the pre-registered finalists; any use before
   that invalidates the run.

## Seeds

- Training seeds (final P4): pre-registered list `[0, 1, 2, 3, 4]`; use 3–5.
- Evaluation noise seeds and class-label seeds: identical across methods so that
  paired differences are possible; fixed in the eval config, not per method.
- 2-seed results must be labelled "preliminary evidence".

## Audit checklist (must pass before P1)

- [ ] all four/five split files exist, hashed, committed;
- [ ] pairwise intersections empty;
- [ ] per-class coverage matches targets (10/5/5/30);
- [ ] no overlap between Train and any eval role;
- [ ] Final not present in any training or phi-update manifest;
- [ ] seed list and eval-seed list recorded in the run metadata.
