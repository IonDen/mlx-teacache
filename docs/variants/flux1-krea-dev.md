# flux1-krea-dev

FLUX.1 Krea [dev] (Black Forest Labs with Krea) — a FLUX.1-dev-architecture finetune that mflux loads through its FLUX.1 path. It shares the transformer and the gate signal with `flux1-dev`, so the variant reuses the FLUX.1 proxy strategy verbatim; what it does not share is the polynomial. Krea changes far more per denoising step than dev, and FLUX.1-dev's coefficients do not transfer, so this variant carries its own calibration and its own default threshold.

## Facts

- Model: [`black-forest-labs/FLUX.1-Krea-dev`](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev), gated (accept the licence on the model page; needs an HF token).
- License: FLUX.1-dev Non-Commercial License, same as `flux1-dev`.
- Recipe: 28 steps, guidance 4.5 (the model card's), 512×512 for the committed numbers; non-distilled.
- Detection: mflux's `krea-dev` / `dev-krea` aliases. `flux1-dev`'s detector matches only `dev`, so the two never collide.
- Default `rel_l1_thresh`: **0.30**, set at the sweep knee (below).
- Patch strategy: FLUX.1 proxy transformer (`ProxyFlux1Transformer` + `flux1_forward_with_gate`), so the `flux.parameters()` caveat from the README applies here too.

## Coefficients: why FLUX.1-dev's tuple was rejected

`scripts/calibrate_flux1.py --model krea-dev` captured per-step pairs of gate-signal change and body-output change for ten calibration prompts at the recipe above (270 pairs). Scored on those pairs, FLUX.1-dev's vendored tuple gives **R² −496**: its dominant 499·x⁴ term, fit on dev's small per-step changes (relative L1 around 0.1–0.25), explodes at Krea's (0.06–0.66). A fresh degree-4 fit on Krea's own pairs gives **R² 0.68** (free fit; the origin-constrained fit gives 0.66 and was not chosen). That is between the FLUX.2 family (0.11–0.65) and Qwen-Image (0.85), and the sweep, not the R², sets the quality bar. The fit and the score are committed in `scripts/_calibration_flux1_krea_dev.json`, and a test pins the config tuple to it.

One property of the fit matters for users: its intercept is about 0.40, and the smallest predicted change per step over the calibration trajectories is about 0.26. The package fallback `rel_l1_thresh=0.20` would therefore never skip on Krea; the per-variant default exists because of that. This follows from the fit; no run at 0.20 was recorded, because the sweep below starts at 0.30.

## Threshold sweep

`scripts/calibrate_flux1.py --model krea-dev --sweep 0.30,0.35,0.40,0.60,0.80`, red-apple prompt, seed 42, 28 steps, guidance 4.5, 512×512, q4, one gated generation per threshold against a vanilla reference. The record is `_artifacts/sweeps/flux1-krea-dev_2026-09-05.json`:

| `rel_l1_thresh` | Skipped (of 26 active) | Longest streak | SSIM vs vanilla | Single-rep speedup |
|---|---|---|---|---|
| 0.30 | 10 | 1 | 0.990 | 1.52× |
| 0.35 | 12 | 1 | 0.890 | 1.80× |
| 0.40 | 13 | 1 | 0.888 | 1.91× |
| 0.60 | 16 | 2 | 0.866 | 2.47× |
| 0.80 | 18 | 3 | 0.863 | 3.12× |

The speed column is one gated run per threshold against one plain run of 129 s; the three-rep bench below has a plain median of 125 s. Several rows sit above what their skipped steps allow (for example 3.12× at 0.80, where 18 skipped steps out of 28 give at most 2.80×), so read the column as single timings. The bench below is the headline.

What the record leaves out: its date, 2026-09-05, is the file time on the machine when the record was made, and the file name carries it (git keeps no file times). It names no MLX or mflux version, hardware, commit or uncommitted-changes flag; `uv.lock` at 3b86c8b pins mflux 0.18.0 and MLX 0.31.2. mflux 0.22.0 loads the bias of FLUX.1's last normalization layer again, which changes its images slightly, so these scores hold for mflux 0.18.0. The script was committed on a working branch before the run and reached main in 3b86c8b; whether the working tree matched that commit is not recorded. The images behind the SSIM scores are not published. [`docs/calibration.md`](../calibration.md#threshold-sweep-records) lists the gaps for all four sweep records.

The Krea fit and its 0.30 default were committed about two minutes after the sweep's last run, and the sweep's 0.30 skip pattern equals the shipped bench's in all three reps, so the sweep most likely ran with that fit.

The knee is sharp: 0.30 holds SSIM 0.99 while skipping 10 of the 26 active steps in a strict alternation, and 0.35 already drops under the 0.90 bar the FLUX.1 quality gate uses. Raising the threshold buys speed at a visible cost on this model, so 0.30 ships and the parity lane pins a 9–11 skip band with an SSIM floor of 0.95 at that default.

## Benchmark

`scripts/bench_speedup.py --variant krea-dev --three-way --reps 3`, red-apple prompt, seed 42, 28 steps, guidance 4.5, 512×512, q4, one fresh subprocess per (condition, rep) so every timing starts cold, chunks interleaved rep-outer, medians of three (M1 Max 32 GB, macOS 26, mflux 0.18.0, 2026-09-05; `_artifacts/v0.11.0_bench_krea_dev.json`):

| Condition | Rep seconds | Median | Skipped (of 26 active) |
|---|---|---|---|
| vanilla | 125.3 / 129.3 / 123.9 | 125.3 s | — |
| wrapper, no gate (`rel_l1_thresh=0.0`) | 121.4 / 127.1 / 119.5 | 121.4 s | 0 |
| wrapper, default 0.30 | 77.2 / 79.6 / 66.5 | 77.2 s | 10 in every rep, longest streak 1 |

The record names commit 040056a, notes uncommitted changes in the working tree without listing files, and has no MLX version field; MLX 0.31.2 per the lock file at 040056a. It has no date field; the date comes from its chunk timestamps. The run started 43 seconds before that commit was made, and the commit before the run still had FLUX.1-dev's coefficients and a 0.20 default, so this variant's own coefficients and 0.30 default were not committed when the run started. `scripts/` and `src/` are identical at 040056a and at e5bd1da, the commit that added the record, on the pull-request branch (public in [PR #35](https://github.com/IonDen/mlx-teacache/pull/35)). mflux 0.22.0 restored a bias in the model's last layer, which changes FLUX.1's images slightly, so the figure holds for mflux 0.18.0.

**1.62× combined** against plain mflux (limit 1.56×). The gated run is about **1.57×** faster than the no-gate run (121.4 s → 77.2 s). The no-gate wrapper's 1.03× over plain mflux is within the rep-to-rep range, and mflux does not `mx.compile` the FLUX.1 predict step, so there is no compiled path for the eager proxy to avoid. Both the 1.62× and the 1.57× are above the 1.56× limit that 10 skipped steps of 28 allow ([Benchmarks footnote ⁷](../benchmarks.md#benchmarks) has the arithmetic), and the record does not say why. One gated rep was much faster than the other two (see the table), and this row will be measured again. Every rep produced the same skip pattern (`CCCSCSCSCSCSCSCSCSCSCSCCCCCC`: the forced first step, the seed step, then a strict alternation until the trailing forced steps). Peak memory 11.1 GiB in every condition; the report's load-time peak reads 0 because mflux materialises weights on first use, so the loop peak is the whole story here.

## Reproduce

`bench_speedup.py` now times a different span than it did for the table above: see [Reproduce a row](../benchmarks.md#reproduce-a-row).

```bash
uv run python scripts/calibrate_flux1.py --model krea-dev --max-prompts 1        # capture, one prompt per invocation
uv run python scripts/calibrate_flux1.py --model krea-dev --score-coefficients 498.651651244,-283.781631,55.8554382,-3.82021401,0.264230861
uv run python scripts/calibrate_flux1.py --model krea-dev --sweep 0.30,0.35,0.40,0.60,0.80 --max-units 1
uv run python scripts/bench_speedup.py --variant krea-dev --three-way --reps 3 --max-chunks 3 --report out.json
uv run pytest tests/test_parity_krea.py -m parity
```
