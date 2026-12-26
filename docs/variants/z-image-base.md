# z-image-base

Z-Image base (Tongyi-MAI) — non-distilled, 50-step CFG recipe. The first non-FLUX model with a TeaCache mini-kernel; unlike the FLUX variants, its gate is calibrated on a latent-dependent internal signal rather than a cheap modulation input.

## Construct via mflux

```python
from mflux.models.z_image.variants.z_image import ZImage
from mflux.models.common.config.model_config import ModelConfig

flux = ZImage(quantize=8, model_config=ModelConfig.z_image())
```

Z-Image base and Z-Image Turbo are the same `ZImage` class, distinguished by `model_config.aliases` (base: `["z-image", "zimage"]`; turbo: `["z-image-turbo", "zimage-turbo"]`). The detector matches base only; Turbo is not a registered variant and falls through to `IncompatibleModelError`.

## Weights on mflux 0.25.0

The speed, memory and sweep figures on this page come from the original weights (`Tongyi-MAI/Z-Image`), on mflux releases before 0.25.0. From mflux 0.25.0, `ZImage(quantize=8, model_config=ModelConfig.z_image())` loads the published 8-bit copy, `mflux-community/z-image-base-mflux-q8`, unless only the complete original is already on disk. `-q 8` on the command line does the same. With a LoRA, mflux by default merges it into the original weights before quantizing, so it loads the original even when the copy is on disk. TeaCache's speed on the copy has not been measured.

A full repo name or a path passed as `model_path` (`--model`) is loaded as given. To keep the original and quantize it while loading, name the full repo:

```python
flux = ZImage(quantize=8, model_config=ModelConfig.z_image(), model_path="Tongyi-MAI/Z-Image")
```

On the command line, pass `--model Tongyi-MAI/Z-Image`.

## Recipe + defaults

- Default recipe: 50 steps, `guidance=4.0` (CFG), quantize=8
- Default `rel_l1_thresh`: **0.12** (per-variant default, set at the SSIM knee from the sweep)
- skip-window defaults: `skip_first_n_steps=1`, `skip_last_n_steps=1`

At the 512×512 red-apple bench recipe on M1 Max 32 GB (subprocess-per-rep, 3 reps, q8, mflux 0.18.0, the bench as of the v0.10.0 work, 2026-08-15):

| Condition | Median wall-clock | Peak memory |
|---|---|---|
| vanilla | 227.4 s | 17.2 GiB |
| wrapper, no gate (compile path bypass only) | 228.9 s | 11.5 GiB |
| wrapper, gated (full TeaCache) | 174.2 s | 11.5 GiB |

The record (`_artifacts/v0.10.0_bench_z_image.json`) has no commit or dirty field, no timestamp and no MLX version; its install-time version string names commit 90fca33. The date comes from the README at the v0.10.0 release. MLX 0.31.2 per the lock file at c33e8d5, the commit that added the record. The gate measured is the one as of the v0.10.0 work, which differs slightly from the release's. mflux 0.22.0 moved Z-Image's transformer to bfloat16, which changes its speed and images, and mflux 0.24.0 changed the default image decode, so the speedup and the memory peaks hold for mflux 0.18.0; this row was measured there and not since.

- **Combined speedup: 1.31×** (gating 1.31×, compile-avoidance 0.99×)
- The wall-clock win is entirely gating. `mx.compile`-path avoidance is not a tailwind on Z-Image — the no-gate wrapper runs at vanilla speed (228.9 s vs 227.4 s; the eager re-walk neither beats nor loses to mflux's compiled `_predict` on this model), so the whole 1.31× is step-skipping.
- Peak memory drops from 17.2 GiB to 11.5 GiB. This is the eager wrapper bypassing mflux's compiled `_predict`, not the skip path: the no-gate wrapper shows the same ~11.5 GiB peak. Same effect documented on klein-base-9b.
- Skip count stable across reps: 15 of 48 active steps skipped at `rel_l1_thresh=0.12`, never two in a row (max consecutive-skip streak 1). SSIM 0.991 vs vanilla on this prompt; that SSIM comes from the threshold sweep below, not from the bench.
- v0.7.0 reported 1.17× at this recipe (245.3 s → 209.4 s, `_artifacts/_bench_z_image_v0_7_0.json`, which records mflux 0.17.5 but has no commit or dirty field, no date and no MLX version; its install-time version string names commit c9db998 and marks uncommitted changes at install time). The skip counts are identical (the record stores counts, not which steps were skipped); the cause of the gap is not recorded.

Run the recipe with `uv run python scripts/bench_speedup.py --variant z-image --three-way --reps 3 --report out.json`; the script now times a different span, so see [Reproduce a row](../benchmarks.md#reproduce-a-row) first. Full report at `_artifacts/v0.10.0_bench_z_image.json`.

An earlier single run at 640×896 and q8 also showed a speedup, but no committed record holds that run. The comparison page has a recorded single run, at a different size: [docs/comparison/z-image-base.md](https://github.com/IonDen/mlx-teacache/blob/main/docs/comparison/z-image-base.md).

## Threshold sweep

`scripts/sweep_threshold_z_image.py` sweeps `rel_l1_thresh` at the 512² recipe and records skip count + SSIM vs vanilla per threshold. SSIM holds ≥ 0.99 through 0.12 (15/48 skips, SSIM 0.991), then drops to ~0.974 at 0.15 and plateaus. 0.12 is the quality-first knee — the last threshold before the cliff.

The record is `_artifacts/sweeps/z-image-base_2026-05-31.json`. Its speed column is one gated run per threshold against one plain run of 246 s, while the three-rep bench above has a plain median of 227 s. The rows read high because their speed is measured against that slower plain run, and the 0.30 row shows a speedup below 1×, one slow run and not a result.

What the record leaves out: its date, 2026-05-31, is the file time on the machine when the record was made, and the file name carries it (git keeps no file times). It names no MLX or mflux version, hardware, commit or uncommitted-changes flag; `uv.lock` at c6a4109 pins mflux 0.17.5 and MLX 0.31.2. mflux 0.22.0 moved Z-Image's transformer to bfloat16, which changes its speed and images, and mflux 0.24.0 changed the default image decode, so these scores hold for mflux 0.17.5. Commit c6a4109, made shortly before the run, has the script as it then stood; whether the working tree matched it is unknown. The sweep predates the gate change in 0.10.0. The images behind the SSIM scores are not published. [`docs/calibration.md`](../calibration.md#threshold-sweep-records) lists the gaps for all four sweep records.

## CFG (guidance > 1.0)

CFG runs through a per-branch gated path (`zimage_cfg_forward_with_gate`). The transformer runs twice per step (positive and negative caption); the gate decision is driven by the positive branch's Signal B and applied to both branches, each maintaining its own cached residual. CFG combine matches mflux's `z_image.py`: `noise + guidance * (noise - negative_noise)` (note this differs from the FLUX.2 form `neg + g*(pos - neg)`). The eager-Python wrapper diverges from vanilla mflux's compiled `_predict` by dispatch noise that compounds to cosine ≥ 0.99 at `rel_l1_thresh=0` — above the parity gate (`tests/test_parity_z_image.py`), not bit-exact.

## Coefficient provenance

Z-Image's adaLN modulation is timestep-only (content-independent), so there is no cheap caption-independent modulation input to gate on, the way the FLUX variants use. The calibration tapped two candidate latent-dependent signals and fit a degree-4 origin-constrained polynomial for each:

- **Signal A** — noise-refiner output rel-L1 (image-only, caption-independent). Rejected: R² = 0.069. Its consecutive-step rel-L1 sits in a compressed [0.01, 0.12] range that cannot track the body change.
- **Signal B** — first-main-layer residual rel-L1 (caption-dependent). **Selected**: R² = 0.400, held-out R² = 0.179.

Signal B's R² is in line with the shipped FLUX.2 variants (klein-base-4b ships at 0.106, klein-9b at 0.471); per-step fit R² is not the arbiter of caching efficacy — the rescale-polynomial plus the accumulator threshold is, and the sweep confirmed a usable skip-vs-SSIM knee.

- `scripts/calibrate_z_image.py --fit-mode origin`
- 10 prompts (7 fit / 3 held-out) × 50 steps × seed=42 on M1 Max 32 GB, q8, 512×512, guidance=4.0 (CFG)
- A first-step self-check asserts the capturing re-walk's CFG noise matches `transformer(...)` at cosine ≥ 0.999 (faithful-port guard)
- Stored verbatim in `src/mlx_teacache/variants/z_image_base/config.py::COEFFICIENTS`

Full report: `scripts/_calibration_z_image.json`.

## Cache contract

The mini-kernel re-walks `ZImageTransformer.__call__`: patchify → noise refiner → caption embed → context refiner → concat (`unified_in`) → 30 main layers (`main_out`) → final layer → unpatchify → negate. The gate signal is the first-main-layer residual; on a compute step it caches `cached_residual = main_out - unified_in` per CFG branch, and on a skip it reconstructs `main_out = unified_in + cached_residual` from the current step's freshly computed prelude. A skip runs the prelude plus one of the 30 main layers (to produce the gate signal), then reuses the cached residual for the other 29.

## License

[`Apache-2.0`](https://huggingface.co/Tongyi-MAI/Z-Image). Permissive, not gated — no acceptance flow required (unlike the FLUX Non-Commercial variants).

## Quirks

- **Default threshold is 0.12, not the package fallback 0.20.** The default comes from the variant's `DEFAULT_THRESH`.
- **q8, not q4.** Z-Image's pinned recipe is 8-bit. The bench and comparison harnesses carry a per-variant quantize for this reason.
- **Calibrated range (0.12.0).** The gate evaluates the signal-B polynomial only inside the range of deltas it was fitted on, 0.0279 to 0.2591 (`CALIBRATED_RANGE`). A smaller delta is priced at 0.082, the fit's value at the bottom of that range, instead of the near-zero the curve gives below its data; a larger one always computes. At the 0.12 default this allows at most one skip in a row. The 512² bench recipe's decisions are unchanged; see `docs/calibration.md`.
- **bfloat16 stream on newer mflux.** mflux's main branch, after the 0.21.0 release, runs Z-Image's hidden stream in bfloat16 (`--float32` opts back into float32). From 0.13.1, TeaCache casts its timestep embedding through mflux's own `stream_t_emb` when the transformer has one, so a TeaCache run uses the same dtypes as plain mflux in both modes. Without the cast, such a build would run a mixed stream: the caption path in bfloat16 through mflux's attention and the rest in float32, which matches neither mode. mflux 0.17.5 to 0.21.0 have no such method and behave exactly as before; the coefficients and default threshold are unchanged on every build. On the bfloat16 stream the gate skips slightly less: at the 512×512, 50-step, guidance 4.0 recipe the default threshold still skipped a few fewer steps than the 15 above, and the image stayed very close to plain mflux. The script and record of that run were not kept in this repository. With mflux's prediction step on its eager path, a TeaCache run at threshold 0 is bit-identical to plain mflux. On chips where mflux compiles that step (M1/M2 Max and Ultra, M3 and later), threshold 0 differs from plain mflux by compiled-versus-eager rounding, which is larger in bfloat16 than in float32.
- **Self-contained mini-kernel.** The variant defines its own internal handle and forward and imports no sibling variant — only the model-agnostic `_kernel/`, the public handle, and the shared mflux lifecycle helpers.
- **Repeatability across a compiled/eager switch needs one line on mflux 0.19 with MLX 0.32; mflux 0.20 fixes it upstream.** mflux 0.19 builds Z-Image's rotary tables (`transformer.rope_embedder.freqs_cis`) as lazy arrays it never evaluates. On MLX 0.32 a compiled vanilla `_predict` traces that pending graph into the compiled function, while the first eager pass through the transformer (TeaCache's proxy, or any direct call) materialises the tables with the eager kernels, and every later compiled run then captures those values. Measured on an M1 Max with mflux 0.19.1 and MLX 0.32.2: a bare `mx.eval` of the tables, with no TeaCache in the process, moves the next vanilla latent by max-abs 6.25e-2 (cosine 0.999977) on the 8-step parity recipe; on MLX 0.31.2 nothing moves. `restore()` puts back every attribute it changed; the materialised tables are what persists, and any eager use of the transformer produces them. If you compare vanilla runs before and after using TeaCache and want them bit-identical on mflux 0.19, run `mx.eval(*flux.transformer.rope_embedder.freqs_cis)` once after loading the model; the parity tests do exactly that. From mflux 0.20, `RopeEmbedder.__init__` evaluates the tables itself (mflux issue #714), so the line is redundant there and harmless.
- The comparison harness clears the MLX buffer cache between reps for this variant (`clear_cache_between_reps=True`); a single 640×896 q8 generation peaks ~18.7 GB, but the cache accumulates across reps in one process and OOMs the Metal command buffer without it.
