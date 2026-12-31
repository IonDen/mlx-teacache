# Changelog

All notable changes to this project are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- For contributors: `scripts/bench_speedup.py` now loads the weights, encodes the prompt and runs a discarded 4-step warm-up before the clock starts, so it times denoising and decoding. It always loads the original weights by their full repo name, and the report names the repo and commit it read. It records the memory peak of the generation beside that of the whole process. The report schema is now 5, its seconds are not comparable with those of older reports, and `compile_avoidance_ratio` is now `vanilla_over_nogate_ratio`. No published figure changed.

### Documentation
- The documentation now says that TeaCache decides each skip from an estimate of the change, and that on FLUX.2 Klein base 4B this estimate can be small where the input change is large.

## [0.18.2] — 2026-12-25

Upgrade if you run mflux 0.25.0. Up to 0.18.1, `apply_teacache` warns once per process there that the mflux version is untested, and still patches the model; 0.18.2 does not warn. The offline test suite passes on mflux 0.25.0 with no model weights. Z-Image was also run on real weights (M1 Max 32 GB, mflux 0.25.0, MLX 0.32.5, 512x512, 8-bit, 50 steps, guidance 4.0, one run each). With the original weights (`Tongyi-MAI/Z-Image`), TeaCache skipped 13 of 50 steps, with SSIM 0.9901 against plain mflux. With the published 8-bit copy (`mflux-community/z-image-base-mflux-q8`), it skipped 12 of 50, with SSIM 0.9892. Two shorter 8-step checks, threshold-0 parity and the skip path, also passed on both (record: `_artifacts/parity/z-image-base_mflux-0.25.0_2026-12-25.json`). No other model was run on real weights on 0.25.0, and no speed was measured. The gate, the defaults, the coefficients, every published figure and the supported ranges are unchanged.

### Changed
- `apply_teacache` no longer warns that mflux 0.25.0 is untested. A newer release, 0.25.1 for example, still gets the warning.
- mflux 0.25.0 dropped the attention masks in Z-Image. There, 0.18.1 still passes masks that let everything through; 0.18.2 passes none, as mflux does.

### Documentation
- From mflux 0.25.0, `quantize=` and `-q` can load a ready-made quantized copy from `mflux-community` instead of the original weights. The README, the benchmarks page and the Z-Image page now say so, and the last two show how to keep the original.

## [0.18.1] — 2026-11-26

Upgrade before you move to the first mflux release that includes mflux pull request [#1021](https://github.com/mflux-community/mflux/pull/1021). That change was merged into mflux's main branch on 2026-11-25 and is in no release yet; the newest release is 0.24.0. With 0.18.0, every Z-Image generation with TeaCache fails with a `TypeError` on that mflux, before its first denoising step. The offline test suite passes on mflux 0.24.0, and in CI it also passes against mflux's main branch, which carries the change. A check reads mflux's source and fails if the call no longer fits the patch. The gate, the defaults, the coefficients, every skip decision and every published number are unchanged. Nothing was measured for this release and nothing was run on real weights.

### Fixed
- mflux pull request #1021 added SSD streaming for Z-Image. It also changed how mflux builds Z-Image's denoising step: mflux now passes a new `compile_predict` argument on every generation. The Z-Image patch in 0.18.0 does not accept that argument, so on the first mflux release with the change, every Z-Image generation with TeaCache fails with a `TypeError` before its first denoising step, after the weights have loaded. mflux 0.24.0 and older are not affected. Z-Image and FLUX.2 Klein now accept the argument, positionally or by keyword. FLUX.2 Klein does not receive it from mflux today.
- If a future mflux passes any other keyword argument the patch does not know, you now get `IncompatibleModelError` that names the argument, the installed mflux version and the mlx-teacache version. Before, you got a bare `TypeError`. This is a clearer error, not a fix for that future mflux.

### Changed
- `apply_teacache` now refuses a model built with mflux's SSD streaming (mflux accepts `ssd_stream=True` for any Z-Image model from Python; `--ssd-stream` on the Z-Image Turbo command line). It raises `IncompatibleModelError` before it changes anything. TeaCache does not support streaming yet. mflux 0.24.0 has no such option, so nothing changes there.
- On Z-Image and FLUX.2 Klein, each generation now checks that the TeaCache patch is the denoising step in use. If a future mflux builds that step some other way, the generation stops at its first step with `IncompatibleModelError`, which names the model class, the mflux version and the mlx-teacache version. Before, it would have finished an image without TeaCache. Call `handle.restore()` to get plain mflux back. FLUX.1 and Qwen-Image do not get this check.

### Documentation
- The threshold-sweep records behind the published similarity figures for Qwen-Image, Qwen-Image-2512, Z-Image and FLUX.1 Krea [dev] are now in the repository under `_artifacts/sweeps/`. In released entries, a similarity figure with no record keeps its value with a dated note.
- Every benchmark figure in the README, `COMPARISON.md` and the variant and comparison pages now names its record under `_artifacts/` and says what that record does not name, such as a commit, date or MLX version. Where a record has no commit field but its install-time version string names one, the page says so. A figure with no committed record is described in words. Each multi-run benchmark speedup above the limit its skipped steps allow now states that limit beside it; the single-run figures on the generated comparison pages are not part of that claim. The pages also say which mflux version each figure holds for. Seven corrections to wording that disagreed with its own record:
  - The Klein base 4B peak-memory drop is about 48%, not 45%.
  - The Klein base 4B gating range is 1.18× to 1.22×.
  - The Klein distilled-versus-base 9B page says the distilled reps differ by about 5%.
  - The Krea notes no longer credit its 1.57× to skipped steps alone, since that is above the 1.56× that 10 skipped steps of 28 allow.
  - The Qwen-Image notes say almost all, not all, of its 2.68× comes from skipped steps.
  - A commit that the comparison report does not name is no longer cited.
  - The generated comparison pages now print each run's own install-time version string. Four of them said 0.11.1 for runs whose records name a later development build.

## [0.18.0] — 2026-11-17

This release makes the ten models warn and handle `restore()` the same way before 1.0. No skip decision changes: the gate, the thresholds, the coefficients and the images are the same as in 0.17.0, and handles still report decision-rule revision 1. If you pass your own `coefficients` to `apply_teacache`, pass a `rel_l1_thresh` with them now, or you will see a new `FutureWarning`. FLUX.1 dev was measured again on mflux 0.24.0 at 1.30×, all from skipped steps, and the older 1.57× is above its limit of about 1.32×. Qwen-Image-2512 passed its real-weights checks on mflux 0.24.0.

### Deprecated
- Passing `coefficients` to `apply_teacache` without `rel_l1_thresh` now emits a `FutureWarning`. The warning names the threshold that was picked, and that threshold is unchanged: 0.30 on FLUX.1 Krea [dev] and 0.20 on every other model. From 1.0 this call raises `TeaCacheValueError`, because a threshold only means something next to the polynomial it was tuned for. To fix it, pass `rel_l1_thresh` with your coefficients. `scripts/sweep_threshold_qwen.py`, `scripts/sweep_threshold_z_image.py`, `scripts/sweep_threshold_klein_base_4b.py` and `scripts/calibrate_flux1.py --sweep` find one for a new polynomial. If your tests turn warnings into errors, the call raises before the model is patched, so you can retry on the same model.
- Setting `handle.variant_id` now emits a `DeprecationWarning`. It never changed which variant was patched, and the value is still stored. The handle becomes read-only in 1.0, when this becomes an error. Read `handle.variant_id` instead of writing it; it is already set when `apply_teacache` returns.

### Changed
- `apply_teacache` now warns with `TeaCacheNoBenefitWarning` on FLUX.1 schnell, as it already did on FLUX.2 Klein 4B and 9B. These distilled models skip nothing. The warning no longer mentions compile avoidance.
- `TeaCacheUncalibratedCheckpointWarning` can now come from any model, not only Qwen-Image. Its text is the same for every model. `VariantInfo.calibrated` uses the same check for every model.
- `restore()` now refuses with `RestoreRefusedError` in two cases. The first is a generation that still has steps to run, on every model. The second is a `generate_image` or `_predict` replacement installed after `apply_teacache`, which `restore()` used to remove without a word. A refusal undoes nothing, and you can call `restore()` again once the cause is gone. One case is not caught: a before-loop callback registered before `apply_teacache` that calls `restore()` is allowed, and that generation runs without TeaCache ([docs/stability.md](docs/stability.md) has the details).
- For contributors: the benchmark report schema is now 4. It drops `load_peak_memory_gb`, which always read about 0 because mflux loads weights lazily, and it drops the load/loop peak split (the per-condition `*_loop_peak_memory_gb` arrays and the matching load arrays). `peak_memory_gb` is now the one peak for the whole process lifetime. The report adds `model_name`, `base_model`, `model_revision` and `git_dirty_files`, plus the git state at the start of the run (`git_commit_at_start`, `git_dirty_at_start`, `git_dirty_files_at_start`). `scripts/bench_klein_base_vs_distilled.py` writes its own schema, 2.

### Added
- `RestoreRefusedError`, a `TeaCacheError`. Its `reason` is `"generation-in-flight"` or `"patched-over"`. It also carries `attribute` (`"generate_image"` or `"_predict"`, for `"patched-over"`) and `remaining_steps` and `active_num_steps` (for `"generation-in-flight"`).

### Documentation
- FLUX.1 dev: the README, COMPARISON and variant pages now give 1.30× as the current speed. It was measured on mflux 0.24.0 and MLX 0.32.2, all from 6 of 25 skipped steps, and on that version the wrapper alone gains nothing: the no-gate run, which computes every step, took the same time as plain mflux (89.46 s both). The earlier 1.57× (mflux 0.18.0) stays as history next to the limit of about 1.32× (25/19) that 6 skipped steps can give, and next to the spread of its plain-mflux times.
- FLUX.1 Krea [dev]: each figure above 1.56× now states that 10 skipped steps out of 28 can give at most about 1.56× (28/18), and that one of the three TeaCache runs was much faster than the other two. No number changed.
- The README threshold table: the 0.10 and 0.15 rows say that no record of them was committed and that a gain with no skipped steps does not come from the cache. The 0.20 row shows the mflux 0.24.0 and 0.18.0 figures side by side, and the 0.25 row states its limit.
- The README speed rows now state what each benchmark record does and does not show (MLX version from the lock file's macOS entry, uncommitted-change flags, and dates from the chunk timestamps, or from the README at the v0.10.0 release where the record has none). The README, COMPARISON and variant pages also say which mflux version each figure holds for, label the Z-Image and FLUX.1 Krea [dev] peaks in GiB, and point three COMPARISON footnote links at the right README footnotes. Two Klein notes are corrected as well: the withdrawn 2.68× for FLUX.2 Klein base 9B now says only what the recorded run shows (the earlier shared-process explanation was wrong), and the FLUX.2 Klein base 4B v0.4.1 compile-avoidance figure now says the change in the ratio came from the plain run and that the records do not say why. The Klein peak figures are labelled GiB.
- The Qwen-Image notes in the README, COMPARISON and the variant page now say what the two Qwen-Image records show and do not show. The sweep SSIM figures left the README intro and footnotes ¹ ⁵ ⁷, and every speed and peak figure is unchanged; the README's two older Qwen-Image peaks are now told in words, with their records linked. The 0.10.0 record has no date field (the README at that release gives 2026-09-01), and the benchmark's Qwen-Image support was committed 24 seconds before the record, although the run lasted longer than that gap. The 0.11.0 record names commit 1536f28 with uncommitted changes in the working tree, and its date, 2026-09-06, comes from its chunk timestamps. The [Qwen-Image page](https://github.com/IonDen/mlx-teacache/blob/main/docs/variants/qwen-image.md#benchmark) has the full account.

## [0.17.0] — 2026-11-12

An internal restructuring with no change in behaviour. The gate, the default thresholds, the coefficients, the variants, the skip decisions and the generated images are the same as in 0.16.0, and `decision_rule_revision` is still 1. The public API is unchanged. Before and after, the library's outputs and skip decisions were compared on small test models and matched exactly. On real weights, the threshold-0 parity checks and the default-threshold checks passed on mflux 0.24.0 for FLUX.1-dev, FLUX.2 Klein base 4B and Z-Image; the rest of the real-weights suite was not run. Neither Qwen-Image variant was checked on real weights in this release. They and the other models were checked only on small test models. This release has no speed or quality measurements.

### Changed
- For contributors: variants now share one internal session type, one patch installer for each patch strategy, one threshold resolver, and one module for the skip checks and residual reuse. A variant never imports another variant's code. The one exception is data: two configs reuse a sibling's coefficients. The FLUX.1, FLUX.2 Klein and Qwen-Image forwards moved to `mlx_teacache.integrations.mflux` and are shared by their variants. Z-Image keeps its own forward and uses the shared predict installer. These modules are private, so code that imported them from a variant package needs the new path.
- The benchmark and calibration scripts keep their per-model memory caps in the scripts. The variant configs no longer carry `memory_cap_hint_gb`.

## [0.16.0] — 2026-11-01

A stability preview. This release writes down what mlx-teacache will promise from 1.0 ([docs/stability.md](docs/stability.md)), adds the pieces that policy needs, and deprecates what it leaves out. Everything deprecated here still works. All of it warns except the `"cfg-fallback"` decision string, which gets this notice and no runtime warning. The gate, the default thresholds, the coefficients, the variants and every generated image are unchanged, and this release has no speed or quality measurements.

### Added
- `TeaCacheHandle` records how it was built, in six properties: `variant_id`, `coefficients`, `skip_first_n_steps`, `skip_last_n_steps`, `decision_rule_revision` and `mflux_version` (`None` when mflux's package metadata is missing). They stay readable after `restore()`. Treat them as read-only: `skip_first_n_steps`, `skip_last_n_steps`, `decision_rule_revision` and `mflux_version` cannot be set; setting `coefficients` is deprecated (below), and setting `variant_id` still works without a warning in this release. `decision_rule_revision` starts at 1 and changes only when the gate's decision rule changes: how the gate decides, how the default threshold is picked, the cap on skips in a row, or which steps are never skipped.
- `mlx_teacache.testing`, with `fake_handle()` to build a handle without a model and `reset_untested_mflux_warning()` to re-arm the once-per-process `TeaCacheUntestedMfluxWarning`. `import mlx_teacache` does not import it, and it needs neither mflux nor pytest.
- `TeaCacheWarning`, the base class of `TeaCacheNoBenefitWarning`, `TeaCacheUncalibratedCheckpointWarning`, `TeaCacheDisabledWarning` and `TeaCacheUntestedMfluxWarning`. It is still a `UserWarning`, and `warnings.filterwarnings("ignore", category=TeaCacheWarning)` silences all four. Deprecation notices keep Python's own `DeprecationWarning`.
- [docs/stability.md](docs/stability.md): what stays stable through 1.x, what does not, and how deprecations work.

### Deprecated
- `TeaCacheStats.cfg_fallback_steps`, both reading it and passing `cfg_fallback_steps=` to the constructor, which still works and warns. It has been 0 since 0.4.1. Use `GenerationStats.cfg_was_active`. Removed in 1.0.
- `TeaCacheStats.total_steps_seen`. Use `total_active_steps`, which is the same number now that CFG fallback no longer exists. Removed in 1.0.
- The `"cfg-fallback"` decision string. No release since 0.4.1 produces it. This notice is all the warning there is: nothing warns at run time. It leaves the decision vocabulary in 1.0.
- The root modules `mlx_teacache.gate`, `.cache`, `.stats` and `.coefficients`. Reading an attribute from one warns; a plain `import` of the module stays silent. `TeaCacheStats`, `GenerationStats`, `StepDecision`, `StatsFrozenError` and `Provenance` are importable from `mlx_teacache`. Everything else in these modules (`gate_step`, `GateDecision`, `GateKind`, `mean_abs_rel_l1`, `poly_eval`, `TeaCacheState`, `Decision`, `validate_custom`) has no public replacement. They fall outside the 1.0 promise and are removed in 2.0.
- Setting `handle.rel_l1_thresh`, `handle.stats`, `handle.provenance` or `handle.coefficients`. In 0.15 `coefficients` was a plain attribute you could write; 0.16 makes it a property, and writing it warns and still stores the value. Neither `rel_l1_thresh` nor `coefficients` ever changed what the gate uses; pass the values to `apply_teacache` instead. These become errors in 1.0, when the handle is read-only.
- `InvalidStepWindowError(num_steps=...)`. Use `active_num_steps=`. Removed in 2.0.

### Changed
- `repr(TeaCacheStats)` no longer shows the deprecated `cfg_fallback_steps` counter.
- `dataclasses.asdict()`, `dataclasses.fields()` and `__match_args__` of `TeaCacheStats` now show the private `_cfg_fallback_steps` in place of `cfg_fallback_steps`. Code that reads `asdict(stats)["cfg_fallback_steps"]` needs to change. The attribute and the constructor keyword still work and warn.
- The `TeaCacheUntestedMfluxWarning` docstring no longer mentions a two-minor-release allowance. The `[mflux]` extra has had no upper bound since 0.15.0.
- For contributors: the release workflow marks PEP 440 pre-release tags such as `1.0.0rc1` as GitHub pre-releases.

## [0.15.0] — 2026-10-29

This release supports mflux 0.24 and now requires it, together with Python 3.11. It drops Python 3.10 and mflux 0.17.5 through 0.23.x. The gate, the default thresholds, the coefficients and the variants are unchanged, and this release has no speed or quality measurements.

mflux 0.24.0 itself needs Python 3.11 or newer and Pillow 13 or newer. Pillow 13 fixes the critical advisory GHSA-5x8w-8jj5-q52h, which affects Pillow 12.3 and older, so an install with the `[mflux]` extra gets the fixed Pillow through mflux. The base install pulls in neither mflux nor Pillow.

To check mflux 0.24.0, the offline test suite (the parity, slow, benchmark and network tests deselected) passed on it, with no model weights loaded. The mflux functions that mlx-teacache copies or wraps were compared by code fingerprint: the denoising steps and transformer forwards are unchanged. In FLUX.2 Klein's and Z-Image's `generate_image`, only code outside the denoising loop changed. Klein gained a check that refuses `pid_decode` together with `small_decoder`, plus extra image metadata; Z-Image gained only extra image metadata. Image-level checks on real weights were not re-run, so this entry does not claim identical images.

### Removed
- Python 3.10. The package now requires Python 3.11 or newer, because mflux 0.24.0 does.
- mflux 0.17.5 through 0.23.x. The `[mflux]` extra is now `mflux>=0.24`.
- If you need Python 3.10 or an older mflux, stay on 0.14.1: `pip install "mlx-teacache[mflux]==0.14.1"`. It still runs on mflux 0.24 but prints the untested-version warning there.

### Changed
- The `[mflux]` extra has no upper bound. A newer mflux than 0.24.0 installs and is patched, but has not been tested; `apply_teacache` prints a one-time `TeaCacheUntestedMfluxWarning` until it is.
- mlx-taef 0.9.0 supports mflux 0.24 in its `[mflux]` extra, so for the live preview you can install `mlx-taef[mflux]>=0.9.0` next to `mlx-teacache[mflux]`; both resolve to mflux 0.24.
- For contributors: CI now tests the 0.24 floor and, every day, the newest mflux release, and the dependency audit checks Pillow. The development lock moves filelock to 4.2.4 and setuptools to 84.2.1, past their published advisories.

## [0.14.1] — 2026-10-23

A guard against mflux's step cache, two documentation corrections and dependency bumps for development and CI. The gate, the default thresholds, the coefficients and every generated image are unchanged, and this release has no speed or quality measurements.

mflux has a step cache of its own, which also skips denoising steps. On mflux 0.23.0 only Qwen-Image 2.1 offers it, and mlx-teacache does not patch that model. The guard is there for a later mflux that adds the option to a model TeaCache does patch: the two features would both skip steps on the same call.

### Added
- A patched model's `generate_image` raises `IncompatibleModelError` before anything runs when the mflux pipeline's `generate_image` accepts `step_cache_ratio`, `teacache_ratio` or `use_step_cache` and the call turns one on, by keyword, by position or by a default. A refused call records no stats, and the next plain call works as usual. On mflux 0.23.0 none of the pipelines mlx-teacache patches accepts these arguments, so the guard does nothing there today, and an unknown argument still gets mflux's own error.

### Fixed
- The 0.14.0 notes and the Qwen-Image variant pages said mflux's command line turns down `--model Qwen/Qwen-Image`. It takes it and loads the original weights on the Qwen-Image-2512 config. On `mflux-generate-qwen`, `--base-model` accepts `qwen-image`, `qwen`, `qwen-image-2512`, `qwen-2512` and `Qwen/Qwen-Image-2512`; it refuses `Qwen/Qwen-Image` and the names of other model families. The command has no `--model-path` flag: a local directory or a mirror is passed as `--model PATH`, or as `model_path` in Python.
- The same notes said TeaCache applies the 2512 calibration for those weights. The `mflux-generate-qwen` command never runs TeaCache; only a Python `apply_teacache` call on a model loaded that way gets the 2512 calibration and its 0.25 default. In Python, a `model_path` resolves to the 2512 config with the default `model_config`, and passing `ModelConfig.from_name("Qwen/Qwen-Image")` as the `model_config` keeps the original variant (per mflux 0.23.0's config resolution).

### Changed
- The committed benchmark reports no longer contain absolute local paths in their image-folder fields; the paths are now relative to the repository. No number in them changed.
- README: a new section on the `mflux-teacache` plugin, which adds `mflux-generate-z-image-teacache` to the mflux command line.
- For contributors: development-only bumps to ruff 0.17.1 and hypothesis 6.168.5, and CI-only bumps to `actions/upload-artifact` 7.0.2, `actions/download-artifact` 8.0.2 and `astral-sh/setup-uv` 10.3.0. Nothing you install changes.

## [0.14.0] — 2026-10-22

A new variant for Qwen-Image-2512, the checkpoint that mflux 0.19 and later load under the `qwen-image` alias. It has its own calibration and its own default threshold. The gate is unchanged, as are the coefficients and default thresholds of every other variant, and this release has no speed benchmark.

Until now `apply_teacache` ran Qwen-Image-2512 on the original Qwen-Image's coefficients and raised `TeaCacheUncalibratedCheckpointWarning`. Those coefficients do not fit the newer checkpoint. Scored on 2512's calibration data they give R² −0.35 on the fit prompts and −0.20 on the held-out ones, which is worse than predicting a constant. The new fit gives 0.818 and 0.785.

Every measurement in this entry ran on a MacBook Pro M1 Max 32 GB with macOS 27, mflux 0.23.0 and MLX 0.32.2, with the model quantized to 4 bits at load. *Note 2026-11-24: the threshold sweep's record holds no hardware or versions; mflux 0.23.0 and MLX 0.32.2 for it come from `uv.lock` at b883378, and its hardware is not recorded.*

The three parity checks for Qwen-Image-2512 pass on real weights at 768×768. At threshold 0 the latents have a cosine similarity of at least 0.99 with plain mflux's, and `restore()` leaves no trace. At the 0.25 default the image keeps SSIM at or above 0.95 against plain mflux, and the skip count falls inside the 24–34 band the check allows (the sweep counted 29 skips at this recipe). The high-threshold skip path gives a finite latent. The original checkpoint's parity checks were not re-run.

At its calibration recipe (768×768, 50 steps), Qwen-Image-2512 needs about 26 GiB. Each calibration prompt peaked at 25.93 GiB and each sweep run at 25.64 GiB, above the roughly 25 GiB recommended working set of a 32 GB M1 Max. The calibration finished with mflux's memory saver freeing the text encoders after the prompt was encoded and with other apps closed. *Note 2026-11-24: no record of the 25.64 GiB sweep peak was committed; the sweep's similarity scores are recorded in `_artifacts/sweeps/qwen-image-2512_plain-q4_2026-10-20.json`.*

0.13.3's memory fix had only been tested on Qwen-Image with weight-free tests. On Qwen-Image-2512 (768×768, 8 steps, `MemorySaver(keep_transformer=False)`, which is what `--low-ram` registers for one seed), MLX's active memory going into the decode was 0.00 GiB with TeaCache applied, against 12.30 GiB in a control run that keeps one reference to the transformer the way 0.13.2 did. One run each.

### Added
- `qwen-image-2512` (Qwen-Image-2512, `Qwen/Qwen-Image-2512`, Apache-2.0). On mflux 0.19 and later, `apply_teacache` picks it for the config behind `qwen-image`, `qwen`, `qwen-image-2512` and `qwen-2512`, and `match_variant` returns it with `calibrated=True`. It runs the same proxy forward and the same gate signal as `qwen-image` (the modulated block-0 image input). The coefficients come from an origin-constrained degree-4 fit over 10 prompts (7 fit, 3 held out) at 768×768, 50 steps, guidance 4.0 and seed 42. The fit covers input changes from 0.0809 to 0.4706, and the gate holds the measured change to that range as it does for the other fits made in this repo. The fit is committed as `scripts/_calibration_qwen_2512.json`.
- The variant's default `rel_l1_thresh` is 0.25, from a threshold sweep with the red-apple prompt at the same recipe (48 active steps, SSIM against plain mflux). 0.15 skipped 22 steps at SSIM 0.991, 0.20 skipped 27 at 0.978, 0.25 skipped 29 at 0.969, 0.30 skipped 32 at 0.947 and 0.40 skipped 35 at 0.928, with longest runs of skips of 3, 4, 4, 5 and 6. 0.25 is the highest swept value that keeps SSIM at or above 0.95, and its image looks the same as plain mflux apart from slightly softer fine detail on the apple skin. The original checkpoint's default of 0.30 falls below that floor on 2512. Replaying the shipped gate over the calibration traces, without loading weights, gives the same 29 skips and longest run of 4. *Note 2026-11-24: the threshold figures are recorded in `_artifacts/sweeps/qwen-image-2512_plain-q4_2026-10-20.json`, and `tests/test_gate_replay.py` pins the replay's 29 skips and longest run of 4.*

### Changed
- On mflux 0.19 and later, mflux resolves almost every way of loading Qwen-Image against its `qwen-image` config, which is Qwen-Image-2512, so a Python `apply_teacache` call picks the `qwen-image-2512` variant for all of them: a model loaded the way `mflux-generate-qwen` loads it (that command itself never runs TeaCache), a `model_path` such as a local directory, and any custom or mirrored Qwen weights. The original Qwen-Image keeps the `qwen-image` variant, its coefficients and its 0.30 default only when you build it in Python with `ModelConfig.from_name("Qwen/Qwen-Image")` as the `model_config`. The repo id is compared without regard to letter case, so `qwen/qwen-image` works too. mflux's command line accepts `--model Qwen/Qwen-Image` and loads those weights on the 2512 config, so a Python `apply_teacache` call on a model loaded that way gets the 2512 variant too; `--base-model` refuses `Qwen/Qwen-Image`. On mflux 0.17.5 and 0.18 the alias is the original checkpoint, so nothing changes there.
- Original Qwen-Image weights loaded any other way on mflux 0.19 or later, a pre-quantized copy for example, are therefore detected as Qwen-Image-2512 and get its coefficients and its 0.25 default without a warning, because nothing in the resolved config records the original checkpoint. Before, they got the original's coefficients and a warning. To run such weights on the original calibration, pass both its coefficients and its threshold: `apply_teacache(flux, coefficients=COEFFICIENTS, rel_l1_thresh=0.30)`, with `COEFFICIENTS` imported from `mlx_teacache.variants.qwen_image.config`. You need both, because with your own coefficients the default threshold becomes 0.20 and the calibrated-range clamp is off.
- For contributors: `scripts/calibrate_qwen.py --model Qwen/Qwen-Image-2512` writes its fit to the committed `scripts/_calibration_qwen_2512.json`, and `scripts/sweep_threshold_qwen.py` gains `--model`, which keeps each checkpoint's chunks, images and results in its own folder. `tests/test_parity_qwen.py` covers both checkpoints (test ids `original` and `2512`) and frees the text encoders with mflux's memory saver. It refuses a session that selects both checkpoints, so run `-k original` and `-k 2512` in separate processes; CI's manually triggered parity job runs them as separate steps.

## [0.13.3] — 2026-10-19

A memory fix for FLUX.1 and Qwen-Image, and mflux 0.23 support. The gate, the default thresholds and the coefficients are unchanged, and there are no new speed measurements.

For a single seed, mflux's memory saver (`--low-ram`, or `--pid-decode`) drops the transformer after the denoising loop by setting `model.transformer = None`, so the decode runs without the transformer's weights in memory. With TeaCache applied to FLUX.1 dev, FLUX.1 Krea [dev], FLUX.1 schnell or Qwen-Image, dropping it freed nothing, because the handle kept its own reference to the original transformer so that `restore()` could put it back. The handle now holds the TeaCache wrapper only weakly and reads the original from it, so the wrapper in `model.transformer` is the only strong reference, and both are freed when mflux drops it. We checked this once with real weights: 4-bit FLUX.1-dev, 512×512, 8 steps, mflux 0.23.0, on an M1 Max. With this release, MLX's active memory going into the decode was 0.01 GiB; with one extra reference kept the way 0.13.2 kept it, it was 6.25 GiB. Whether the run's overall peak drops depends on whether the decode or the denoising loop is the larger of the two at your image size. Qwen-Image uses the same code and was checked with weight-free tests, not on real weights. FLUX.2 Klein and Z-Image already freed the transformer.

`restore()` after mflux has dropped the transformer leaves `model.transformer` as `None`, the same as plain mflux, and still removes the rest of the patch. `restore()` only puts the original back while the TeaCache wrapper is still the model's transformer, so it also leaves alone a transformer you installed yourself after `apply_teacache`.

mflux 0.23.0 now counts as checked, so it no longer triggers `TeaCacheUntestedMfluxWarning`. No mflux function that TeaCache copies changed in 0.23.0, so the only real-weights run on it was the FLUX.1-dev memory check above; the other variants were not re-run. If you install any mflux release up to 0.23.0 together with pillow 13.0.0 on Python 3.11 to 3.14, importing mflux's model classes or running its commands fails, because mflux reads a private pillow module that pillow 13 broke. mflux has fixed this on its main branch (https://github.com/mflux-community/mflux/pull/890). Until a release with that fix is out, install `pillow<13` next to it.

### Fixed
- FLUX.1 dev, Krea [dev], schnell and Qwen-Image: when mflux's memory saver drops the transformer (`--low-ram` or `--pid-decode`, for a single seed), it is freed before the decode.
- `restore()` puts the original transformer back only while the TeaCache wrapper is still installed.

### Changed
- The `[mflux]` extra now allows `mflux>=0.17.5,<0.26`: the releases checked here (0.17.5 through 0.23.0) plus the next two minor versions.
- For contributors: the development lock moves to mflux 0.23.0, with pillow staying on 12.3.0. The drift test records mflux 0.23.0. CI's newest-mflux job installs `pillow<13` until an mflux release with the pillow fix is the newest one in range.

## [0.13.2] — 2026-10-08

mflux 0.22 support. The gate, the default thresholds, the coefficients and the copied forwards are unchanged. 0.22.0 is now the newest mflux release this library is checked against, so it no longer triggers `TeaCacheUntestedMfluxWarning`. The checks were the fast test suite, a comparison of the copied functions against mflux 0.22.0's source, a new weight-free test that runs a two-block mflux Qwen-Image transformer with random weights, and a real-weights check of FLUX.1-dev (4-bit, from the original Hugging Face weights): at threshold 0, TeaCache's latents are bit-identical to plain mflux for text-to-image and for image-to-image at strengths 0.5 and 0.7, and `restore()` leaves no trace. The other variants were not re-run on real weights, and there are no new speed measurements.

Two changes in mflux 0.22 touch models TeaCache patches. For Qwen-Image-Edit-2511, mflux now modulates the reference-image tokens with the timestep-0 embedding (`zero_cond_t`). Text-to-image Qwen-Image never turns that on, so TeaCache's Qwen-Image forward still does the same arithmetic as plain mflux. mflux 0.22 also loads the output norm's bias for FLUX.1 and Qwen-Image when the checkpoint has one; earlier releases left it out. TeaCache calls mflux's own norm module, so it gets the bias as well. Images loaded from the original Hugging Face weights can therefore differ from 0.21 at the same seed, with or without TeaCache, while a model saved by an earlier mflux has no bias and renders as before. This release did not measure that difference, and the skip counts for FLUX.1 and Qwen-Image on 0.22 were not re-measured. The gate reads block 0's input, before that norm, but the trajectory it sees can still shift.

### Changed
- The `[mflux]` extra now allows `mflux>=0.17.5,<0.25`: the releases fingerprinted here (0.17.5 through 0.22.0) plus the next two minor versions.
- `apply_teacache` raises `IncompatibleModelError` for a Qwen-Image model whose transformer is built with `zero_cond_t`, because TeaCache does not implement that path, and `match_variant` returns `None` for a config that turns it on. The Qwen-Image-Edit pipelines were already refused by their class; this check looks at the config and the transformer themselves.
- For contributors: the development lock moves to mflux 0.22.0 and fsspec 2026.9.0 (fsspec 2026.4.0 failed the dependency audit with CVE-2026-104851, fixed in 2026.6.0). The drift test records mflux 0.22.0 and tracks mflux main at 52295bc. A new weight-free test checks that a computed Qwen-Image step under TeaCache is bit-identical to a two-block mflux transformer with random weights, for both the positive and the negative prompt, in bfloat16 and with 4-bit quantized layers.

## [0.13.1] — 2026-10-04

Z-Image now follows mflux's bfloat16 transformer stream on mflux builds that have it. That change landed on mflux's main branch after the 0.21.0 release, where plain mflux runs the transformer's hidden stream in bfloat16 and keeps float32 as an opt-in `--float32` mode. Before this patch, a TeaCache run on such a build used a mixed stream: the caption path ran in bfloat16 through mflux's attention and the rest in float32, which matches neither mode. On mflux 0.17.5 to 0.21.0 the behavior, the gate, the default thresholds, the coefficients and the skip decisions are unchanged. On builds with the bfloat16 stream, the coefficients and the default thresholds are unchanged. Measured with real weights on mflux's main branch (Z-Image base, q8, 512×512, 50 steps, guidance 4.0, seed 42, default threshold 0.12), the bfloat16 stream skips 12 of the 48 active steps instead of 15, because bfloat16 rounding raises the gate's measured change slightly, and the image keeps an SSIM of 0.990 against plain mflux. In `--float32` mode it skips 15, the count the committed 0.10.0 benchmark measured for this recipe. *Note 2026-11-24: the script and record of the bfloat16 run were not kept in this repository, so no record of its skip count or SSIM figure was committed.*

### Changed
- Z-Image's timestep embedding goes through mflux's own `stream_t_emb` when the transformer has it, and honors the transformer's `float32` flag, so TeaCache runs the same dtypes as plain mflux in both modes. Releases without `stream_t_emb` take the same path as before.
- For contributors: the drift test now judges a git install of mflux main against the fingerprints of a reviewed upstream commit instead of the last release's row, since a main checkout cannot be told apart from the release by its version string. A wheel install is judged as before.

## [0.13.0] — 2026-10-04

Adds mflux 0.21 support, a wider mflux range, and two checks a program can run before it loads any weights. Skip decisions, default thresholds, coefficients and generated images are unchanged for every supported model, and this release has no new speedup measurements. Only Z-Image was checked against real mflux 0.21 weights; the other variants are covered by the fast tests and the mflux function fingerprints.

Verified, not changed: with TeaCache applied to Z-Image or FLUX.2 Klein, nothing keeps the transformer alive once mflux drops its prediction closure, so `--low-ram` can free it, and mflux 0.21 drops that closure after the denoising loop, before decoding. FLUX.1 and Qwen-Image are not covered by this.

mlx-taef 0.8.3's own `[mflux]` extra pins `mflux<0.21`, so installing it together with `mlx-teacache[mflux]` resolves to mflux 0.20. To use mflux 0.21 with mlx-taef's live preview, install `mlx-taef` without its `[mflux]` extra next to `mlx-teacache[mflux]`.

### Added
- `match_variant(model_config, pipeline_class)` tells you which variant `apply_teacache` would use for a model that an mflux pipeline class (for example `ZImage`) builds from a `ModelConfig`, or `None` when it would raise `IncompatibleModelError`. It returns a `VariantInfo` with the variant id, a display name, the default threshold (`None` for the distilled Klein 4B and 9B), the mflux model names the variant is detected by, and `calibrated`. `calibrated` is `False` when the config names a checkpoint the coefficients were not fitted on (today that is Qwen-Image-2512, which the `qwen-image` alias loads on mflux 0.19 and later). It reads no weights, imports nothing from mflux, and runs the same detection code as `apply_teacache`, so the two agree.
- `check_step_window(active_num_steps, *, skip_first_n_steps=1, skip_last_n_steps=1)` raises `InvalidStepWindowError` when a run has too few denoising steps for TeaCache. `apply_teacache` makes the same check on the first step of a generation; now you can make it before loading. With the default window, 3 or fewer active steps skip nothing and 2 or fewer are refused. For image-to-image, pass the number of steps mflux actually runs. A count of 0 is refused too, which is stricter than `apply_teacache`, where a zero-step generation is a valid no-op.
- `TeaCacheUntestedMfluxWarning`, emitted once per process when the installed mflux is newer than the newest release this version was checked on (0.21.0). TeaCache still applies. If a generation fails or looks wrong on that mflux, please open an issue with both version numbers.

### Changed
- The `[mflux]` extra now allows `mflux>=0.17.5,<0.24`: every release up to 0.21, plus the next two minor versions, so a new mflux minor installs without waiting for a release here.
- The Qwen-Image bench, sweep and calibration scripts and the Qwen parity test load `Qwen/Qwen-Image` by name. On mflux 0.19 and later the `qwen-image` alias is Qwen-Image-2512, which the shipped coefficients were not fitted on.
- `scripts/calibrate_qwen.py --model` calibrates another Qwen-Image checkpoint, for example `Qwen/Qwen-Image-2512`. It writes its chunks and fit under `scripts/_calib_qwen_chunks/<model>/`, never the committed calibration.
- The development lock moved to mflux 0.21.0, MLX 0.32.2 and mlx-taef 0.8.3. Benchmarks keep the mflux version they were measured on.
- For contributors: the test that fingerprints the mflux functions TeaCache copies now accepts an mflux release newer than every recorded one when none of those functions changed, and fails as before when one did. CI also runs the fast tests against mflux's main branch; that job never blocks a merge.

## [0.12.1] — 2026-09-29

Hardening patch. `apply_teacache` now refuses pipelines it cannot gate, a finished generation keeps its image when you restore inside a callback, and bad arguments fail at the call. Skip decisions, default thresholds, coefficients and generated images are unchanged for every supported model, and there are no new speedup measurements in this release.

### Fixed
- Detection checks the mflux pipeline class as well as the model alias. mflux builds its edit, concept, in-context, redux, kontext, fill, depth and ControlNet pipelines on the same model configs as text-to-image. `apply_teacache` used to patch them anyway, and they either failed on the first step (Klein Edit calls the prediction step with arguments TeaCache doesn't handle) or ran at a threshold nobody had checked. They now raise `IncompatibleModelError` before anything is patched. A class you define yourself outside mflux is still matched by its alias.
- Calling `handle.restore()` from an after-loop callback, for example to free TeaCache before the VAE decode, used to raise `StatsFrozenError` and lose the finished image. It now returns the image, and callbacks registered after yours still run. If the number of recorded step decisions ever disagrees with the step count, TeaCache drops that generation's stats and emits a `RuntimeWarning` instead of raising.
- The proxy transformer that FLUX.1 and Qwen-Image use now passes `load_weights`, `update`, `set_dtype`, `eval()` and `nn.quantize` through to the wrapped transformer. Before, `flux.transformer.load_weights(...)` after `apply_teacache` succeeded and loaded nothing. Quantizing or updating the parent `flux` object still doesn't reach the proxied transformer, as before.
- `MissingGenerationContextError` no longer tells FLUX.1 and Qwen-Image users that a "FLUX.2 generation started".
- The typed exceptions can be pickled, which matters when `apply_teacache` runs in a worker process.
- `handle.provenance.default_thresh` is filled in for every variant.
- Two variant packages that declare the same id now fail at import instead of one silently replacing the other.

### Changed
- Input validation is stricter. `skip_first_n_steps` and `skip_last_n_steps` must be non-negative integers; numpy integers are fine. NaN, floats (including `1.0`), `None` and bools now raise `TeaCacheValueError`. NaN used to get through, and it could make the gate skip the final denoising step. `rel_l1_thresh` must be a real number between 0 and 1, so a `Decimal` is rejected too. `gate_step` rejects a calibrated range given as (hi, lo).
- numpy is no longer a runtime dependency of the package. It is still used by the calibration scripts and the tests.
- The sdist no longer ships `docs/papers/`.
- The memory watchdog in the bench, sweep and calibration scripts now exits with code 4. Exit 3 means only "partial, run again". If you wrap these scripts in a retry loop keyed on exit 3, a memory abort no longer looks like progress.
- A pytest session that selects parity tests now arms the same active-plus-cache memory watchdog and a wall-clock limit (`PYTEST_PARITY_WALL_S`, default 3 hours). `PYTEST_PARITY_HEADROOM_GIB` sets the memory headroom. A trip writes an `.aborted.json` record (`pytest-parity`) under the watchdog-aborts folder of the tests' artifacts directory and exits 4.
- The calibration scripts reduce each denoising step to a few numbers as they go instead of keeping every step's activations. The Qwen-Image calibrator held several GB of arrays for a full run and could not finish under its own watchdog. The fitted values come out the same on the same inputs, and the calibrators now reuse the library's own gate-signal and forward code.
- `tests/generate_references.py` sets memory caps and arms the watchdog like the other heavy scripts.
- Bench reports record the MLX version, a git-describe version of this repo, and repo-relative image paths. Two old bench reports moved from `scripts/` to `_artifacts/`, with the README links updated.
- The release workflow now starts with a `verify` job. It checks that the tagged commit is on `main` and waits up to 30 minutes for CI's push run on that commit, and it fails the release unless that run succeeded. PyPI publishing still uses the pinned PyPI publish action; only the GitHub Release step now uses the GitHub CLI instead of a third-party release action. Every workflow action is pinned by commit SHA.
- The `TeaCacheNoBenefitWarning` that `apply_teacache` emits for the distilled Klein models has new wording: it now says that any wall-clock difference comes from bypassing `mx.compile`, and only on Macs where mflux compiles the prediction step. Update any code that matches the old message, such as a warnings filter keyed on its text.
- The combined mlx-teacache + mlx-taef example now runs FLUX.1-dev at 25 steps with TAEF1 previews, instead of Klein base 4B at 4 steps.
- Docs corrections: numbers and benchmark rows that had no current measurement are removed, the Klein base vs distilled comparison in the README now states its recipes (4B at 768×1024 with 3 reps, 9B at 512×512 with 2 reps), and README links are absolute so they also work on the PyPI page.

### Internal
- New fakes for the Qwen-Image, FLUX.2 and Z-Image forwards make one-line bugs fail in the fast test suite instead of only in the multi-hour real-weights tests. Examples: the negative CFG branch reusing the positive branch's cached residual, a skipped step that reuses nothing, and Klein base's CFG path falling back to the non-CFG forward.
- The pure-core CI job now runs the mflux-free detection tests under `tests/variants/`; a basename match had been marking all of them as mflux tests and skipping them.
- A real-weights test that could never pass for the distilled Klein models is fixed: its helper expected a warning that `apply_teacache` deliberately suppresses when you pass your own coefficients.
- The mflux drift check also pins the upstream block code that the gate signal copies (the FLUX.2 block and modulation, the Qwen-Image block and its `_modulate` helper) across mflux 0.17.5 to 0.20.0.
- The Klein base CFG quality gates assert the measured SSIM (0.95 floor) and a skip-count range instead of "at least one skip".
- Tests pin the public surface (`__all__` and the `apply_teacache` signature) and run apply, restore and provenance checks across all nine variants.
- CI: the combined coverage floor rises from 58% to 92%. A dependency audit job reports advisories without blocking merges, Dependabot proposes GitHub Actions and uv updates, every `uv sync` runs with `--locked`, and workflows get least-privilege permissions with `persist-credentials: false` on every checkout.
- Packaging: the build backend is pinned (hatchling 1.32.4, hatch-vcs 0.5.0), the sdist smoke check also looks for dead links and paths that must not ship, and the development lockfile is refreshed (transformers, torch, pillow and others).

## [0.12.0] — 2026-09-29

A gate fix for the FLUX.2 [klein] base, Z-Image and Qwen-Image variants, and the rebuilt comparison page. No change to the public API. At the committed bench recipes one number moves: Klein base 4B now skips 8 of 48 active steps instead of 9 and runs 1.20× faster instead of 1.22×. Klein base 9B (benched with the range clamp, before the rule for changes above the range was added) and the Z-Image and Qwen-Image replays skip exactly the steps they skipped before.

### Fixed
- **The gate no longer treats a tiny change in its input as no change at all.** The polynomials for Klein base, Z-Image and Qwen-Image were fitted with the curve forced through zero, so below the smallest input change their calibration produced, the curve's shape decided the prediction, not the data. On an 864×1152, 50-step Klein base 4B run, steps 2, 6 and 7 had input changes of 0.0035, 0.0067 and 0.0033, about a tenth of the smallest calibrated one (0.0283). The polynomial priced them at 0.025 to 0.049 of output change, although every output change measured during calibration was at least 0.107, so those steps were skipped at every threshold down to 0.08. The gate now holds the input change to the range the coefficients were fitted on before evaluating the polynomial. Each of these variants records that range (`CALIBRATED_RANGE` in its config), and the step statistics still report the measured change. A change above the range always recomputes: on Klein base the polynomial's value at the top of its range (0.164) is below the 0.17 default, so pricing it there would still let a larger-than-calibrated change be skipped. The rule changes no decision in any trace available: the calibration traces and the two traced Klein base 4B runs, all committed as replay tests, never price a change above the range. The Klein base 9B bench was not traced. With the range in place, a single skip always adds at least 0.144 (Klein base), 0.082 (Z-Image) or 0.067 (Qwen-Image) to the running total, which limits the longest run of skips at the shipped thresholds to 1, 1 and 4 steps. FLUX.1 dev, schnell and Krea, the distilled Klein variants, and coefficients you pass yourself are evaluated as before.
- Klein base 4B at its canonical recipe (50 steps, guidance 4.0, 512×512) was re-benched three-way with this gate: 1.20× combined, 1.18× from skipped steps, SSIM 0.985 against vanilla, the longest skip run now 1 instead of 2. Klein base 9B was re-benched too: 1.37× combined, 1.35× from skipped steps, SSIM 0.993, the same 13 skips as before. Z-Image and Qwen-Image were not re-benched: their bench recipe is their calibration recipe, and replaying the gate over their calibration traces gives the same decisions with and without the range. The README, the variant pages, the calibration notes and the streak table cite the new reports (`_artifacts/v0.12.0_bench_klein_base_4b.json`, `_artifacts/v0.12.0_bench_klein_base_9b.json`).
- The comparison page's TeaCache-on images for Klein base, Z-Image and Qwen-Image were rendered with 0.11.1 and are not re-rendered in this release. A note on the page says so; for the Klein base 4B pair a replay of its gate predicts 10 skipped steps instead of 11.
- README footnote ¹ no longer credits part of FLUX.1-dev's speedup to `mx.compile`-path avoidance. mflux does not compile the FLUX.1 predict step, and the gap the footnote described was run-to-run spread, not a second speedup mechanism.

### Changed
- COMPARISON.md is rebuilt: one tennis-at-sunset scene per non-distilled model, generated once with TeaCache off and once with it on, each pair backed by its own page of per-step previews and full generation details. A new schema-2 report is written to `_artifacts/comparison/report.json`; the earlier report stays as it was. The old showcase images are removed, and `docs/comparison/` is left out of the sdist. The distilled-vs-base Klein study moves to its own page.
- The Qwen-Image calibrated-checkpoint check is now a small shared function. No behavior change.
- The Z-Image and FLUX.2 [klein] base pairs on COMPARISON.md are rendered again, in 8-bit weights. Z-Image runs at 864×1152 with its own wording of the scene and a negative prompt, which clears the red cheek patches and white specks the shared prompt produced. Klein base 4B runs at 864×1152 and Klein base 9B at 576×768. Each model page now shows the prompt it ran with, and the negative prompt where one was set; the main page no longer quotes it.
- `scripts/bench_comparison.py --quality-probe NAME` renders one candidate setting without touching the comparison chunks or report, for condition A or B, with optional overrides for size, guidance, quantization, prompt, negative prompt and TeaCache threshold.

### Internal
- `scripts/bench_comparison.py --quality-probe` records the gate's per-step trace (decision, timestep, measured change, running total) in each TeaCache-on record, so a skip pattern can be explained without re-running the model.
- Fast tests pin the range: kernel tests for both ends of the clamp and for in-range changes, a replay of the real 864×1152 trace that reproduces the two measured pre-0.12 runs and the new decisions, config pins against the calibration files, a wiring test for every `apply()` and gate call site, a streak-bound test per clamped variant, and README-to-report pins for both Klein base benchmark rows.

## [0.11.1] — 2026-09-24

mflux 0.20 support. The pin widens to `mflux>=0.17.5,<0.21`. No change to the public API, the gate, the coefficients or any generated image.

### Changed
- **mflux 0.20 is supported; the pin widens to `>=0.17.5,<0.21`.** Three of the upstream functions this library copies or wraps moved between 0.19.1 and 0.20.0, and none of the changes is on the path the copies take. The FLUX.2 and Z-Image transformer forwards gained optional gradient checkpointing in 0.19.2, which only mflux's training adapters switch on. FLUX.2 Klein's generate loop now hands its VAE tiling setting to the decode after the loop, and the wrapper passes that call through untouched. The real-weights parity lane passed on 0.20.0 for FLUX.1-dev, FLUX.1 Krea [dev], FLUX.1-schnell's step-window test, all four FLUX.2 Klein variants (threshold-zero parity, the CFG path and the image-quality gates) and Z-Image, and TeaCache still composes with mlx-taef's live preview.
- Two smaller upstream changes are worth knowing about. In-loop callbacks can now receive each step's `denoised` prediction, but only if they declare that argument, and this library's callbacks don't. And mflux 0.20 evaluates Z-Image's rotary tables when it builds the model, so the one-liner on the Z-Image page for bit-identical vanilla runs is only needed on mflux 0.19 with MLX 0.32.
- Qwen-Image is where 0.11.0 left it. On mflux 0.19 and 0.20 the `qwen-image` alias loads `Qwen/Qwen-Image-2512`, which the coefficients were not calibrated on, and `apply_teacache` still warns there. mflux 0.20's new Qwen-Image-2.1 is a different architecture and not a supported variant: `apply_teacache` raises `IncompatibleModelError` for it.
- mflux 0.20 keeps 0.19's floors (MLX 0.32, torch 2.13). Pair it with mlx-taef 0.8.1 or later for live previews, as with 0.19.
- The README's research-notes links now open the rendered papers on ineshin.space, and the distilled-Klein benchmark footnote is numbered 2, so the footnotes run 1 to 8 without a gap.

### Internal
- The drift guard carries verified fingerprints for mflux 0.19.2 and 0.20.0.
- The test session bounds MLX's buffer cache in one more case, as a precaution: when a device report has no recommended working-set size to derive a wired cap from, the pool is capped at 5 % of memory (at most 2 GiB) instead of being left at MLX's default, which sits near physical memory. The Krea parity module also clears the MLX cache between tests, as the Qwen module already did.
- A config test now requires the `test-mflux` group, the CI job that installs the newest in-range mflux, and the README to quote the same mflux range as the `[mflux]` extra. A partial pin bump can no longer leave that CI job testing the previous minor.
- A detector test pins that Qwen-Image-2.1 is not taken for Qwen-Image.
- The `apply_teacache` docstring test reads each variant's default threshold from the registry instead of hardcoded numbers, so a recalibrated default with a stale docstring now fails.
- Two stale parity-test docstrings are corrected (the FLUX.2 threshold-zero gate and CFG path, and FLUX.1 within-process determinism, which is observed rather than guaranteed).

## [0.11.0] — 2026-09-06

mflux 0.19 support and one new model. The pin widens to `mflux>=0.17.5,<0.20` after the real-weights parity lane passed on 0.19.1; FLUX.1 Krea [dev] joins with its own calibration; Qwen-Image's default threshold was re-swept and re-benched on the guarded harness. No change to the public API.

### Added
- **FLUX.1 Krea [dev]** (`flux1-krea-dev`, gated `black-forest-labs/FLUX.1-Krea-dev`, FLUX.1-dev Non-Commercial). A FLUX.1-dev-architecture finetune that mflux loads through its FLUX.1 path, so the variant reuses the FLUX.1 proxy strategy unchanged, and detection is Krea's own `krea-dev` alias, disjoint from `flux1-dev`'s. What it does not reuse is the polynomial: scored on Krea's own calibration pairs, FLUX.1-dev's vendored tuple gives R² −496, because Krea changes roughly three times more per denoising step and the 499·x⁴ term explodes there. Krea ships its own degree-4 fit (R² 0.68, ten prompts at the model card's 28-step, guidance 4.5 recipe, 512×512, q4; the fit and the rejected score are committed and pinned to the config). The per-variant default is `rel_l1_thresh=0.30`, the sharp knee of its threshold sweep: SSIM 0.990 against vanilla with 10 of 26 active steps skipped, never two in a row, where 0.35 already falls to 0.890. The package fallback 0.20 would skip nothing on this model, since the fit predicts at least about 0.26 of change per step. Four real-weights parity tests pin the threshold-zero identity, a clean restore, a 9 to 11 skip band and an SSIM floor of 0.95 at the default.
- `scripts/calibrate_flux1.py`: a FLUX.1-family calibrator (dev, krea-dev) that captures per-step pairs one subprocess per prompt, fits a polynomial, scores a supplied tuple on the same pairs, and sweeps thresholds against a vanilla reference with SSIM, skip count and streak. It calls the same prelude, body and tail helpers the FLUX.1 forward runs, so it cannot drift from the runtime.
- Weight-free tests now pin the private mflux surface the four integrations read (every attribute by AST over the transformer classes' own `__init__`, every method by `hasattr`, the staticmethod `_predict` the eager closures shadow, the FLUX.1 block-0 modulation tuple, Qwen's block-0 modulation surface and its two-calls-per-step loop), and a drift guard fingerprints the ten upstream forwards and loops the copies depend on, keyed by mflux version; it goes red on a version whose forwards have not been verified against the copies. A test asserts every mflux `ModelConfig` matches at most one variant and that the registry walk is alphabetical.
- `TeaCacheUncalibratedCheckpointWarning`, raised once at apply time when the model was loaded from a checkpoint other than the one the variant's coefficients were calibrated on and the caller passed no coefficients. Today that is Qwen-Image on mflux 0.19, which loads `Qwen/Qwen-Image-2512` under the `qwen-image` alias; the polynomial was fitted on `Qwen/Qwen-Image`, and a finetune can move the per-step dynamics a long way (Krea scores R² −496 with dev's tuple). Calibrate with `scripts/calibrate_qwen.py` and pass `coefficients=` to silence it, or filter the category.

### Changed
- **mflux 0.19 is supported; the pin widens to `>=0.17.5,<0.20`.** 0.19 adds an optional controlnet hook to the Z-Image transformer forward and gives every generate loop a `bake_lora` flag and a PiD-decoder branch, all off by default, so the forwards this library copies take the same path they took on 0.18; the drift guard carries 0.19.1's fingerprints, and the real-weights parity lane passed on 0.19.1 for FLUX.1-dev, FLUX.1 Krea [dev], FLUX.1-schnell's step-window test, the FLUX.2 Klein family and Z-Image. Qwen-Image is the exception: mflux 0.19 resolves the `qwen-image` alias to `Qwen/Qwen-Image-2512`, a newer checkpoint than the `Qwen/Qwen-Image` the coefficients were calibrated on, and that checkpoint was not verified (its 58 GB of weights did not fit on the bench machine's disk, and the parity recipe peaks at 26 GB without the encoder-freeing trick, above this 32 GB Mac's recommended working set), so on mflux 0.19 the variant still applies but `apply_teacache` warns that its operating point is unmeasured (see Added). Before upgrading: mflux 0.19 raises its floors to MLX 0.32 and torch 2.13 (torch and opencv were already mflux dependencies in 0.18), the project now lives at the `mflux-community/mflux` repository (the old URL redirects), and on MLX 0.32 Z-Image's lazily built rotary tables make a vanilla run after any eager pass through the transformer differ from one before it by Metal noise (max-abs 6.25e-2, cosine 0.999977 on the 8-step parity recipe, measured on an M1 Max). `restore()` puts back every attribute it changed; what persists is the materialised tables, which any eager use of the transformer produces. The parity fixture evaluates them once after loading, and the Z-Image variant page shows the one-liner if you need the same repeatability. mlx-taef users pair mflux 0.19 with mlx-taef 0.8.1 or later, whose live-preview callback accepts the new `control_images` argument.
- `scripts/bench_speedup.py` benches `krea-dev` at 28 steps and guidance 4.5.
- `scripts/bench_speedup.py` and `scripts/sweep_threshold_qwen.py` free Qwen-Image's text encoders once the prompt is encoded (mflux's `MemorySaver`), which takes the loop peak from 26.2 GB to 24.1 GB on stock q4 at 768×768, under a 32 GB Mac's recommended working set; the reports and sweep chunks record it as `memory_saver`.

*Corrected 2026-11-15.* The line above names `MemorySaver` as the cause of the lower peak. No run isolates it. The 0.10.0 and 0.11.0 runs differ in six things: `MemorySaver` freeing the text encoders, a 1 GiB bound on MLX's cache pool, a peak reset, a different chunk order, a new abort watchdog, and different mlx-teacache library code. The 26.2 GB above [26.16 GiB in the record] comes from a report whose record has no date, commit or MLX version; the README at the 0.10.0 release dates that run 2026-09-01. The benchmark's Qwen-Image support was committed on the pull-request branch at 17:27:40 UTC on 2026-09-01, 24 seconds before the report, and reached `main` on 2026-09-02, so in the published history the run began before that code was committed.

### Fixed
- The real-weights parity lane no longer trips on two of its own habits. The test that applies explicit coefficients to a distilled Klein variant expected the at-apply "no benefit" warning the API deliberately withholds when coefficients are given; both sides shipped in 0.10.0, so that test could not pass on a distilled variant since, and its failed expectation left the model patched so the next two tests reported it as already patched. And the Z-Image fixture now evaluates mflux's lazily built rotary tables once after loading, so the restore-trace checks compare like with like on MLX 0.32 (see the mflux 0.19 note above). The test session also bounds MLX's cache pool the way the heavy scripts do, after a FLUX.1 parity module grew to 26 GB and paged a 32 GB Mac.

### Performance
- FLUX.1 Krea [dev] at the red-apple 512×512 recipe (subprocess-per-rep, three cold reps, q4, 28 steps, guidance 4.5, M1 Max 32 GB, mflux 0.18.0): **1.62×** median against vanilla (125.3 s → 77.2 s), 1.57× of it from gating; the no-gate wrapper's 1.03× is run-to-run noise, since mflux does not compile the FLUX.1 predict step. 10 of 26 active steps skipped in every rep, longest streak 1, peak memory 11.1 GB. Report: `_artifacts/v0.11.0_bench_krea_dev.json`. *Corrected 2026-11-17:* 10 skipped steps out of 28 can give at most about 1.56× (28/18), so the 1.62× and the 1.57× are above that limit; one of the three TeaCache runs was much faster than the other two (66.5 s against 77.2 and 79.6 s), and the no-gate 1.03× is within the spread between runs.
- Qwen-Image's default threshold was re-swept under the current gate and stays at 0.30. On stock q4 at the 768×768, 50-step recipe (red-apple prompt, seed 42, guidance 4.0; one subprocess per threshold, text encoders freed after prompt encoding): 0.15 skips 24 of 48 active steps at SSIM 0.980, 0.20 skips 26 at 0.980, 0.25 skips 30 at 0.976, 0.30 skips 33 at 0.967, longest streaks 2 / 2 / 3 / 4. No cliff, every point above the 0.95 parity floor, and the 0.9.x quality point is one setting away at `rel_l1_thresh=0.20`. The three-way bench at the same recipe (subprocess-per-rep, three cold reps interleaved rep-outer, mflux 0.18.0, M1 Max 32 GB): **2.68×** median against vanilla (642.6 s → 239.4 s), 2.57× of it from gating; the no-gate wrapper's 1.04× over vanilla sits inside the vanilla reps' own spread, which retires the unexplained 1.10× from 0.10.0 as noise. 33 of 48 active steps skipped in every rep, longest streak 4, peak 24.1 GB. The 0.10.0 numbers (850.3 s vanilla, 3.02×) were taken with the loop peak above the recommended working set; this run stays under it, and the vanilla time fell more than the gated one. This supersedes the 0.10.1 note that Qwen-Image had not been re-measured. Report: `_artifacts/v0.11.0_bench_qwen_image.json`.

*Corrected 2026-11-15.* The 2.68×, 2.57× and 24.1 GB above [24.08–24.13 GiB in the record] come from a run on 2026-09-06 (the date is from the record's chunk timestamps) whose report names commit 1536f28 and notes uncommitted changes in the working tree; the harness writes both when it writes the report, after the last chunk, and the report lists no files. `scripts/` and `src/` are identical at 46612df (the last commit before the first chunk), at 1536f28 and at 97f4385 (public in PR #35), and the lock file resolves MLX 0.31.2 (macOS entry), but the report records no MLX version and an uncommitted edit during the run cannot be ruled out. The peak, 24.08–24.13 GiB, is read after model load; with a load phase near zero it is also the whole-run peak. The 3.02× and the peak above the working set come from a 0.10.0 report whose record has no date or commit field; the README at that release dates the run 2026-09-01. The benchmark's Qwen-Image support was committed on the pull-request branch at 17:27:40 UTC on 2026-09-01, 24 seconds before the report, and reached `main` on 2026-09-02, so in the published history the run began before that code was committed. The runs differ in six things (see the note under the Changed entry), so the lower peak and ratio are not credited to `MemorySaver` or to any one change.

## [0.10.1] — 2026-09-05

Safety patch. No public API change. Images at the shipped defaults are unchanged on FLUX.1-dev and Z-Image, re-validated on real weights; Qwen-Image was not re-validated in this release (see Performance).

### Fixed
- **The heavy scripts can no longer walk a 32 GB Mac into a paging storm.** Every model-loading script bounds MLX's retained cache pool and runs a watchdog that aborts the worker, with an artifact saying why, the moment resident memory (active plus cached) exceeds physical memory minus 4 GiB. The wired cap stays, but it only ever prevented the wired-exhaustion panic, and the advisory soft limit never stopped an allocation. Five scripts that still set literal wired caps, which fail at startup on a 16 GB or 24 GB Mac, derive them from the device instead.
- **The cached residual is materialised and released.** `body_out - body_in` was left lazy, which pinned both operands across every step (twice its own size, four times under CFG), and the residual and anchor stayed resident through VAE decode and for as long as the handle lived. They are now evaluated at the one place they are written and dropped after the denoising loop and on `restore()`.
- **The gate's reductions return float32 scalars.** `mx.mean` on a bf16 array accumulates in float32 but rounds its result back to bf16, about 1e-3 relative on each of the two numbers the gate divides (3.6e-3 on the four-million-element signal `tests/test_gate.py` uses, before the fix) and not something a polynomial fit on one trace can absorb; at Z-Image's 0.12 threshold it could move the predicted distance by up to 3 percent. The two scalars are now cast before the reduction and read back in one sync. A finite signal whose reduction overflows now counts as a numerical miss (compute, drop the residual) rather than a zero prediction that would let the gate skip until the runaway cap.
- **FLUX.2 and Z-Image roll back a failed callback registration.** On those five variants a registration that raised after a partial append left the callback behind; FLUX.1 and Qwen-Image already handled it. Fast tests cover both failure points for every variant.
- FLUX.1's shape-mismatch error reports the per-generation step counter, as every other variant does.

### Changed
- `scripts/bench_speedup.py` runs its chunks rep-outer (vanilla, no-gate, gated, then the next rep) so slow host drift lands on every condition alike; resets the peak-memory counter after the model load and reports load peak, loop peak and cache pool separately (report schema 3); stamps each chunk with timestamps and the report with the git commit; and exits 4 with a `*.aborted.json` when the watchdog fires. `scripts/sweep_threshold_qwen.py` records the skip pattern and longest streak per threshold and gains `--thresholds`, `--max-units` and `--plain-q4`, which sweeps the shipped uniform-q4 build instead of the mixed-precision showcase build.

### Performance
- FLUX.1-dev and Z-Image were re-validated on real weights after the arithmetic change: FLUX.1-dev still skips 6 of 25 on the red-apple recipe and passes its paired parity gate; Z-Image stays inside its 10 to 20 skip band at SSIM 0.9913 against vanilla (0.10.0 measured 0.991). The committed bench numbers for every variant stand as published.
- Qwen-Image was not re-measured. A fresh threshold sweep and an interleaved three-way bench on the guarded harness were planned; the sweep's vanilla reference ran (920 s for 50 steps at 768×768 q4 with a 26.2 GiB active peak, figures from that run's log rather than a committed artifact, the watchdog silent), then the host ran out of memory during the first gated unit and the run was stopped from outside the process. The 0.10.0 figures stand: 3.02× against vanilla and 2.73× against the no-gate run, 33 of 48 active steps skipped at the 0.30 default, the gap between those two baselines still unexplained. The two arithmetic changes above move Qwen's predicted distance by at most 0.16 percent per step, and the gate replayed over its committed calibration trace still gives 32 to 33 skips, so the shipped behaviour is expected to be unchanged. That is a replay, not a real-weights measurement; the sweep and the re-bench are the next benchmark run.

*Corrected 2026-11-15.* The 3.02× and 2.73× come from the 0.10.0 report, whose record has no date, commit or MLX version; the README at the 0.10.0 release dates that run 2026-09-01. The benchmark's Qwen-Image support was committed on the pull-request branch at 17:27:40 UTC on 2026-09-01, 24 seconds before the report, and reached `main` on 2026-09-02, so in the published history the run began before that code was committed.

## [0.10.0] — 2026-09-01

Gate-correctness release. On FLUX.1, the FLUX.2 Klein family and Z-Image, generated images at the shipped defaults are unchanged, and not merely to within a tolerance: re-running the comparison showcase produced files byte-identical to the ones 0.9.x committed, with every skip count and per-step pattern re-measured identical. Qwen-Image is the exception. It skips more of its schedule than it did in 0.9.x, which is the corrected gate working as intended on the variant most sensitive to it, and its output moves accordingly — details in the first entry below. The real-weights parity lane (FLUX.1, FLUX.2 Klein, Z-Image, Qwen-Image) passed with no quality failures.

### Changed
- **The gate anchors on the immediately previous step.** The relative-L1 signal now compares each step's modulated block-0 input (or Z-Image's first-main-layer residual) against the previous gated step, computed or skipped, instead of against the last *computed* step. That is how the calibration scripts measure their training pairs and how upstream TeaCache anchors, so the polynomial is now fed the quantity it was fit on. After a skip this can let a step qualify that 0.9.x would have recomputed. On their bench recipes FLUX.1-dev, klein-base-4b, klein-base-9b and Z-Image did not move at their shipped defaults, skipping 6/25, 9/50, 13/50 and 15/50 with the same per-step patterns as 0.9.x (for FLUX.1-dev this is a guarantee, not just a measurement: its polynomial never predicts less than 0.18, so two consecutive skips are impossible at the 0.20 default under either anchoring). Qwen-Image did move: at its shipped 0.30 it now skips 33 of 48 active steps where 0.9.x documented 24 on the same 768×768 recipe. That costs some fidelity — SSIM against vanilla goes from 0.978 to 0.967, measured from the parity lane's saved vanilla/wrapper pairs for each release — still clear of the 0.95 floor its parity gate enforces, but a visible change from the images 0.9.x produced. Gate replay over the committed calibration trace puts 0.20 at about 26 skips, close to the 0.9.x operating point, if you want it back. Qwen's threshold was picked at the SSIM knee under the old anchoring, so the same number now sits further along the speed/quality curve; lower it if you want 0.9.x's operating point back. Re-check image quality if you run a threshold you tuned yourself. *Note 2026-11-24: no record of the 0.978 figure was committed. The later sweep record `_artifacts/sweeps/qwen-image_plain-q4_2026-09-06.json` gives the same 0.967 at 0.30 on the 768×768 red-apple recipe.*
- **A runaway guard bounds cached-residual reuse.** The wrapper forces a recompute after 8 consecutive skips (`MAX_CONSECUTIVE_SKIPS` in `mlx_teacache/_kernel/gate.py`) regardless of the accumulator. The origin-constrained polynomials cross zero at large deltas, beyond the range they were fit on, and the clamp then reads a large real change as no change at all; without a guard that could stall the accumulator and let one cached residual be reused indefinitely. At the shipped defaults the longest run of consecutive skips is 1 on FLUX.1-dev, klein-base-9b and Z-Image, 2 on klein-base-4b, and 4 on Qwen-Image, which skips much the largest share of its schedule. The cap therefore sits above every measured operating point and mainly bounds degenerate settings such as an all-zero polynomial. Upstream TeaCache has no such cap; this is a deliberate departure, like the existing clamp on the polynomial output.
- **Distilled Klein variants warn at apply time.** `apply_teacache()` on `flux2-klein-4b` or `flux2-klein-9b` now emits `TeaCacheNoBenefitWarning` immediately, since their few-step distilled schedules never let the gate engage; previously the warning came only after a generation. Under `filterwarnings = error` this raises at apply. Passing your own `coefficients` suppresses it, since the warning is about the builtin polynomial. Every other variant is unaffected.
- The gate kernel owns the anchor update; the per-variant forwards no longer write it. Same behavior, one place to reason about.
- A non-finite gate signal (the `numerical-miss` path) now also drops the residual cached before it and zeroes the accumulator, so the next finite step re-seeds instead of being allowed to skip on a residual that is two or more steps stale. Unreachable in a healthy generation; closes a gap the review found.
- `scripts/calibrate_flux2.py` and `scripts/sweep_threshold_klein_base_4b.py` cap wired memory before loading a model and run one subprocess per prompt / per threshold, writing each result to disk as it finishes and resuming past completed chunks. `scripts/bench_speedup.py` and `scripts/bench_comparison.py` gained the same per-chunk persistence and resume (`--max-chunks` / `--max-workers` bound one invocation), and their reports now record the per-step skip pattern and the longest skip streak.

### Added
- A default-threshold SSIM gate for Z-Image in the parity lane (512×512, q8, 50 steps, guidance 4.0): the wrapper must skip 10–20 of the 48 active steps and hold SSIM ≥ 0.97 against vanilla (measured 15 skips, SSIM 0.991).
- `docs/calibration.md` documents the anchoring convention, the runaway guard, and a per-variant table of the longest observed skip streaks; `docs/m3-plus-tradeoff.md` gains a benchmark protocol for community-submitted numbers (process isolation, warm-up discard, three repetitions, mechanism attribution, one shared recipe, mains power).
- A doc-pin guard test keeps `docs/manual-verification.md`'s install pin on the latest released version.

### Performance
- All five engaged variants re-benched three-way (subprocess-per-rep, three cold reps per condition, M1 Max 32 GB, mflux 0.18.0), each run started on mains power. FLUX.1-dev at 25 steps: **1.57×** median (vanilla 113.1 s → 71.9 s), 1.50× fastest-to-fastest; the wrapper time matches 0.6.3's 71.0 s and the ratio moved because vanilla measured slower and wider this session, so read 1.5× as the conservative headline. klein-base-4b CFG: **1.22×** (233.9 s → 192.4 s; 0.6.0 measured 1.23×). klein-base-9b CFG: **1.37×** (520.6 s → 379.1 s; 0.6.0 measured 1.36×). Z-Image: **1.31×** (227.4 s → 174.2 s); 0.7.0's 1.17× at the same recipe had a host-constrained wrapper time, since the skip count and pattern are identical. Qwen-Image at its pinned 768×768 recipe: **3.02×** against vanilla (850.3 s → 282.0 s) and **2.73×** against the wrapper's own no-gate run (770.7 s → 282.0 s), from 33 of 48 active steps skipped — the largest gain of any variant either way. The 1.10× between those two baselines is not step-skipping and not a change in the computation — the no-gate output is pixel-identical to vanilla's — yet it reproduces: the 0.9.0 sweep showed the same zero-skip wrapper 1.18–1.20× ahead of vanilla. Its mechanism is not established, so read the true figure as sitting between the two. This recipe also peaks at 26.2 GB, above the 25.0 GB recommended working set on a 32 GB M1 Max, and completes only under low host memory pressure. Reports under `_artifacts/v0.10.0_bench_*.json`; the README benchmark table and per-variant pages cite them.

*Corrected 2026-11-15.* The Qwen-Image figures here (3.02×, 2.73×, the 26.2 GB peak [26.16 GiB in the record]) come from a report whose record has no date, commit or MLX version; the README at this release dates the run 2026-09-01. The benchmark's Qwen-Image support was committed on the pull-request branch at 17:27:40 UTC on 2026-09-01, 24 seconds before the report, and reached `main` on 2026-09-02, so in the published history the run began before that code was committed. The record's peak is 26.16 GiB. The working set this project uses for a 32 GB M1 Max is 24.96 GiB, the comparison recipes' default; the release text's "25.0 GB" is that figure rounded and labelled in the wrong unit.

## [0.9.3] — 2026-07-25

Maintenance release. Gate math, coefficients, and generated output are unchanged.

### Changed
- **Python 3.10 is now supported** (`requires-python >= 3.10`, previously 3.11). No library code needed changes: `mlx` itself allows 3.10, and the only 3.11-only constructs in the repo were `tomllib` imports in two test files (guarded with `tomli` on 3.10) and `datetime.UTC` in two bench scripts (replaced with `timezone.utc`). Lint and type checking now target the 3.10 floor.
- CI runs the mflux test lane on Python 3.10 through 3.13, and a configuration-guard test suite pins the declared floor, the PyPI classifiers, the CI matrix, the mypy/ruff targets, and the README badge to a single supported-versions list — a version cannot be advertised without a CI job running it.
- The README Python badge states the floor (`3.10+`) instead of enumerating individual versions.

## [0.9.2] — 2026-07-10

Maintenance release. Gate math, coefficients, and generated output are unchanged.

### Fixed
- A callback-registration failure during `apply_teacache()` now restores the original FLUX.1 or Qwen transformer instead of leaving a proxy installed without a handle. `restore()` also attempts every teardown action before reporting a failure. The double-apply sentinel remains set until teardown succeeds, so a second patch cannot be nested on a partially restored model.
- The test-suite memory guard now derives a positive wired-memory cap from each machine's recommended working-set limit. Wired and advisory memory caps are installed independently, so an unavailable wired-limit API no longer prevents the soft cap from being applied.
- The pinned README install command now uses valid PEP 508 ordering: `mlx-teacache[mflux]==0.9.2`.

### Changed
- Source distributions no longer include the test tree without its excluded reference fixtures. A package smoke job verifies that the sdist stays lean and does not cite ignored test artifacts.
- CI now runs the fast suite against both mflux 0.17.5 and the newest release allowed by `mflux>=0.17.5,<0.19`.
- Public docs no longer point at ignored benchmark and threshold-sweep outputs. The API docs include Qwen-Image's `0.30` default, the first README example uses the recommended FLUX.1-dev recipe, and stale test routing and integration commentary were removed.

## [0.9.1] — 2026-06-19

Maintenance release: supports the current mflux, with no change to any generated image.

### Changed
- **Allow mflux 0.18.x** (pin `>=0.17.5,<0.19`). The lower bound rises to 0.17.5, the version v0.9.0 shipped and was validated on (0.17.0–0.17.4 were never validated). No library code changed: the integration ports the same private mflux internals, which 0.18.0 leaves intact, so output matches v0.9.0. Compatibility was checked per variant against the installed 0.18.0 source and confirmed by generating with FLUX.1, FLUX.2 Klein, Z-Image, and Qwen-Image.
- PyPI keywords and the package description now name Qwen-Image and Z-Image, not only FLUX.

### Added
- A weight-free contract test pinning the real-mflux structures the integration relies on (the callback-registry layout, each variant's model-config aliases, and the precision default), so a future mflux change to any of them surfaces in CI instead of at generation time.
- A CI job that runs the fast lane against the lowest supported mflux (0.17.5), guarding the lower bound.

## [0.9.0] — 2026-06-18

### Added
- **Qwen-Image support** (`qwen-image`) — Alibaba's ~20B dual-stream MMDiT (Apache-2.0). At the package default it skips 25 of 48 active steps (~52%) for a 1.74× warm-median speedup, with output visually equivalent to vanilla (SSIM 0.987 at the quality-first threshold). Qwen-Image is FLUX-shaped, so the gate taps the FLUX-canonical modulated block-0 input (Signal A), calibrated in-repo at R² 0.849 — well above Z-Image's 0.40 and the FLUX.2 family's 0.11–0.47. Per-variant default `rel_l1_thresh=0.30`, set from `scripts/sweep_threshold_qwen.py` (SSIM degrades gracefully with no cliff). *Note 2026-11-24: no record of the 0.987 figure was committed. The 1.74× and the 25 skips are recorded in `_artifacts/comparison_report.json`, which names the mixed-precision build (4-bit base) and mflux 0.17.5.*
- This is the first variant that proxies `flux.transformer` (the FLUX.1 pattern) **and** runs true two-pass CFG. Qwen has no `_predict` factory and no `mx.compile`, so the integration re-walks `QwenTransformer.__call__` through a proxy instead of replacing `_predict`. `generate_image` calls the transformer twice per step — positive then negative caption, combined outside it — so a branch-pairing state machine threads one shared gate decision and two cached residuals across the pair. Sharing one decision is exact, not an approximation: the gate signal depends on the latents and timestep, never the caption. The whole speedup is step-skipping; there is no compiled `_predict` to bypass the way the FLUX.2 variants do.
- `docs/variants/qwen-image.md`; a Qwen-Image row in `COMPARISON.md`; committed artifacts `scripts/calibrate_qwen.py`, `scripts/sweep_threshold_qwen.py`, and `scripts/_calibration_qwen.json`. The calibration and sweep are chunked (one worker subprocess per prompt / per threshold, resumable) so a long run survives an interruption.

### Notes
- The Qwen-Image recipe is 768×768 / 50 steps (the official Qwen recipe). On a 32 GB Mac, stock 4-bit quantization over-quantizes Qwen's sensitive layers and yields a grainy texture — a Qwen + q4 limitation, independent of TeaCache (the wrapper faithfully reproduces whatever the base model generates). The showcase portraits use a mixed-precision build (8-bit edge transformer blocks + bf16 embeddings; ~30.4 GB peak); mlx-teacache itself stays quantization-agnostic, and the shipped coefficients (calibrated on stock q4) transfer cleanly to it. The variant page has the construction snippet.

## [0.8.1] — 2026-06-13

Maintenance release — no new models and no change to generated images or benchmark numbers (gate math and coefficients untouched). Defensive cleanups and internal hygiene; a normal txt2img or img2img run behaves exactly as it did on 0.8.0.

### Fixed
- **Teardown restores a pre-existing instance `_predict` instead of deleting it.** The FLUX.2 and Z-Image variants patch `flux._predict` at the instance level, and `handle.restore()` used to delete that attribute unconditionally — which would discard a caller's own instance-level `_predict` if one had been set before `apply_teacache()`. Restore now records whether `_predict` was an instance attribute and puts the original back, the same way `generate_image` was already handled. On a stock model `_predict` is a class method, so the usual case is unchanged.
- **A malformed variant now fails with a named error.** Building the variant registry wraps each variant's import and metadata, so a broken or incomplete variant raises a `CalibrationError` naming the offending subpackage instead of an opaque `ImportError` or `KeyError` at `import mlx_teacache`.
- **FLUX.1 img2img window check uses the active step count.** A defensive fallback in the FLUX.1 forward — reached only if the per-generation step count was never set up — validated the skip window against the nominal schedule length instead of the active denoising count (`num_inference_steps - init_time_step`). It now uses the active count, matching the lifecycle. Normal generations never reach this path.

### Internal
- The package root imports its public types (`Provenance` and the stats types) from the canonical kernel modules rather than the deprecated top-level compatibility shims; the shims stay in place, so importing from them still works.
- Removed `from __future__ import annotations` across the package, with a guard test to keep it from returning. Added comments on the gate's `max(0.0, ...)` clamp (an intentional divergence from upstream) and the FLUX.2 active-step-count invariant.

## [0.8.0] — 2026-06-11

Correctness release — no new models and no change to generated images or benchmark numbers (gate math and coefficients untouched). The work is error handling, input validation, and tests that turn red when the cache goes dormant.

### Changed (behavior)
- **Invalid custom coefficients now fail at the call site.** `apply_teacache(coefficients=...)` accepts any 5-element sequence of finite floats and normalizes it to a tuple, so `handle.coefficients` is always a `tuple`. Entries that are nan, inf, or non-numeric raise `TeaCacheValueError` immediately instead of producing a gate that never skips. The rejected inputs were never valid per the documented "all finite" contract; what changes is when you find out. All seven variants now report `handle.provenance.source == "user"` after an override — five of them previously kept the builtin attribution.
- **`rel_l1_thresh=0.0` now warns.** Zero sits inside the valid range but hard-disables caching (every step computes, no speedup), which read as "safest setting" to anyone assuming lower = more conservative. A one-time `TeaCacheDisabledWarning` fires at apply time, and the `apply_teacache` docstring now states the direction: higher threshold = more skips. Zero stays accepted — it is the deliberate vanilla-equivalent reference mode the parity suite depends on. Suppress with `warnings.filterwarnings("ignore", category=TeaCacheDisabledWarning)`.

### Fixed
- **`apply()` is transactional on every variant.** Only flux1-dev guarded its install sequence; on the other six, a failure mid-apply (for example `wrap_generate_image` raising after the callback registered) left a registered callback, a swapped transformer or instance `_predict`, and no handle to restore with. All seven now reverse completed mutations in reverse install order before re-raising, and rollback-on-failure tests cover each one.
- **`except TeaCacheError` now catches everything the package raises.** `StatsFrozenError` was rooted on bare `Exception`; argument validation raised bare `ValueError` (now `TeaCacheValueError`, which is still a `ValueError`, so existing handlers keep working); `CalibrationError` was exported but had no raise site — it now backs an import-time self-check that validates every builtin coefficient tuple, so a corrupt package fails loudly at `import mlx_teacache` instead of degrading silently.

### Tests / CI
- The fast fake-based integration tests (FLUX.1 proxy, FLUX.2 predict, the lifecycle/dispatch suite) sat behind the manual parity lane and never ran on a normal PR. They now run in the per-PR lanes, and a collection guard pins the routing so they cannot drift back.
- The FLUX.2 image-quality oracle was rebuilt per recipe. It previously asserted a single unmeasured 0.85 SSIM across four variants at different step counts, and the distilled rows had dropped their skip assertion — a fully disabled cache passed green. Base txt2img rows now assert cache engagement plus floors measured at their own recipe (base-4b: 3/25 skips, SSIM 0.9927; base-9b: 7/25 skips, SSIM 0.9920 — 25 steps, seed 42, guidance 1.0, q4, M1 Max 32 GB; floors committed at 0.95 with headroom). Distilled and img2img rows keep finiteness checks only until a real measurement exists. flux1-dev's default-threshold skip count is pinned to the 5–7 band from the committed bench, so a quiet 6-to-1 decay in the advertised speedup turns the suite red.
- Suite-honesty pass: the callback-registry fakes now mirror the real mflux contract (bare-name lists, conditional registration — the path production code actually takes); skip-step residual reconstruction and CFG per-branch cache independence are pinned against independently derived references; an AST gate catches function-local `mflux` imports in `_kernel/`; tautological and permanently-skipped tests were removed. Carried from earlier hardening on main: committed coefficient/calibration artifacts are value-pinned, the `TransformerShapeError` guard is covered, and the re-export shims are identity-asserted.

### Docs
- `apply_teacache` documents the per-variant default thresholds and `handle.rel_l1_thresh`. The calibration guide routes recalibration to `variants/<id>/config.py` and `integration.py` — the dead top-level `coefficients.py` shim is no longer presented as an edit target, with a regression guard to keep it that way. The stale 1.48× FLUX.1 figure is reconciled to the benched 1.46×, the README threshold table is labeled as single-run illustration, and the hero logo renders at full width.

## [0.7.0] — 2026-06-01

### Added
- **Z-Image base support** (`z-image-base`) — the first non-FLUX variant; unlike the FLUX variants, its gate is calibrated on a latent-dependent internal signal rather than a modulation input. Z-Image (Tongyi-MAI, Apache-2.0) is a single-stream DiT whose adaLN modulation is timestep-only, so there is no cheap caption-independent signal to gate on the way the FLUX variants do. The gate taps the first-main-layer residual rel-L1, calibrated in-repo with `scripts/calibrate_z_image.py` (Signal B, origin-constrained R² = 0.400 / held-out 0.179). A caption-independent noise-refiner tap (Signal A) was tried and rejected at R² = 0.069 — its rel-L1 range is too compressed to track the body. Per-variant default `rel_l1_thresh=0.12`, set at the SSIM knee from `scripts/sweep_threshold_z_image.py`.
- Self-contained mini-kernel at `src/mlx_teacache/variants/z_image_base/{config,detect,integration}.py`. It re-walks `ZImageTransformer.__call__` with the gate, caches `main_out - unified_in` per CFG branch, and reconstructs `unified_in + cached_residual` on a skipped step. No sibling-variant imports — the variant defines its own internal handle and depends only on `_kernel/`, the public handle, and the shared mflux lifecycle. CFG combine matches mflux's `noise + guidance * (noise - negative_noise)`.
- `docs/variants/z-image-base.md`; a Z-Image row in `COMPARISON.md` (640×896 q8 portrait); committed artifacts `scripts/_calibration_z_image.json` and `scripts/_bench_z_image_v0_7_0.json`.
- Scripts and tests: `scripts/calibrate_z_image.py`, `scripts/sweep_threshold_z_image.py`, `tests/test_forward_z_image.py` (pure detect/config/registry), `tests/test_calibrate_z_image.py` (fit helper), `tests/test_parity_z_image.py` (threshold-0 cosine parity + skip-path engagement, mflux-marked).

### Changed
- `scripts/bench_speedup.py` and `scripts/bench_comparison.py` now carry a per-variant quantize (q8 for Z-Image) and resolution. `bench_comparison.py` adds a per-variant wired-memory cap and optional buffer-cache clearing between reps, needed for q8 at 640×896 where a single generation peaks ~18.7 GB but the cache otherwise accumulates across reps and OOMs the Metal command buffer.

### Performance
- `z-image-base` at the 512×512 red-apple bench recipe (subprocess-per-rep, q8, 50 steps, g=4.0): **1.17× combined**, 15 of 48 active steps skipped, SSIM 0.991, peak memory 17.2 GB → 11.9 GB. The wall-clock win is entirely gating; `mx.compile`-path avoidance is not a tailwind on Z-Image (the no-gate wrapper measured no faster than vanilla). The memory drop comes from the eager wrapper bypassing mflux's compiled `_predict`, not from gating. At the 640×896 COMPARISON portrait recipe: 1.33× warm, SSIM 0.957.

## [0.6.3] — 2026-05-31

### Added
- `_artifacts/v0.6.3_bench_flux1_dev.json` — committed three-way `bench_speedup.py` report (3 reps, subprocess-per-rep) for the FLUX.1-dev headline, so the README's headline row ships with the artifact that produced it, the way the klein rows already do.
- `tests/test_bench_artifacts.py` — pins the README FLUX.1-dev row (speedup, skip count, per-condition seconds) to that committed JSON so the headline can't drift from its artifact again.

### Changed
- FLUX.1-dev headline corrected **1.44× → 1.46×** across the README, `docs/m3-plus-tradeoff.md`, and the `mflux_teacache_flux1.py` example. The figure now comes from `_artifacts/v0.6.3_bench_flux1_dev.json` (vanilla 103.8s → wrapper 71.0s median, 6/25 skips). v0.6.1's changelog called 1.44× "the reproducible `bench_speedup.py` number" before any JSON was committed. The three-way run measures 1.46× and puts the entire win on gating (1.47× gating × 1.00× compile-avoidance), confirming step-skipping as the cause on this recipe.

### Fixed
- Removed dangling links to local-only working-docs paths from four user-facing docs the README links to (`docs/m3-plus-tradeoff.md`, `docs/calibration.md`, `docs/variants/flux2-klein-9b.md`, `docs/variants/flux2-klein-base-9b.md`), inlining the relevant reasoning where the link carried it. Corrected the `tests/conftest.py` docstring to describe the actual `_MFLUX_FILES` exact-match auto-marker logic instead of the glob it implied.

## [0.6.2] — 2026-05-27

Discoverability sweep. No runtime behavior changed; this release is a docs + metadata patch.

### Added
- `examples/` directory with three runnable scripts:
  - `mflux_teacache_flux1.py` — Flux1.from_name("dev") + apply_teacache, 25 steps. Headline 1.44× recipe.
  - `mflux_teacache_flux2_base.py` — Flux2Klein with base-4b model_config, 50 steps + g=4.0. Where step-skipping actually engages on FLUX.2.
  - `mflux_combined_with_taef.py` — symmetric counterpart to mlx-taef's combined-use example; same generation, just discoverable from this repo.
- README "Which library do I need?" section under the intro. Three-paragraph decision tree cross-linking `mlx-taef`.

### Changed
- PyPI `keywords` expanded 5 → 12 (added `apple-silicon`, `flux1`, `flux2`, `mflux`, `inference-acceleration`, `step-skipping`, `image-generation`, `cfg`) so need-based PyPI search returns this package.
- PyPI `project.urls` adds `Source`, `Changelog`, `Comparison`, and `Roadmap` entries pointing at the committed docs on `main`.
- Trove classifier `Development Status :: 3 - Alpha` → `4 - Beta`. The v0.6.x line ships with measured benchmarks and the subprocess-per-rep harness; Alpha was no longer an honest signal.

## [0.6.1] — 2026-05-26

Docs-only fast-follow. No code or behavior changes. Corrects stale and self-contradictory claims across README, COMPARISON, and the distilled-klein per-variant docs after the v0.6.0 release shipped.

### Changed
- README "Quick start" install pin: bumped the `==0.4.1` example to `==0.6.1`.
- README headline + threshold guide + chip table + Limitations + bench-table: aligned FLUX.1-dev at 25 steps to **1.44×** (the reproducible `bench_speedup.py` number) and removed the conflicting "1.48×" appearances from the earlier sweep era. Both numbers describe the same recipe; keeping one is the honest fix.
- README "Per-variant notes" + bench-table row + footnote ⁴ + Limitations: replaced `flux2-klein-base-4b` CFG headline of 1.26× combined / 1.16× gating / 1.09× compile-avoidance (v0.4.1 same-process measurement) with the v0.6.0 subprocess-per-rep numbers: **1.23× combined / 1.22× gating / 1.01× compile-avoidance**. Combined number is within day-to-day noise of v0.4.1's claim; decomposition shifted honestly under cold isolation. Same correction pattern previously applied to the 9B 2.68× → 1.36×.
- README "How the speedup happens" → mechanism (2): replaced the blanket "~1.2-1.9× faster than the compiled path even when zero steps get skipped" claim. v0.6.0's three-way bench measured compile-avoidance at 1.01-1.02× on klein-base 50-step CFG, so the wide range applies specifically to short distilled schedules (8 steps), not to long non-distilled ones. Both regimes are now called out by their measured numbers.
- README bench table: added a `flux2-klein-base-9b` row mirroring the 4B CFG row (1.36× combined, 13/50 skips, footnote ⁵) so the 9B story is in the main table rather than only in the per-variant notes.
- README bench-table footer: added v0.6.0 measurement dates (2026-05-26) and the harness distinction (subprocess-per-rep vs same-process). Distilled klein rows footnoted † as pending re-bench.
- README footnote ³ (klein-base-4b @ 25-step): flagged the 1.41× as v0.4.0 same-process measurement, not yet re-bench'd; v0.6.0's 50-step finding suggests the decomposition may shift on re-measurement.
- README "How it works" calibration sentence: now mentions all four FLUX.2 calibrated tuples (distilled klein-4b/9b, base-4b each have their own; klein-base-9b cross-imports base-4b) instead of only the distilled pair.
- COMPARISON.md header rewritten to acknowledge two harnesses (`bench_comparison.py` for flux1-dev + klein-base-4b, `bench_speedup.py --three-way` for klein-base-9b). The previous "Every number comes from bench_comparison.py" claim was false after the 9B row was added.
- COMPARISON.md "Test machine" version bumped 0.4.1 → 0.6.1.
- COMPARISON.md "Reproducing these numbers" split into two reproducer commands (bench_comparison.py for flux1-dev + 4B, bench_speedup.py for 9B) with their respective wall-times.
- docs/variants/flux2-klein-4b.md + flux2-klein-9b.md: tightened the "~1.5-2.0× wall-clock improvement" claim. v0.4-era same-process figure flagged as pending re-bench; v0.6.0's re-measurement of the same mechanism on klein-base 50-step CFG came out at 1.01-1.02× so the larger distilled figure is specific to short schedules where per-step dispatch overhead dominates wall-clock.

### Not changed
- All code paths. The 6 variant integrations, the dispatcher, the kernel, and the lifecycle wrapper are untouched.
- CHANGELOG entries for v0.6.0 and earlier. Historical entries record what was true at release time and stay as-is; v0.6.1 corrects what current docs say about those releases, not the releases themselves.

## [0.6.0] — 2026-05-21

Per-variant cores + shared algorithmic kernel. The single 315-line `api.py` and the per-family integration modules (`flux1.py`, `flux2.py`, `forward.py`, `detect.py` under `integrations/mflux/`) are replaced by:

- `src/mlx_teacache/_kernel/` — pure-algorithm primitives (`gate`, `cache`, `stats`, `coefficients`). No mflux imports anywhere in this subtree; `tests/_kernel/test_kernel_no_mflux_import.py` walks the modules in a simulated no-mflux env and asserts every import succeeds.
- `src/mlx_teacache/variants/<id>/` — one subpackage per FLUX variant with `config.py` (META + COEFFICIENTS + RECIPES, mflux-free), `detect.py` (alias-based matcher, mflux-free), `integration.py` (the per-variant `apply()` plus its share of the verbatim forward port, mflux-imported lazily).
- `src/mlx_teacache/handle.py` — variant-agnostic `TeaCacheHandle` + `VariantPatch` rollback/finalizer contract. Variants build a `VariantPatch` describing their teardown; the handle runs rollbacks in reverse order on `restore()`. Stats commit/discard stays in the mflux lifecycle wrapper — `restore()` does not finalize stats (audit finding F2).

Behavior is byte-equivalent to v0.5.0 for end users. The 4-kwarg `apply_teacache(flux, *, rel_l1_thresh, coefficients, skip_first_n_steps, skip_last_n_steps)` signature is preserved (audit F3); `tests/test_api_dispatch.py` + `tests/test_public_api.py` enforce this via `inspect.signature` and a subprocess that forces `mflux` unimportable and confirms `import mlx_teacache` still works (audit F4).

### Added
- `src/mlx_teacache/_kernel/{gate,cache,stats,coefficients}.py` — verbatim extraction from the legacy module locations. Module docstring is the only diff; field sets, function bodies, and import-time behavior unchanged.
- `src/mlx_teacache/variants/__init__.py` — `_REGISTRY` walker that eagerly imports each variant's `config.py` + `detect.py` on first `mlx_teacache.variants` import; `integration.py` is loaded lazily via `entry["load_integration"]()` only after `apply_teacache` picks the winning variant.
- `src/mlx_teacache/handle.py::TeaCacheHandle` with `VariantPatch`. `tests/test_handle.py` includes a static-grep audit that `handle.py` mentions no variant names.
- Six variant subpackages under `src/mlx_teacache/variants/` covering all v0.5.x FLUX models: `flux1_dev`, `flux1_schnell`, `flux2_klein_4b`, `flux2_klein_9b`, `flux2_klein_base_4b`, `flux2_klein_base_9b`.
- `tests/conftest.py` — session-level `mx.set_wired_limit(20 GB)` + `mx.set_memory_limit(22 GB)` cap. Prevents kernel watchdog panics from misrouted parity tests that load real FLUX models (root-caused after the v0.5.x test suite triggered a kernel panic on 2026-05-20 with the conftest unguarded).
- `tests/test_api_dispatch.py` — gates the 4-kwarg `apply_teacache` signature via `inspect.signature` (audit F3 regression guard).
- `tests/test_public_api.py` — snapshots every documented v0.5.x import path + the subprocess "import without mflux" check (audit F4).
- `docs/_generate_supported_models.py` — reads `_REGISTRY` and emits the README's `## Supported models` table between `<!-- SUPPORTED_MODELS_START -->` markers. Future variants land in README automatically when registered.
- `docs/variants/<id>.md` — one page per FLUX variant covering mflux constructor, recipe + defaults, coefficient provenance, license obligations, quirks.

### Changed
- `src/mlx_teacache/api.py` is now an 86-line dispatcher that walks `_REGISTRY`. The FLUX.1 + FLUX.2 branches that used to live inline moved into each variant's `integration.py::apply()`.
- `src/mlx_teacache/integrations/mflux/lifecycle.py` is kept as the shared lifecycle module (`GenerationContextCallback`, `wrap_generate_image`, `_remove_callback_by_identity`). `_remove_callback_by_identity` moved here from `api.py`; all six variant integrations now import it from `integrations/mflux/lifecycle`.
- `src/mlx_teacache/coefficients.py` shrinks from ~235 lines to an 8-line compatibility shim that re-exports `Provenance` and `validate_custom` from `_kernel.coefficients`. `_REGISTRY`, `load_builtin`, and the per-variant coefficient tuples are gone — each variant's `config.py` owns its own COEFFICIENTS literal now (with the vendoring/calibration comment block carried over).
- `scripts/bench_speedup.py` refactored to subprocess-per-rep. Each (variant, condition, rep) runs in a fresh Python subprocess; workers print `::BENCH_RESULT::<json>` sentinels and the orchestrator aggregates median/min/max + peak memory + skip counts. Memory caps applied in each worker before model load. Folds the v0.5.1 "always intended" fix into this release.
- `scripts/calibrate_flux2.py` and several tests retargeted to import from the variant subpackages instead of the deleted `integrations/mflux/forward.py`.

### Removed
- `src/mlx_teacache/integrations/mflux/{forward,flux1,flux2,detect}.py` — 1000+ lines of legacy code. The verbatim ports live in `variants/<id>/integration.py`.
- `mlx_teacache.coefficients._REGISTRY` + the four per-variant coefficient tuples + `load_builtin`. The legacy registry served its purpose during the migration (transcription-error catcher); each variant owns its tuple now.

### Measured

Three-way bench on `flux2-klein-base-9b` at the canonical 50-step + g=4.0 recipe (3 reps, subprocess-per-rep, M1 Max 32 GB, bf16, q4):

- **Combined: 1.36×** (vanilla 517.6 s median, wrapper 380.6 s median)
- **Gating contribution: 1.34×** (no-gate 509.3 s → gated 380.6 s) — the v0.4.1 effect
- **`mx.compile`-path avoidance: 1.02×** (vanilla 517.6 s → no-gate 509.3 s) — the v0.4 effect, much smaller than measured on klein-base-4b
- Skip count: 13/48 active steps at `rel_l1_thresh=0.17` (stable across 3 reps)
- Wrapper peak memory: ~10 GB vs vanilla's ~22 GB

**Correction to v0.5.0's headline.** v0.5.0 reported a 2.68× combined speedup on klein-base-9b (vanilla 2744 s, wrapper 1025 s). That measurement was inflated by same-process MLX state leakage: the v0.5.0 bench harness ran vanilla and wrapper sequentially in one Python interpreter, so the vanilla rep paid the full-cold MLX compilation cost while the wrapper rep inherited warm allocator state from it. Wall-clock difference under that setup conflates the variant difference with the cold-vs-warm gap. v0.6.0's subprocess-per-rep harness gives every (variant, condition, rep) its own fresh interpreter, so vanilla and wrapper are both genuinely cold. The honest number is 1.36×, in line with v0.4.1's klein-base-4b result of 1.26×. v0.5.0's `README.md` and `docs/variants/flux2-klein-base-9b.md` are updated in this release.

*Corrected 2026-11-13.* The explanation in the paragraph above was wrong. The v0.5.0 record (`_artifacts/validation_klein_base_9b.json`) shows plain mflux and the wrapper each ran once, each in its own process, at 768×1024. Plain mflux peaked at 25.21 GiB, above the 24 GiB cap that run set. The wrapper peaked at 13.17 GiB. That fits a slowdown from memory pressure in the plain run. The run did not test whether memory pressure caused it, and it was never repeated. The 1.36× above comes from a different recipe (512×512, a different prompt, three reps). The 2.68× stays withdrawn, and the current 1.37× (v0.12.0) stands at its own recipe.

Three-way bench on `flux2-klein-base-4b` at the same recipe (3 reps, subprocess-per-rep, M1 Max 32 GB, bf16, q4):

- **Combined: 1.23×** (vanilla 236.2 s median, wrapper 191.8 s median)
- **Gating contribution: 1.22×** (no-gate 233.4 s → gated 191.8 s)
- **`mx.compile`-path avoidance: 1.01×** (vanilla 236.2 s → no-gate 233.4 s) — effectively noise on M1 Max for this recipe
- Skip count: 9/48 active steps at `rel_l1_thresh=0.17` (stable across 3 reps, byte-identical to v0.4.1's algorithmic skip count)
- Wrapper peak memory: ~5.9 GB vs vanilla's ~10.7 GB

The 1.23× combined lands inside the day-to-day noise band on the v0.4.1 claim of 1.26×, so the verbatim ports preserved v0.4.1 behavior. What did shift is the decomposition: v0.4.1 attributed 1.16× to gating and 1.09× to compile-avoidance, but subprocess isolation reveals that gating is doing essentially all the work (1.22×) and compile-avoidance is at noise level (1.01×). The 4B decomposition matches the 9B finding (gating 1.34×, compile-avoidance 1.02×): the same mechanism dominance across both base variants.

Full evidence: `_artifacts/v0.6.0_bench_klein_base_9b.json` and `_artifacts/v0.6.0_bench_klein_base_4b.json`. Regenerate side-by-side images with `scripts/bench_comparison.py`.

### Why this refactor

In v0.5.0, adding a new FLUX variant required edits to four cross-cutting files (`detect.py`, `coefficients.py::_REGISTRY`, `forward.py`, `api.py::apply_teacache`) plus the matching test plumbing. The per-variant layout reduces that to a directory copy: a new FLUX variant lands as `variants/<new-id>/{__init__,config,detect,integration}.py` plus `tests/variants/<new-id>/`. The kernel functions (`gate_step`, `poly_eval`, `mean_abs_rel_l1`) live in `_kernel/` and are not redefined in the per-variant integrations.

The architectural pieces also bring the subprocess-per-rep bench into this release, because the memory-safety story for 9B + CFG on 32 GB depends on it.

## [0.5.0] — 2026-05-19

Adds `flux2-klein-base-9b` (non-distilled FLUX.2 Klein 9B, FLUX Non-Commercial license) as a supported variant. Ships by reusing `flux2-klein-base-4b`'s polynomial coefficients verbatim and the same `rel_l1_thresh=0.17` default — justified by the shared architecture family and identical 25-step / g=1.0 calibration recipe — then validating empirically at the canonical 50-step CFG recipe before tagging.

### Added
- `flux2-klein-base-9b` in `src/mlx_teacache/integrations/mflux/detect.py` (`VariantId` Literal + `_SUPPORTED` tuple + alias branch).
- `flux2-klein-base-9b` registry entry in `src/mlx_teacache/coefficients.py` pointing at the shared `_FLUX2_KLEIN_BASE_4B_COEFFS` tuple. Provenance comment cites the reuse rationale and links the validation evidence path.
- `scripts/validate_klein_base_9b.py` — one-shot release-gate harness. Generates one fixed prompt at 50 steps + g=4.0 vanilla + wrapped, decodes through the VAE, computes SSIM, writes `_artifacts/validation_klein_base_9b.json`. Exits non-zero if SSIM < 0.95.
- `klein-base-9b` choice in `scripts/bench_speedup.py` (50 steps + g=4.0; three-way mode default-on).
- `klein-base-9b` parametrization in `tests/test_parity_flux2.py` and `tests/test_image_quality_flux2.py` (real-weight test suites, behind `HF_TOKEN`).

### Changed
- `tests/test_detect.py`: v0.4 rejection test replaced with acceptance test.
- `tests/test_coefficients.py`: new unit tests asserting `flux2-klein-base-9b` coefficients are identity-equal to `flux2-klein-base-4b` and `default_thresh == 0.17` (catches accidental drift from the intentional reuse).
- `scripts/calibrate_flux2.py`: `klein-base-9b` is no longer stubbed with `NotImplementedError`. The script is runnable for users who want to override the reused coefficients with a fresh fit; v0.5.0 itself does not run it.
- README "Supported models" gains a `flux2-klein-base-9b` row with a footnote covering the license and the validation evidence. README "When to use" updated to mention both non-distilled Klein variants.

### Measured

- **Validation SSIM**: 0.986 (50 steps, guidance=4.0, seed=42, 1024×768, M1 Max 32GB, bf16, q4, subprocess-isolated cold rep). Clears the 0.95 release gate.
- **Wall-clock**: vanilla 2744s, wrapper 1025s → **2.68×** combined speedup. 12 of 48 active steps skipped at `rel_l1_thresh=0.17`. Wrapper peak memory 13.2 GB vs vanilla 25.2 GB (the wrapper bypasses mflux's compiled `_predict` and avoids its activation overhead).
- **Caveat on the attribution.** The 2.68× combines step-skipping (the v0.4.1 gating effect) with `mx.compile`-path avoidance (the v0.4 effect that drops vanilla peak memory and runs the eager wrapper kernel-path). A clean three-way bench (vanilla / wrapped-no-gate / wrapped-gated) would attribute the two mechanisms separately. Deferred to v0.5.1 because the existing `bench_speedup.py` runs 9 same-process generations and is not memory-safe at 9B on 32 GB; refactoring it to subprocess-per-rep is the v0.5.1 follow-up.
- **Evidence**: `_artifacts/validation_klein_base_9b.json` (full JSON with hardware + memory peaks + skip counts) and `_artifacts/validation_klein_base_9b_images/{vanilla,wrapper}.webp` (side-by-side images, perceptually equivalent).

### Why the coefficient reuse is honest

`flux2-klein-base-4b` and `flux2-klein-base-9b` share the same FLUX.2 Klein transformer architecture (different depth / hidden size, same block layout) and the same non-distilled 25-step / guidance=1.0 calibration recipe. The polynomial maps cumulative input-modulation rel-L1 onto output rel-L1, a per-step property of the architecture rather than the parameter count. Validating empirically at the shipping recipe before merge converts this "should transfer" assumption into a measured fact. If the validation fails, v0.5.0 holds and a fresh calibration runs in a follow-up branch.

## [0.4.1] — 2026-05-17

CFG-engaged TeaCache for FLUX.2. The canonical upstream recipe (`guidance_scale=4.0, num_inference_steps=50`) on `flux2-klein-base-4b` now runs through a gated forward with one shared decision per step and a cached residual per branch. Measured 1.26× wall-clock vs vanilla mflux on M1 Max (1.16× from step-skipping, 1.09× from `mx.compile`-path avoidance; 9/50 skips stable across 3 reps). SSIM ≥ 0.85 PR-gate passed; cosine ≥ 0.97 parity vs real mflux at threshold=0.

### Added
- `flux2_cfg_forward_with_gate` in `src/mlx_teacache/integrations/mflux/forward.py`. One shared polynomial-gate decision per step (the `mod_in` signal is encoder-independent; see `forward.py:258-304`), two cached residuals (positive + negative branch). CFG combination math runs after the per-branch tail.
- `TeaCacheState.cached_residual_neg` for the negative branch under CFG. Cleared alongside `cached_residual` in `reset_for_new_generation`.
- `GenerationStats.cfg_was_active` now derives from a new `_Staging.cfg_was_active` flag set by the predict closure on first CFG branch entry. Replaces the obsolete `cfg_fallback > 0` derivation.
- Three-way bench protocol on `scripts/bench_speedup.py --variant klein-base-4b`: vanilla mflux / wrapped-no-gate (`rel_l1_thresh=0`, compile-avoidance only) / wrapped-gated (full v0.4.1). Separates the v0.4 compile-avoidance effect from the v0.4.1 gating effect, so future regressions land on the right mechanism.
- `scripts/calibrate_flux2.py` gains `--guidance`, `--num-inference-steps`, `--fit-branch-policy` CLI flags plus a CFG-aware capturing closure (computes both branches, returns CFG-combined noise to the scheduler, captures per-branch `body_out` plus the shared `mod_in`). Useful if a future variant's g=1.0 polynomial does not engage under CFG; v0.4.1 itself ships the existing polynomial unchanged.

### Changed
- `_vanilla_flux2_cfg_predict()` no longer runs in any production path. It stays in `src/mlx_teacache/integrations/mflux/flux2.py` with a docstring labeling it test-only and is used only by the diagnostic parity test in `tests/test_parity_flux2.py`.
- Lifecycle's distilled-step "no benefit" warning no longer suppresses on `guidance > 1.0` for FLUX.2. The regular `possible_skips == 0` check is the single source of truth.
- **Behavior change: skip-window validation under CFG.** An all-CFG generation with `skip_first_n_steps + skip_last_n_steps >= num_inference_steps` previously ran vanilla math silently. v0.4.1 raises `InvalidStepWindowError` via the lazy-validation path, which is now lifted up to fire on the first gated step regardless of CFG. Same validation as non-CFG v0.4.0.

### Deprecated
- `TeaCacheStats.cfg_fallback_steps`. Always `0` from v0.4.1+ because CFG no longer falls back. Use `GenerationStats.cfg_was_active` instead. Slated for removal in v1.0.

## [0.4.0] — 2026-05-17

This release ships `flux2-klein-base-4b` (Apache-2.0, non-distilled FLUX.2 Klein 4B). It is the first FLUX.2 variant where TeaCache step-skipping engages at the package default. The polynomial gate fires 3/25 skips and the wrapper measures 1.41× wall-clock vs vanilla on M1 Max at 25 steps — both FLUX.2 speedup mechanisms contribute (step-skipping plus `mx.compile`-path avoidance). SSIM > 0.99 vs vanilla. CFG-engaged caching for FLUX.2 is deferred to v0.4.1. *Note 2026-11-24: no record of the 1.41× wall-clock figure (here and below) or of the SSIM figure was committed.*

### Added
- **`flux2-klein-base-4b` support.** Apply TeaCache to mflux's `Flux2Klein` with `ModelConfig.flux2_klein_base_4b()`. Coefficients calibrated in-repo on M1 Max (10 prompts × 25 steps, origin-constrained polyfit, R² = 0.106). At the per-variant default `rel_l1_thresh=0.17` the gate skips 3/25 steps. Measured 1.41× wall-clock vs vanilla on M1 Max — ~12% from step-skipping alone (`25/(25-3) - 1`), the rest from `mx.compile`-path avoidance, same mechanism that drives the wall-clock benefit on distilled Klein 4B / 9B at 8 steps. SSIM ≥ 0.99 vs vanilla on the red-apple bench prompt (≥ 0.85 PR-gate). Cosine parity ≥ 0.97 at threshold 0.
- **Per-variant default `rel_l1_thresh` mechanism.** `Provenance` gains a `default_thresh: float | None = None` field. When a caller of `apply_teacache(flux)` does not pass `rel_l1_thresh` explicitly, the per-variant default is consulted; if `None` (the default for FLUX.1 and distilled Klein), the package-wide 0.20 fallback applies — preserving existing behavior for those variants. `flux2-klein-base-4b` ships with `default_thresh=0.17`. Resolution priority: explicit kwarg > per-variant default > 0.20 fallback.
- New `--variant klein-base-4b` argument on `scripts/bench_speedup.py` (25 steps, g=1.0).
- New `--variant klein-base-4b` argument on `scripts/calibrate_flux2.py` (replaces the v0.3 `_not_wired("v0.4.0")` placeholder).
- New `scripts/_calibration_flux2_klein_base_4b.json` calibration report.

### Changed
- `apply_teacache()`'s `rel_l1_thresh` parameter accepts a sentinel default (`_UNSET`) so the function can distinguish "user did not pass anything" from "user explicitly passed 0.20" and route through the per-variant default lookup correctly. The public-facing signature documentation is updated. `TeaCacheHandle.rel_l1_thresh` still exposes the resolved `float` value.
- Test parametrization for FLUX.2 image-quality + parity tests extended with `klein-base-4b`; `_gen_kwargs_klein()` is now variant-aware (distilled Klein at 8 steps, base-4b at 25 steps). Resolves the audit finding that base-4b would otherwise have been validated at the distilled 8-step schedule, evaluating the calibrated polynomial outside its fit range.
- `detect.identify_variant()` returns `"flux2-klein-base-4b"` for the new variant id; `VariantId` Literal + `_SUPPORTED` tuple extended accordingly.

### Scope notes
- TeaCache on base-4b is engaged at `guidance=1.0` only. At `guidance > 1.0`, the wrapper records a `cfg-fallback` decision and runs vanilla mflux per the v0.1 design. The upstream BFL model card recommends `guidance_scale=4.0`; that recipe runs at vanilla mflux speed in v0.4.0 and gets caching in v0.4.1 (per-branch caching for FLUX.2).
- Distilled FLUX.2 Klein 4B + 9B remain out of scope for algorithmic step-skipping by design (already documented in v0.3.0). Their `Provenance.default_thresh` stays `None`, so callers see no behavior change.
- The polynomial fit on base-4b has R² = 0.106 — much lower than FLUX.1-family (~0.8+) or Klein 9B (0.47). At the FLUX.1-tuned package default 0.20 the gate over-fires (19/25 skips, SSIM 0.76). The 0.17 per-variant default was tuned empirically against a threshold sweep — reproducer at `scripts/sweep_threshold_klein_base_4b.py`; the cliff above 0.17 is sharp (at 0.175, 14 skips fire and SSIM collapses to 0.78). Better fit methods are open research for a future release. *Note 2026-11-24: no record of this sweep (the 19/25 skips and the SSIM figures of 0.76 and 0.78) was committed.*

## [0.3.0] — 2026-05-16

This release ships `flux2-klein-9b` support and corrects misleading performance framing from v0.2.0. The polynomial gate works as advertised on FLUX.1-dev at long schedules; on FLUX.2 Klein at distilled 4-8 step defaults it does not engage, and the README + benchmarks now say so explicitly.

### Added
- **`flux2-klein-9b` support.** Apply TeaCache to mflux's `Flux2Klein` with
  `ModelConfig.flux2_klein_9b()`. Coefficients calibrated in-repo on M1 Max
  (10 prompts × 8 steps, origin-constrained polyfit). Output quality
  preserved (SSIM ≥ 0.85 PR-gate). The polynomial gate produces 0 skips at
  the package default threshold on Klein 9B's 8-step schedule; wall-clock
  improvement (~1.5-2.0× measured) comes from `mx.compile`-path avoidance
  rather than caching. See README "Benchmarks → How the speedup happens"
  for the full mechanism breakdown.
- **`scripts/bench_speedup.py`** — committed reproducer for all benchmark
  numbers in the README. Pins seed, prompt, image dimensions, step count;
  warmup + 3 timed reps; reports median wall-clock and per-rep skip
  telemetry. README's Benchmarks rows now all carry a one-line `uv run`
  command users can rerun on their hardware.
- **`--fit-mode {free, origin}`** flag on `scripts/calibrate_flux2.py`.
  `origin` constrains the polynomial through (0, 0) so the predicted
  output rel-L1 is 0 when the input rel-L1 is 0. Added during the v0.3.0
  diagnosis when the unconstrained Klein 9B fit produced `poly(0) ≈ 5.36`
  (physically nonsensical). The Klein 9B registry entry uses `origin`.
  Calibration JSON also now carries the raw `(x, y)` arrays so future
  refits can run offline.
- README `## License obligations` section flagging the FLUX.2 Klein
  non-commercial terms and BFL safety-filter requirements for 9B.

### Changed
- **README benchmarks rewritten** with measured numbers from
  `scripts/bench_speedup.py` on M1 Max 32GB. The table now reports skip
  counts alongside wall-clock so users can see which rows are TeaCache
  step-skipping (FLUX.1-dev: 6/25 skipped, 1.44×) and which are
  `mx.compile`-path avoidance only (Klein 4B + 9B at 8 steps: 0/8 skipped,
  1.26-1.93×).
- **README "How the speedup happens" subsection added** explaining the two
  mechanisms (step-skipping vs compile-path avoidance) and which fires on
  which variant + schedule.
- `scripts/calibrate_flux2_klein.py` renamed to `scripts/calibrate_flux2.py`
  with a `--variant` flag (klein-4b, klein-9b wired; klein-base-4b and
  klein-base-9b declared but raise `NotImplementedError`, wired in v0.4.0
  and v0.5.0).
- `scripts/_calibration_flux2_klein.json` renamed to
  `_calibration_flux2_klein_4b.json` (4B coefficients themselves unchanged).
- `TeaCacheHandle.variant_id` now reuses `detect.VariantId`; the
  `IncompatibleModelError` `supported` list in `api.py` has a single source
  of truth (`detect._SUPPORTED`).
- FLUX.2 `_predict` defensive guard broadened from
  `variant_id == "flux2-klein-4b"` to `variant_id.startswith("flux2-")`.

### Removed
- **`Img2ImgNotSupportedError`** (deprecated in v0.2.0 with explicit
  removal-in-v0.3.0 intent). Migration: catch the underlying
  `IncompatibleModelError` or `InvalidStepWindowError` instead.

### Correction of v0.2.0 framing
- The v0.2.0 README presented the "~1.2× Klein 4B speedup" as a TeaCache
  step-skipping outcome. Today's bench (`bench_speedup.py`) shows that
  Klein 4B at the 8-step default produces 0 cache-skipped steps across 3
  reps; the 1.26× wall-clock improvement comes entirely from
  `mx.compile`-path avoidance. v0.2.0 was correct on quality (output is
  preserved) and on the wall-clock measurement, but wrong on the
  mechanism. v0.3.0 corrects the README + CHANGELOG framing. Distilled
  schedules are now declared out of scope for algorithmic step-skipping
  (see `Limitations`). v0.4.0 targets `flux2-klein-base-4b` (non-distilled,
  Apache-2.0) — the first FLUX.2 variant where the polynomial gate is
  expected to engage on its own.

## [0.2.0] — 2026-05-16

### Added
- **img2img support** for FLUX.1 dev/schnell and FLUX.2 Klein 4B. Pass
  `image_path` + `image_strength > 0` to `flux.generate_image()` with TeaCache
  active. Caching engages on the effective denoising window
  (`num_inference_steps - init_time_step` predict calls per mflux's `Config`
  semantics). Same polynomial coefficients as txt2img — verified by SSIM gates
  on a fixed init-image suite.
- **`TeaCacheNoBenefitWarning`** category emitted once per handle when the
  current configuration cannot produce any cache-skipped steps — i.e., when
  `active_num_steps - skip_first_n_steps - skip_last_n_steps <= 1`. Examples:
  very short schedules (`num_inference_steps=3` with default skip windows),
  or aggressive `skip_first` / `skip_last` on any schedule. Suppress via the
  standard `warnings` module.
- `docs/calibration.md` documents the coefficient calibration procedure
  (cross-reference for `scripts/calibrate_flux2_klein.py`).

### Changed
- `InvalidStepWindowError` message now references "active denoising steps"
  and reports both nominal and active step counts under img2img.
- FLUX.1 forward path: cache reset is now lifecycle-owned (was: triggered by
  `t == 0`); step indexing inside the gate uses a 0-based counter (was:
  absolute scheduler timestep). No behavior change for txt2img; fixes
  silent state leakage under img2img.
- FLUX.2 predict closure: removed the redundant cache reset (lifecycle owns
  it now); the context-consumption guard and `MissingGenerationContextError`
  paths are unchanged.
- README per-chip Performance section corrected: M1 Pro / M2 Pro are eager
  in mflux 0.17.5 (the `is_m1_or_m2()` predicate only excludes Max + Ultra
  variants). M5 TensorOps wording softened to "may lose some or all" pending
  hardware-side benchmark confirmation.
- `docs/manual-verification.md` rewritten to use a working recipe
  (`after_loop` callback for latent capture; FLUX.2 cosine oracle).

### Deprecated
- `Img2ImgNotSupportedError` is deprecated; constructing it issues
  `DeprecationWarning`. It is no longer raised internally. Removal planned
  for v0.3.0.

### Fixed
- Stats finalization under img2img now passes the active denoising step count
  (not nominal) to `finalize_last_generation`, preserving the
  `len(decisions) == num_inference_steps` invariant.

## [0.1.1] — 2026-05-15

### Changed
- Repo-wide `ruff format` pass (no behavior change).
- Replaced a `# type: ignore[arg-type]` in `integrations/mflux/flux2.py` with explicit `assert ... is not None` for the CFG-fallback `negative_prompt_embeds` / `negative_text_ids` narrowing. Same runtime behavior; cleaner type story.

### Fixed
- CI: `test-pure-core` no longer runs on Linux (MLX has no Linux wheel — `libmlx.so` is macOS-only). Moved to `macos-14`.
- CI: `test-parity` is now gated behind `workflow_dispatch` because it needs gated HuggingFace weights (FLUX.1-dev terms-acceptance) that a fresh GitHub-hosted runner can't provide.
- CI: image-quality test modules use `pytest.importorskip("skimage.metrics")` so the pure-core job can collect them cleanly when scikit-image isn't in the active dependency group.
- CI: coverage floor adjusted from an aspirational 100% to a structural 70%. The mflux integration paths are only reachable with real model weights and live behind `pytest.mark.parity`. Bumping later is fine once we wire HF auth.

## [0.1.0] — 2026-05-15

### Added
- Initial public release.
- `apply_teacache(flux, *, rel_l1_thresh=0.20, ...)` for FLUX.1 dev/schnell and FLUX.2 Klein 4b.
- Context-manager-compatible `TeaCacheHandle` with live `.stats`, `.provenance`, `.restore()`.
- Built-in polynomial coefficients vendored from ali-vilab/TeaCache (FLUX.1) and derived in-repo (FLUX.2 Klein 4b).
- Custom-coefficient override path.
- Auto-disable on FLUX.2 CFG (`guidance > 1.0`); bit-exact vanilla fallback.
- img2img rejection with `Img2ImgNotSupportedError`.
- Threshold-zero fast path: at `rel_l1_thresh <= 0` the wrapper skips building cache tensors entirely (cheap no-op).
- Five-tier test pyramid: shape/dtype unit tests, paired same-process latent parity (bit-exact for FLUX.1, cosine ≥ 0.97 for FLUX.2), image-level SSIM gates on VAE-decoded outputs.
- Trusted-Publishing release pipeline.

### Calibration notes (2026-05-15)
- Default `rel_l1_thresh` chosen by visual comparison + SSIM measurement: at 0.25 some text/synthetic prompts changed rendering style; at 0.20 outputs are indistinguishable from vanilla while still skipping ~25% of steps.
- FLUX.1-dev / 25 steps / M1 Max: measured 1.48× speedup at default threshold, SSIM ≥ 0.80 on a 5-prompt suite.
- FLUX.1 polynomial coefficients corrected from a transcription error in an earlier revision (`c0..c3` were ~10× too large); now match ali-vilab upstream exactly.

### Known limitations
- v0.1 supports txt2img only.
- FLUX.2 Klein variants other than `flux2-klein-4b` are not in v0.1.
- Distilled-step schedules (FLUX.1 schnell 4-step, Klein 4-step) see no measurable speedup.
- M3+ users lose mflux's `mx.compile` of `_predict`; net behavior unmeasured in v0.1 (M1 Max benchmarks only).
- FLUX.2 parity is numerical, not bit-exact: vanilla-compiled vs wrapper-eager Metal kernel dispatch differs by ~1 ULP per element. Cosine similarity ≥ 0.99 measured; image-level SSIM is the user-facing guarantee. CFG-fallback path remains bit-exact.
