# flux2-klein-base-9b

FLUX.2 Klein base 9B — non-distilled, 50-step canonical CFG recipe. The headline FLUX.2 result, shipped in v0.5.0.

## Construct via mflux

```python
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.common.config.model_config import ModelConfig

flux = Flux2Klein(quantize=4, model_config=ModelConfig.flux2_klein_base_9b())
```

## Recipe + defaults

- Default recipe: 50 steps, `guidance=4.0` (canonical CFG, matches upstream)
- Alternative recipe `low_step`: 25 steps, `guidance=1.0`
- Default `rel_l1_thresh`: **0.17** (reuses `flux2_klein_base_4b`'s)
- skip-window defaults: `skip_first_n_steps=1`, `skip_last_n_steps=1`
- Memory cap for the bench and calibration scripts: 24 GB soft cap, set in the scripts (`scripts/_memory_cap_hints.py`), not in the variant config. It leaves headroom on a 32 GB Mac.

At the canonical 50-step CFG recipe on M1 Max 32 GB (subprocess-per-rep, 3 reps interleaved rep-outer, bf16, q4, mflux 0.18.0, v0.12.0 bench, 2026-09-28):

| Condition | Median wall-clock | Peak memory |
|---|---|---|
| vanilla | 517.3 s | ~22 GiB |
| wrapper, no gate (compile-avoidance only) | 508.3 s | ~9.8 GiB |
| wrapper, gated (full TeaCache) | 377.5 s | ~9.8 GiB |

The record (`_artifacts/v0.12.0_bench_klein_base_9b.json`) names commit ec4d110 with a clean tree and has no MLX version field; MLX 0.31.2 per the lock file at ec4d110. The date comes from the record's chunk timestamps, and `scripts/` and `src/` are identical at ec4d110 and at 1290c01, the commit that added the record, on the pull-request branch (public in [PR #42](https://github.com/IonDen/mlx-teacache/pull/42), squashed into main as 0a3482c; that merge also added to `gate.py` the rule that a change above the calibrated range always computes). The record stores the Darwin kernel version, 27.0.0, which maps to macOS 27.0. mflux 0.24.0 changed the default image decode for FLUX.2 Klein to use far less memory, and the bench timer includes the decode, so the timings and the memory peaks in the table hold for mflux 0.18.0. The v0.10.0 record has no commit or dirty field, no date and no MLX version; its install-time version string names commit 90fca33. The v0.6.0 record (mflux 0.17.5) has no commit, dirty flag, date or MLX version, and its version string names no commit.

- **Combined speedup: 1.37×**. The 13 skipped steps of 50 alone allow 1.35× (50/37); the rest is the 1.02× compile avoidance. Each factor below is rounded on its own from the unrounded medians, so the rounded factors need not multiply to the rounded total. (v0.10.0 measured 1.37× and v0.6.0 1.36× at the same recipe; both are above that limit too)
- **Gating contribution (v0.4.1 effect): 1.35×**
- **`mx.compile`-path avoidance (v0.4 effect): 1.02×** — small on this recipe/chip
- Skip count stable across reps: 13 of 48 active steps skipped at `rel_l1_thresh=0.17`, never two in a row (max consecutive-skip streak 1), the same steps as before 0.12.0's calibrated-range clamp, which changes nothing at this recipe (the bench ran before the rule that always computes a change above the range was added; that rule was not traced on 9B)
- SSIM 0.993 vs vanilla at this recipe (`_artifacts/v0.12.0_klein_base_ssim.json`)

> **Correction to v0.5.0.** v0.5.0 reported 2.68× combined on this variant. It came from one run of each condition, plain mflux and the wrapper, each in its own process, at 768×1024 (`_artifacts/validation_klein_base_9b.json`, dated 2026-05-19 in the record; one run per condition, and the record names no mflux or MLX version, no commit and no dirty flag). Plain mflux took 2743.9 s and the wrapper 1025.3 s. Plain mflux peaked at 25.21 GiB, above the 24 GiB cap the run set and above the 24.96 GiB working set the scripts assume for a 32 GB M1 Max (a default in the scripts, not a value recorded on a device). The wrapper peaked at 13.17 GiB. That fits a slowdown from memory pressure in the plain run. The run did not test whether memory pressure caused it, and nobody repeated it. The 1.36× at v0.6.0 (`_artifacts/v0.6.0_bench_klein_base_9b.json`, mflux 0.17.5) and the 1.37× at v0.10.0 (`_artifacts/v0.10.0_bench_klein_base_9b.json`, mflux 0.18.0) and v0.12.0 are a different recipe: 512×512, a different prompt, three reps. The v0.6.0 and v0.10.0 figures are above the 1.35× limit. About 1.02× of each of the 1.36× and 1.37× comes from compile avoidance and the rest from skipped steps. Neither older record has a date or MLX version; their commit gaps are described above. No other tracked 768×1024 timing of this model exists. The 2.68× stays withdrawn, and 1.37× stands at its own recipe.
>
> (Corrected 2026-11-13: an earlier version of this note said the two runs shared one Python process, so the wrapper inherited a warm allocator. The record shows each ran in its own process. That explanation was wrong.)

Run the recipe with `uv run python scripts/bench_speedup.py --variant klein-base-9b --three-way --reps 3 --report out.json`; the script now times a different span, so see [Reproduce a row](../benchmarks.md#reproduce-a-row) first. Full report at `_artifacts/v0.12.0_bench_klein_base_9b.json` (v0.10.0's and v0.6.0's sit alongside it); regenerate side-by-side images with `scripts/bench_comparison.py`.

## Coefficient provenance — intentional reuse

Coefficients are **reused from `flux2_klein_base_4b`'s config** (object-identity-equal — `BASE_9B is BASE_4B`). The reuse is justified by:
- Same architecture family (FLUX.2 Klein, non-distilled).
- Same calibration recipe (25-step, guidance=1.0, origin-constrained polyfit).
- Validated empirically before each release: `tests/variants/flux2_klein_base_9b/test_shared_coefficients.py` enforces the identity invariant.

If a future release recalibrates 9B-specific coefficients, that test will need to flip from `assert BASE_9B is BASE_4B` to a value-equal check (or move 9B to its own literal tuple).

## License

[`FLUX Non-Commercial`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) — accept on the Hugging Face model page before downloading. **For commercial use, see Black Forest Labs licensing.**

## Quirks

- **Memory cap hint = 24 GB.** The advisory soft cap the bench and calibration scripts look up for this variant in `scripts/_memory_cap_hints.py` (it is not a config field). The heavy workers pass it to `scripts/_mlx_caps.py::install_caps` before model load. `install_caps` sets three limits: a device-clamped wired cap (the request, capped at 0.85× the machine's recommended working set, so it can never exceed the system wired limit and still works on a 16/24 GB Mac), the 24 GB advisory soft limit, and a bounded MLX cache pool. On a 32 GB M1 Max the clamp puts the wired cap near 21 GB regardless of the request. Lower the hint if you have less than 32 GB or are competing with other memory-heavy processes; see [Memory guardrails](#memory-guardrails) below.
- Default threshold 0.17 (reuses base-4b's), not the package fallback 0.20.
- The 1.37× headline number (1.35× from skipped steps × 1.02× from compile avoidance) is reproducible via `scripts/bench_speedup.py --variant klein-base-9b --three-way --reps 3` as the script was at the tag `v0.18.2`; it has since [changed what it times](../benchmarks.md#reproduce-a-row).

## Memory guardrails

On 32 GB Apple Silicon running the canonical 50-step + g=4.0 recipe, peak memory has crossed the system limit twice (2026-05-17 jetsam, 2026-05-19 kernel watchdog panic). The current mitigations:

1. Every heavy worker calls `scripts/_mlx_caps.py::install_caps` before model load — a device-clamped wired cap, an advisory soft cap (24 GB for this variant, from the scripts' cap table), and a bounded MLX cache pool (dropped buffers pool there instead of returning to the OS, and MLX's default pool sits near physical RAM).
2. The same worker arms `scripts/_mlx_watchdog.py::arm_mlx_watchdog`, a daemon thread that aborts the run — writing an artifact that says why — the moment `active + cache` memory exceeds physical memory minus a headroom (4 GiB by default).
3. `tests/conftest.py` installs the same device-derived caps and bounds the cache pool for the test session.

The wired cap is the only hard ceiling, but it bounds only non-pageable (wired) allocations — it does not stop a run from over-allocating pageable memory, which pages instead of failing, and a sustained paging storm is what panicked the machine in 2026-05. So the watchdog, not the wired cap, is what makes a heavy run on this recipe safe. See [ml-explore/mlx-lm#883](https://github.com/ml-explore/mlx-lm/issues/883) for upstream context on the wired-limit mechanism.
