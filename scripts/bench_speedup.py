"""Wall-clock benchmark: vanilla mflux vs. mlx-teacache wrapper.

Produces the speedup numbers cited in README.md's "Benchmarks" table. Pins
seed, prompt, image dimensions, step count, and dtype so the result is
reproducible across runs (within the bounds of Metal / thermal noise on the
measuring host).

For each --variant:
  1. Load the model inside a fresh subprocess.
  2. Time one generation per (condition, rep). Every combination spawns an
     isolated Python interpreter, so each one starts from a clean MLX
     allocator state and goes through the same load and warm-up.
  3. Report the median per condition, the ratios, the per-rep skip counts and
     the speedup those skips would give if every step cost the same, so that a
     gain with another cause shows.

Architecture
------------

Each (variant, condition, rep) runs in a SEPARATE subprocess so timing is
not contaminated by warm MLX kernel state or Metal wired-memory from a prior
run. The same file is both orchestrator and worker — selected by --worker flag.
Workers print one JSON line (prefixed by WORKER_RESULT_SENTINEL) on stdout;
the orchestrator collects + aggregates into the final report.

Run as:
  uv run python scripts/bench_speedup.py --variant klein-9b
  uv run python scripts/bench_speedup.py --variant klein-4b
  uv run python scripts/bench_speedup.py --variant klein-base-4b   # 50-step, g=4.0
  uv run python scripts/bench_speedup.py --variant klein-base-9b   # 50-step, g=4.0
  uv run python scripts/bench_speedup.py --variant klein-base-9b --portrait  # 768x1024
  uv run python scripts/bench_speedup.py --variant qwen-2512       # 50-step, g=4.0, 768x768
  uv run python scripts/bench_speedup.py --variant flux1-dev

Three-way mode (--three-way) additionally runs a wrapped-no-gate condition
(rel_l1_thresh=0.0) to separate what the wrapper changes from what the gate skips:
  A = vanilla                (no wrapper)
  B = wrapped, no gate       (rel_l1_thresh=0.0, every step computed)
  C = wrapped, gated         (the variant's default threshold)
  A/B = the wrapper alone. mflux compiles the predict step of FLUX.2 Klein and
        Z-Image on every chip but the base and Pro M1 and M2; there A/B includes
        leaving that compilation out. FLUX.1 and Qwen-Image have no compiled step.
  B/C = the gate.

What is timed
-------------

The clock covers `generate_image` with the prompt already encoded, so denoising
and decoding, the same for every condition and variant. Before it starts, the
worker evaluates the text encoders, encodes the prompt, evaluates the
transformer and the VAE, and generates one 4-step image that is discarded, so
that first-call setup is not timed. One part of it comes back: plain mflux
compiles the predict step of Klein and Z-Image anew in every `generate_image`,
so one trace of it is in the timed span, as in normal use. The load, encode and
warm-up seconds are fields of their own. For klein-9b, klein-base-9b, qwen and
qwen-2512 the text encoders are released once the prompt is encoded, so that
the recipe fits a 32 GB Mac; the other variants keep them, as a normal run does.

The conditions take turns going first: ABC, BCA, CAB over the reps, AB, BA
without --three-way. The order depends on the rep number only. `order_balanced`
says whether the reps are a multiple of the conditions, so that each went first
equally often. Even then a machine that slows down steadily moves the ratios of
the medians: the rotation evens out the mean place of a condition in the run, not
the median place. So the report has `ratios_of_means` and `ratios_per_rep` beside
the medians, which stay the headline, and sets `order_sensitive` when a ratio of
the medians and that of the means differ by more than 2 %.

A run that skips S of N steps is N / (N - S) times faster if every step costs the
same. The report calls that the skip limit, sets `above_skip_limit` when the gated
median beats the no-gate or the vanilla median by more, and names the ratio in
`ratios_above_skip_limit`. That is a reason to look at the run, not a proof that
it is wrong, since steps need not cost the same; and a ratio below the limit is no
proof that it is right. For Klein and Z-Image the vanilla ratio alone can be above
it in a sound run, because the wrapper also leaves the compilation out.

`skipped_counts` and `computed_counts` are the gate's decisions, as in
`TeaCacheStats`. The steps forced at both ends of the schedule are computed too,
but are in neither, so the full computations are the steps minus the skipped ones.

A separate process does not give a worker a machine in a fresh state: the file
cache, the memory pressure and the heat of earlier workers stay. Right before and
right after the timed generation, outside the clock, the worker reads the system's
swapout and pageout counters (`vm_stat`). Chunk and report carry the differences,
in pages of the whole system, null where a counter could not be read.

Output: prints summary to stdout, optionally writes JSON via --report.

The script also saves one image per condition under
tests/_artifacts/bench_images/<variant>/ for visual quality comparison. The
bench_images/ directory is git-ignored. A --portrait run keeps its images and
its chunks in <variant>-portrait/. Each chunk names the image it wrote, and
`bench_images` in the report comes from the chunks.

Chunking / resume
-----------------
Every (variant, condition, rep) worker result is persisted the moment the
worker returns, to ``--results-dir/<variant>/<condition>_rep<N>.json``
(default ``tests/_artifacts/bench_chunks/``, git-ignored). A re-invocation
skips chunks whose file exists and the report is written only once every
chunk is present, so one three-way bench can be split into several short,
finite jobs — with --three-way, ``--max-chunks 3`` runs one rep of each
condition per invocation — and an interruption loses at most the in-flight
worker. The first run of an invocation comes after a pause, on a machine that may
have cooled, so an invocation ends only after a whole rep: ``--max-chunks`` must
be a multiple of the conditions, and a resume first finishes a rep that was
interrupted, which does not count towards it. The report lists those first runs in
`first_in_invocation`, and sets `uneven_invocation_starts` when one condition was
first more than one time oftener than another.

Chunks whose variant, condition or rep is not what their file name says are
refused on every read. Chunks that differ from this run in recipe, conditions
(with or without --three-way) or harness schema, or from each other in checkpoint,
are refused before anything runs and again before the report is built. A worker
that reads other weights than the chunks were measured on, or weights without a
Hub repo and commit, or that finds no text encoder to release where the recipe
wants it released, stops before it generates. Also
refused, before each new chunk: chunks measured with another mflux or MLX, with
other code (src/ or this bench's own scripts; other commits do not matter), on
another OS version, chip or physical memory size, under other memory limits
(--cap-gb), or gated at another threshold than the variant's current default. A
finished run can still be reported after an upgrade: `measured_with` in the report comes from the
chunks, the hardware block from the machine that writes the report. Move the
variant's chunk subdir to the Trash for a fresh measurement. The commit and
dirty state when the measurement started are stored beside the chunks in
``run_start.json``; a resumed run keeps that first reading, and the report
writes it next to the report-time one.

Memory safety
-------------

Each worker installs three caps BEFORE the model loads (``_mlx_caps.install_caps``):
a device-clamped wired cap (the only hard ceiling; non-pageable Metal memory),
the advisory soft cap, and a bound on MLX's retained cache pool (2 GiB, 1 GiB
for qwen and qwen-2512), then arms the active+cache watchdog (``_mlx_watchdog``), which
aborts the worker with exit 4 and a ``::BENCH_RESULT::{"aborted": ...}`` line
the moment resident memory exceeds ``memory_size - 4 GiB``. The orchestrator
persists that payload as ``<condition>_rep<N>.aborted.json`` (never as a chunk)
and exits 4. The limits really installed are in every chunk. The soft cap is
taken from the variant's hint in _memory_cap_hints.py (a cap request, not a peak
prediction), 22 GB by default, or --cap-gb. Running vanilla then wrapper in the
same process panicked the kernel on 2026-05-19 and 2026-05-20 on a 32 GB M1 Max;
subprocess isolation prevents wired-memory accumulation, and the watchdog is
what stops a pageable-memory paging storm.

A chunk holds two memory peaks: `generation_peak_memory_gb`, of the warm-up and
the timed generation, and `peak_memory_gb`, the larger of that and the peak of
loading and encoding.

Exit codes: 0 report written · 3 PARTIAL (chunks pending, re-invoke) · 4 ABORTED
by the memory watchdog (artifact written, nothing persisted as a result). The worker
itself also dies with 4 on an abort; 3 is never a watchdog code.

Compatibility note
------------------

Report schema 5 changed what the seconds cover, so they are not comparable with
those of older reports, whose timed span held the loading of the weights and the
encoding of the prompt. `vanilla_over_nogate_ratio` was `compile_avoidance_ratio`.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from _bench_recipe import (
    SCHEMA_VERSION,
    BenchRecipe,
    code_digest,
    first_in_invocation,
    invocation_chunks,
    last_generation_counts,
    order_sensitive,
    paging_between,
    paging_counters,
    recipe_stamp,
    rotated,
    sequence_run,
    skip_limit,
    speedup_ratios,
    uneven_starts,
    whole_rep_chunks,
)
from _bench_telemetry import _GIT_TIMEOUT_SECONDS, mlx_version, repo_relative, teacache_version
from _bench_telemetry import streak_telemetry as _streak_telemetry
from _comparison_models import (
    DENOISER_ATTRS,
    ENCODER_ATTRS,
    assert_prompt_cache_hit,
    evaluate_modules,
    generate_kwargs_for,
    precompute_prompt,
    release_text_encoders,
)
from _mlx_watchdog import WATCHDOG_EXIT_CODE, arm_mlx_watchdog
from _original_weights import WeightsRead, original_repo, watch_weights
from validate_klein_base_9b import HEIGHT as PORTRAIT_HEIGHT
from validate_klein_base_9b import PROMPT as PORTRAIT_PROMPT
from validate_klein_base_9b import SEED as PORTRAIT_SEED
from validate_klein_base_9b import WIDTH as PORTRAIT_WIDTH

PARTIAL_EXIT_CODE = 3

PROMPT = "a red apple on a wooden table"
SEED = 42
HEIGHT = 512
WIDTH = 512

# Each worker first generates one image of this many steps and discards it, so that the first-call setup (kernels,
# buffers) is done before the clock starts. With three steps, the fewest TeaCache accepts, the gate computes them all by
# rule; the fourth is the first whose distance it measures. What no warm-up can take out: plain mflux calls mx.compile
# on a new predict function in every generate_image of FLUX.2 Klein and Z-Image (not on the base and Pro M1 and M2).
WARMUP_STEPS = 4
TIMED_SPAN = (
    "generate_image with the prompt already encoded: denoising and decoding to the finished image. Loading the "
    "weights, encoding the prompt and the warm-up generation are outside it. Where plain mflux compiles its predict "
    "step (FLUX.2 Klein and Z-Image), it does so in every generation, so that one trace is inside, as in normal use."
)

WORKER_RESULT_SENTINEL = "::BENCH_RESULT::"

# Variants supported by this script. Maps the CLI --variant slug to the
# registry variant_id used in _REGISTRY.
_VARIANT_SLUG_TO_ID: dict[str, str] = {
    "klein-4b": "flux2-klein-4b",
    "klein-9b": "flux2-klein-9b",
    "klein-base-4b": "flux2-klein-base-4b",
    "klein-base-9b": "flux2-klein-base-9b",
    "flux1-dev": "flux1-dev",
    "flux1-schnell": "flux1-schnell",
    "krea-dev": "flux1-krea-dev",
    "z-image": "z-image-base",
    "qwen": "qwen-image",
    "qwen-2512": "qwen-image-2512",
}

# The loader names of _comparison_models, where they differ from the CLI slug.
_VARIANT_LOADER: dict[str, str] = {
    "krea-dev": "flux1-krea-dev",
    "qwen": "qwen-image-original",
    "qwen-2512": "qwen-image-2512",
}

# Default bench recipe per variant (num_inference_steps, guidance).
_VARIANT_RECIPE: dict[str, dict[str, Any]] = {
    "klein-4b": {"num_inference_steps": 8, "guidance": 1.0},
    "klein-9b": {"num_inference_steps": 8, "guidance": 1.0},
    "klein-base-4b": {"num_inference_steps": 50, "guidance": 4.0},
    "klein-base-9b": {"num_inference_steps": 50, "guidance": 4.0},
    "flux1-dev": {"num_inference_steps": 25, "guidance": 3.5},
    "flux1-schnell": {"num_inference_steps": 4, "guidance": 1.0},
    "krea-dev": {"num_inference_steps": 28, "guidance": 4.5},
    "z-image": {"num_inference_steps": 50, "guidance": 4.0},
    "qwen": {"num_inference_steps": 50, "guidance": 4.0},
    "qwen-2512": {"num_inference_steps": 50, "guidance": 4.0},
}

# Quantization bits per variant. FLUX variants bench at q4; Z-Image at q8 (its
# pinned recipe — findings 2026-05-31). Reported in the bench JSON hardware block.
_VARIANT_QUANTIZE: dict[str, int] = {
    "klein-4b": 4,
    "klein-9b": 4,
    "klein-base-4b": 4,
    "klein-base-9b": 4,
    "flux1-dev": 4,
    "flux1-schnell": 4,
    "krea-dev": 4,
    "z-image": 8,
    "qwen": 4,
    "qwen-2512": 4,
}

# Per-variant render size. Everything benches at the shared 512x512 recipe
# except the two Qwen-Image checkpoints, whose default thresholds were calibrated and
# swept at 768x768 (scripts/calibrate_qwen.py, scripts/sweep_threshold_qwen.py) — the
# same size the parity gate uses. Benching them at 512x512 would report a skip
# pattern for an operating point the threshold was never tuned against.
_VARIANT_RESOLUTION: dict[str, tuple[int, int]] = {
    "qwen": (768, 768),
    "qwen-2512": (768, 768),
}


def _resolution_for(variant: str) -> tuple[int, int]:
    """Return (height, width) for a CLI variant slug."""
    return _VARIANT_RESOLUTION.get(variant, (HEIGHT, WIDTH))


# Default soft memory cap (GB) for a variant with no hint in _memory_cap_hints.py.
# Workers derive the hard wired cap as (soft_cap - 2) GB. This is a cap request
# (the wired cap is clamped to the device anyway), not a prediction of the peak.
_DEFAULT_CAP_GB = 22

# MLX cache-pool bound per variant. Qwen-Image is the tightest recipe on a 32 GiB machine (~26.2 GiB of active
# memory at 768x768 q4 before the load was staged), so its pool gets 1 GiB: the 28 GiB watchdog ceiling is a live
# gate on it, not a distant backstop (see --headroom-gib). Everything else has room for 2 GiB.
_VARIANT_CACHE_GB: dict[str, float] = {"qwen": 1.0, "qwen-2512": 1.0}
_DEFAULT_CACHE_GB = 2.0

# The text encoders are released once the prompt is encoded, before the transformer is loaded, on the recipes that need
# the room on a 32 GB Mac. Qwen-Image with its encoder resident sat within a few GB of physical memory, where the host
# falls into compressed-memory thrash (a step went from ~20 s to ~230 s on 2026-09-06). The other variants keep them,
# so their peak stays that of a normal run. The same for every condition; the report records it.
_VARIANTS_WITHOUT_ENCODERS = frozenset({"klein-9b", "klein-base-9b", "qwen", "qwen-2512"})

# Plain mflux compiles the predict step of these pipelines (not on the base and Pro M1 and M2); the wrapper does not.
_COMPILED_VARIANTS = frozenset({"klein-4b", "klein-9b", "klein-base-4b", "klein-base-9b", "z-image"})

# The one variant sized for the portrait recipe of scripts/validate_klein_base_9b.py.
_PORTRAIT_VARIANTS = frozenset({"klein-base-9b"})


def _recipe_for(
    variant: str,
    *,
    portrait: bool = False,
    num_inference_steps: int | None = None,
    guidance: float | None = None,
) -> BenchRecipe:
    """The variant's recipe with the CLI overrides in it. The orchestrator and the worker both build it here."""
    defaults = _VARIANT_RECIPE[variant]
    height, width = (PORTRAIT_HEIGHT, PORTRAIT_WIDTH) if portrait else _resolution_for(variant)
    return BenchRecipe(
        run_name=f"{variant}-portrait" if portrait else variant,
        loader=_VARIANT_LOADER.get(variant, variant),
        prompt=PORTRAIT_PROMPT if portrait else PROMPT,
        seed=PORTRAIT_SEED if portrait else SEED,
        height=height,
        width=width,
        steps=num_inference_steps if num_inference_steps is not None else defaults["num_inference_steps"],
        guidance=guidance if guidance is not None else defaults["guidance"],
        quantize=_VARIANT_QUANTIZE[variant],
        free_encoders=variant in _VARIANTS_WITHOUT_ENCODERS,
    )


# ---------------------------------------------------------------------------
# WORKER side — runs in a subprocess for one (variant, condition, rep).
# ---------------------------------------------------------------------------


def _load_flux(variant: str) -> Any:
    """Load and freeze the mflux model for the given CLI variant slug."""
    if variant in ("klein-4b", "klein-9b", "klein-base-4b", "klein-base-9b"):
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

        cfg_map = {
            "klein-4b": ModelConfig.flux2_klein_4b,
            "klein-9b": ModelConfig.flux2_klein_9b,
            "klein-base-4b": ModelConfig.flux2_klein_base_4b,
            "klein-base-9b": ModelConfig.flux2_klein_base_9b,
        }
        config = cfg_map[variant]()
        flux = Flux2Klein(quantize=4, model_config=config, model_path=original_repo(config))
    elif variant in ("flux1-dev", "flux1-schnell"):
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux.variants.txt2img.flux import Flux1

        config = ModelConfig.dev() if variant == "flux1-dev" else ModelConfig.schnell()
        flux = Flux1(quantize=4, model_config=config, model_path=original_repo(config))
    elif variant == "krea-dev":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux.variants.txt2img.flux import Flux1

        config = ModelConfig.krea_dev()
        flux = Flux1(quantize=4, model_config=config, model_path=original_repo(config))
    elif variant == "z-image":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.z_image.variants.z_image import ZImage

        config = ModelConfig.z_image()
        flux = ZImage(
            quantize=_VARIANT_QUANTIZE[variant], model_config=config, model_path=original_repo(config)
        )
    elif variant == "qwen":
        from _qwen_config import qwen_original_config
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

        flux = QwenImage(
            quantize=_VARIANT_QUANTIZE[variant],
            model_config=qwen_original_config(),
            model_path=original_repo(qwen_original_config()),
        )
    elif variant == "qwen-2512":
        from _qwen_config import QWEN_2512, qwen_config
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

        flux = QwenImage(
            quantize=_VARIANT_QUANTIZE[variant],
            model_config=qwen_config(QWEN_2512),
            model_path=original_repo(qwen_config(QWEN_2512)),
        )
    else:
        raise ValueError(f"unsupported variant: {variant!r}")
    flux.freeze()
    return flux


def _checkpoint_fields(flux: Any, weights: WeightsRead) -> dict[str, str | None]:
    """The checkpoint the loaded model came from: its config's repo id and base model, and the repo
    and commit its weights were read from (None where the folder mflux read does not say)."""
    config = flux.model_config
    return {
        "model_name": config.model_name,
        "base_model": config.base_model,
        **weights.record(),
    }


_CHECKPOINT_KEYS = ("model_name", "base_model", "weights_repo", "model_revision")


def _report_checkpoint(all_results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The one checkpoint every chunk loaded. A chunk persisted before the checkpoint was
    recorded reads as None in each field, so it cannot be mixed with recorded ones either."""
    seen: dict[tuple[Any, ...], list[str]] = {}
    for condition, results in all_results.items():
        for r in results:
            key = tuple(r.get(k) for k in _CHECKPOINT_KEYS)
            seen.setdefault(key, []).append(f"{condition} rep {r.get('rep')}")
    if len(seen) > 1:
        detail = "; ".join(
            f"{dict(zip(_CHECKPOINT_KEYS, key, strict=True))} in {', '.join(chunks)}"
            for key, chunks in seen.items()
        )
        raise SystemExit(f"the chunks loaded different checkpoints, refusing to build one report: {detail}")
    (only,) = seen
    return dict(zip(_CHECKPOINT_KEYS, only, strict=True))


def _refuse_unknown_or_other_weights(
    read: dict[str, str | None], expected: dict[str, str | None] | None
) -> None:
    """Stop a worker that cannot name its weights, or that read others than the persisted chunks were measured on."""
    if read["weights_repo"] is None or read["model_revision"] is None:
        raise SystemExit(
            f"this worker cannot say which weights it loaded ({read}); nothing was measured. The bench needs one Hub "
            "snapshot, with a repo and a commit."
        )
    if expected is not None and read != expected:
        raise SystemExit(
            f"this worker loaded other weights ({read}) than the persisted chunks were measured on ({expected}); "
            "nothing was measured. Move the chunks to the Trash for a fresh measurement."
        )


def _staged_load(flux: Any, recipe: BenchRecipe) -> tuple[float, float, bool]:
    """Evaluate the encoders, encode the prompt, release the encoders where the recipe says so, then evaluate the
    transformer and the VAE. Returns the seconds of evaluation, the seconds of encoding, and whether encoders were
    released."""
    start = time.perf_counter()
    evaluate_modules(flux, ENCODER_ATTRS)
    evaluated = time.perf_counter()
    precompute_prompt(flux, recipe, recipe.prompt)
    encoded = time.perf_counter()
    released = release_text_encoders(flux) if recipe.free_encoders else []
    before_denoiser = time.perf_counter()
    evaluate_modules(flux, DENOISER_ATTRS)
    load_seconds = (evaluated - start) + (time.perf_counter() - before_denoiser)
    return load_seconds, encoded - evaluated, bool(released)


def _generate(flux: Any, recipe: BenchRecipe, *, steps: int) -> tuple[float, Any]:
    """Time one generation of the recipe with ``steps`` steps. Flushes the GPU before stopping the clock."""
    import mlx.core as mx

    start = time.perf_counter()
    image = flux.generate_image(
        prompt=recipe.prompt,
        seed=recipe.seed,
        num_inference_steps=steps,
        height=recipe.height,
        width=recipe.width,
        guidance=recipe.guidance,
        **generate_kwargs_for(recipe),
    )
    mx.synchronize()  # drain submitted GPU work; generate_image already returned a host-side image
    return time.perf_counter() - start, image


def _paging_now() -> dict[str, int | None]:
    """The system's swapout and pageout counters, None in each when ``vm_stat`` cannot be read."""
    try:
        # close_fds=False with a full path: Python then spawns it without forking this process, which holds the model.
        out = subprocess.run(
            ["/usr/bin/vm_stat"], capture_output=True, text=True, check=True, close_fds=False, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    return paging_counters(out)


def _warm_up(flux: Any, recipe: BenchRecipe) -> float:
    """Generate and discard one short image under the condition that is timed next. Returns its seconds."""
    seconds, _ = _generate(flux, recipe, steps=WARMUP_STEPS)
    return seconds


# apply_teacache's arguments per wrapped condition. No threshold means the variant's own default.
_TEACACHE_KWARGS: dict[str, dict[str, float]] = {"wrapper_nogate": {"rel_l1_thresh": 0.0}, "wrapper": {}}
_WORKER_CONDITIONS = ("vanilla", *_TEACACHE_KWARGS)


@contextmanager
def _condition_applied(flux: Any, condition: str) -> Iterator[Any]:
    """The TeaCache handle of a wrapped condition, None for plain mflux."""
    if condition == "vanilla":
        yield None
        return
    from mlx_teacache import apply_teacache

    with apply_teacache(flux, **_TEACACHE_KWARGS[condition]) as handle:
        yield handle


def _timed_stats(handle: Any) -> dict[str, Any]:
    """What TeaCache did in the timed generation, the second one on this handle."""
    return {
        **last_generation_counts(handle.stats, generations=2),
        "rel_l1_thresh_used": handle.rel_l1_thresh,
        **_streak_telemetry(handle.stats),
    }


def _requested_caps(variant: str, cap_gb: int | None) -> dict[str, float]:
    """What a worker asks ``install_caps`` for: --cap-gb, else the variant's hint, else the default."""
    from _memory_cap_hints import memory_cap_hint_gb

    soft_gb = cap_gb if cap_gb is not None else memory_cap_hint_gb(_VARIANT_SLUG_TO_ID[variant])
    if soft_gb is None:
        soft_gb = _DEFAULT_CAP_GB
    return {
        "wired_gb": max(1, soft_gb - 2),
        "soft_gb": soft_gb,
        "cache_gb": _VARIANT_CACHE_GB.get(variant, _DEFAULT_CACHE_GB),
    }


_LIMIT_KEYS = ("wired_limit_bytes", "soft_limit_bytes", "cache_limit_bytes")


def _limits_to_install(requested: dict[str, float]) -> dict[str, int]:
    """The limits ``install_caps`` will set on this machine for these caps, worked out without setting them."""
    import mlx.core as mx
    from _mlx_caps import GIB, clamped_cache_bytes, clamped_wired_bytes

    wired = clamped_wired_bytes(
        requested["wired_gb"], int(mx.device_info()["max_recommended_working_set_size"])
    )
    limits = (
        wired,
        max(int(requested["soft_gb"] * GIB), wired),
        clamped_cache_bytes(requested["cache_gb"], wired),
    )
    return dict(zip(_LIMIT_KEYS, limits, strict=True))


def _worker_main(args: argparse.Namespace) -> None:
    """Subprocess entrypoint. Runs ONE (variant, condition, rep) and prints
    a single JSON line prefixed by WORKER_RESULT_SENTINEL on stdout."""
    import mlx.core as mx

    if args.condition not in _WORKER_CONDITIONS:
        raise ValueError(f"unknown --condition {args.condition!r}")
    recipe = _recipe_for(
        args.variant,
        portrait=args.portrait,
        num_inference_steps=args.num_inference_steps,
        guidance=args.guidance,
    )

    variant = args.variant
    condition = args.condition
    rep = args.rep

    # --- Memory guardrail (MUST come before model load) ---
    from _mlx_caps import install_caps

    wired_b, soft_b, cache_b = install_caps(**_requested_caps(variant, args.cap_gb))
    print(
        f"  [worker] memory caps: wired={wired_b / 1024**3:.2f} GB (hard), "
        f"memory={soft_b / 1024**3:.2f} GB (advisory), cache pool={cache_b / 1024**3:.2f} GB",
        flush=True,
    )

    def _on_abort(payload: dict[str, int]) -> None:
        abort = {"aborted": "active-memory watchdog", "variant": variant, "condition": condition, "rep": rep}
        print(f"{WORKER_RESULT_SENTINEL}{json.dumps({**abort, **payload})}", flush=True)

    arm_mlx_watchdog(on_abort=_on_abort, headroom_gib=args.headroom_gib)
    measured_with = _measured_with()
    _refuse_without_commit(measured_with["git_commit"])
    started_at = datetime.now(UTC).isoformat()

    build_start = time.perf_counter()
    with watch_weights() as weights:
        flux = _load_flux(variant)
    build_seconds = time.perf_counter() - build_start
    checkpoint = _checkpoint_fields(flux, weights)
    _refuse_unknown_or_other_weights(
        checkpoint, json.loads(args.expect_checkpoint) if args.expect_checkpoint else None
    )

    evaluate_seconds, encode_seconds, released = _staged_load(flux, recipe)
    if released != recipe.free_encoders:
        raise SystemExit(
            f"the recipe of {variant} wants the text encoders released before the generation, but none was found to "
            "release; nothing was measured"
        )
    # The generation gets a peak of its own: on Qwen-Image the text encoder may set the one of the whole process. What the
    # last command buffers still hold would be counted in it, so they finish first.
    mx.synchronize()
    setup_peak = int(mx.get_peak_memory())
    mx.reset_peak_memory()
    with _condition_applied(flux, condition) as handle:
        warmup_seconds = _warm_up(flux, recipe)
        paging_before = _paging_now()
        elapsed, image = _generate(flux, recipe, steps=recipe.steps)
        paging = paging_between(paging_before, _paging_now())
        stats_summary = _timed_stats(handle) if handle is not None else {}
    generation_peak = int(mx.get_peak_memory())
    assert_prompt_cache_hit(flux, recipe)

    if args.save_to:
        save_path = Path(args.save_to)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path=str(save_path), export_json_metadata=False, overwrite=True)
    skips = (
        f" (skipped {stats_summary['skipped_count']}/{recipe.steps}, "
        f"max streak {stats_summary['max_consecutive_skips']}, pattern {stats_summary['skip_pattern']})"
        if stats_summary
        else ""
    )
    print(f"  {condition} rep {rep + 1}: {elapsed:.2f}s{skips}", flush=True)

    result: dict[str, Any] = {
        "variant": variant,
        "condition": condition,
        "rep": rep,
        **recipe_stamp(recipe),
        "elapsed_s": elapsed,
        "load_seconds": build_seconds + evaluate_seconds,
        "encode_seconds": encode_seconds,
        "warmup_seconds": warmup_seconds,
        **checkpoint,
        **measured_with,
        **dict(zip(_LIMIT_KEYS, (wired_b, soft_b, cache_b), strict=True)),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        **_memory_fields(
            setup_peak_bytes=setup_peak,
            generation_peak_bytes=generation_peak,
            cache_bytes=int(mx.get_cache_memory()),
        ),
        **paging,
        "image": str(Path(args.save_to).resolve()) if args.save_to else None,
        "stats_summary": stats_summary,
    }
    print(f"{WORKER_RESULT_SENTINEL}{json.dumps(result)}", flush=True)


def _memory_fields(
    *, setup_peak_bytes: int, generation_peak_bytes: int, cache_bytes: int
) -> dict[str, float]:
    """The peak of the whole process, that of the warm-up and the timed generation, and the cache pool, all in GiB."""
    gib = 1024**3
    return {
        "peak_memory_gb": max(setup_peak_bytes, generation_peak_bytes) / gib,
        "generation_peak_memory_gb": generation_peak_bytes / gib,
        "cache_memory_gb": cache_bytes / gib,
    }


# ---------------------------------------------------------------------------
# ORCHESTRATOR side — spawns the workers and assembles the report.
# ---------------------------------------------------------------------------


def _mflux_version() -> str:
    try:
        from importlib.metadata import version

        return version("mflux")
    except Exception:
        return "unknown"


REPO_ROOT = Path(__file__).resolve().parent.parent


def _mlx_teacache_version() -> str:
    from mlx_teacache import __version__

    return teacache_version(REPO_ROOT, fallback=__version__)


def _images_dir_field(path: Path) -> str:
    return repo_relative(path, REPO_ROOT)


def _macos_sysctl(key: str) -> str | None:
    """Read a macOS sysctl value as a string. Returns None on failure."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _git_revision(cwd: Path) -> dict[str, Any]:
    """Commit, dirty flag and dirty paths of the checkout the bench ran from (all None outside
    a repo). The package `__version__` freezes at install time, so it cannot identify the code.
    Each dirty path is a `git status --porcelain` line without its two status letters; a rename
    keeps git's `old -> new` form. The list names untracked, non-ignored files too, so read it
    before committing a report. Any git failure, including a timeout, gives the None fields."""
    git = ["git", "-C", str(cwd)]
    try:
        sha = subprocess.run(
            [*git, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        ).stdout.strip()
        status = subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=normal"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None, "git_dirty_files": None}
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    return {"git_commit": sha, "git_dirty": bool(status.strip()), "git_dirty_files": dirty_files}


def _refuse_without_commit(git_commit: str | None) -> None:
    if git_commit is None:
        raise SystemExit(f"git gives no commit for {REPO_ROOT}, so a chunk could not say what it measured")


def _chip() -> str:
    return _macos_sysctl("machdep.cpu.brand_string") or platform.processor() or "Apple Silicon"


def _os_release() -> str:
    return f"{platform.system()} {platform.release()}"


def _physical_memory_bytes() -> int:
    """The machine's memory, from where the watchdog reads it."""
    import mlx.core as mx

    return int(mx.device_info()["memory_size"])


def _measured_with() -> dict[str, Any]:
    """The libraries, the code and the machine this process measures with, written into each chunk."""
    return {
        "mflux_version": _mflux_version(),
        "mlx_version": mlx_version(),
        "git_commit": _git_revision(REPO_ROOT)["git_commit"],
        "code_digest": code_digest(REPO_ROOT),
        "os": _os_release(),
        "chip": _chip(),
        "physical_memory_bytes": _physical_memory_bytes(),
    }


# What the chunks of one report share, besides the recipe and the weights. The commit may differ where the code did not.
_MACHINE_KEYS = ("os", "chip", "physical_memory_bytes")
_SHARED_KEYS = ("mflux_version", "mlx_version", "code_digest", *_MACHINE_KEYS, *_LIMIT_KEYS)


def _default_threshold(variant: str) -> float:
    """The threshold apply_teacache gives this variant when none is passed, read without a model."""
    from mlx_teacache._kernel.resolve import resolve_thresh
    from mlx_teacache.variants import _REGISTRY

    entry = _REGISTRY[_VARIANT_SLUG_TO_ID[variant]]
    return resolve_thresh(
        caller=None, default=entry["default_thresh"], coefficients=None, policy=entry["thresh_policy"]
    )


_RUN_START_FILE = "run_start.json"
_RUN_START_UNKNOWN: dict[str, Any] = {
    "git_commit_at_start": None,
    "git_dirty_at_start": None,
    "git_dirty_files_at_start": None,
}


def _run_start_reading(results_dir: Path, *, resumed: bool) -> dict[str, Any]:
    """The commit and dirty state when this measurement started, stored beside its chunks.

    A run with no persisted chunk yet reads git now and stores the reading in
    `<results_dir>/run_start.json`, replacing any reading left by an earlier invocation
    that kept no chunk. A resumed run returns the stored reading, so later invocations
    never overwrite it; chunks persisted before this reading existed give None in each field.
    Only the three start keys are read back (a missing one is None), so a stale or edited file
    cannot override the measured hardware fields the report merges this reading into."""
    path = results_dir / _RUN_START_FILE
    if resumed:
        if path.exists():
            stored = cast(dict[str, Any], json.loads(path.read_text()))
            return {key: stored.get(key) for key in _RUN_START_UNKNOWN}
        return dict(_RUN_START_UNKNOWN)
    rev = _git_revision(REPO_ROOT)
    reading = {f"{key}_at_start": value for key, value in rev.items()}
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reading, indent=2))
    tmp.replace(path)
    return reading


def _detect_hardware(*, quantize: int) -> dict[str, Any]:
    ram_bytes_str = _macos_sysctl("hw.memsize")
    ram_gb: int | None = None
    if ram_bytes_str is not None:
        try:
            ram_gb = round(int(ram_bytes_str) / (1024**3))
        except ValueError:
            ram_gb = None
    return {
        "chip": _chip(),
        "ram_gb": ram_gb,
        "machine": platform.machine(),
        "os": _os_release(),
        "mlx_version": mlx_version(),
        "mlx_teacache_version": _mlx_teacache_version(),
        **_git_revision(REPO_ROOT),
        "mflux_version": _mflux_version(),
        "quantize": quantize,
        "dtype": "bf16",
    }


def _run_one_worker(
    *,
    variant: str,
    condition: str,
    rep: int,
    cap_gb: int | None,
    num_inference_steps: int | None,
    guidance: float | None,
    save_to: Path | None,
    headroom_gib: float = 4.0,
    portrait: bool = False,
    expect_checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Spawn one worker subprocess and return its parsed result dict."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--variant",
        variant,
        "--condition",
        condition,
        "--rep",
        str(rep),
    ]
    if cap_gb is not None:
        cmd += ["--cap-gb", str(cap_gb)]
    cmd += ["--headroom-gib", str(headroom_gib)]
    if num_inference_steps is not None:
        cmd += ["--num-inference-steps", str(num_inference_steps)]
    if guidance is not None:
        cmd += ["--guidance", str(guidance)]
    if save_to is not None:
        cmd += ["--save-to", str(save_to)]
    if portrait:
        cmd += ["--portrait"]
    if expect_checkpoint is not None:
        cmd += ["--expect-checkpoint", json.dumps(expect_checkpoint)]

    label = f"{variant}/{condition}/rep{rep}"
    print(f"\n>> spawning worker: {label}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    payload = _parse_worker_line(proc.stdout)
    if payload is not None and "aborted" in payload:
        return payload  # the caller persists the abort artifact and stops
    if proc.returncode == WATCHDOG_EXIT_CODE:
        raise RuntimeError(f"worker {label} was ABORTED by the memory watchdog but emitted no abort payload")
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed for {label}: exit {proc.returncode}")
    if payload is None:
        raise RuntimeError(f"worker for {label} did not emit a {WORKER_RESULT_SENTINEL} result line")
    return payload


def _parse_worker_line(stdout: str) -> dict[str, Any] | None:
    """The worker's sentinel-prefixed JSON payload, or None if it never printed one.
    An abort payload wins over an earlier result line: the watchdog can fire after
    the result was printed (during image.save), and that run must not count."""
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(WORKER_RESULT_SENTINEL):
            payload = cast(dict[str, Any], json.loads(line[len(WORKER_RESULT_SENTINEL) :]))
            if "aborted" in payload:
                return payload
            found = payload
    return found


def _image_path_for(bench_dir: Path, condition: str, rep: int, *, three_way: bool) -> Path | None:
    """Image destination for a worker: only rep 0 of each condition saves an image."""
    if rep != 0:
        return None
    if condition == "vanilla":
        return bench_dir / "vanilla.png"
    if condition == "wrapper_nogate":
        return bench_dir / "wrapper_nogate.png"
    return bench_dir / ("wrapper_gated.png" if three_way else "wrapper.png")


def _wrapper_streak_arrays(results: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Per-rep skip patterns + max streaks for the report (empty/0 for pre-telemetry chunks)."""
    return {
        "skip_patterns": [str(r["stats_summary"].get("skip_pattern", "")) for r in results],
        "max_consecutive_skips": [int(r["stats_summary"].get("max_consecutive_skips", 0)) for r in results],
    }


# --- Per-chunk persistence + resume ---------------------------------------
# One (condition, rep) worker = one chunk. Each chunk's result is written to
# disk the instant the worker returns, and a re-invocation skips chunks whose
# file already exists, so a three-way bench can be split into several short
# finite jobs (e.g. one rep of each condition per invocation via --max-chunks) and an
# interruption loses at most the in-flight worker.


def _chunk_path(results_dir: Path, condition: str, rep: int) -> Path:
    return results_dir / f"{condition}_rep{rep}.json"


def _pending_chunks(conditions: list[str], reps: int, results_dir: Path) -> list[tuple[str, int]]:
    """(condition, rep) pairs with no persisted result yet, in run order.

    Rep-outer, and each rep starts with the next condition (A0 B0 C0, B1 C1 A1, C2 A2 B2, ...), so slow host-state
    drift and whatever the first run of a rep gains or loses land on every condition alike. The order within a rep
    depends on the rep only, so a resumed run keeps it."""
    return [
        (condition, rep)
        for rep in range(reps)
        for condition in rotated(conditions, rep)
        if not _chunk_path(results_dir, condition, rep).exists()
    ]


def _abort_path(results_dir: Path, condition: str, rep: int) -> Path:
    return results_dir / f"{condition}_rep{rep}.aborted.json"


def _persist_abort(results_dir: Path, payload: dict[str, Any]) -> Path:
    """Write a watchdog-abort payload beside the chunk it failed to produce. It never
    counts as a result: `_pending_chunks` looks only for `<condition>_rep<N>.json`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    dest = _abort_path(results_dir, str(payload["condition"]), int(payload["rep"]))
    dest.write_text(json.dumps(payload, indent=2))
    return dest


def _memory_arrays(results: list[dict[str, Any]], key: str) -> list[float | None]:
    """Per-rep memory figures; None where a chunk lacks the key (pre-v0.10.1 chunks
    carry only `peak_memory_gb`, so their cache pool is unknown)."""
    return [float(r[key]) if key in r else None for r in results]


def _persist_chunk(results_dir: Path, result: dict[str, Any]) -> Path:
    """Write one worker result to its chunk file (atomic replace); return the path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    dest = _chunk_path(results_dir, str(result["condition"]), int(result["rep"]))
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(dest)
    return dest


def _read_chunk(results_dir: Path, condition: str, rep: int, *, variant: str) -> dict[str, Any] | None:
    """One persisted worker result, None when there is none yet. Refused when the chunk itself says that it is another
    one than its file name does: counted as this one, it would give a condition the seconds of another run."""
    path = _chunk_path(results_dir, condition, rep)
    if not path.exists():
        return None
    chunk = cast(dict[str, Any], json.loads(path.read_text()))
    for key, want in {"variant": variant, "condition": condition, "rep": rep}.items():
        if chunk.get(key) != want:
            raise SystemExit(
                f"persisted chunk {path} holds a run with {key}={chunk.get(key)!r} where {key}={want!r} belongs; "
                f"move {results_dir} to the Trash for a fresh measurement"
            )
    return chunk


def _persisted_chunks(
    conditions: list[str], reps: int, results_dir: Path, *, variant: str
) -> dict[str, list[dict[str, Any]]]:
    """The worker results already on disk, keyed by condition, ordered by rep."""
    return {
        condition: [
            chunk
            for rep in range(reps)
            if (chunk := _read_chunk(results_dir, condition, rep, variant=variant)) is not None
        ]
        for condition in conditions
    }


def _load_chunks(
    conditions: list[str], reps: int, results_dir: Path, *, variant: str
) -> dict[str, list[dict[str, Any]]] | None:
    """All persisted worker results keyed by condition (ordered by rep), or None if any is missing."""
    if _pending_chunks(conditions, reps, results_dir):
        return None
    return _persisted_chunks(conditions, reps, results_dir, variant=variant)


def _verify_chunk_recipes(
    conditions: list[str], reps: int, results_dir: Path, recipe: BenchRecipe, *, variant: str
) -> None:
    """Refuse to reuse a persisted chunk measured under a different recipe or beside other conditions.

    Chunks are keyed by (condition, rep) only, so without this check a re-run with other settings, or with a
    harness that times something else, would silently aggregate the old timings under the new report header. A
    condition added later would run as a block at the end instead of taking turns with the others."""
    for condition, chunks in _persisted_chunks(conditions, reps, results_dir, variant=variant).items():
        for chunk in chunks:
            for key, want in {**recipe_stamp(recipe), "conditions": conditions}.items():
                got = chunk.get(key)
                if got != want:
                    raise SystemExit(
                        f"persisted chunk {_chunk_path(results_dir, condition, chunk['rep'])} was measured with "
                        f"{key}={got!r} but this invocation uses {key}={want!r}; move {results_dir} "
                        "to the Trash for a fresh measurement"
                    )


def _verify_chunk_code(
    conditions: list[str], reps: int, results_dir: Path, *, variant: str, now: dict[str, Any] | None = None
) -> None:
    """Refuse persisted chunks measured with other libraries, other code, on another machine, under other memory
    limits or at another gated threshold than ``now``.

    Without ``now`` nothing is about to be measured, so the chunks only have to agree with the first of them.
    A differing commit alone is accepted: ``code_digest`` says whether the measured code changed."""
    if now is not None:
        _refuse_without_commit(now["git_commit"])
    whose = "this invocation uses" if now is not None else "the first chunk has"
    for condition, chunks in _persisted_chunks(conditions, reps, results_dir, variant=variant).items():
        for chunk in chunks:
            now = now or chunk
            got = {key: chunk.get(key) for key in (*_SHARED_KEYS, "git_commit")}
            if condition == "wrapper" and "rel_l1_thresh_used" in now:
                got["rel_l1_thresh_used"] = chunk["stats_summary"]["rel_l1_thresh_used"]
            for key, value in got.items():
                if value is None or (value != now[key] and key != "git_commit"):
                    raise SystemExit(
                        f"persisted chunk {_chunk_path(results_dir, condition, chunk['rep'])} was measured with "
                        f"{key}={value!r} at commit {got['git_commit']} but {whose} {key}={now.get(key)!r} at commit "
                        f"{now.get('git_commit')}; move {results_dir} to the Trash for a fresh measurement"
                    )


def _report_measured_with(all_results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """What the chunks were measured with. The commits are a list: they may differ where the code did not."""
    chunks = [chunk for results in all_results.values() for chunk in results]
    return {
        **{key: chunks[0][key] for key in _SHARED_KEYS},
        "git_commits": sorted({chunk["git_commit"] for chunk in chunks}),
    }


def _persisted_checkpoint(
    conditions: list[str], reps: int, results_dir: Path, *, variant: str
) -> dict[str, Any] | None:
    """The checkpoint the persisted chunks were measured on, None when there is no chunk yet. A mix is refused."""
    persisted = _persisted_chunks(conditions, reps, results_dir, variant=variant)
    return _report_checkpoint(persisted) if any(persisted.values()) else None


def _gated_threshold(gated: list[dict[str, Any]]) -> float:
    """The one threshold the gated runs used."""
    used = sorted({float(r["stats_summary"]["rel_l1_thresh_used"]) for r in gated})
    if len(used) > 1:
        raise SystemExit(f"the gated chunks used different thresholds, refusing to build one report: {used}")
    return used[0]


def _images(all_results: dict[str, list[dict[str, Any]]]) -> dict[str, str | None]:
    """The image each condition's chunks say they wrote, None where none did."""
    return {
        condition: next((chunk["image"] for chunk in results if chunk["image"]), None)
        for condition, results in all_results.items()
    }


def _build_report(
    *,
    all_results: dict[str, list[dict[str, Any]]],
    variant: str,
    recipe: BenchRecipe,
    reps: int,
    three_way: bool,
    hardware: dict[str, Any],
    run_start: dict[str, Any],
) -> dict[str, Any]:
    """The report from every condition's per-rep chunks: timings, skip telemetry, the speedup the skipped steps would
    give if every step cost the same (`skip_limit`), what the order may have done to the ratios, and per-rep memory (the
    peak of the whole worker, that of its generations, the cache pool, and the pages the system swapped and paged out
    during the timed run). `skipped_counts` and `computed_counts` are the gate's decisions without the forced steps.
    `generated_at` is the UTC time the report is built; the hardware block carries the report-time git reading and,
    beside it, the reading taken when the run started."""

    def _per_rep(cond: str, key: str) -> list[Any]:
        return [r[key] for r in all_results[cond]]

    def _counts(cond: str, key: str) -> list[int]:
        return [r["stats_summary"][key] for r in all_results[cond]]

    names = {"vanilla": "vanilla", "wrapper": "wrapper"}
    if three_way:
        names["wrapper_nogate"] = "nogate"
    vanilla_med = statistics.median(_per_rep("vanilla", "elapsed_s"))
    wrapper_med = statistics.median(_per_rep("wrapper", "elapsed_s"))
    skipped_counts = _counts("wrapper", "skipped_count")
    limit = skip_limit(recipe.steps, statistics.median(skipped_counts))
    speedups = {"speedup_median": vanilla_med / wrapper_med}
    if three_way:
        nogate_med = statistics.median(_per_rep("wrapper_nogate", "elapsed_s"))
        speedups["gating_ratio"] = nogate_med / wrapper_med
    above_limit = [name for name, speedup in speedups.items() if speedup > limit]
    seconds = {cond: _per_rep(cond, "elapsed_s") for cond in names}
    ratios = {"vanilla_over_gated": speedup_ratios(seconds["vanilla"], seconds["wrapper"])}
    if three_way:
        ratios["nogate_over_gated"] = speedup_ratios(seconds["wrapper_nogate"], seconds["wrapper"])
        ratios["vanilla_over_nogate"] = speedup_ratios(seconds["vanilla"], seconds["wrapper_nogate"])
    sensitive = [pair for pair, ratio in ratios.items() if order_sensitive(ratio)]
    firsts = first_in_invocation(all_results)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "isolation": "subprocess-per-rep",
        "chunk_order": "rep-outer, conditions rotated per rep",
        "chunk_sequence": sequence_run(all_results),
        "order_balanced": reps % len(names) == 0,
        "first_in_invocation": firsts,
        "uneven_invocation_starts": uneven_starts(firsts, list(names)),
        "timed_span": TIMED_SPAN,
        "warmup_steps": WARMUP_STEPS,
        "encoders_released": all_results["vanilla"][0]["encoders_released"],
        "variant": variant,
        **_report_checkpoint(all_results),
        "measured_with": _report_measured_with(all_results),
        "num_inference_steps": recipe.steps,
        "guidance": recipe.guidance,
        "prompt": recipe.prompt,
        "seed": recipe.seed,
        "height": recipe.height,
        "width": recipe.width,
        "reps": reps,
        "hardware": {**hardware, **run_start},
        "vanilla_seconds": _per_rep("vanilla", "elapsed_s"),
        "wrapper_seconds": _per_rep("wrapper", "elapsed_s"),
        **{
            f"{name}_{phase}": _per_rep(cond, phase)
            for cond, name in names.items()
            for phase in ("load_seconds", "encode_seconds", "warmup_seconds")
        },
        "vanilla_median": vanilla_med,
        "wrapper_median": wrapper_med,
        **speedups,
        "ratios_of_means": {pair: ratio["mean"] for pair, ratio in ratios.items()},
        "ratios_per_rep": {pair: ratio["per_rep"] for pair, ratio in ratios.items()},
        "order_sensitive": bool(sensitive),
        "order_sensitive_ratios": sensitive,
        "skip_limit": limit,
        "above_skip_limit": bool(above_limit),
        "ratios_above_skip_limit": above_limit,
        "rel_l1_thresh_used": _gated_threshold(all_results["wrapper"]),
        "skipped_counts": skipped_counts,
        "computed_counts": _counts("wrapper", "computed_count"),
        **_wrapper_streak_arrays(all_results["wrapper"]),
        "bench_images": {
            condition: _images_dir_field(Path(image)) if image else None
            for condition, image in _images(all_results).items()
        },
        **{
            f"{name}_{peak}": _per_rep(cond, peak)
            for cond, name in names.items()
            for peak in ("peak_memory_gb", "generation_peak_memory_gb", "swapouts", "pageouts")
        },
        "vanilla_cache_memory_gb": _memory_arrays(all_results["vanilla"], "cache_memory_gb"),
        "wrapper_cache_memory_gb": _memory_arrays(all_results["wrapper"], "cache_memory_gb"),
        "chunk_timestamps": {
            cond: [[r.get("started_at"), r.get("finished_at")] for r in results]
            for cond, results in all_results.items()
        },
    }
    if three_way:
        report["nogate_seconds"] = _per_rep("wrapper_nogate", "elapsed_s")
        report["nogate_median"] = nogate_med
        report["vanilla_over_nogate_ratio"] = vanilla_med / nogate_med
        report["combined_ratio"] = vanilla_med / wrapper_med
        report["nogate_skipped_counts"] = _counts("wrapper_nogate", "skipped_count")
        report["nogate_computed_counts"] = _counts("wrapper_nogate", "computed_count")
        report["nogate_cache_memory_gb"] = _memory_arrays(all_results["wrapper_nogate"], "cache_memory_gb")
    return report


def _above_limit_line(variant: str, ratios: list[str]) -> str:
    """Which ratios are larger than equal steps would give, and what that means for the run."""
    names = {"speedup_median": "vanilla / gated", "gating_ratio": "no-gate / gated"}
    which = " and ".join(names[ratio] for ratio in ratios) + (" is" if len(ratios) == 1 else " are")
    if ratios == ["speedup_median"] and variant in _COMPILED_VARIANTS:
        advice = (
            "The cause may be that only plain mflux compiles this variant's predict step (not on the base and Pro M1 "
            "and M2): see vanilla / no-gate of a --three-way run before you publish it."
        )
    else:
        advice = "Do not publish it before the cause is known."
    return (
        f"  ** ABOVE THE LIMIT: {which} larger than the skipped steps give when every step costs the same. That is a "
        f"reason to look at the run, not a proof that it is wrong. {advice} **"
    )


# How the summary names each pair, and the field with the ratio of its medians.
_PAIRS = {
    "vanilla_over_gated": ("vanilla / gated", "speedup_median"),
    "nogate_over_gated": ("no-gate / gated", "gating_ratio"),
    "vanilla_over_nogate": ("vanilla / no-gate", "vanilla_over_nogate_ratio"),
}
_ARM_NAMES = {"vanilla": "vanilla", "wrapper_nogate": "no-gate", "wrapper": "gated"}


def _order_lines(report: dict[str, Any]) -> list[str]:
    """What the order of the runs and the pauses between them may have done to the ratios."""
    firsts = report["first_in_invocation"]
    balanced = (
        "balanced" if report["order_balanced"] else "not balanced, the reps are no multiple of the arms"
    )
    lines = [f"  order:               {balanced}", f"  first after a pause: {', '.join(firsts)}"]
    if report["uneven_invocation_starts"]:
        times = ", ".join(
            f"{_ARM_NAMES[arm]} {sum(name.startswith(f'{arm}/') for name in firsts)}"
            for arm in report["chunk_timestamps"]
        )
        lines.append(
            f"  ** UNEVEN STARTS: how often each arm came first in an invocation: {times}. A machine that cooled in "
            "the pause favours the arm that starts. **"
        )
    for pair in report["order_sensitive_ratios"]:
        name, of_medians = _PAIRS[pair]
        lines.append(
            f"  ** ORDER SENSITIVE: {name} is {report[of_medians]:.3f}x by the medians and "
            f"{report['ratios_of_means'][pair]:.3f}x by the means, more than 2 % apart. The order, a drift of the "
            "machine or one odd run may have moved it. **"
        )
    return lines


def _swapouts_line(report: dict[str, Any]) -> str:
    """The runs during which the system swapped, and those where nobody can say."""
    runs = {
        f"{arm}/rep{rep}": pages
        for arm, name in (("vanilla", "vanilla"), ("wrapper_nogate", "nogate"), ("wrapper", "wrapper"))
        for rep, pages in enumerate(report.get(f"{name}_swapouts", []))
    }
    named = [
        f"{run} ({'unknown' if pages is None else f'{pages} pages'})"
        for run, pages in runs.items()
        if pages != 0
    ]
    return f"  swapouts while timed: {', '.join(named) or 'none'}"


def _print_summary(report: dict[str, Any], images: dict[str, str | None]) -> None:
    def _rounded(key: str) -> list[float]:
        return [round(x, 2) for x in report[key]]

    three_way = "nogate_median" in report
    print("\n== Summary ==")
    print(f"  variant:             {report['variant']} ({report['width']}x{report['height']})")
    print("  isolation:           subprocess-per-rep")
    print(f"  num_inference_steps: {report['num_inference_steps']}")
    print(f"  guidance:            {report['guidance']}")
    print(f"  reps:                {report['reps']}")
    print(f"  order run:           {', '.join(report['chunk_sequence'])}")
    print("\n".join(_order_lines(report)))
    print(f"  encoders released:   {report['encoders_released']}")
    print(f"  vanilla median:      {report['vanilla_median']:.2f}s   (all: {_rounded('vanilla_seconds')})")
    print(f"  wrapper median:      {report['wrapper_median']:.2f}s   (all: {_rounded('wrapper_seconds')})")
    print(f"  speedup (median):    {report['speedup_median']:.2f}x")
    for pair, mean in report["ratios_of_means"].items():
        per_rep = ", ".join(f"{ratio:.2f}" for ratio in report["ratios_per_rep"][pair])
        print(f"  {_PAIRS[pair][0] + ':':<20} {mean:.2f}x by the means   (per rep: {per_rep})")
    print(
        f"  gate decisions:      {report['skipped_counts']} / {report['computed_counts']} skipped / computed, "
        "without the forced steps"
    )
    print(f"  threshold:           {report['rel_l1_thresh_used']}")
    print(f"  limit from skipping: {report['skip_limit']:.2f}x when every step costs the same")
    print(_swapouts_line(report))
    if three_way:
        print(
            f"  three-way medians:   vanilla {report['vanilla_median']:.2f}s | "
            f"no-gate {report['nogate_median']:.2f}s | gated {report['wrapper_median']:.2f}s"
        )
        print(f"  vanilla / no-gate:   {report['vanilla_over_nogate_ratio']:.2f}x")
        print(f"  no-gate / gated:     {report['gating_ratio']:.2f}x")
        print(f"  vanilla / gated:     {report['combined_ratio']:.2f}x")
    if report["above_skip_limit"]:
        print(_above_limit_line(report["variant"], report["ratios_above_skip_limit"]))
    print(f"  bench images:        {', '.join(image for image in images.values() if image) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    # --worker flag puts this invocation in worker mode.
    parser.add_argument(
        "--worker",
        action="store_true",
        help="(internal) run as a worker subprocess for one (variant, condition, rep).",
    )

    # Shared args (used by both orchestrator and worker).
    parser.add_argument(
        "--variant",
        choices=list(_VARIANT_SLUG_TO_ID.keys()),
        help="Variant slug.",
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=None,
        help="Override the variant's default guidance value.",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        dest="num_inference_steps",
        help="Override the variant's default step count.",
    )
    parser.add_argument(
        "--cap-gb",
        type=int,
        default=None,
        dest="cap_gb",
        help=(
            "Advisory MLX memory cap in GB. The worker also sets a device-clamped hard "
            "wired cap at (cap - 2) GB, bounds the MLX cache pool, and arms the "
            "active+cache watchdog. Defaults to the variant's hint in _memory_cap_hints.py "
            f"(a cap request, not a peak prediction) or {_DEFAULT_CAP_GB} GB otherwise."
        ),
    )

    parser.add_argument(
        "--headroom-gib",
        type=float,
        default=4.0,
        dest="headroom_gib",
        help=(
            "Memory the watchdog leaves to the OS: the worker aborts once active+cached MLX memory "
            "exceeds memory_size minus this (default 4 GiB, so a 28 GiB ceiling on a 32 GB Mac)."
        ),
    )

    parser.add_argument(
        "--portrait",
        action="store_true",
        help=(
            "Bench the portrait recipe of scripts/validate_klein_base_9b.py (its prompt, seed 42, 1024 high, 768 "
            "wide) instead of the 512x512 one, in its own results and images folder. Only for klein-base-9b."
        ),
    )

    # Worker-only args.
    parser.add_argument("--condition", help="vanilla / wrapper / wrapper_nogate (worker mode).")
    parser.add_argument("--rep", type=int, default=0, help="Rep index 0-based (worker mode).")
    parser.add_argument(
        "--expect-checkpoint",
        default=None,
        dest="expect_checkpoint",
        help="JSON checkpoint fields of the persisted chunks; other weights are refused (worker mode).",
    )
    parser.add_argument(
        "--save-to", default=None, dest="save_to", help="Image destination path (worker mode)."
    )

    # Orchestrator-only args.
    parser.add_argument("--reps", type=int, default=3, help="Timed reps per condition (orchestrator mode).")
    parser.add_argument(
        "--three-way",
        action="store_true",
        default=None,
        dest="three_way",
        help=(
            "Run vanilla + wrapped-no-gate + wrapped-gated conditions. "
            "Three-way mode separates the wrapper itself (A/B) from the gate (B/C)."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON output path for the summary.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(__file__).parent.parent / "tests" / "_artifacts" / "bench_images",
        dest="images_dir",
        help="Root directory for saved bench images (one subdir per variant).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "tests" / "_artifacts" / "bench_chunks",
        dest="results_dir",
        help=(
            "Root directory for per-chunk worker results (one subdir per variant; one JSON per "
            "(condition, rep)). Existing chunks are REUSED on re-invocation — move the variant's "
            "subdir to the Trash for a fresh measurement."
        ),
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        dest="max_chunks",
        help=(
            "Run this many pending (condition, rep) chunks this invocation, then exit; the report is written "
            "only once every chunk exists (re-invoke to continue). It must be a multiple of the number of "
            "conditions, so that an invocation ends after a whole rep: with --three-way, --max-chunks 3 = one rep "
            "of each condition. What is left of an interrupted rep runs first and is not counted. An invocation "
            "that leaves chunks pending exits with status 3."
        ),
    )

    # Legacy alias kept for backward-compat.
    parser.add_argument(
        "--mlx-memory-cap-gb",
        type=int,
        default=None,
        dest="mlx_memory_cap_gb",
        help=argparse.SUPPRESS,  # hidden; use --cap-gb instead
    )

    args = parser.parse_args()

    # --worker → subprocess worker mode.
    if args.worker:
        # Merge legacy alias into cap_gb.
        if args.cap_gb is None and args.mlx_memory_cap_gb is not None:
            args.cap_gb = args.mlx_memory_cap_gb
        if args.variant is None or args.condition is None:
            parser.error("--worker requires --variant and --condition")
        _worker_main(args)
        return

    # Orchestrator mode — --variant is required.
    if args.variant is None:
        parser.error("--variant is required")

    # Merge legacy alias.
    cap_gb = args.cap_gb if args.cap_gb is not None else args.mlx_memory_cap_gb

    variant = args.variant
    if args.portrait and variant not in _PORTRAIT_VARIANTS:
        parser.error(f"--portrait is sized only for {', '.join(sorted(_PORTRAIT_VARIANTS))}")
    recipe = _recipe_for(
        variant,
        portrait=args.portrait,
        num_inference_steps=args.num_inference_steps,
        guidance=args.guidance,
    )
    reps: int = args.reps
    # three_way defaults to None from argparse (store_true + default=None).
    three_way: bool = bool(args.three_way)

    bench_dir = args.images_dir / recipe.run_name

    conditions = ["vanilla"]
    if three_way:
        conditions.append("wrapper_nogate")
    conditions.append("wrapper")
    if args.max_chunks is not None:
        valid = whole_rep_chunks(args.max_chunks, conditions=len(conditions))
        if args.max_chunks != valid:
            parser.error(
                f"--max-chunks {args.max_chunks} does not end the invocation after a whole rep of {len(conditions)} "
                f"conditions, so one of them could start after every pause; the next valid value is --max-chunks {valid}"
            )

    results_dir: Path = args.results_dir / recipe.run_name
    _verify_chunk_recipes(conditions, reps, results_dir, recipe, variant=variant)
    checkpoint = _persisted_checkpoint(conditions, reps, results_dir, variant=variant)
    threshold = {"rel_l1_thresh_used": _default_threshold(variant)}
    pending = _pending_chunks(conditions, reps, results_dir)
    total_chunks = len(conditions) * reps
    if len(pending) < total_chunks:
        reused = [f"{c}/rep{r}" for c in conditions for r in range(reps) if (c, r) not in pending]
        print(f"\n== RESUMING: reusing {len(reused)}/{total_chunks} persisted chunks from {results_dir} ==")
        for name in reused:
            print(f"   {name}")
    to_run = invocation_chunks(pending, conditions=len(conditions), max_chunks=args.max_chunks)
    invocation = {"conditions": conditions, "invocation_started_at": datetime.now(UTC).isoformat()}
    run_start = _run_start_reading(results_dir, resumed=len(pending) < total_chunks)
    print(f"\n== running {len(to_run)} of {len(pending)} pending chunks (reps={reps}) ==")

    for condition, rep in to_run:
        limits = _limits_to_install(_requested_caps(variant, cap_gb))
        now = {**_measured_with(), **limits, **threshold}
        _verify_chunk_code(conditions, reps, results_dir, variant=variant, now=now)
        result = _run_one_worker(
            variant=variant,
            condition=condition,
            rep=rep,
            cap_gb=cap_gb,
            headroom_gib=args.headroom_gib,
            num_inference_steps=args.num_inference_steps,
            guidance=args.guidance,
            save_to=_image_path_for(bench_dir, condition, rep, three_way=three_way),
            portrait=args.portrait,
            expect_checkpoint=checkpoint,
        )
        if "aborted" in result:
            written = _persist_abort(results_dir, result)
            print(
                f"\n== ABORTED by the memory watchdog: {result['resident_bytes'] / 1024**3:.2f} GB resident "
                f"> {result['ceiling_bytes'] / 1024**3:.2f} GB ceiling; artifact {written}. "
                f"No chunk persisted. Other caps or another recipe need a fresh set: move {results_dir} to the Trash "
                "first, since the chunks there hold only for the caps and the recipe they were measured under. =="
            )
            sys.exit(WATCHDOG_EXIT_CODE)
        written = _persist_chunk(results_dir, {**result, **invocation})
        print(f">> chunk persisted: {written}", flush=True)
        checkpoint = _persisted_checkpoint(conditions, reps, results_dir, variant=variant)

    loaded = _load_chunks(conditions, reps, results_dir, variant=variant)
    if loaded is None:
        remaining = _pending_chunks(conditions, reps, results_dir)
        print(
            f"\n== PARTIAL: {total_chunks - len(remaining)}/{total_chunks} chunks persisted under "
            f"{results_dir}; {len(remaining)} pending — re-invoke to continue. No report written. =="
        )
        sys.exit(PARTIAL_EXIT_CODE)
    all_results: dict[str, list[dict[str, Any]]] = loaded
    _verify_chunk_recipes(conditions, reps, results_dir, recipe, variant=variant)
    _verify_chunk_code(conditions, reps, results_dir, variant=variant)

    report = _build_report(
        all_results=all_results,
        variant=variant,
        recipe=recipe,
        reps=reps,
        three_way=three_way,
        hardware=_detect_hardware(quantize=recipe.quantize),
        run_start=run_start,
    )
    _print_summary(report, _images(all_results))

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        print(f"  report:              {args.report}")


if __name__ == "__main__":
    main()
