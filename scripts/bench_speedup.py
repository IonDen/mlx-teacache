"""Wall-clock benchmark: vanilla mflux vs. mlx-teacache wrapper.

Produces the speedup numbers cited in README.md's "Benchmarks" table. Pins
seed, prompt, image dimensions, step count, and dtype so the result is
reproducible across runs (within the bounds of Metal / thermal noise on the
measuring host).

For each --variant:
  1. Load the model inside a fresh subprocess.
  2. Run --reps generations per (condition, rep) — every combination spawns
     an isolated Python interpreter so each timing starts from a clean
     MLX allocator state ("cold" reps are genuinely cold).
  3. Report the median per condition + ratio + per-rep skip counts so the
     wall-clock improvement can be attributed to step-skipping or to
     other causes (e.g. avoiding mflux's mx.compile).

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
  uv run python scripts/bench_speedup.py --variant flux1-dev

Three-way mode (--three-way) additionally runs a wrapped-no-gate condition
(rel_l1_thresh=0.0) to separate the compile-avoidance effect from the gating
effect:
  A = vanilla                (no wrapper)
  B = wrapped, no gate       (rel_l1_thresh=0.0 — compile-avoidance only)
  C = wrapped, gated         (default threshold — full TeaCache)
  A/B = compile-avoidance contribution  [v0.4 effect]
  B/C = gating contribution             [v0.4.1 effect]

Output: prints summary to stdout, optionally writes JSON via --report.

The script also generates and saves a single vanilla + wrapper image pair
under tests/_artifacts/bench_images/<variant>/ for visual quality comparison.
The bench_images/ directory is git-ignored.

Chunking / resume
-----------------
Every (variant, condition, rep) worker result is persisted the moment the
worker returns, to ``--results-dir/<variant>/<condition>_rep<N>.json``
(default ``tests/_artifacts/bench_chunks/``, git-ignored). A re-invocation
skips chunks whose file exists and the report is written only once every
chunk is present, so one three-way bench can be split into several short,
finite jobs — ``--max-chunks 3`` with ``--reps 3`` runs one condition per
invocation — and an interruption loses at most the in-flight worker. Move the
variant's chunk subdir to the Trash for a fresh measurement. The commit and dirty
state when the measurement started are stored beside the chunks in ``run_start.json``;
a resumed run keeps that first reading, and the report writes it next to the
report-time one.

Memory safety
-------------

Each worker installs three caps BEFORE the model loads (``_mlx_caps.install_caps``):
a device-clamped wired cap (the only hard ceiling; non-pageable Metal memory),
the advisory soft cap, and a bound on MLX's retained cache pool (2 GiB, 1 GiB
for qwen), then arms the active+cache watchdog (``_mlx_watchdog``), which
aborts the worker with exit 4 and a ``::BENCH_RESULT::{"aborted": ...}`` line
the moment resident memory exceeds ``memory_size - 4 GiB``. The orchestrator
persists that payload as ``<condition>_rep<N>.aborted.json`` (never as a chunk)
and exits 4. The soft cap is taken from the variant's hint in _memory_cap_hints.py
(a cap request, not a peak prediction), 22 GB by default, or --cap-gb. Running
vanilla then wrapper in the same process panicked the kernel on 2026-05-19 and
2026-05-20 on a 32 GB M1 Max; subprocess isolation prevents wired-memory
accumulation, and the watchdog is what stops a pageable-memory paging storm.

Exit codes: 0 report written · 3 PARTIAL (chunks pending, re-invoke) · 4 ABORTED
by the memory watchdog (artifact written, nothing persisted as a result). The worker
itself also dies with 4 on an abort; 3 is never a watchdog code.

Compatibility note
------------------

The orchestrator output format (Summary section + JSON keys in --report) is
backward-compatible with the pre-v0.6.0 format where possible. The new JSON
adds "isolation": "subprocess-per-rep" and per-rep arrays for peak_memory_gb.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from _bench_telemetry import _GIT_TIMEOUT_SECONDS, mlx_version, repo_relative, teacache_version
from _bench_telemetry import streak_telemetry as _streak_telemetry
from _memory_saver import make_memory_saver as _make_memory_saver
from _mlx_watchdog import WATCHDOG_EXIT_CODE, arm_mlx_watchdog
from _original_weights import WeightsRead, original_repo, watch_weights

PARTIAL_EXIT_CODE = 3

PROMPT = "a red apple on a wooden table"
SEED = 42
HEIGHT = 512
WIDTH = 512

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
}

# Per-variant render size. Everything benches at the shared 512x512 recipe
# except qwen-image, whose DEFAULT_THRESH=0.30 was calibrated and swept at
# 768x768 (scripts/calibrate_qwen.py, scripts/sweep_threshold_qwen.py) — the
# same size its parity gate uses. Benching it at 512x512 would report a skip
# pattern for an operating point the threshold was never tuned against.
_VARIANT_RESOLUTION: dict[str, tuple[int, int]] = {
    "qwen": (768, 768),
}


def _resolution_for(variant: str) -> tuple[int, int]:
    """Return (height, width) for a CLI variant slug."""
    return _VARIANT_RESOLUTION.get(variant, (HEIGHT, WIDTH))


# Default soft memory cap (GB) for a variant with no hint in _memory_cap_hints.py.
# Workers derive the hard wired cap as (soft_cap - 2) GB. This is a cap request
# (the wired cap is clamped to the device anyway), not a prediction of the peak.
_DEFAULT_CAP_GB = 22

# MLX cache-pool bound per variant. qwen's active peak at 768x768 q4 is ~26.2 GiB
# on a 32 GiB machine, so its pool gets 1 GiB and still clears the 28 GiB watchdog
# ceiling by under 2 GiB — the watchdog is a live gate on that recipe, not a
# distant backstop (see --headroom-gib). Everything else has room for 2 GiB.
_VARIANT_CACHE_GB: dict[str, float] = {"qwen": 1.0}
_DEFAULT_CACHE_GB = 2.0

# mflux's MemorySaver frees the text encoders once the prompt is encoded. Only qwen
# needs it: its Qwen2.5-VL encoder is several GB at q4 and the 768x768 recipe otherwise
# sits within a few GB of physical memory on a 32 GB Mac, where the host falls into
# compressed-memory thrash (a step went from ~20 s to ~230 s on 2026-09-06). Applied to
# every condition of the run alike; the report records it.
_VARIANT_MEMORY_SAVER: dict[str, bool] = {"qwen": True}


def _memory_saver_for(variant: str) -> bool:
    return _VARIANT_MEMORY_SAVER.get(variant, False)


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


def _generate(
    flux: Any,
    *,
    num_inference_steps: int,
    guidance: float,
    height: int,
    width: int,
    save_path: Path | None = None,
) -> tuple[float, Any]:
    """Time one generation. Flushes GPU before stopping the clock."""
    import mlx.core as mx

    start = time.perf_counter()
    image = flux.generate_image(
        prompt=PROMPT,
        seed=SEED,
        num_inference_steps=num_inference_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    mx.synchronize()  # drain submitted GPU work; generate_image already returned a host-side image
    elapsed = time.perf_counter() - start
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path=str(save_path), export_json_metadata=False)
    return elapsed, image


def _worker_main(args: argparse.Namespace) -> None:
    """Subprocess entrypoint. Runs ONE (variant, condition, rep) and prints
    a single JSON line prefixed by WORKER_RESULT_SENTINEL on stdout."""
    import mlx.core as mx

    # --- Memory guardrail (MUST come before model load) ---
    # cap_gb is passed by the orchestrator; fall back to _DEFAULT_CAP_GB.
    cap_gb: int = args.cap_gb if args.cap_gb is not None else _DEFAULT_CAP_GB
    # If the variant has a cap hint, prefer that (unless orchestrator overrode).
    if args.cap_gb is None:
        variant_id = _VARIANT_SLUG_TO_ID.get(args.variant, "")
        if variant_id:
            from _memory_cap_hints import memory_cap_hint_gb

            hint = memory_cap_hint_gb(variant_id)
            if hint is not None:
                cap_gb = hint

    wired_gb = max(1, cap_gb - 2)
    from _mlx_caps import install_caps

    variant = args.variant
    condition = args.condition
    rep = args.rep
    cache_gb = _VARIANT_CACHE_GB.get(variant, _DEFAULT_CACHE_GB)
    wired_b, soft_b, cache_b = install_caps(wired_gb=wired_gb, soft_gb=cap_gb, cache_gb=cache_gb)
    print(
        f"  [worker] memory caps: wired={wired_b / 1024**3:.2f} GB (hard), "
        f"memory={soft_b / 1024**3:.2f} GB (advisory), cache pool={cache_b / 1024**3:.2f} GB",
        flush=True,
    )

    def _on_abort(payload: dict[str, int]) -> None:
        abort = {"aborted": "active-memory watchdog", "variant": variant, "condition": condition, "rep": rep}
        print(f"{WORKER_RESULT_SENTINEL}{json.dumps({**abort, **payload})}", flush=True)

    arm_mlx_watchdog(on_abort=_on_abort, headroom_gib=args.headroom_gib)
    started_at = datetime.now(UTC).isoformat()
    recipe = _VARIANT_RECIPE[variant]
    num_inference_steps: int = (
        args.num_inference_steps if args.num_inference_steps is not None else recipe["num_inference_steps"]
    )
    guidance: float = args.guidance if args.guidance is not None else recipe["guidance"]
    height, width = _resolution_for(variant)
    save_path: Path | None = Path(args.save_to) if args.save_to else None

    with watch_weights() as weights:
        flux = _load_flux(variant)
    if _memory_saver_for(variant):
        from mflux.callbacks.instances.memory_saver import MemorySaver

        flux.callbacks.register(_make_memory_saver(flux, MemorySaver))

    stats_summary: dict[str, Any] = {}
    elapsed: float

    if condition == "vanilla":
        elapsed, _ = _generate(
            flux,
            num_inference_steps=num_inference_steps,
            guidance=guidance,
            height=height,
            width=width,
            save_path=save_path,
        )
        print(f"  vanilla rep {rep + 1}: {elapsed:.2f}s", flush=True)
    elif condition == "wrapper_nogate":
        from mlx_teacache import apply_teacache

        with apply_teacache(flux, rel_l1_thresh=0.0) as handle:
            elapsed, _ = _generate(
                flux,
                num_inference_steps=num_inference_steps,
                guidance=guidance,
                height=height,
                width=width,
                save_path=save_path,
            )
            stats_summary = {
                "skipped_count": handle.stats.skipped_count,
                "computed_count": handle.stats.computed_count,
                "rel_l1_thresh_used": 0.0,
                **_streak_telemetry(handle.stats),
            }
        print(
            f"  wrapper_nogate rep {rep + 1}: {elapsed:.2f}s "
            f"(skipped {stats_summary['skipped_count']}/{num_inference_steps})",
            flush=True,
        )
    elif condition == "wrapper":
        from mlx_teacache import apply_teacache

        with apply_teacache(flux) as handle:
            elapsed, _ = _generate(
                flux,
                num_inference_steps=num_inference_steps,
                guidance=guidance,
                height=height,
                width=width,
                save_path=save_path,
            )
            stats_summary = {
                "skipped_count": handle.stats.skipped_count,
                "computed_count": handle.stats.computed_count,
                "rel_l1_thresh_used": handle.rel_l1_thresh,
                **_streak_telemetry(handle.stats),
            }
        print(
            f"  wrapper rep {rep + 1}: {elapsed:.2f}s "
            f"(skipped {stats_summary['skipped_count']}/{num_inference_steps}, "
            f"max streak {stats_summary['max_consecutive_skips']}, pattern {stats_summary['skip_pattern']})",
            flush=True,
        )
    else:
        raise ValueError(f"unknown --condition {condition!r}")

    # One lifetime peak read after the generation: mflux materialises the weights lazily inside it.
    peak = int(mx.get_peak_memory())
    result: dict[str, Any] = {
        "variant": variant,
        "condition": condition,
        "rep": rep,
        "num_inference_steps": num_inference_steps,
        "guidance": guidance,
        "elapsed_s": elapsed,
        "memory_saver": _memory_saver_for(variant),
        **_checkpoint_fields(flux, weights),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        **_memory_fields(peak_bytes=peak, cache_bytes=int(mx.get_cache_memory())),
        "stats_summary": stats_summary,
    }
    print(f"{WORKER_RESULT_SENTINEL}{json.dumps(result)}", flush=True)


def _memory_fields(*, peak_bytes: int, cache_bytes: int) -> dict[str, float]:
    """Schema 4: the process-lifetime peak (weight materialisation included) and the
    cache pool at exit, both in GiB."""
    gib = 1024**3
    return {"peak_memory_gb": peak_bytes / gib, "cache_memory_gb": cache_bytes / gib}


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
    chip = _macos_sysctl("machdep.cpu.brand_string") or platform.processor() or "Apple Silicon"
    ram_bytes_str = _macos_sysctl("hw.memsize")
    ram_gb: int | None = None
    if ram_bytes_str is not None:
        try:
            ram_gb = round(int(ram_bytes_str) / (1024**3))
        except ValueError:
            ram_gb = None
    return {
        "chip": chip,
        "ram_gb": ram_gb,
        "machine": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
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
# finite jobs (e.g. one condition per invocation via --max-chunks) and an
# interruption loses at most the in-flight worker.


def _chunk_path(results_dir: Path, condition: str, rep: int) -> Path:
    return results_dir / f"{condition}_rep{rep}.json"


def _pending_chunks(conditions: list[str], reps: int, results_dir: Path) -> list[tuple[str, int]]:
    """(condition, rep) pairs with no persisted result yet, in run order.

    Rep-outer / condition-inner (A0, B0, C0, A1, B1, C1, ...) so slow host-state
    drift over a multi-hour run lands on every condition alike instead of on
    whichever condition happened to run last."""
    return [
        (condition, rep)
        for rep in range(reps)
        for condition in conditions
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


def _load_chunks(
    conditions: list[str], reps: int, results_dir: Path
) -> dict[str, list[dict[str, Any]]] | None:
    """All persisted worker results keyed by condition (ordered by rep), or None if any is missing."""
    if _pending_chunks(conditions, reps, results_dir):
        return None
    return {
        condition: [
            cast(dict[str, Any], json.loads(_chunk_path(results_dir, condition, rep).read_text()))
            for rep in range(reps)
        ]
        for condition in conditions
    }


def _verify_chunk_recipes(
    conditions: list[str], reps: int, results_dir: Path, *, num_inference_steps: int, guidance: float
) -> None:
    """Refuse to reuse a persisted chunk measured under a different recipe.

    Chunks are keyed by (condition, rep) only, so without this check a re-run
    with another --num-inference-steps / --guidance would silently aggregate
    the old timings under the new report header."""
    expected = {"num_inference_steps": num_inference_steps, "guidance": guidance}
    for condition in conditions:
        for r in range(reps):
            path = _chunk_path(results_dir, condition, r)
            if not path.exists():
                continue
            chunk = json.loads(path.read_text())
            for key, want in expected.items():
                got = chunk.get(key)
                if got is None or float(got) != float(want):
                    raise SystemExit(
                        f"persisted chunk {path} was measured with {key}={got} but this invocation "
                        f"uses {key}={want}; move {results_dir} to the Trash for a fresh measurement"
                    )


def _build_report(
    *,
    all_results: dict[str, list[dict[str, Any]]],
    variant: str,
    num_inference_steps: int,
    guidance: float,
    reps: int,
    three_way: bool,
    bench_dir: Path,
    hardware: dict[str, Any],
    run_start: dict[str, Any],
) -> dict[str, Any]:
    """The schema-4 report from every condition's per-rep chunks: timings, skip
    telemetry, and per-rep memory (the lifetime peak and the cache pool only).
    `generated_at` is the UTC time the report is built; the hardware block carries the
    report-time git reading and, beside it, the reading taken when the run started."""

    def _times(cond: str) -> list[float]:
        return [r["elapsed_s"] for r in all_results[cond]]

    vanilla_med = statistics.median(_times("vanilla"))
    wrapper_med = statistics.median(_times("wrapper"))
    conditions = ["vanilla", "wrapper_nogate", "wrapper"] if three_way else ["vanilla", "wrapper"]
    report: dict[str, Any] = {
        "schema_version": 4,
        "generated_at": datetime.now(UTC).isoformat(),
        "isolation": "subprocess-per-rep",
        "chunk_order": "rep-outer",
        "memory_saver": _memory_saver_for(variant),
        "variant": variant,
        **_report_checkpoint(all_results),
        "num_inference_steps": num_inference_steps,
        "guidance": guidance,
        "prompt": PROMPT,
        "seed": SEED,
        "height": _resolution_for(variant)[0],
        "width": _resolution_for(variant)[1],
        "reps": reps,
        "hardware": {**hardware, **run_start},
        "vanilla_seconds": _times("vanilla"),
        "wrapper_seconds": _times("wrapper"),
        "vanilla_median": vanilla_med,
        "wrapper_median": wrapper_med,
        "speedup_median": vanilla_med / wrapper_med,
        "skipped_counts": [r["stats_summary"].get("skipped_count", 0) for r in all_results["wrapper"]],
        "computed_counts": [r["stats_summary"].get("computed_count", 0) for r in all_results["wrapper"]],
        **_wrapper_streak_arrays(all_results["wrapper"]),
        "bench_images_dir": _images_dir_field(bench_dir),
        "vanilla_peak_memory_gb": [r["peak_memory_gb"] for r in all_results["vanilla"]],
        "wrapper_peak_memory_gb": [r["peak_memory_gb"] for r in all_results["wrapper"]],
        "vanilla_cache_memory_gb": _memory_arrays(all_results["vanilla"], "cache_memory_gb"),
        "wrapper_cache_memory_gb": _memory_arrays(all_results["wrapper"], "cache_memory_gb"),
        "chunk_timestamps": {
            cond: [[r.get("started_at"), r.get("finished_at")] for r in all_results[cond]]
            for cond in conditions
        },
    }
    if three_way:
        nogate_med = statistics.median(_times("wrapper_nogate"))
        report["nogate_seconds"] = _times("wrapper_nogate")
        report["nogate_median"] = nogate_med
        report["compile_avoidance_ratio"] = vanilla_med / nogate_med
        report["gating_ratio"] = nogate_med / wrapper_med
        report["combined_ratio"] = vanilla_med / wrapper_med
        report["nogate_peak_memory_gb"] = [r["peak_memory_gb"] for r in all_results["wrapper_nogate"]]
        report["nogate_cache_memory_gb"] = _memory_arrays(all_results["wrapper_nogate"], "cache_memory_gb")
    return report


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
            "exceeds memory_size minus this (default 4 GiB; on a 32 GB Mac the shipped qwen recipe "
            "clears the resulting 28 GiB ceiling by under 2 GiB)."
        ),
    )

    # Worker-only args.
    parser.add_argument("--condition", help="vanilla / wrapper / wrapper_nogate (worker mode).")
    parser.add_argument("--rep", type=int, default=0, help="Rep index 0-based (worker mode).")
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
            "Three-way mode separates compile-avoidance (A/B) from gating (B/C)."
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
            "Run at most this many pending (condition, rep) chunks this invocation, then exit; "
            "the report is written only once every chunk exists (re-invoke to continue). "
            "With --reps 3, --max-chunks 3 = one condition per invocation. An invocation that "
            "leaves chunks pending exits with status 3."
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
    recipe = _VARIANT_RECIPE[variant]
    num_inference_steps: int = (
        args.num_inference_steps if args.num_inference_steps is not None else recipe["num_inference_steps"]
    )
    guidance: float = args.guidance if args.guidance is not None else recipe["guidance"]
    reps: int = args.reps
    # three_way defaults to None from argparse (store_true + default=None).
    three_way: bool = bool(args.three_way)

    bench_dir = args.images_dir / variant

    conditions = ["vanilla"]
    if three_way:
        conditions.append("wrapper_nogate")
    conditions.append("wrapper")

    results_dir: Path = args.results_dir / variant
    _verify_chunk_recipes(
        conditions, reps, results_dir, num_inference_steps=num_inference_steps, guidance=guidance
    )
    pending = _pending_chunks(conditions, reps, results_dir)
    total_chunks = len(conditions) * reps
    if len(pending) < total_chunks:
        reused = [f"{c}/rep{r}" for c in conditions for r in range(reps) if (c, r) not in pending]
        print(f"\n== RESUMING: reusing {len(reused)}/{total_chunks} persisted chunks from {results_dir} ==")
        for name in reused:
            print(f"   {name}")
    to_run = pending if args.max_chunks is None else pending[: args.max_chunks]
    run_start = _run_start_reading(results_dir, resumed=len(pending) < total_chunks)
    print(f"\n== running {len(to_run)} of {len(pending)} pending chunks (reps={reps}) ==")

    for condition, rep in to_run:
        result = _run_one_worker(
            variant=variant,
            condition=condition,
            rep=rep,
            cap_gb=cap_gb,
            headroom_gib=args.headroom_gib,
            num_inference_steps=num_inference_steps if args.num_inference_steps is not None else None,
            guidance=guidance if args.guidance is not None else None,
            save_to=_image_path_for(bench_dir, condition, rep, three_way=three_way),
        )
        if "aborted" in result:
            written = _persist_abort(results_dir, result)
            print(
                f"\n== ABORTED by the memory watchdog: {result['resident_bytes'] / 1024**3:.2f} GB resident "
                f"> {result['ceiling_bytes'] / 1024**3:.2f} GB ceiling; artifact {written}. "
                "No chunk persisted; re-invoke only after lowering the recipe or the caps. =="
            )
            sys.exit(WATCHDOG_EXIT_CODE)
        written = _persist_chunk(results_dir, result)
        print(f">> chunk persisted: {written}", flush=True)

    loaded = _load_chunks(conditions, reps, results_dir)
    if loaded is None:
        remaining = _pending_chunks(conditions, reps, results_dir)
        print(
            f"\n== PARTIAL: {total_chunks - len(remaining)}/{total_chunks} chunks persisted under "
            f"{results_dir}; {len(remaining)} pending — re-invoke to continue. No report written. =="
        )
        sys.exit(PARTIAL_EXIT_CODE)
    all_results: dict[str, list[dict[str, Any]]] = loaded

    # --- Aggregate ---
    def _times(cond: str) -> list[float]:
        return [r["elapsed_s"] for r in all_results[cond]]

    def _skipped(cond: str) -> list[int]:
        return [r["stats_summary"].get("skipped_count", 0) for r in all_results[cond]]

    def _computed(cond: str) -> list[int]:
        return [r["stats_summary"].get("computed_count", 0) for r in all_results[cond]]

    vanilla_times = _times("vanilla")
    wrapper_times = _times("wrapper")
    vanilla_med = statistics.median(vanilla_times)
    wrapper_med = statistics.median(wrapper_times)
    speedup = vanilla_med / wrapper_med
    skipped_counts = _skipped("wrapper")
    computed_counts = _computed("wrapper")

    print("\n== Summary ==")
    print(f"  variant:             {variant}")
    print("  isolation:           subprocess-per-rep")
    print(f"  num_inference_steps: {num_inference_steps}")
    print(f"  guidance:            {guidance}")
    print(f"  reps:                {reps}")
    print(f"  vanilla median:      {vanilla_med:.2f}s   (all: {[round(x, 2) for x in vanilla_times]})")
    print(f"  wrapper median:      {wrapper_med:.2f}s   (all: {[round(x, 2) for x in wrapper_times]})")
    print(f"  speedup (median):    {speedup:.2f}x")
    print(f"  skipped/computed:    {skipped_counts} / {computed_counts}")

    if three_way:
        nogate_times = _times("wrapper_nogate")
        nogate_med = statistics.median(nogate_times)
        compile_avoidance_ratio = vanilla_med / nogate_med
        gating_ratio = nogate_med / wrapper_med
        combined_ratio = vanilla_med / wrapper_med
        print(
            f"  three-way medians:   vanilla {vanilla_med:.2f}s | no-gate {nogate_med:.2f}s | gated {wrapper_med:.2f}s"
        )
        print(f"  compile-avoidance (vanilla / no-gate): {compile_avoidance_ratio:.2f}x  [v0.4 effect]")
        print(f"  gating          (no-gate / gated):     {gating_ratio:.2f}x  [v0.4.1 effect]")
        print(f"  combined        (vanilla / gated):     {combined_ratio:.2f}x")
        print(f"  bench images:        {bench_dir}/{{vanilla,wrapper_nogate,wrapper_gated}}.png")
    else:
        print(f"  bench images:        {bench_dir}/{{vanilla,wrapper}}.png")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        report_data = _build_report(
            all_results=all_results,
            variant=variant,
            num_inference_steps=num_inference_steps,
            guidance=guidance,
            reps=reps,
            three_way=three_way,
            bench_dir=bench_dir,
            hardware=_detect_hardware(quantize=_VARIANT_QUANTIZE[variant]),
            run_start=run_start,
        )
        args.report.write_text(json.dumps(report_data, indent=2))
        print(f"  report:              {args.report}")


if __name__ == "__main__":
    main()
