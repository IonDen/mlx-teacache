"""COMPARISON.md harness (schema 2): one tennis scene, A = TeaCache off, B = on, per-step taef previews.

Needs mflux 0.20 and mlx-taef installed:

    python scripts/bench_comparison.py --probe --only klein-base-9b          # memory probe (writes no chunk)
    python scripts/bench_comparison.py --only flux1-dev --max-workers 1       # one worker = one condition
    python scripts/bench_comparison.py --only flux1-dev --finalize            # SSIM + contact sheets + report
    python scripts/bench_comparison.py --only flux1-dev --finalize --export-jpg  # also writes the showcase JPGs
    python scripts/bench_comparison.py --only flux1-dev --smoke               # 4 steps at 256x256, throwaway

One worker subprocess per (slug, condition), one generation each. Each worker loads the model in stages and evaluates
the weights and the prompt embeddings before its timers (mflux loads lazily), stamps every step before and after the
taef preview callback, and samples memory per phase. A chunk counts only when its recipe stamp matches and its final
PNG and every preview frame exist. The v1 _artifacts/comparison_report.json is frozen (a published paper links it);
this writes _artifacts/comparison/report.json. The mlx-teacache version and git sha are provenance, not part of the
recipe stamp (an editable install changes them on every commit).
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from _comparison_recipes import Recipe, prompt_for
from _comparison_sheet import frame_paths
from _comparison_steps import medians_by_kind, preview_subtracted_speedup, steady_state_speedup
from _mlx_watchdog import WATCHDOG_EXIT_CODE
from _original_weights import one_weights_record, watch_weights

PARTIAL_EXIT_CODE = 3

REPO = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO / "_artifacts" / "comparison" / "report.json"
CHUNKS_DIR = REPO / "tests" / "_artifacts" / "comparison_chunks_v2"
RAW_ROOT = REPO / "tests" / "_artifacts" / "comparison_raw"
PROBE_DIR = REPO / "tests" / "_artifacts" / "comparison_probe"
SMOKE_ROOT = REPO / "tests" / "_artifacts" / "comparison_smoke"
QUALITY_PROBE_ROOT = REPO / "tests" / "_artifacts" / "quality_probe"
CONDITIONS: tuple[str, ...] = ("a", "b")
WORKER_RESULT_SENTINEL = "::BENCH_RESULT::"
GIB = 1024**3


def chunk_path(chunks_dir: Path, slug: str, condition: str) -> Path:
    return chunks_dir / slug / f"{condition}.json"


def raw_dir_for(raw_root: Path, slug: str) -> Path:
    return raw_root / slug


def frames_dir_for(raw_root: Path, slug: str, condition: str) -> Path:
    return raw_root / slug / "frames" / condition


def quality_probe_dir(root: Path, slug: str, name: str) -> Path:
    return root / slug / name


def quality_probe_record_path(
    root: Path, slug: str, name: str, condition: str, *, aborted: bool = False
) -> Path:
    """Condition A keeps ``record.json`` (the name the A-only probes already use); B gets ``record.b.json``,
    so a TeaCache-on probe sits next to the TeaCache-off one under the same NAME without overwriting it."""
    stem = "record" if condition == "a" else f"record.{condition}"
    return quality_probe_dir(root, slug, name) / f"{stem}{'.aborted' if aborted else ''}.json"


def reset_quality_probe_outputs(
    root: Path, slug: str, name: str, condition: str, *, trash: Path, tag: str
) -> list[Path]:
    """Move one condition's previous probe outputs (final PNG, frames, record, abort record) to the Trash
    (rule F) before a fresh run of that condition; the other condition's files stay where they are."""
    moved: list[Path] = []
    for aborted in (False, True):
        record = quality_probe_record_path(root, slug, name, condition, aborted=aborted)
        if record.exists():
            trash.mkdir(parents=True, exist_ok=True)
            dest = trash / f"quality-probe-{slug}-{name}-{record.stem}-{tag}{record.suffix}"
            shutil.move(str(record), dest)
            moved.append(dest)
    if quality_probe_dir(root, slug, name).exists():
        trash.mkdir(parents=True, exist_ok=True)
        moved += reset_condition_outputs(root, f"{slug}/{name}", condition, trash=trash, tag=tag)
    return moved


def quality_probe_record(
    name: str,
    recipe: Recipe,
    *,
    overrides: dict[str, object],
    result: dict[str, Any],
    versions: dict[str, str],
) -> dict[str, Any]:
    """The JSON record for one quality-probe generation: the resolved recipe (as a stamp, for
    reproducibility), what was overridden, the resolved prompt/negative and whether the negative actually
    reached the model, generation time, and the memory peaks/phases -- everything needed to judge a
    candidate setting without touching chunks, the report, or _artifacts/."""
    from _comparison_models import negative_used_for
    from _comparison_recipes import prompt_for, recipe_stamp

    memory = result["memory"]
    teacache = (
        {
            key: result[key]
            for key in ("rel_l1_thresh", "skipped", "computed", "max_consecutive_skips", "skip_pattern")
        }
        if "rel_l1_thresh" in result
        else None
    )
    return {
        "name": name,
        "slug": recipe.slug,
        "condition": result.get("condition", "a"),
        "teacache": teacache,
        "stamp": recipe_stamp(recipe, versions=versions),
        "overrides": dict(overrides),
        "width": recipe.width,
        "height": recipe.height,
        "steps": recipe.steps,
        "guidance": recipe.guidance,
        "quantize": recipe.quantize,
        **one_weights_record([result]),
        "prompt": prompt_for(recipe),
        "negative_prompt": recipe.negative_prompt,
        "negative_used": negative_used_for(recipe),
        "gate_trace": result.get("gate_trace"),
        "generation_seconds": result["generation_seconds"],
        "peaks": {
            "mlx_peak_load_bytes": result["mlx_peak_load_bytes"],
            "mlx_peak_encode_bytes": result["mlx_peak_encode_bytes"],
            "mlx_peak_generation_bytes": result["mlx_peak_generation_bytes"],
            "peak_resident_bytes": memory["peak_resident_bytes"],
            "peak_footprint_bytes": memory["peak_footprint_bytes"],
        },
        "min_host_free_pct": memory["min_host_free_pct"],
        "memory_phases": memory.get("phases", {}),
    }


def chunk_is_complete(chunks_dir: Path, raw_root: Path, slug: str, condition: str, steps: int) -> bool:
    if not chunk_path(chunks_dir, slug, condition).exists():
        return False
    if not (raw_dir_for(raw_root, slug) / f"{condition}.png").exists():
        return False
    frames = frames_dir_for(raw_root, slug, condition)
    return frames.is_dir() and len(frame_paths(frames)) == steps


def check_chunk_stamp(chunk: dict[str, Any], expected: dict[str, object], path: Path) -> None:
    hint = f"move {path.parent} and the matching raw outputs to the Trash for a fresh measurement"
    stamp = chunk.get("stamp")
    if not isinstance(stamp, dict) or not stamp:
        raise SystemExit(f"{path}: no recipe stamp; {hint}")
    differing = sorted(k for k in set(stamp) | set(expected) if stamp.get(k) != expected.get(k))
    if differing:
        raise SystemExit(f"{path}: measured under a different recipe ({', '.join(differing)}); {hint}")


def plan_conditions(
    chunks_dir: Path, raw_root: Path, slug: str, steps: int, expected: dict[str, object], budget: int
) -> list[str]:
    pending: list[str] = []
    for condition in CONDITIONS:
        if chunk_is_complete(chunks_dir, raw_root, slug, condition, steps):
            path = chunk_path(chunks_dir, slug, condition)
            check_chunk_stamp(json.loads(path.read_text()), expected, path)
        else:
            pending.append(condition)
    return pending if budget < 0 else pending[:budget]


def load_pair(
    chunks_dir: Path, raw_root: Path, slug: str, steps: int, expected: dict[str, object]
) -> tuple[dict[str, Any], dict[str, Any]]:
    pending = [c for c in CONDITIONS if not chunk_is_complete(chunks_dir, raw_root, slug, c, steps)]
    if pending:
        raise SystemExit(f"{slug}: chunks pending {pending}")
    pair = []
    for condition in CONDITIONS:
        path = chunk_path(chunks_dir, slug, condition)
        chunk = cast(dict[str, Any], json.loads(path.read_text()))
        check_chunk_stamp(chunk, expected, path)
        pair.append(chunk)
    a, b = pair
    if (a["width"], a["height"]) != (b["width"], b["height"]):
        raise SystemExit(
            f"{slug}: A and B differ in size ({a['width']}x{a['height']} vs {b['width']}x{b['height']})"
        )
    return a, b


def parse_worker_line(stdout: str) -> dict[str, Any] | None:
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(WORKER_RESULT_SENTINEL):
            payload = cast(dict[str, Any], json.loads(line[len(WORKER_RESULT_SENTINEL) :]))
            if "aborted" in payload:
                return payload
            found = payload
    return found


_SUMMARY_KEYS = (
    "load_seconds",
    "encode_seconds",
    "generation_seconds",
    "mlx_peak_load_bytes",
    "mlx_peak_encode_bytes",
    "mlx_peak_generation_bytes",
    "frames",
    "released_encoders",
    "git_sha",
    "mlx_teacache_version",
)
_B_KEYS = ("rel_l1_thresh", "skipped", "computed", "max_consecutive_skips", "skip_pattern", "decision_kinds")
# mflux only wraps FLUX.2 Klein's and Z-Image's predict step in mx.compile; FLUX.1 and Qwen-Image have no
# compiled predict step at all, so they can never be credited with compile avoidance regardless of chip.
_COMPILED_PREDICT_LOADERS = frozenset({"klein-base-4b", "klein-base-9b", "z-image"})


def condition_summary(result: dict[str, Any], *, is_b: bool) -> dict[str, Any]:
    out = {k: result[k] for k in _SUMMARY_KEYS}
    memory = result["memory"]
    out.update(
        peak_resident_bytes=memory["peak_resident_bytes"],
        peak_footprint_bytes=memory["peak_footprint_bytes"],
        min_host_free_pct=memory["min_host_free_pct"],
        memory_phases=memory.get("phases", {}),
    )
    out["compute_seconds"] = list(result["compute_seconds"])
    out["preview_seconds"] = list(result["preview_seconds"])
    out["preview_seconds_total"] = sum(result["preview_seconds"])
    kinds = result["decision_kinds"] if is_b else ["computed"] * len(result["compute_seconds"])
    out["step_medians"] = medians_by_kind(result["compute_seconds"], kinds)
    if is_b:
        out.update({k: result[k] for k in _B_KEYS})
    return out


def assemble_entry(
    recipe: Recipe,
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    ssim: float,
    provenance: dict[str, str],
    mflux_compiles_on_this_chip: bool,
) -> dict[str, Any]:
    if len(a["compute_seconds"]) != len(b["compute_seconds"]):
        raise ValueError(f"{recipe.slug}: A and B recorded different step counts")
    base = f"_artifacts/comparison/{recipe.slug}"
    return {
        "variant_id": recipe.variant_id,
        "display_name": recipe.display_name,
        "checkpoint": recipe.checkpoint,
        **one_weights_record([a, b]),
        "decoder": recipe.decoder,
        "bench_report": recipe.bench_report,
        "steps": recipe.steps,
        "guidance": recipe.guidance,
        "quantize": recipe.quantize,
        "width": a["width"],
        "height": a["height"],
        "free_encoders": recipe.free_encoders,
        "a_compiled_predict": recipe.loader in _COMPILED_PREDICT_LOADERS and mflux_compiles_on_this_chip,
        "prompt_sha256": a["stamp"]["prompt_sha256"],
        "prompt": prompt_for(recipe),
        "negative_prompt": recipe.negative_prompt,
        "negative_prompt_sha256": a["stamp"].get("negative_prompt_sha256"),
        "a": condition_summary(a, is_b=False),
        "b": condition_summary(b, is_b=True),
        "speedup_wall": a["generation_seconds"] / b["generation_seconds"],
        "speedup_steady": steady_state_speedup(a["compute_seconds"], b["compute_seconds"]),
        "speedup_preview_subtracted": preview_subtracted_speedup(
            a_wall=a["generation_seconds"],
            a_preview=a["preview_seconds"],
            b_wall=b["generation_seconds"],
            b_preview=b["preview_seconds"],
        ),
        "ssim": ssim,
        "provenance": dict(provenance),
        "images": {
            "a": f"{base}/a.jpg",
            "b": f"{base}/b.jpg",
            "steps_a": f"{base}/steps-a.jpg",
            "steps_b": f"{base}/steps-b.jpg",
        },
    }


def merge_entry(
    report: dict[str, Any], slug: str, entry: dict[str, Any], *, generated_at: str
) -> dict[str, Any]:
    out = dict(report)
    out["generated_at"] = generated_at
    out["variants"] = {**report.get("variants", {}), slug: entry}
    return out


def reset_condition_outputs(
    raw_root: Path, slug: str, condition: str, *, trash: Path, tag: str
) -> list[Path]:
    """Move a previous attempt's frames and final PNG to the Trash (rule F) before a worker writes new ones."""
    moved: list[Path] = []
    final = raw_dir_for(raw_root, slug) / f"{condition}.png"
    frames = frames_dir_for(raw_root, slug, condition)
    flat = slug.replace("/", "-")  # a quality probe's nested "<slug>/<name>" must stay one Trash entry
    for path, label in ((final, f"{flat}-{condition}-final"), (frames, f"{flat}-{condition}-frames")):
        if path.exists():
            dest = trash / f"comparison-{label}-{tag}{path.suffix}"
            shutil.move(str(path), dest)
            moved.append(dest)
    return moved


def retire_chunk(path: Path, *, trash: Path, tag: str) -> Path | None:
    """Move a stale chunk JSON out of the way before its worker respawns (rule F: Trash, never rm).

    Without this, a re-run that fails after ``image.save`` can leave an old chunk paired with a fresh image
    and fresh preview frames, so the next successful worker's chunk gets counted complete against stale
    provenance. Returns the Trash destination, or None if there was nothing to move."""
    if not path.exists():
        return None
    trash.mkdir(parents=True, exist_ok=True)
    dest = trash / f"comparison-chunk-{path.parent.name}-{path.stem}-{tag}{path.suffix}"
    shutil.move(str(path), dest)
    return dest


def soft_cap_gb(wired_cap_gb: float, cache_gb: float, working_set_bytes: int) -> float:
    """The advisory soft memory cap: wired_cap_gb + 1 GiB headroom, but never above what the device's
    working set leaves after the cache pool. ``wired_cap_gb + 1`` alone can sit above the working set
    (Z-Image: wired 24 -> soft 25, above a 24.96 GiB working set)."""
    return min(wired_cap_gb + 1, working_set_bytes / GIB - cache_gb)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


_QUALITY_PROBE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def quality_probe_name(text: str) -> str:
    """Argparse ``type=`` for --quality-probe NAME: a plain path segment, never a traversal (``../x``), a
    nested path (``a/b``), or a bare ``.``/``..``/``...`` (a dot-only name still resolves to the current or
    parent directory) that could escape QUALITY_PROBE_ROOT through quality_probe_dir's plain path join."""
    if not _QUALITY_PROBE_NAME_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(
            f"--quality-probe NAME must match {_QUALITY_PROBE_NAME_RE.pattern!r}, got {text!r}"
        )
    return text


def _read_override_file(path: Path, *, label: str) -> str:
    """Read and strip a --prompt-file/--negative-file; refuses one that is empty (or all whitespace) after
    stripping instead of silently applying it as an empty-string override."""
    text = path.read_text().strip()
    if not text:
        raise SystemExit(f"--{label}-file {path}: file is empty")
    return text


def _now_tag() -> str:
    """Second resolution alone lets two retires in the same run (a chunk and its stale .aborted.json
    marker, or two fast test retries) collide on one Trash destination; microseconds make every tag unique."""
    return datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")


def _mlx_teacache_version() -> str:
    """The installed package version. The public comparison page credits this string (through
    docs/_generate_comparison.py's release label), so it stays a package version; the git-describe
    stamp belongs to the bench reports only."""
    import mlx_teacache

    return str(mlx_teacache.__version__)


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {"mflux": version("mflux"), "mlx": version("mlx"), "mlx_taef": version("mlx-taef")}


def _git_sha() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False
    )
    return out.stdout.strip() or "unknown"


def _load_probes(slug: str) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(p.read_text())) for p in sorted(PROBE_DIR.glob(f"{slug}_*x*.json"))
    ]


def _run_generation(
    recipe: Recipe, condition: str, *, raw_root: Path, steps: int, path_slug: str | None = None
) -> dict[str, Any]:
    """One generation with every guard in place; staged load; per-phase memory. Returns the result dict.

    ``path_slug`` overrides ``recipe.slug`` for output-path nesting only (the quality-probe worker nests by
    ``<slug>/<name>`` instead of ``<slug>``); every other use of the recipe is unaffected."""
    import mlx.core as mx
    from _comparison_memory import (
        PeakSampler,
        SamplerError,
        host_free_pct,
        mlx_resident_sampler,
        phys_footprint_bytes,
    )
    from _comparison_models import (
        DENOISER_ATTRS,
        ENCODER_ATTRS,
        assert_prompt_cache_hit,
        evaluate_modules,
        generate_kwargs_for,
        load_model,
        precompute_prompt,
        release_text_encoders,
    )
    from _comparison_recipes import SEED, prompt_for, teacache_kwargs
    from _comparison_steps import decision_kinds, gate_trace, register_stamped_preview, split_steps
    from mlx_taef.integrations.mflux import LivePreviewCallback

    slug = path_slug or recipe.slug
    reset_condition_outputs(raw_root, slug, condition, trash=Path.home() / ".Trash", tag=_now_tag())
    frames_dir = frames_dir_for(raw_root, slug, condition)
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_png = raw_dir_for(raw_root, slug) / f"{condition}.png"
    prompt = prompt_for(recipe)

    sampler = PeakSampler(
        sample_resident=mlx_resident_sampler(),
        sample_footprint=phys_footprint_bytes,
        sample_host_free=host_free_pct,
    )
    sampler.start()
    failed = False
    try:
        # Load: encoders first; the denoiser waits until the encoders are gone where the recipe frees them.
        t0 = time.perf_counter()
        with watch_weights() as weights:
            flux = load_model(recipe)
        evaluate_modules(flux, ENCODER_ATTRS)
        preview = LivePreviewCallback(
            flux=flux,
            variant=recipe.decoder,
            every=1,
            numbered_frames=True,
            save_to=frames_dir / "step.png",
            on_error="raise",
        )
        mx.eval(preview.model.parameters())
        load_seconds = time.perf_counter() - t0
        mlx_peak_load = int(mx.get_peak_memory())
        sampler.end_phase("load")

        # Encode, then free the encoders (where set), then evaluate the transformer and VAE. The denoiser
        # eval is materialization/quantization, not prompt encoding, so its time is folded into
        # load_seconds; encode_seconds covers only precompute_prompt + release_text_encoders. The memory
        # phase boundary stays here (mlx_peak_encode_bytes is still the peak across this whole window).
        mx.reset_peak_memory()
        t1 = time.perf_counter()
        precompute_prompt(flux, recipe, prompt)
        released = release_text_encoders(flux) if recipe.free_encoders else []
        encode_seconds = time.perf_counter() - t1
        t2 = time.perf_counter()
        evaluate_modules(flux, DENOISER_ATTRS)
        load_seconds += time.perf_counter() - t2
        mlx_peak_encode = int(mx.get_peak_memory())
        sampler.end_phase("encode")

        pre, post = register_stamped_preview(flux.callbacks.register, preview)
        handle = None
        if condition == "b":
            from mlx_teacache import apply_teacache
            from mlx_teacache.errors import TeaCacheUncalibratedCheckpointWarning

            with warnings.catch_warnings():
                warnings.simplefilter("error", TeaCacheUncalibratedCheckpointWarning)
                handle = apply_teacache(flux, **teacache_kwargs(recipe))

        mx.clear_cache()  # so load leftovers do not sit in the generation window
        mx.reset_peak_memory()
        gen_start = time.perf_counter()
        image = flux.generate_image(
            prompt=prompt,
            seed=SEED,
            num_inference_steps=steps,
            height=recipe.height,
            width=recipe.width,
            guidance=recipe.guidance,
            **generate_kwargs_for(recipe),
        )
        mx.synchronize()
        generation_seconds = time.perf_counter() - gen_start
        mlx_peak_generation = int(mx.get_peak_memory())
        sampler.end_phase("generation")
    except BaseException:
        failed = True
        raise
    finally:
        if failed:
            # A real error is already propagating; a sampler-teardown failure on top of it must not mask it.
            try:
                sampler.stop()
            except SamplerError as exc:
                print(
                    f"{recipe.slug}/{condition}: memory sampler also failed during teardown: {exc}",
                    file=sys.stderr,
                )
        else:
            memory = sampler.stop()

    assert_prompt_cache_hit(flux, recipe)
    if len(preview.saved_paths) != steps:
        raise RuntimeError(f"expected {steps} preview frames, got {len(preview.saved_paths)}")
    compute, preview_cost = split_steps(gen_start, pre.stamps, post.stamps)
    image.save(path=str(out_png), export_json_metadata=False, overwrite=True)

    result: dict[str, Any] = {
        "condition": condition,
        "width": recipe.width,
        "height": recipe.height,
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "generation_seconds": generation_seconds,
        "compute_seconds": compute,
        "preview_seconds": preview_cost,
        "mlx_peak_load_bytes": mlx_peak_load,
        "mlx_peak_encode_bytes": mlx_peak_encode,
        "mlx_peak_generation_bytes": mlx_peak_generation,
        "memory": memory,
        "frames": len(preview.saved_paths),
        "released_encoders": released,
        **weights.record(),
        "mlx_teacache_version": _mlx_teacache_version(),
    }
    if handle is not None:
        from _bench_telemetry import streak_telemetry

        kinds = decision_kinds(handle.stats.last_generation.decisions, steps)
        telemetry = streak_telemetry(handle.stats)
        result.update(
            rel_l1_thresh=handle.rel_l1_thresh,
            decision_kinds=kinds,
            skipped=kinds.count("skipped"),
            computed=kinds.count("computed"),
            max_consecutive_skips=telemetry["max_consecutive_skips"],
            skip_pattern=telemetry["skip_pattern"],
            gate_trace=gate_trace(handle.stats.last_generation.decisions, steps),
        )
        handle.restore()
    return result


def _install_guards(recipe: Recipe, label: str) -> None:
    import mlx.core as mx
    from _mlx_caps import install_caps
    from _mlx_watchdog import arm_mlx_watchdog

    working_set_bytes = int(mx.device_info()["max_recommended_working_set_size"])
    soft_gb = soft_cap_gb(recipe.wired_cap_gb, recipe.cache_gb, working_set_bytes)
    wired_b, soft_b, cache_b = install_caps(
        wired_gb=recipe.wired_cap_gb, soft_gb=soft_gb, cache_gb=recipe.cache_gb
    )
    print(
        f"  [worker] {label}: caps wired={wired_b / GIB:.2f} soft={soft_b / GIB:.2f} cache={cache_b / GIB:.2f} GiB",
        flush=True,
    )

    def _on_abort(payload: dict[str, int]) -> None:
        line = json.dumps({"aborted": "active-memory watchdog", "label": label, **payload})
        print(f"{WORKER_RESULT_SENTINEL}{line}", flush=True)

    arm_mlx_watchdog(on_abort=_on_abort, headroom_gib=4.0)


def _smoke_recipe(recipe: Recipe) -> Recipe:
    from dataclasses import replace

    # 4, not 2: TeaCache always computes the first and last step (skip_first_n_steps=1 +
    # skip_last_n_steps=1), so 2 steps leave nothing outside that always-computed window and
    # condition B raises InvalidStepWindowError.
    return replace(recipe, steps=4, width=256, height=256, free_encoders=True)


def _worker_main(args: argparse.Namespace) -> None:
    from _comparison_recipes import recipe_for, recipe_stamp, with_resolution

    if args.quality_probe:
        _quality_probe_worker(args)
        return

    recipe = with_resolution(recipe_for(args.only), args.width, args.height)
    if args.smoke:
        recipe = _smoke_recipe(recipe)
    raw_root = SMOKE_ROOT if args.smoke else (PROBE_DIR / "raw" if args.probe else RAW_ROOT)
    _install_guards(recipe, f"{recipe.slug}/{args.condition}")
    steps = 3 if args.probe else recipe.steps
    result = _run_generation(recipe, args.condition, raw_root=raw_root, steps=steps)
    result["stamp"] = recipe_stamp(recipe, versions=_versions())
    result["git_sha"] = _git_sha()
    print(f"{WORKER_RESULT_SENTINEL}{json.dumps(result)}", flush=True)


def _probe_overrides(args: argparse.Namespace) -> dict[str, object]:
    """Only the overrides the caller actually gave, keyed the way ``apply_overrides`` expects. Prompt and
    negative prompt are read (and stripped) from their files here rather than round-tripped through argv."""
    return {
        k: v
        for k, v in {
            "width": args.width,
            "height": args.height,
            "guidance": args.guidance,
            "quantize": args.quantize,
            "rel_l1_thresh": args.rel_l1_thresh,
            "prompt": _read_override_file(args.prompt_file, label="prompt") if args.prompt_file else None,
            "negative_prompt": (
                _read_override_file(args.negative_file, label="negative") if args.negative_file else None
            ),
        }.items()
        if v is not None
    }


def _quality_probe_worker(args: argparse.Namespace) -> None:
    """(internal, --worker --quality-probe) One generation of --condition (A, or B with TeaCache on) with the
    given overrides; writes that condition's final PNG, preview frames and JSON record under
    QUALITY_PROBE_ROOT/<slug>/<name>/, leaving the other condition's files alone. Touches no chunk, no
    report, no _artifacts/."""
    from _comparison_recipes import apply_overrides, recipe_for

    name = args.quality_probe
    overrides = _probe_overrides(args)
    recipe = apply_overrides(recipe_for(args.only), **overrides)
    condition = args.condition
    reset_quality_probe_outputs(
        QUALITY_PROBE_ROOT, recipe.slug, name, condition, trash=Path.home() / ".Trash", tag=_now_tag()
    )
    _install_guards(recipe, f"{recipe.slug}/quality-probe/{name}/{condition}")
    result = _run_generation(
        recipe, condition, raw_root=QUALITY_PROBE_ROOT, steps=recipe.steps, path_slug=f"{recipe.slug}/{name}"
    )
    record = quality_probe_record(name, recipe, overrides=overrides, result=result, versions=_versions())
    quality_probe_record_path(QUALITY_PROBE_ROOT, recipe.slug, name, condition).write_text(
        json.dumps(record, indent=2)
    )
    print(f"{WORKER_RESULT_SENTINEL}{json.dumps(record)}", flush=True)


def _stream_worker(cmd: list[str]) -> tuple[int, str]:
    """Run a worker subprocess; stream its output live (heavy-runs monitoring) while collecting it."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    lines: list[str] = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, text=True, env=env) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
        returncode = proc.wait()
    return returncode, "".join(lines)


def _run_worker(cmd: list[str], label: str) -> dict[str, Any]:
    """Spawn one worker subprocess, stream its output, and return its parsed result -- the ``aborted``
    payload if the memory watchdog fired, otherwise the worker's own result dict. A worker killed by macOS's
    GPU watchdog (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) exits by SIGABRT with no parseable
    result line -- ``-signal.SIGABRT`` direct from ``subprocess``, or ``128 + signal.SIGABRT`` if a shell
    reported it -- and that is recorded as an abort too, not thrown away as a bare RuntimeError. Raises on
    any other failure (non-zero exit with no parseable result line)."""
    returncode, out = _stream_worker(cmd)
    payload = parse_worker_line(out)
    if payload is not None and "aborted" in payload:
        return payload
    if payload is None and returncode in (-signal.SIGABRT, 128 + signal.SIGABRT):
        return {
            "aborted": "SIGABRT (likely the macOS GPU time limit: Impacting Interactivity)",
            "label": label,
            "returncode": returncode,
        }
    if returncode == WATCHDOG_EXIT_CODE:
        raise RuntimeError(f"worker {label} was ABORTED by the memory watchdog but emitted no abort payload")
    if returncode != 0 or payload is None:
        raise RuntimeError(f"worker {label} failed: exit {returncode}")
    return payload


def _spawn(recipe: Recipe, condition: str, *, probe: bool, smoke: bool) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--only",
        recipe.slug,
        "--condition",
        condition,
        "--width",
        str(recipe.width),
        "--height",
        str(recipe.height),
    ]
    cmd += ["--probe"] if probe else []
    cmd += ["--smoke"] if smoke else []
    print(
        f"\n>> worker {recipe.slug}/{condition} {recipe.width}x{recipe.height}{' probe' if probe else ''}",
        flush=True,
    )
    return _run_worker(cmd, f"{recipe.slug}/{condition}")


def _quality_probe(
    args: argparse.Namespace, *, run_worker: Callable[[list[str], str], dict[str, Any]] | None = None
) -> int:
    """Top-level --quality-probe NAME --only <slug>: forward only the overrides the caller actually gave to
    ONE worker of --condition (prompt/negative as file paths, so the worker re-reads them itself instead of
    round-tripping arbitrary text through argv). The worker applies them with apply_overrides.

    A watchdog abort is recorded the same way ``_orchestrate`` records a chunk abort: the payload is written
    to that condition's ``quality_probe_record_path(..., aborted=True)`` and exit code 4 is returned -- never a bare
    ``RuntimeError`` that throws the measurement away with no artifact."""
    from _comparison_models import _NO_NEGATIVE_ROUTE_LOADERS
    from _comparison_recipes import recipe_for

    worker_fn = run_worker or _run_worker
    label = f"{args.only}/{args.quality_probe}/{args.condition}"
    if args.negative_file is not None and recipe_for(args.only).loader in _NO_NEGATIVE_ROUTE_LOADERS:
        raise SystemExit(f"{label}: {args.only} has no negative-prompt route (FLUX.1/Krea)")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--quality-probe",
        args.quality_probe,
        "--only",
        args.only,
        "--condition",
        args.condition,
    ]
    for flag, value in (
        ("--width", args.width),
        ("--height", args.height),
        ("--guidance", args.guidance),
        ("--quantize", args.quantize),
        ("--rel-l1-thresh", args.rel_l1_thresh),
    ):
        if value is not None:
            cmd += [flag, str(value)]
    if args.prompt_file is not None:
        cmd += ["--prompt-file", str(args.prompt_file)]
    if args.negative_file is not None:
        cmd += ["--negative-file", str(args.negative_file)]
    print(f"\n>> quality-probe {label}", flush=True)
    result = worker_fn(cmd, label)
    if "aborted" in result:
        abort_path = quality_probe_record_path(
            QUALITY_PROBE_ROOT, args.only, args.quality_probe, args.condition, aborted=True
        )
        abort_path.parent.mkdir(parents=True, exist_ok=True)
        abort_path.write_text(json.dumps(result, indent=2))
        print(f"== ABORTED ({result['aborted']}) on quality-probe {label}; nothing persisted ==", flush=True)
        return 4
    return 0


def merge_probe_results(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge condition A and B's raw probe measurements into one worst-case reading.

    A 3-step probe of condition A alone never sees B's cached TeaCache residuals, which measurably add
    0.5-0.8 GiB on top of everything A holds. So the probe records the worse side per field -- the higher
    peak, the higher footprint, the lower host-free floor -- and an abort on either side fails the whole
    probe, the same as an A-only abort always has."""
    if "aborted" in a:
        return a
    if "aborted" in b:
        return b
    return {
        **one_weights_record([a, b]),
        "mlx_peak_load_bytes": max(a["mlx_peak_load_bytes"], b["mlx_peak_load_bytes"]),
        "mlx_peak_encode_bytes": max(a["mlx_peak_encode_bytes"], b["mlx_peak_encode_bytes"]),
        "mlx_peak_generation_bytes": max(a["mlx_peak_generation_bytes"], b["mlx_peak_generation_bytes"]),
        "memory": {
            "peak_footprint_bytes": max(
                a["memory"]["peak_footprint_bytes"], b["memory"]["peak_footprint_bytes"]
            ),
            "min_host_free_pct": min(a["memory"]["min_host_free_pct"], b["memory"]["min_host_free_pct"]),
        },
    }


def probe_record_from_worker(
    recipe: Recipe, result: dict[str, Any], *, working_set_bytes: int, versions: dict[str, str]
) -> dict[str, Any]:
    """Map a worker's raw result (or an ``aborted`` payload) onto ``probe_record``'s inputs: the three MLX
    phase peaks, the host free-memory floor, and the OS process footprint mlx-guard actually kills on."""
    from _comparison_recipes import probe_record

    if "aborted" in result:
        return probe_record(
            recipe,
            phase_peaks={},
            min_host_free_pct=None,
            working_set_bytes=working_set_bytes,
            versions=versions,
            aborted=str(result["aborted"]),
        )
    memory = result["memory"]
    record = probe_record(
        recipe,
        phase_peaks={
            "load": result["mlx_peak_load_bytes"],
            "encode": result["mlx_peak_encode_bytes"],
            "generation": result["mlx_peak_generation_bytes"],
        },
        min_host_free_pct=memory["min_host_free_pct"],
        working_set_bytes=working_set_bytes,
        versions=versions,
        peak_footprint_bytes=memory["peak_footprint_bytes"],
    )
    record["memory"] = memory
    record.update(one_weights_record([result]))
    return record


def _probe(slug: str, *, fallback: bool) -> int:
    """3-step probe of BOTH conditions: B holds cached TeaCache residuals on top of everything A holds
    (+0.5-0.8 GiB measured), so judging the probe on A alone misses B's worse memory. The record gates on
    whichever condition peaked higher (``merge_probe_results``); an abort on either side fails it."""
    import mlx.core as mx
    from _comparison_recipes import WORKING_SET_BYTES_DEFAULT, recipe_for, with_resolution

    base = recipe_for(slug)
    if base.fallback is None:
        raise SystemExit(f"{slug} has no fallback and needs no probe")
    recipe = with_resolution(base, *base.fallback) if fallback else base
    working_set = int(mx.device_info().get("max_recommended_working_set_size", WORKING_SET_BYTES_DEFAULT))
    result_a = _spawn(recipe, "a", probe=True, smoke=False)
    result_b = _spawn(recipe, "b", probe=True, smoke=False)
    merged = merge_probe_results(result_a, result_b)
    record = probe_record_from_worker(recipe, merged, working_set_bytes=working_set, versions=_versions())
    _write_probe(record)
    print(f"probe {slug} {recipe.width}x{recipe.height}: pass={record['pass']}", flush=True)
    return 0  # a failed probe is a measurement, not a failure; resolve_resolution acts on it


def _write_probe(record: dict[str, Any]) -> None:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    (PROBE_DIR / f"{record['slug']}_{record['width']}x{record['height']}.json").write_text(
        json.dumps(record, indent=2)
    )


def _probe_failed(slug: str, *, fallback: bool, reason: str) -> None:
    """Hand-record a probe killed from outside (mlx-guard kills the whole group, so no record was written)."""
    from _comparison_recipes import WORKING_SET_BYTES_DEFAULT, probe_record, recipe_for, with_resolution

    base = recipe_for(slug)
    recipe = with_resolution(base, *base.fallback) if fallback and base.fallback else base
    _write_probe(
        probe_record(
            recipe,
            phase_peaks={},
            min_host_free_pct=None,
            working_set_bytes=WORKING_SET_BYTES_DEFAULT,
            versions=_versions(),
            aborted=reason,
        )
    )


def _resolved(slug: str, *, smoke: bool) -> Recipe:
    from _comparison_recipes import recipe_for, resolve_resolution

    if smoke:
        return _smoke_recipe(recipe_for(slug))
    return resolve_resolution(recipe_for(slug), _load_probes(slug), versions=_versions())


def _orchestrate(
    slug: str,
    *,
    budget: int,
    smoke: bool,
    spawn: Callable[..., dict[str, Any]] | None = None,
    trash: Path | None = None,
    chunks_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> int:
    from _comparison_recipes import recipe_stamp

    spawn_fn = spawn or _spawn
    trash_dir = trash if trash is not None else (Path.home() / ".Trash")
    recipe = _resolved(slug, smoke=smoke)
    chunks = chunks_dir if chunks_dir is not None else (SMOKE_ROOT / "chunks" if smoke else CHUNKS_DIR)
    raw_root = raw_dir if raw_dir is not None else (SMOKE_ROOT if smoke else RAW_ROOT)
    expected = recipe_stamp(recipe, versions=_versions())
    for condition in plan_conditions(chunks, raw_root, slug, recipe.steps, expected, budget):
        path = chunk_path(chunks, slug, condition)
        retire_chunk(path, trash=trash_dir, tag=_now_tag())
        retire_chunk(path.with_suffix(".aborted.json"), trash=trash_dir, tag=_now_tag())
        result = spawn_fn(recipe, condition, probe=False, smoke=smoke)
        if "aborted" in result:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".aborted.json").write_text(json.dumps(result, indent=2))
            print(f"== ABORTED ({result['aborted']}) on {slug}/{condition}; nothing persisted ==", flush=True)
            return 4
        check_chunk_stamp(result, expected, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(path)
        print(f"  chunk persisted: {path}", flush=True)
    remaining = plan_conditions(chunks, raw_root, slug, recipe.steps, expected, -1)
    return PARTIAL_EXIT_CODE if remaining else 0


def _finalize(slug: str, *, export_jpg: bool = False) -> None:
    """Both chunks done → SSIM on the raw PNGs, contact sheets, report entry, render check.

    ``export_jpg`` additionally converts the four raw PNGs to the JPGs COMPARISON.md and the per-model
    pages actually link — off by default so a routine re-finalize (step L) does not touch the committed,
    already-optimised JPGs; pass it only when regenerating the showcase images themselves."""
    import numpy as np
    from _comparison_recipes import recipe_stamp
    from _comparison_sheet import build_contact_sheet, export_jpgs
    from PIL import Image
    from skimage.metrics import structural_similarity

    recipe = _resolved(slug, smoke=False)
    a, b = load_pair(CHUNKS_DIR, RAW_ROOT, slug, recipe.steps, recipe_stamp(recipe, versions=_versions()))
    if a["git_sha"] != b["git_sha"]:
        print(f"  warning: A ran at {a['git_sha']}, B at {b['git_sha']}", flush=True)
    raw = raw_dir_for(RAW_ROOT, slug)
    with Image.open(raw / "a.png") as ia, Image.open(raw / "b.png") as ib:
        ssim = float(
            structural_similarity(
                np.asarray(ia.convert("RGB")), np.asarray(ib.convert("RGB")), channel_axis=2, data_range=255
            )
        )
    for cond, kinds in (("a", ["computed"] * recipe.steps), ("b", b["decision_kinds"])):
        build_contact_sheet(frame_paths(frames_dir_for(RAW_ROOT, slug, cond)), kinds).save(
            raw / f"steps-{cond}.png"
        )
    if export_jpg:
        export_jpgs(raw, REPO / "_artifacts" / "comparison" / slug)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    provenance = {
        "generated_at": generated_at,
        "git_sha_a": a["git_sha"],
        "git_sha_b": b["git_sha"],
        "mlx_teacache_version": a["mlx_teacache_version"],
        **{k: str(v) for k, v in a["stamp"].items() if k.startswith("version_")},
    }
    header = _report_header()
    entry = assemble_entry(
        recipe,
        a,
        b,
        ssim=ssim,
        provenance=provenance,
        mflux_compiles_on_this_chip=header["mflux_compiles_on_this_chip"],
    )
    report: dict[str, Any] = (
        json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {"schema_version": 2, "variants": {}}
    )
    report.pop("mflux_compiles_predict", None)  # pre-rename key; header below always supplies the new one
    report = {**merge_entry(report, slug, entry, generated_at=generated_at), **header}
    sys.path.insert(0, str(REPO / "docs"))
    import _generate_comparison

    _generate_comparison.render_blocks(report)  # fails loudly if the page cannot render this entry
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(
        f"{slug}: ssim={ssim:.4f} wall={entry['speedup_wall']:.2f}x steady={entry['speedup_steady']:.2f}x "
        f"preview-subtracted={entry['speedup_preview_subtracted']:.2f}x -> {REPORT_PATH}",
        flush=True,
    )


def _report_header() -> dict[str, Any]:
    import platform

    from _comparison_recipes import PROMPT, QWEN_PROMPT_SUFFIX, SEED
    from mflux.utils.apple_silicon import AppleSiliconUtil

    def sysctl(key: str) -> str:
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "schema_version": 2,
        "prompt": PROMPT,
        "qwen_prompt_suffix": QWEN_PROMPT_SUFFIX,
        "seed": SEED,
        "protocol": "one cold generation per condition in its own process; weights and prompt embeddings evaluated "
        "before the clock; taef preview decoded every step",
        # mflux mx.compiles the FLUX.2 Klein / Z-Image predict step on every chip except M1/M2 (which
        # AppleSiliconUtil treats as eager). One flag for the whole run; assemble_entry AND-gates it with
        # whether the model itself has a compiled predict step at all (per-entry ``a_compiled_predict``).
        "mflux_compiles_on_this_chip": not AppleSiliconUtil.is_m1_or_m2(),
        "hardware": {
            "chip": sysctl("machdep.cpu.brand_string"),
            "ram_gb": round(int(sysctl("hw.memsize") or 0) / GIB),
            "os": f"macOS {platform.mac_ver()[0]}",
            "python": platform.python_version(),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    from _comparison_recipes import RECIPES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true", help="(internal) run one condition in this process")
    ap.add_argument("--only", required=True, choices=[r.slug for r in RECIPES])
    ap.add_argument("--condition", choices=CONDITIONS, default="a")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    # --probe / --smoke / --finalize / --quality-probe are different run modes for the same --only slug and
    # never make sense combined; mutually exclusive so a typo'd command line is refused instead of running
    # whichever mode happens to be checked first.
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--probe",
        action="store_true",
        help="3-step memory probe of conditions A and B, gated on the worse; writes no chunk",
    )
    ap.add_argument(
        "--fallback", action="store_true", help="with --probe / --probe-failed: the fallback size"
    )
    ap.add_argument(
        "--probe-failed", action="store_true", help="record a probe killed from outside as failed"
    )
    ap.add_argument("--reason", default="killed by mlx-guard")
    ap.add_argument("--max-workers", type=positive_int, default=None)
    mode.add_argument("--finalize", action="store_true", help="SSIM + contact sheets + report entry")
    ap.add_argument(
        "--export-jpg",
        action="store_true",
        help="with --finalize: also write the showcase JPGs to _artifacts/comparison/<slug>/",
    )
    mode.add_argument(
        "--smoke", action="store_true", help="4 steps at 256x256 into tests/_artifacts/comparison_smoke"
    )
    mode.add_argument(
        "--quality-probe",
        metavar="NAME",
        type=quality_probe_name,
        default=None,
        help="one-off generation (condition A, or B with --condition b) to compare a candidate setting; writes "
        "tests/_artifacts/quality_probe/<slug>/NAME/ only -- no chunk, no report, no _artifacts/",
    )
    ap.add_argument("--guidance", type=float, default=None, help="with --quality-probe: override guidance")
    ap.add_argument(
        "--quantize",
        type=int,
        choices=(3, 4, 5, 6, 8),
        default=None,
        help="with --quality-probe: override quantize bits",
    )
    ap.add_argument(
        "--rel-l1-thresh",
        type=float,
        default=None,
        help="with --quality-probe --condition b: TeaCache threshold instead of the variant default",
    )
    ap.add_argument("--prompt-file", type=Path, default=None, help="with --quality-probe: prompt text file")
    ap.add_argument(
        "--negative-file", type=Path, default=None, help="with --quality-probe: negative-prompt text file"
    )
    return ap


_PROBE_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("guidance", "--guidance"),
    ("quantize", "--quantize"),
    ("rel_l1_thresh", "--rel-l1-thresh"),
    ("prompt_file", "--prompt-file"),
    ("negative_file", "--negative-file"),
)


def probe_only_flags_misused(args: argparse.Namespace) -> list[str]:
    """Flags that only make sense with --quality-probe (a candidate-setting override), given without it --
    they silently do nothing, since there is no condition-B apply_teacache call outside a quality probe to
    feed them to."""
    if args.quality_probe is not None:
        return []
    return [flag for attr, flag in _PROBE_ONLY_FLAGS if getattr(args, attr) is not None]


def rel_l1_thresh_needs_condition_b(args: argparse.Namespace) -> bool:
    """True when --rel-l1-thresh is given for condition A, which never applies TeaCache, so the threshold
    could never take effect there."""
    return args.rel_l1_thresh is not None and args.condition == "a"


def _parse_and_validate(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    misused = probe_only_flags_misused(args)
    if misused:
        parser.error(f"{', '.join(misused)} requires --quality-probe")
    if rel_l1_thresh_needs_condition_b(args):
        parser.error("--rel-l1-thresh requires --condition b (condition A never applies TeaCache)")
    return args


def main() -> None:
    args = _parse_and_validate()
    if args.worker:
        _worker_main(args)
        return
    if args.probe_failed:
        _probe_failed(args.only, fallback=args.fallback, reason=args.reason)
        return
    if args.probe:
        raise SystemExit(_probe(args.only, fallback=args.fallback))
    if args.finalize:
        _finalize(args.only, export_jpg=args.export_jpg)
        return
    if args.quality_probe:
        raise SystemExit(_quality_probe(args))
    budget = args.max_workers if args.max_workers is not None else -1
    raise SystemExit(_orchestrate(args.only, budget=budget, smoke=args.smoke))


if __name__ == "__main__":
    main()
