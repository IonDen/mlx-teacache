"""What one ``bench_speedup.py`` run measures, in which order, and how far its ratios can be trusted.

Pure: no mlx and no mflux import, so the orchestrator and the tests use it without a model."""

import hashlib
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# The version of both the chunk files and the report. Raise it when a change makes old timings incomparable.
SCHEMA_VERSION = 5

# bench_speedup.py and every script it imports, directly or not.
HARNESS_FILES = (
    "_bench_recipe.py",
    "_bench_telemetry.py",
    "_comparison_models.py",
    "_comparison_recipes.py",
    "_memory_cap_hints.py",
    "_mlx_caps.py",
    "_mlx_watchdog.py",
    "_original_weights.py",
    "_qwen_config.py",
    "bench_speedup.py",
    "validate_klein_base_9b.py",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchRecipe:
    """One variant's generation. The fields the helpers in ``_comparison_models`` read are named as in its Recipe."""

    run_name: str  # the results and images folder
    loader: str
    prompt: str
    seed: int
    height: int
    width: int
    steps: int
    guidance: float
    quantize: int
    free_encoders: bool
    negative_prompt: str | None = None

    @property
    def slug(self) -> str:
        return self.run_name


def recipe_stamp(recipe: BenchRecipe) -> dict[str, Any]:
    """The fields every chunk of one report must share, written into each chunk."""
    return {
        "schema_version": SCHEMA_VERSION,
        "prompt": recipe.prompt,
        "seed": recipe.seed,
        "height": recipe.height,
        "width": recipe.width,
        "num_inference_steps": recipe.steps,
        "guidance": recipe.guidance,
        "quantize": recipe.quantize,
        "encoders_released": recipe.free_encoders,
    }


def code_digest(repo_root: Path) -> str:
    """One hash over the code that is measured: src/ and the harness's own files, uncommitted edits included.

    The generated ``_version.py`` is left out: it changes with every commit, a docs commit too."""
    source = sorted(p for p in (repo_root / "src").rglob("*.py") if p.name != "_version.py")
    digest = hashlib.sha256()
    for path in [*source, *(repo_root / "scripts" / name for name in HARNESS_FILES)]:
        digest.update(path.relative_to(repo_root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def rotated(conditions: Sequence[str], rep: int) -> list[str]:
    """The conditions in the order rep ``rep`` runs them: ABC, BCA, CAB, then ABC again (two conditions: AB, BA)."""
    first = rep % len(conditions)
    return [*conditions[first:], *conditions[:first]]


def whole_rep_chunks(max_chunks: int, *, conditions: int) -> int:
    """The smallest number of chunks that is not below ``max_chunks`` and makes one or more whole reps."""
    return max(1, -(-max_chunks // conditions)) * conditions


def invocation_chunks(
    pending: Sequence[tuple[str, int]], *, conditions: int, max_chunks: int | None
) -> list[tuple[str, int]]:
    """The (condition, rep) chunks this invocation runs, so that it ends after a whole rep.

    What is left of a rep already begun comes first and is not counted; then ``max_chunks`` chunks of whole reps."""
    left = Counter(rep for _, rep in pending)
    begun = [chunk for chunk in pending if left[chunk[1]] < conditions]
    whole = [chunk for chunk in pending if left[chunk[1]] == conditions]
    return [*begun, *whole[:max_chunks]]


def sequence_run(chunks: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """``condition/repN`` in the order the workers really started."""
    started = [
        (datetime.fromisoformat(chunk["started_at"]), f"{condition}/rep{chunk['rep']}")
        for condition, results in chunks.items()
        for chunk in results
    ]
    return [name for _, name in sorted(started)]


def first_in_invocation(chunks: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """``condition/repN`` of the first run of every invocation. It came after a pause, on a machine that may have
    cooled or freed memory in the meantime."""
    invocation = {
        f"{condition}/rep{chunk['rep']}": chunk["invocation_started_at"]
        for condition, results in chunks.items()
        for chunk in results
    }
    firsts: dict[str, str] = {}
    for name in sequence_run(chunks):
        firsts.setdefault(invocation[name], name)
    return list(firsts.values())


def uneven_starts(firsts: Sequence[str], conditions: Sequence[str]) -> bool:
    """Whether one condition came first in an invocation more than one time oftener than another."""
    counts = Counter(name.split("/")[0] for name in firsts)
    times = [counts[condition] for condition in conditions]
    return max(times) - min(times) > 1


def speedup_ratios(baseline: Sequence[float], faster: Sequence[float]) -> dict[str, Any]:
    """One speedup in three ways: of the medians, of the means and of every rep.

    The rotation gives every condition the same mean place in the run, not the same median place, so a machine that
    slows down steadily moves the ratio of the medians and leaves that of the means alone."""
    return {
        "median": statistics.median(baseline) / statistics.median(faster),
        "mean": statistics.mean(baseline) / statistics.mean(faster),
        "per_rep": [one / other for one, other in zip(baseline, faster, strict=True)],
    }


# How far the ratio of the medians may be from that of the means before the report calls it order-sensitive.
_ORDER_TOLERANCE = 0.02


def order_sensitive(ratios: Mapping[str, Any]) -> bool:
    """Whether the ratio of the medians and that of the means differ by more than 2 %."""
    return bool(abs(ratios["median"] / ratios["mean"] - 1) > _ORDER_TOLERANCE)


def paging_counters(vm_stat: str) -> dict[str, int | None]:
    """The pages swapped and paged out since the last restart, from ``vm_stat``'s output. None where it has none."""
    lines = (line.partition(":") for line in vm_stat.splitlines())
    counts = {name.strip().lower(): value.strip().rstrip(".") for name, _, value in lines}
    return {
        key: int(counts[key]) if counts.get(key, "").isdigit() else None for key in ("swapouts", "pageouts")
    }


def paging_between(
    before: Mapping[str, int | None], after: Mapping[str, int | None]
) -> dict[str, int | None]:
    """How far each counter rose between two readings, None where one of them is unknown."""

    def rise(first: int | None, last: int | None) -> int | None:
        return None if first is None or last is None else last - first

    return {key: rise(first, after[key]) for key, first in before.items()}


def skip_limit(steps: int, skipped: float) -> float:
    """The speedup from skipping ``skipped`` of ``steps`` steps when every step costs the same.

    Steps need not cost the same, so a larger ratio is a reason to look at the run, not a proof that it is wrong; and
    a smaller one does not prove it right."""
    return steps / (steps - skipped)


def last_generation_counts(stats: Any, *, generations: int) -> dict[str, int]:
    """What the gate decided in the handle's last generation (``stats.skipped_count`` adds up all of them).

    As in ``TeaCacheStats``, the steps the window forces at both ends are computed too but are in neither count, because
    the gate does not decide them. So the full computations are the steps minus ``skipped_count``, not
    ``computed_count``. ``generations`` is how many the handle must have recorded: when mlx-teacache discarded the last
    record, the one before it is not the answer."""
    if stats.generations != generations:
        raise RuntimeError(f"TeaCache recorded {stats.generations} of {generations} generations")
    kinds = Counter(decision.decision for decision in stats.last_generation.decisions)
    return {"skipped_count": kinds["skipped"], "computed_count": kinds["computed"]}
