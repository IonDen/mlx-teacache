"""The run order, the step-skipping limit and the counts behind a ``bench_speedup.py`` report."""

import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _bench_recipe as br  # noqa: E402

from mlx_teacache._kernel.stats import StepDecision, TeaCacheStats  # noqa: E402

# ----- the condition order -----


@pytest.mark.parametrize(
    ("rep", "order"), [(0, "ABC"), (1, "BCA"), (2, "CAB"), (3, "ABC")], ids=["rep0", "rep1", "rep2", "rep3"]
)
def test_three_conditions_take_turns_going_first(rep: int, order: str) -> None:
    """Bug: vanilla runs first in every rep, or the rotation goes the other way (CAB in rep 1)."""
    assert "".join(br.rotated(["A", "B", "C"], rep)) == order


@pytest.mark.parametrize(("rep", "order"), [(0, "AB"), (1, "BA"), (2, "AB")], ids=["rep0", "rep1", "rep2"])
def test_two_conditions_swap_places(rep: int, order: str) -> None:
    """Bug: the rotation is written for three conditions, so rep 2 of a two-way run is wrong."""
    assert "".join(br.rotated(["A", "B"], rep)) == order


def test_the_sequence_run_is_read_from_the_start_times() -> None:
    """Bug: the report prints the planned order, or sorts the times as text, which another UTC offset breaks."""
    chunks = {
        "vanilla": [
            {"rep": 0, "started_at": "2026-12-26T10:00:02+00:00"},
            {"rep": 1, "started_at": "2026-12-26T09:59:59.900000+00:00"},
        ],
        "wrapper": [
            {"rep": 0, "started_at": "2026-12-26T10:00:01.500000+00:00"},
            {"rep": 1, "started_at": "2026-12-26T12:00:00.100000+02:00"},
        ],
    }
    assert br.sequence_run(chunks) == ["vanilla/rep1", "wrapper/rep1", "wrapper/rep0", "vanilla/rep0"]


# ----- the limit that the skipped steps set -----


@pytest.mark.parametrize(
    ("steps", "skipped", "limit"),
    [(25, 6, 1.3158), (28, 10, 1.5556), (50, 0, 1.0), (4, 2, 2.0)],
    ids=["FLUX.1-dev", "Krea", "nothing skipped", "half skipped"],
)
def test_skip_limit_is_steps_over_steps_that_were_computed(steps: int, skipped: int, limit: float) -> None:
    """Bug: the limit is steps / skipped, or counts the skipped steps on top."""
    assert br.skip_limit(steps, skipped) == pytest.approx(limit, abs=5e-5)


# ----- the counts of the timed generation -----


def _run(stats: TeaCacheStats, kinds: list[str]) -> None:
    for i, kind in enumerate(kinds):
        stats.record(
            StepDecision(step_idx=i, timestep=0.5, rel_l1=0.1, accumulated_distance=0.1, decision=kind)  # type: ignore[arg-type]
        )
    stats.finalize_last_generation(num_inference_steps=len(kinds), cfg_was_active=False)


def test_counts_are_those_of_the_last_generation_only() -> None:
    """Bug: the handle's running totals are recorded, so the warm-up's steps are added to the timed ones."""
    stats = TeaCacheStats()
    _run(stats, ["forced", "computed", "forced"])
    _run(stats, ["forced", "computed", "skipped", "skipped", "computed", "forced"])
    assert br.last_generation_counts(stats, generations=2) == {"skipped_count": 2, "computed_count": 2}


def test_counts_are_refused_when_the_timed_generation_left_none() -> None:
    """Bug: the timed generation's record was discarded and the warm-up's counts are written in its place."""
    stats = TeaCacheStats()
    _run(stats, ["forced", "computed", "forced"])
    with pytest.raises(RuntimeError, match="1 of 2 generations"):
        br.last_generation_counts(stats, generations=2)


# ----- what one invocation runs, and which runs came right after a pause -----


@pytest.mark.parametrize(
    ("asked", "conditions", "valid"),
    [(1, 3, 3), (2, 3, 3), (3, 3, 3), (4, 3, 6), (1, 2, 2), (2, 2, 2), (3, 2, 4), (0, 3, 3), (-3, 3, 3)],
)
def test_the_next_valid_split_is_a_whole_number_of_reps(asked: int, conditions: int, valid: int) -> None:
    """Bugs: 4 of 3 conditions is rounded down to 3; 0 or a negative number passes as a multiple."""
    assert br.whole_rep_chunks(asked, conditions=conditions) == valid


_THREE = ["A", "B", "C"]
_REP1, _REP2 = [("B", 1), ("C", 1), ("A", 1)], [("C", 2), ("A", 2), ("B", 2)]


@pytest.mark.parametrize(
    ("pending", "max_chunks", "runs"),
    [
        ([*_REP1, *_REP2], 3, _REP1),
        ([*_REP1, *_REP2], None, [*_REP1, *_REP2]),
        ([("C", 0), *_REP1, *_REP2], 3, [("C", 0), *_REP1]),
        ([("C", 0)], 3, [("C", 0)]),
        ([*_REP1, ("B", 2)], 3, [("B", 2), *_REP1]),
    ],
    ids=[
        "whole reps",
        "no limit",
        "a rep is left unfinished",
        "only the rest of a rep",
        "a later rep is begun",
    ],
)
def test_an_invocation_ends_after_a_whole_rep(
    pending: list[tuple[str, int]], max_chunks: int | None, runs: list[tuple[str, int]]
) -> None:
    """Bug: the rest of an interrupted rep counts towards the limit, so every later invocation stops inside a rep."""
    assert br.invocation_chunks(pending, conditions=3, max_chunks=max_chunks) == runs


def _started(*runs: tuple[str, int, int, str]) -> dict[str, list[dict[str, object]]]:
    """Chunks from (condition, rep, minute it started, invocation)."""
    chunks: dict[str, list[dict[str, object]]] = {}
    for condition, rep, minute, invocation in runs:
        at = f"2026-12-26T10:{minute:02d}:00+00:00"
        chunks.setdefault(condition, []).append(
            {"rep": rep, "started_at": at, "invocation_started_at": invocation}
        )
    return chunks


def test_the_first_run_of_every_invocation_is_named() -> None:
    """Bug: the planned order is taken for the real one, or only the first invocation is looked at."""
    chunks = _started(("A", 0, 1, "x"), ("A", 1, 30, "y"), ("B", 0, 2, "x"), ("B", 1, 20, "y"))
    assert br.first_in_invocation(chunks) == ["A/rep0", "B/rep1"]


@pytest.mark.parametrize(
    ("firsts", "uneven"),
    [
        (["A/rep0"], False),
        (["A/rep0", "B/rep1", "C/rep2"], False),
        (["A/rep0", "A/rep1", "B/rep1"], True),
        (["A/rep0", "A/rep3", "B/rep1", "C/rep2"], False),
        (["C/rep0", "C/rep1"], True),
    ],
    ids=["one invocation", "one each", "twice against never", "once more often", "only one arm"],
)
def test_an_arm_that_often_came_first_is_noticed(firsts: list[str], uneven: bool) -> None:
    """Bugs: an arm that never came first is left out of the comparison; one more start already counts as uneven."""
    assert br.uneven_starts(firsts, _THREE) is uneven


# ----- the medians against the means -----


def _drift(first: float, step: float) -> dict[str, list[float]]:
    """Seconds per condition when nine equal runs in the order ABC BCA CAB each take ``step`` longer."""
    a, b, c = (0, 5, 7), (1, 3, 8), (2, 4, 6)
    return {name: [first + step * i for i in runs] for name, runs in zip("ABC", (a, b, c), strict=True)}


def test_equal_runs_on_a_drifting_machine_have_equal_means_but_not_equal_medians() -> None:
    """Bugs: the ratio of the means is worked out from the medians, or is the mean of the ratios."""
    seconds = _drift(100.0, 1.0)
    a_over_b = br.speedup_ratios(seconds["A"], seconds["B"])
    a_over_c = br.speedup_ratios(seconds["A"], seconds["C"])
    assert (a_over_b["median"], a_over_c["median"]) == (105 / 103, 105 / 104)
    assert (a_over_b["mean"], a_over_c["mean"]) == (1.0, 1.0)
    assert a_over_b["per_rep"] == [100 / 101, 105 / 103, 107 / 108]


@pytest.mark.parametrize(
    ("median", "mean", "sensitive"),
    [(1.019, 1.0, False), (1.021, 1.0, True), (0.981, 1.0, False), (0.979, 1.0, True)]
    + [(1.525, 1.5, False), (0.515, 0.5, True)],
)
def test_a_ratio_is_order_sensitive_from_two_percent(median: float, mean: float, sensitive: bool) -> None:
    """Bugs: only a median above the mean is noticed; the difference is absolute instead of relative; another limit."""
    assert br.order_sensitive({"median": median, "mean": mean, "per_rep": []}) is sensitive


# ----- the system's paging counters -----

_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     1002.
"Translation faults":                     1340409449.
Pageins:                                    22147967.
Pageouts:                                      19064.
Swapins:                                    85089161.
Swapouts:                                   86287096.
"""


def test_the_paging_counters_are_read_from_vm_stat() -> None:
    """Bug: Swapins or Pageins is read instead."""
    assert br.paging_counters(_VM_STAT) == {"swapouts": 86287096, "pageouts": 19064}


@pytest.mark.parametrize("text", ["", "Swapouts:\nPageouts: many.\n"], ids=["nothing", "no number"])
def test_a_counter_that_cannot_be_read_is_unknown(text: str) -> None:
    """Bug: an unreadable counter is written as 0, which says that nothing was swapped."""
    assert br.paging_counters(text) == {"swapouts": None, "pageouts": None}


def test_paging_during_a_run_is_the_difference_of_two_readings() -> None:
    """Bugs: the counter since the last restart is recorded; an unknown reading becomes a number, or stops the run."""
    before = {"swapouts": 100, "pageouts": 3}
    assert br.paging_between(before, {"swapouts": 107, "pageouts": 3}) == {"swapouts": 7, "pageouts": 0}
    assert br.paging_between(before, {"swapouts": 107, "pageouts": None}) == {"swapouts": 7, "pageouts": None}
    assert br.paging_between({**before, "swapouts": None}, before) == {"swapouts": None, "pageouts": 0}


# ----- the recipe a chunk was measured under -----

_RECIPE = br.BenchRecipe(
    run_name="klein-base-9b-portrait",
    loader="klein-base-9b",
    prompt="a portrait",
    seed=42,
    height=1024,
    width=768,
    steps=50,
    guidance=4.0,
    quantize=4,
    free_encoders=True,
)


def test_the_stamp_holds_everything_that_changes_a_timing() -> None:
    """Bug: a field is left out of the stamp, so a resumed run mixes chunks that differ in it."""
    assert br.recipe_stamp(_RECIPE) == {
        "schema_version": 5,
        "prompt": "a portrait",
        "seed": 42,
        "height": 1024,
        "width": 768,
        "num_inference_steps": 50,
        "guidance": 4.0,
        "quantize": 4,
        "encoders_released": True,
    }


# ----- the code a chunk was measured with -----

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _imported_scripts(name: str) -> set[str]:
    """The files of scripts/ that ``name`` imports, at the top or inside a function."""
    tree = ast.parse((_SCRIPTS / name).read_text())
    nodes = list(ast.walk(tree))
    modules = {node.module for node in nodes if isinstance(node, ast.ImportFrom) and node.module}
    modules |= {alias.name for node in nodes if isinstance(node, ast.Import) for alias in node.names}
    return {f"{module}.py" for module in modules if (_SCRIPTS / f"{module}.py").exists()}


def test_the_harness_files_are_the_bench_and_every_script_it_imports() -> None:
    """Bug: the bench gets a new helper that is not listed, so a change in it does not count as a code change."""
    found, todo = set(), {"bench_speedup.py"}
    while todo:
        found |= todo
        todo = set().union(*map(_imported_scripts, todo)) - found
    assert set(br.HARNESS_FILES) == found


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    files = [
        *["src/mlx_teacache/api.py", "src/mlx_teacache/_version.py", "src/mlx_teacache/_kernel/gate.py"],
        *["docs/calibration.md", "scripts/calibrate_qwen.py", "CHANGELOG.md"],
        *[f"scripts/{name}" for name in br.HARNESS_FILES],
    ]
    for file in files:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {file}\n")
    return tmp_path


@pytest.mark.parametrize(
    "changed",
    ["src/mlx_teacache/_kernel/gate.py", "scripts/bench_speedup.py", "scripts/_comparison_models.py"],
)
def test_the_digest_changes_with_the_code_that_is_measured(checkout: Path, changed: str) -> None:
    """Bug: only the top folder of src/, or only the main script, is read."""
    before = br.code_digest(checkout)
    (checkout / changed).write_text("x = 1\n")
    assert br.code_digest(checkout) != before


def test_the_digest_changes_when_a_source_file_is_renamed(checkout: Path) -> None:
    """Bug: only the contents are read, so a module moved to another name counts as no change."""
    before = br.code_digest(checkout)
    (checkout / "src/mlx_teacache/api.py").rename(checkout / "src/mlx_teacache/apj.py")
    assert br.code_digest(checkout) != before


@pytest.mark.parametrize(
    "changed",
    ["docs/calibration.md", "CHANGELOG.md", "scripts/calibrate_qwen.py", "src/mlx_teacache/_version.py"],
)
def test_the_digest_ignores_what_no_measurement_reads(checkout: Path, changed: str) -> None:
    """Bug: a docs commit throws away the chunks, directly or through the generated file that holds the version."""
    before = br.code_digest(checkout)
    (checkout / changed).write_text("x = 1\n")
    assert br.code_digest(checkout) == before
