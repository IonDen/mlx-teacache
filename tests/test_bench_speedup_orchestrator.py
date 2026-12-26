"""``bench_speedup.py`` as it is invoked, with a stand-in for the worker subprocess: order, resume, folders, exits."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _bench_recipe as br  # noqa: E402
import bench_speedup as bs  # noqa: E402

_CHECKPOINT = {
    "model_name": "org/model",
    "base_model": None,
    "weights_repo": "org/model",
    "model_revision": "a" * 40,
}


_MEASURED_WITH = {
    "mflux_version": "0.25.0",
    "mlx_version": "0.32.5",
    "git_commit": "c" * 40,
    "code_digest": "d" * 64,
    "os": "Darwin 27.3.0",
    "chip": "Apple M1 Max",
    "physical_memory_bytes": 32 * 1024**3,
}
_GIB = 1024**3


def _limits(variant: str, cap_gb: int | None) -> dict[str, int]:
    """What a worker installs on a 32 GB M1 Max, whose recommended working set is taken as 25 GiB."""
    cap = cap_gb or {"klein-base-9b": 24}.get(variant, 22)
    wired = min((cap - 2) * _GIB, int(25 * _GIB * 0.85))
    return {"wired_limit_bytes": wired, "soft_limit_bytes": cap * _GIB, "cache_limit_bytes": 2 * _GIB}


class _Workers:
    """Answers each spawned worker from its command line, as the worker itself parses it, and remembers it.
    ``installed`` is what this machine measures with; a test changes it to stand for an upgrade or a commit."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.real_run = subprocess.run
        self.spawned: list[Any] = []
        self.abort_at: int | None = None
        self.installed: dict[str, Any] = dict(_MEASURED_WITH)
        self.after_chunk: dict[int, dict[str, Any]] = {}
        self.elapsed: dict[str, float] = {}
        self.drift = 0.0  # seconds every run takes longer than the one before it
        self.overrides: dict[int, dict[str, Any]] = {}  # what the first, second, ... chunk says instead

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--worker" not in cmd:
            return self.real_run(cmd, **kwargs)
        with self.monkeypatch.context() as patch:
            patch.setattr(sys, "argv", cmd[1:])
            patch.setattr(bs, "_worker_main", self.spawned.append)
            bs.main()
        args = self.spawned[-1]
        chunk = {"variant": args.variant, "condition": args.condition, "rep": args.rep}
        if self.abort_at == len(self.spawned):
            aborted = {"aborted": "watchdog", **chunk, "resident_bytes": 29 * 1024**3, "ceiling_bytes": 1}
            return subprocess.CompletedProcess(cmd, 4, stdout=self._line(aborted), stderr="")
        recipe = bs._recipe_for(
            args.variant,
            portrait=args.portrait,
            num_inference_steps=args.num_inference_steps,
            guidance=args.guidance,
        )
        chunk |= {
            **br.recipe_stamp(recipe),
            **_CHECKPOINT,
            **self.installed,
            **_limits(args.variant, args.cap_gb),
            "elapsed_s": self.elapsed.get(args.condition, 10.0) + self.drift * (len(self.spawned) - 1),
            "load_seconds": 1.0,
            "encode_seconds": 1.0,
            "warmup_seconds": 1.0,
            "peak_memory_gb": 1.0,
            "generation_peak_memory_gb": 1.0,
            "cache_memory_gb": 1.0,
            "swapouts": 0,
            "pageouts": 0,
            "image": args.save_to,
            "started_at": f"2026-12-26T10:00:{len(self.spawned):02d}+00:00",
            "finished_at": f"2026-12-26T10:00:{len(self.spawned):02d}+00:00",
            "stats_summary": {
                "skipped_count": 0,
                "computed_count": 23,
                "rel_l1_thresh_used": {"klein-base-9b": 0.17}.get(args.variant, 0.2),
            }
            if args.condition != "vanilla"
            else {},
            **self.overrides.get(len(self.spawned), {}),
        }
        self.installed |= self.after_chunk.get(len(self.spawned), {})
        return subprocess.CompletedProcess(cmd, 0, stdout=self._line(chunk), stderr="")

    @staticmethod
    def _line(payload: dict[str, Any]) -> str:
        return f"{bs.WORKER_RESULT_SENTINEL}{json.dumps(payload)}\n"

    @property
    def names(self) -> list[str]:
        return [f"{a.condition}/rep{a.rep}" for a in self.spawned]


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> _Workers:
    fake = _Workers(monkeypatch)
    working_set = {"max_recommended_working_set_size": 25 * _GIB}
    monkeypatch.setattr(
        mx, "device_info", lambda: {**working_set, "memory_size": fake.installed["physical_memory_bytes"]}
    )
    monkeypatch.setattr(bs, "_os_release", lambda: fake.installed["os"], raising=False)
    monkeypatch.setattr(bs, "_chip", lambda: fake.installed["chip"], raising=False)
    monkeypatch.setattr(bs.subprocess, "run", fake)
    monkeypatch.setattr(bs, "_mflux_version", lambda: fake.installed["mflux_version"])
    monkeypatch.setattr(bs, "mlx_version", lambda: fake.installed["mlx_version"])
    monkeypatch.setattr(bs, "code_digest", lambda _root: fake.installed["code_digest"], raising=False)
    revision = {"git_dirty": False, "git_dirty_files": []}
    monkeypatch.setattr(
        bs, "_git_revision", lambda _cwd: {"git_commit": fake.installed["git_commit"], **revision}
    )
    return fake


def _bench(monkeypatch: pytest.MonkeyPatch, tmp: Path, *args: str) -> None:
    folders = ["--results-dir", str(tmp / "chunks"), "--images-dir", str(tmp / "images")]
    monkeypatch.setattr(sys, "argv", ["bench_speedup.py", *folders, *args])
    bs.main()


_THREE_WAY = [
    *["vanilla/rep0", "wrapper_nogate/rep0", "wrapper/rep0"],
    *["wrapper_nogate/rep1", "wrapper/rep1", "vanilla/rep1"],
    *["wrapper/rep2", "vanilla/rep2", "wrapper_nogate/rep2"],
]


def test_a_run_split_by_max_chunks_keeps_the_rotation(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bugs: each invocation starts the rotation over, so the order depends on where the run was split; the report does
    not say which runs came after a pause."""
    bench = ["--variant", "flux1-dev", "--three-way", "--report", str(tmp_path / "report.json")]
    for _ in range(2):
        with pytest.raises(SystemExit) as partial:
            _bench(monkeypatch, tmp_path, *bench, "--max-chunks", "3")
        assert partial.value.code == 3
        assert not (tmp_path / "report.json").exists()
    _bench(monkeypatch, tmp_path, *bench, "--max-chunks", "3")
    assert workers.names == _THREE_WAY
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["schema_version"] == 5
    assert report["chunk_sequence"] == _THREE_WAY
    assert report["first_in_invocation"] == ["vanilla/rep0", "wrapper_nogate/rep1", "wrapper/rep2"]
    assert report["uneven_invocation_starts"] is False


@pytest.mark.parametrize(
    ("three_way", "asked", "valid"),
    [(["--three-way"], "2", "3"), (["--three-way"], "4", "6"), ([], "1", "2"), ([], "0", "2")],
)
def test_a_split_inside_a_rep_is_refused(
    workers: _Workers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    three_way: list[str],
    asked: str,
    valid: str,
) -> None:
    """Bug: --max-chunks 2 on a three-way run lets every gated run start an invocation, on a machine that cooled."""
    with pytest.raises(SystemExit) as refused:
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", *three_way, "--max-chunks", asked)
    assert refused.value.code == 2
    assert f"--max-chunks {valid}" in capsys.readouterr().err
    assert workers.spawned == []


def test_a_resume_finishes_the_interrupted_rep_before_it_counts(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bugs: the rest of the interrupted rep uses up the limit, so the invocation ends inside the next one; a chunk does
    not say in which invocation it was measured."""
    bench = ["--variant", "flux1-dev", "--three-way", "--max-chunks", "3"]
    workers.abort_at = 2
    with pytest.raises(SystemExit):
        _bench(monkeypatch, tmp_path, *bench)
    workers.spawned.clear()
    workers.abort_at = None
    with pytest.raises(SystemExit) as partial:
        _bench(monkeypatch, tmp_path, *bench)
    assert partial.value.code == 3
    assert workers.names == _THREE_WAY[1:6]
    chunks = [json.loads(p.read_text()) for p in (tmp_path / "chunks" / "flux1-dev").glob("*_rep?.json")]
    invocations = {f"{c['condition']}/rep{c['rep']}": c["invocation_started_at"] for c in chunks}
    first = invocations.pop("vanilla/rep0")
    (second,) = set(invocations.values())
    assert datetime.fromisoformat(first) < datetime.fromisoformat(second)


def test_the_summary_says_when_one_arm_often_came_after_a_pause(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: a run that was interrupted before nearly every gated run is reported like one that was not."""
    bench = ["--variant", "flux1-dev", "--three-way", "--report", str(tmp_path / "report.json")]
    _bench(monkeypatch, tmp_path, *bench)
    assert "UNEVEN STARTS" not in capsys.readouterr().out
    for i, name in enumerate(_THREE_WAY):
        condition, rep = name.split("/rep")
        hour = 10 + sum(i >= gated for gated in (2, 4, 6))  # a new invocation at each of the three gated runs
        _edit(
            tmp_path / "chunks" / "flux1-dev" / f"{condition}_rep{rep}.json",
            invocation_started_at=f"2026-12-26T{hour}:00:00+00:00",
        )
    _bench(monkeypatch, tmp_path, *bench)
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "UNEVEN STARTS" in line]
    assert "vanilla 1, no-gate 0, gated 3" in line
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["first_in_invocation"] == ["vanilla/rep0", "wrapper/rep0", "wrapper/rep1", "wrapper/rep2"]
    assert report["uneven_invocation_starts"] is True


@pytest.mark.parametrize(
    ("drift", "medians", "sensitive"),
    [(1.0, (105.0, 103.0, 104.0), []), (2.0, (110.0, 106.0, 108.0), ["vanilla_over_nogate"])],
    ids=["1 s per run", "2 s per run"],
)
def test_a_machine_that_slows_down_shows_beside_the_medians(
    workers: _Workers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    drift: float,
    medians: tuple[float, float, float],
    sensitive: list[str],
) -> None:
    """Bugs: nine equal runs, each a little slower than the one before, are reported as a speedup and nothing says so;
    the means replace the medians as the headline."""
    workers.elapsed = dict.fromkeys(("vanilla", "wrapper_nogate", "wrapper"), 100.0)
    workers.drift = drift
    path = tmp_path / "report.json"
    _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--three-way", "--report", str(path))
    report = json.loads(path.read_text())
    assert (report["vanilla_median"], report["nogate_median"], report["wrapper_median"]) == medians
    assert report["speedup_median"] == medians[0] / medians[2]
    pairs = ("vanilla_over_gated", "nogate_over_gated", "vanilla_over_nogate")
    assert report["ratios_of_means"] == dict.fromkeys(pairs, 1.0)
    first, last = 100.0, 100.0 + 2 * drift  # vanilla and gated of rep 0
    assert report["ratios_per_rep"]["vanilla_over_gated"][0] == first / last
    assert [len(report["ratios_per_rep"][pair]) for pair in pairs] == [3, 3, 3]
    assert report["order_sensitive"] is bool(sensitive)
    assert report["order_sensitive_ratios"] == sensitive
    out = capsys.readouterr().out
    assert ("ORDER SENSITIVE: vanilla / no-gate is 1.038x by the medians and 1.000x by" in out) is bool(
        sensitive
    )


@pytest.mark.parametrize(
    ("args", "balanced"),
    [([], False), (["--reps", "4"], True), (["--three-way"], True), (["--three-way", "--reps", "2"], False)],
)
def test_the_report_says_whether_every_arm_went_first_equally_often(
    workers: _Workers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    balanced: bool,
) -> None:
    """Bug: the default two-way run, AB BA AB, passes as balanced because it has three reps."""
    path = tmp_path / "report.json"
    _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", *args, "--report", str(path))
    assert json.loads(path.read_text())["order_balanced"] is balanced
    assert ("not balanced" in capsys.readouterr().out) is not balanced


def test_the_summary_names_the_runs_the_system_swapped_in(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: swapping during one arm stays in its chunk; a counter nobody could read passes as no swapping."""
    bench = ["--variant", "flux1-dev", "--reps", "2"]
    _bench(monkeypatch, tmp_path / "calm", *bench)
    assert "swapouts while timed: none" in capsys.readouterr().out
    workers.spawned.clear()
    workers.overrides = {2: {"swapouts": 12, "pageouts": 5}, 3: {"swapouts": None, "pageouts": None}}
    path = tmp_path / "report.json"
    _bench(monkeypatch, tmp_path, *bench, "--report", str(path))
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "swapouts while timed" in line]
    assert "wrapper/rep0 (12 pages)" in line and "wrapper/rep1 (unknown)" in line and "vanilla" not in line
    report = json.loads(path.read_text())
    assert (report["vanilla_swapouts"], report["wrapper_swapouts"]) == ([0, 0], [12, None])
    assert (report["vanilla_pageouts"], report["wrapper_pageouts"]) == ([0, 0], [5, None])


def test_the_report_names_the_images_its_chunks_wrote(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: a finished run is reported again with another --images-dir, and the report names a folder nothing was
    written to; a run without an image gets one."""
    monkeypatch.setattr(bs, "REPO_ROOT", tmp_path)
    path = tmp_path / "report.json"
    bench = ["--variant", "flux1-dev", "--reps", "1", "--report", str(path)]
    workers.overrides = {2: {"image": None}}
    _bench(monkeypatch, tmp_path, *bench)
    capsys.readouterr()
    _bench(monkeypatch, tmp_path, *bench, "--images-dir", str(tmp_path / "elsewhere"))
    report = json.loads(path.read_text())
    assert report["bench_images"] == {"vanilla": "images/flux1-dev/vanilla.png", "wrapper": None}
    assert "bench_images_dir" not in report
    out = capsys.readouterr().out
    assert str(tmp_path / "images" / "flux1-dev" / "vanilla.png") in out and "elsewhere" not in out


def test_a_watchdog_abort_exits_4_and_keeps_no_chunk(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: an aborted worker counts as a result, or the orchestrator goes on to the next chunk; the hint suggests to
    resume with other caps, which is then refused."""
    workers.abort_at = 2
    with pytest.raises(SystemExit) as aborted:
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert aborted.value.code == 4
    folder = tmp_path / "chunks" / "flux1-dev"
    hint = capsys.readouterr().out
    assert "need a fresh set" in hint and f"move {folder} to the Trash" in hint
    written = sorted(path.name for path in folder.iterdir())
    assert written == ["run_start.json", "vanilla_rep0.json", "wrapper_rep0.aborted.json"]


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 4},
        {"height": 1024},
        {"prompt": "a green apple"},
        {"num_inference_steps": 20},
        {"guidance": 1.0},
        {"encoders_released": True},
        {"model_revision": "b" * 40},
        {"weights_repo": "org/copy"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_a_chunk_of_another_recipe_is_refused_before_anything_runs(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: dict[str, Any]
) -> None:
    """Bug: the mismatch surfaces when the report is built, hours after the new chunks were started."""
    with pytest.raises(SystemExit):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--max-chunks", "2")
    changed = tmp_path / "chunks" / "flux1-dev" / "wrapper_rep0.json"
    changed.write_text(json.dumps({**json.loads(changed.read_text()), **change}))
    workers.spawned.clear()
    with pytest.raises(SystemExit, match=str(next(iter(change)))):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []


@pytest.mark.parametrize(
    ("key", "other"),
    [("variant", "klein-4b"), ("condition", "vanilla"), ("rep", 1)],
    ids=lambda value: str(value),
)
def test_a_chunk_that_is_not_what_its_file_name_says_is_refused(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, other: Any
) -> None:
    """Bug: a chunk copied over another counts the same seconds twice, or gives plain mflux the time of a gated run."""
    folder = _two_chunks(monkeypatch, tmp_path, workers)
    _edit(folder / "wrapper_rep0.json", **{key: other})
    with pytest.raises(SystemExit, match=f"wrapper_rep0.json.*{key}={other!r}"):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []


def test_a_chunk_measured_under_another_recipe_in_this_very_run_is_not_reported(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: the recipe is compared only before the first worker, so what the workers of this run did is not checked."""
    workers.overrides = {2: {"encoders_released": True}}
    path = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="wrapper_rep0.json.*encoders_released=True"):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--reps", "1", "--report", str(path))
    assert not path.exists()


def test_the_summary_says_what_the_limit_and_the_counts_mean(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: the limit reads as one no run can pass; the gate's 23 decisions read as all steps that were computed."""
    _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--reps", "1")
    lines = capsys.readouterr().out.splitlines()
    (limit,) = [line for line in lines if "limit from skipping" in line]
    (counts,) = [line for line in lines if "[0] / [23]" in line]
    assert "every step costs the same" in limit
    assert "gate" in counts and "without the forced steps" in counts


def test_every_later_worker_is_told_which_weights_to_expect(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: a worker that reads another commit than the persisted chunks is found out only by the report."""
    with pytest.raises(SystemExit):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--max-chunks", "2")
    with pytest.raises(SystemExit):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--max-chunks", "2")
    told = [args.expect_checkpoint and json.loads(args.expect_checkpoint) for args in workers.spawned]
    assert told == [None, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT]


def test_a_portrait_run_has_its_own_folders_and_reaches_the_worker(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: the option stops at the orchestrator, or its chunks and images land in the 512x512 run's folder."""
    bench = ["--variant", "klein-base-9b", "--portrait", "--reps", "1", "--report", str(tmp_path / "r.json")]
    _bench(monkeypatch, tmp_path, *bench)
    assert [args.portrait for args in workers.spawned] == [True, True]
    images = tmp_path / "images" / "klein-base-9b-portrait"
    assert [args.save_to for args in workers.spawned] == [
        str(images / "vanilla.png"),
        str(images / "wrapper.png"),
    ]
    assert [path.name for path in (tmp_path / "chunks").iterdir()] == ["klein-base-9b-portrait"]
    report = json.loads((tmp_path / "r.json").read_text())
    assert (report["variant"], report["height"], report["width"]) == ("klein-base-9b", 1024, 768)


def test_the_portrait_recipe_is_refused_for_other_variants(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: a variant nobody sized for 1024x768 starts loading."""
    with pytest.raises(SystemExit) as refused:
        _bench(monkeypatch, tmp_path, "--variant", "qwen", "--portrait")
    assert refused.value.code == 2
    assert "--portrait" in capsys.readouterr().err
    assert workers.spawned == []


# No step is skipped, so the limit is 1.0 and a baseline that takes 11 s against 10 s is above it.
@pytest.mark.parametrize(
    ("variant", "slow", "named", "compilation"),
    [
        ("flux1-dev", ["vanilla"], "vanilla / gated is", False),
        ("klein-4b", ["vanilla"], "vanilla / gated is", True),
        ("z-image", ["vanilla"], "vanilla / gated is", True),
        ("klein-4b", ["wrapper_nogate"], "no-gate / gated is", False),
        ("klein-4b", ["vanilla", "wrapper_nogate"], "vanilla / gated and no-gate / gated are", False),
    ],
)
def test_the_summary_names_the_speedup_that_cannot_come_from_skipping(
    workers: _Workers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    variant: str,
    slow: list[str],
    named: str,
    compilation: bool,
) -> None:
    """Bugs: the flag is only in the JSON; it does not say which ratio is too large; a sound FLUX.2 Klein or Z-Image
    run, where only plain mflux compiles its predict step, reads as a broken one; or that excuse is given to FLUX.1, or
    to a no-gate ratio, where compilation cannot be the cause."""
    bench = ["--variant", variant, "--three-way", "--reps", "1"]
    _bench(monkeypatch, tmp_path / "level", *bench)
    assert "ABOVE" not in capsys.readouterr().out
    workers.elapsed = dict.fromkeys(slow, 11.0)
    _bench(monkeypatch, tmp_path / "slow", *bench)
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "ABOVE THE LIMIT" in line]
    assert f"ABOVE THE LIMIT: {named} larger" in line
    assert "every step costs the same" in line and "not a proof" in line
    assert ("compile" in line) is compilation


# ----- the libraries and the code the chunks were measured with -----


def _two_chunks(monkeypatch: pytest.MonkeyPatch, tmp: Path, workers: _Workers) -> Path:
    """vanilla/rep0 and wrapper/rep0 of a two-way FLUX.1-dev run, measured with _MEASURED_WITH."""
    with pytest.raises(SystemExit) as partial:
        _bench(monkeypatch, tmp, "--variant", "flux1-dev", "--max-chunks", "2")
    assert partial.value.code == 3
    workers.spawned.clear()
    return tmp / "chunks" / "flux1-dev"


def _edit(chunk: Path, **changes: Any) -> None:
    chunk.write_text(json.dumps({**json.loads(chunk.read_text()), **changes}))


@pytest.mark.parametrize(
    ("key", "new"),
    [
        *[("mflux_version", "0.26.0"), ("mlx_version", "0.33.0"), ("code_digest", "e" * 64)],
        *[("os", "Darwin 28.0.0"), ("chip", "Apple M5 Max"), ("physical_memory_bytes", 64 * _GIB)],
    ],
)
def test_chunks_of_another_version_are_refused_before_a_new_one_runs(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, new: Any
) -> None:
    """Bug: a library, the code or the OS changes between two sittings and the report mixes both without a word."""
    folder = _two_chunks(monkeypatch, tmp_path, workers)
    workers.installed[key] = new
    with pytest.raises(SystemExit) as refused:
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []
    message = str(refused.value)
    assert f"{key}={_MEASURED_WITH[key]!r}" in message and f"{key}={new!r}" in message
    assert str(folder / "vanilla_rep0.json") in message and "to the Trash" in message


def test_chunks_measured_under_other_memory_caps_are_refused(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: a run is resumed with a lower --cap-gb and its timings are mixed with those under the first caps."""
    folder = _two_chunks(monkeypatch, tmp_path, workers)
    with pytest.raises(SystemExit) as refused:
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--cap-gb", "18")
    assert workers.spawned == []
    message = str(refused.value)
    assert f"wired_limit_bytes={20 * _GIB}" in message and f"wired_limit_bytes={16 * _GIB}" in message
    assert f"move {folder} to the Trash" in message


@pytest.mark.parametrize("variant", ["flux1-dev", "klein-base-9b", "klein-4b"])
@pytest.mark.parametrize("cap", [[], ["--cap-gb", "18"]], ids=["the variant's caps", "--cap-gb"])
def test_a_run_resumed_with_the_same_arguments_goes_on(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: str, cap: list[str]
) -> None:
    """Bug: the limits worked out before a worker starts are not the ones it installs (the variant's own cap, the clamp
    to the device), so a plain resume is refused."""
    bench = ["--variant", variant, "--reps", "2", *cap]
    with pytest.raises(SystemExit) as partial:
        _bench(monkeypatch, tmp_path, *bench, "--max-chunks", "2")
    assert partial.value.code == 3
    _bench(monkeypatch, tmp_path, *bench)
    assert workers.names == ["vanilla/rep0", "wrapper/rep0", "wrapper/rep1", "vanilla/rep1"]


@pytest.mark.parametrize(
    ("first", "then"),
    [(["--max-chunks", "2"], ["--three-way"]), (["--three-way"], [])],
    ids=["two-way to three-way", "finished three-way to two-way"],
)
def test_a_run_keeps_the_conditions_it_was_started_with(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first: list[str], then: list[str]
) -> None:
    """Bug: a two-way run is extended to --three-way: the no-gate runs then stand in a block at the end instead of
    taking turns, and the report says that the conditions were rotated."""
    bench = ["--variant", "flux1-dev", "--reps", "2"]
    try:
        _bench(monkeypatch, tmp_path, *bench, *first)
    except SystemExit as partial:
        assert partial.code == 3
    workers.spawned.clear()
    with pytest.raises(SystemExit, match=r"vanilla_rep0.json was measured with conditions=\["):
        _bench(monkeypatch, tmp_path, *bench, *then)
    assert workers.spawned == []


@pytest.mark.parametrize(
    "key", [*_MEASURED_WITH, "wired_limit_bytes", "soft_limit_bytes", "cache_limit_bytes"]
)
def test_a_chunk_that_does_not_say_what_it_was_measured_with_is_refused(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    """Bug: a chunk of the harness before this record, or one git gave no commit for, passes as matching."""
    folder = _two_chunks(monkeypatch, tmp_path, workers)
    _edit(folder / "wrapper_rep0.json", **{key: None})
    with pytest.raises(SystemExit, match=f"wrapper_rep0.json.*{key}=None"):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []


def test_a_finished_run_of_the_harness_before_this_record_is_refused(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: chunks without the four fields agree with each other, so they are reported, or crash with a KeyError."""
    bench = ["--variant", "flux1-dev", "--reps", "1"]
    _bench(monkeypatch, tmp_path, *bench)
    for path in (tmp_path / "chunks" / "flux1-dev").glob("*_rep0.json"):
        chunk = json.loads(path.read_text())
        path.write_text(json.dumps({key: chunk[key] for key in chunk.keys() - _MEASURED_WITH.keys()}))
    with pytest.raises(SystemExit, match="mflux_version=None"):
        _bench(monkeypatch, tmp_path, *bench)


def test_a_commit_that_leaves_the_measured_code_alone_keeps_the_chunks(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: a docs commit between two sittings throws away the measurement, or the report names one commit only."""
    _two_chunks(monkeypatch, tmp_path, workers)
    workers.installed["git_commit"] = "f" * 40
    report = tmp_path / "report.json"
    _bench(monkeypatch, tmp_path, "--variant", "flux1-dev", "--report", str(report))
    assert len(workers.spawned) == 4
    assert json.loads(report.read_text())["measured_with"] == {
        "mflux_version": "0.25.0",
        "mlx_version": "0.32.5",
        "code_digest": "d" * 64,
        "os": "Darwin 27.3.0",
        "chip": "Apple M1 Max",
        "physical_memory_bytes": 32 * _GIB,
        "wired_limit_bytes": 20 * _GIB,
        "soft_limit_bytes": 22 * _GIB,
        "cache_limit_bytes": 2 * _GIB,
        "git_commits": ["c" * 40, "f" * 40],
    }


def test_nothing_is_measured_where_git_gives_no_commit(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: the first worker runs for minutes and its chunk is then refused, since it names no commit."""
    workers.installed["git_commit"] = None
    with pytest.raises(SystemExit, match="git"):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []


def test_a_change_during_the_run_stops_it_before_the_next_chunk(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: the check runs once at the start, so code edited during a long run is found at its end or never."""
    workers.after_chunk[2] = {"code_digest": "e" * 64}
    with pytest.raises(SystemExit, match="code_digest"):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.names == ["vanilla/rep0", "wrapper/rep0"]


def test_a_gated_chunk_at_another_threshold_is_refused_before_a_new_one_runs(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: a default threshold that changed between two sittings is found only when the report is built."""
    folder = _two_chunks(monkeypatch, tmp_path, workers)
    stats = {"skipped_count": 0, "computed_count": 23, "rel_l1_thresh_used": 0.35}
    _edit(folder / "wrapper_rep0.json", stats_summary=stats)
    with pytest.raises(
        SystemExit, match=r"wrapper_rep0.json.*rel_l1_thresh_used=0.35.*rel_l1_thresh_used=0.2\b"
    ):
        _bench(monkeypatch, tmp_path, "--variant", "flux1-dev")
    assert workers.spawned == []


def test_the_no_gate_threshold_is_not_held_against_the_default(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: every wrapped chunk is compared with the default, so no three-way run can be resumed."""
    bench = ["--variant", "flux1-dev", "--three-way", "--reps", "1"]
    workers.abort_at = 3
    with pytest.raises(SystemExit):
        _bench(monkeypatch, tmp_path, *bench)
    stats = {"skipped_count": 0, "computed_count": 25, "rel_l1_thresh_used": 0.0}
    _edit(tmp_path / "chunks" / "flux1-dev" / "wrapper_nogate_rep0.json", stats_summary=stats)
    _bench(monkeypatch, tmp_path, *bench)
    assert workers.names == ["vanilla/rep0", "wrapper_nogate/rep0", "wrapper/rep0", "wrapper/rep0"]


def test_a_finished_run_reports_what_its_chunks_were_measured_with_after_an_upgrade(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bugs: the report names the versions installed when it is written; or rebuilding it, which measures nothing,
    is refused because of them."""
    bench = ["--variant", "flux1-dev", "--reps", "1", "--report", str(tmp_path / "report.json")]
    _bench(monkeypatch, tmp_path, *bench)
    workers.installed |= {"mflux_version": "0.26.0", "mlx_version": "0.33.0", "code_digest": "e" * 64}
    workers.installed["os"] = "Darwin 28.0.0"
    _bench(monkeypatch, tmp_path, *bench)
    assert len(workers.spawned) == 2
    measured = json.loads((tmp_path / "report.json").read_text())["measured_with"]
    assert (measured["mflux_version"], measured["mlx_version"]) == ("0.25.0", "0.32.5")
    assert measured["os"] == "Darwin 27.3.0"


@pytest.mark.parametrize("key", ["mflux_version", "mlx_version", "code_digest", "os", "chip"])
def test_no_report_is_built_from_chunks_that_differ_from_each_other(
    workers: _Workers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    """Bug: with no chunk pending nothing compares them, so the last chunk may come from other code."""
    bench = ["--variant", "flux1-dev", "--reps", "1", "--report", str(tmp_path / "report.json")]
    _bench(monkeypatch, tmp_path, *bench)
    (tmp_path / "report.json").unlink()
    _edit(tmp_path / "chunks" / "flux1-dev" / "wrapper_rep0.json", **{key: "other"})
    with pytest.raises(SystemExit, match=f"{key}='other'.*{key}='{_MEASURED_WITH[key]}'"):
        _bench(monkeypatch, tmp_path, *bench)
    assert not (tmp_path / "report.json").exists()
