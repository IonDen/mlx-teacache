"""One ``bench_speedup.py`` worker, run on mflux's own pipelines without weights.

The pipelines, their ``generate_image`` and their prompt encoding are mflux's; only the tokenizers, encoders,
transformer and VAE are small stand-ins. They advance a clock by a known amount, so a test can say which work each
recorded time covers. As in MLX, weights cost their time when they are evaluated, not when they are named."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _bench_recipe as br  # noqa: E402
import bench_speedup as bs  # noqa: E402

pytestmark = pytest.mark.mflux

_BUILD, _LOAD, _EVALUATE, _ENCODE, _DECODE, _STEP = 100_000.0, 10_000.0, 5_000.0, 1_000.0, 100.0, 1.0
_NOT_REPORTED = (
    0.25  # releasing the encoders, resetting the peak, reading vm_stat: in none of the recorded times
)
_PROMPT = 7.0  # the value the encoders fill their output with
_GIB = 1024**3


class _Work:
    """The clock and the memory peak the worker reads, and what was done in which order."""

    def __init__(self) -> None:
        self.now = 0.0
        self.done: list[str] = []
        self.guards: dict[str, dict[str, Any]] = {}
        self.weights: dict[int, tuple[str, mx.array]] = {}  # named, not evaluated yet
        self.prompts: list[mx.array] = []  # encoded and evaluated
        self.holds: dict[str, list[float]] = {}  # the GiB held by the first, second, ... work of a name
        self.peak = 0.0
        self.drained = False
        self.vm_stat_fails: Exception | None = None
        self.weights_folder = Path("/hub/models--org--model/snapshots") / ("a" * 40)

    def spend(self, what: str, seconds: float) -> None:
        self.now += seconds
        self.drained = False
        self.peak = max([self.peak, *self.holds.get(what, [])[self.done.count(what) :][:1]])
        self.done.append(what)

    def evaluated(self, arrays: list[Any]) -> None:
        for array in arrays:
            if id(array) in self.weights:
                self.spend(self.weights.pop(id(array))[0], _LOAD)
            elif bool(mx.any(array == _PROMPT)) and not any(array is seen for seen in self.prompts):
                self.prompts.append(array)
                self.spend("evaluate prompt", _EVALUATE)

    def vm_stat(self) -> str:
        """The system's counters: 1000 pages swapped out in every generation, one paged out in every step."""
        self.spend("vm_stat", _NOT_REPORTED)
        if self.vm_stat_fails is not None:
            raise self.vm_stat_fails
        swapouts, pageouts = 1000 * self.done.count("decode"), self.done.count("step")
        return f"Pages free: 5.\nPageouts: {pageouts}.\nSwapins: 3.\nSwapouts: {swapouts}.\n"

    def drain(self) -> None:
        self.drained = True

    def reset_peak(self) -> None:
        """As in MLX: what the last command buffers still hold is counted again after the reset."""
        self.peak = 0.0 if self.drained else self.peak
        self.spend("reset peak", _NOT_REPORTED)


class _Part:
    """A module with one small weight."""

    def __init__(self, name: str, work: _Work) -> None:
        self.name, self.work = name, work

    def parameters(self) -> dict[str, mx.array]:
        weight = mx.zeros((4,))
        self.work.weights[id(weight)] = (f"load {self.name}", weight)
        return {"weight": weight}

    def freeze(self) -> None: ...

    def set_float32(self, _enabled: bool) -> None: ...


class _Encoder(_Part):
    def _encode(self) -> mx.array:
        self.work.spend("encode", _ENCODE)
        return mx.full((1, 4, 8), _PROMPT)

    def get_prompt_embeds(self, **_kw: Any) -> mx.array:  # FLUX.2
        return self._encode()

    def __call__(self, *_args: Any, **_kw: Any) -> Any:
        return self._encode()


class _QwenEncoder(_Encoder):
    def __call__(self, *_args: Any, **_kw: Any) -> Any:
        return self._encode(), mx.ones((1, 4))


class _Transformer(_Part):
    def __call__(self, **kw: Any) -> mx.array:
        return mx.zeros_like(kw["x"] if "x" in kw else kw["hidden_states"])


class _Vae(_Part):
    def decode(self, _latent: mx.array) -> mx.array:
        """A black image the first time, then white ones."""
        color = 1.0 if "decode" in self.work.done else -1.0
        self.work.spend("decode", _DECODE)
        return mx.full((1, 3, 8, 8), color)

    def decode_packed_latents(self, latent: mx.array, **_kw: Any) -> mx.array:  # FLUX.2
        return self.decode(latent)


class _Steps:
    def __init__(self, work: _Work) -> None:
        self.work = work

    def call_in_loop(self, *_args: Any, **_kw: Any) -> None:
        self.work.spend("step", _STEP)


def _tokenize(prompt: str, **_kw: Any) -> Any:
    return SimpleNamespace(input_ids=mx.zeros((1, 4)), attention_mask=mx.ones((1, 4)))


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch) -> _Work:
    """What the worker reads and calls outside the model. The memory caps and the watchdog are only noted: they would
    outlive the worker in this process. ``mx.eval`` and the release of the encoders do their work and are noted."""
    import _mlx_caps
    from mflux.models.common.resolution.path_resolution import PathResolution

    from mlx_teacache._kernel import gate

    done = _Work()

    def install_caps(**caps: Any) -> tuple[int, int, int]:
        done.guards["caps"] = caps
        done.spend("caps", _NOT_REPORTED)
        return 17 * _GIB, 19 * _GIB, _GIB

    def arm_mlx_watchdog(**arguments: Any) -> None:
        done.guards["watchdog"] = arguments
        done.spend("watchdog", _NOT_REPORTED)

    monkeypatch.setattr(_mlx_caps, "install_caps", install_caps)
    monkeypatch.setattr(bs, "arm_mlx_watchdog", arm_mlx_watchdog)
    monkeypatch.setattr(bs, "time", SimpleNamespace(perf_counter=lambda: done.now))
    monkeypatch.setattr(bs, "_git_revision", lambda _root: {"git_commit": "c" * 40})
    monkeypatch.setattr(PathResolution, "resolve", staticmethod(lambda *_a, **_kw: done.weights_folder))
    monkeypatch.setattr(mx, "get_peak_memory", lambda: int(done.peak * _GIB))
    monkeypatch.setattr(mx, "reset_peak_memory", done.reset_peak)
    monkeypatch.setattr(mx, "synchronize", done.drain)

    real_run = subprocess.run

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if not cmd[0].endswith("vm_stat"):
            return real_run(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout=done.vm_stat(), stderr="")

    monkeypatch.setattr(bs.subprocess, "run", run)

    evaluate, release, distance = mx.eval, bs.release_text_encoders, gate.mean_abs_rel_l1

    def noted_eval(*trees: Any) -> None:
        evaluate(*trees)
        done.evaluated([leaf for _, leaf in tree_flatten(trees) if isinstance(leaf, mx.array)])

    def noted_release(flux: Any) -> list[str]:
        done.spend("release", _NOT_REPORTED)
        return release(flux)

    def noted_distance(current: mx.array, previous: mx.array) -> float:
        done.spend("distance", 0.0)
        return distance(current, previous)

    monkeypatch.setattr(mx, "eval", noted_eval)
    monkeypatch.setattr(bs, "release_text_encoders", noted_release)
    monkeypatch.setattr(gate, "mean_abs_rel_l1", noted_distance)
    return done


def _resolve_weights() -> None:
    from mflux.models.common.resolution.path_resolution import PathResolution

    PathResolution.resolve(path="org/model", patterns=[])


@pytest.fixture
def built(work: _Work, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every model the worker builds, with mflux's initializers run on the stand-in parts."""
    from mflux.models.flux.flux_initializer import FluxInitializer
    from mflux.models.flux2.flux2_initializer import Flux2Initializer
    from mflux.models.qwen.qwen_initializer import QwenImageInitializer
    from mflux.models.z_image.z_image_initializer import ZImageInitializer

    encoders: dict[Any, dict[str, type[_Encoder]]] = {
        FluxInitializer: {"t5_text_encoder": _Encoder, "clip_text_encoder": _Encoder},
        Flux2Initializer: {"text_encoder": _Encoder},
        ZImageInitializer: {"text_encoder": _Encoder},
        QwenImageInitializer: {"text_encoder": _QwenEncoder},
    }

    def init_models(parts: dict[str, type[_Encoder]]) -> Callable[..., None]:
        def init(model: Any, *_args: Any, **_kw: Any) -> None:
            _resolve_weights()
            for name, kind in {**parts, "transformer": _Transformer, "vae": _Vae}.items():
                setattr(model, name, kind(name, work))
            model.bits, model.lora_paths, model.lora_scales = 4, None, None
            model.callbacks.register(_Steps(work))

        return init

    def init_tokenizers(model: Any, *_args: Any, **_kw: Any) -> None:
        tokenizer = SimpleNamespace(tokenize=_tokenize)
        model.tokenizers = dict.fromkeys(("t5", "clip", "qwen3", "z_image", "qwen"), tokenizer)

    for initializer, parts in encoders.items():
        monkeypatch.setattr(initializer, "_init_models", staticmethod(init_models(parts)))
        monkeypatch.setattr(initializer, "_init_tokenizers", staticmethod(init_tokenizers))
        for step in ("_load_weights", "_apply_weights", "_apply_lora"):
            monkeypatch.setattr(initializer, step, staticmethod(lambda *_a, **_k: None))

    models: list[Any] = []
    load = bs._load_flux

    def load_and_keep(variant: str) -> Any:
        work.spend("build", _BUILD)
        models.append(load(variant))
        return models[-1]

    monkeypatch.setattr(bs, "_load_flux", load_and_keep)
    return models


def _run_worker(capsys: pytest.CaptureFixture[str], variant: str, **changes: Any) -> dict[str, Any]:
    args = {
        "variant": variant,
        "portrait": False,
        "condition": "vanilla",
        "rep": 0,
        "cap_gb": 20,
        "headroom_gib": 4.0,
        "num_inference_steps": None,
        "guidance": None,
        "save_to": None,
        "expect_checkpoint": None,
    }
    bs._worker_main(SimpleNamespace(**{**args, **changes}))  # type: ignore[arg-type]
    result = bs._parse_worker_line(capsys.readouterr().out)
    assert result is not None
    return result


_TWO_ENCODERS = ["load clip_text_encoder", "load t5_text_encoder"]
_ONE_ENCODER = ["load text_encoder"]
# variant, its encoders, encoder calls (FLUX.1: T5 and CLIP; with guidance: prompt and negative), steps, released
_VARIANTS = [
    ("klein-4b", _ONE_ENCODER, 1, 8, False),
    ("klein-9b", _ONE_ENCODER, 1, 8, True),
    ("klein-base-4b", _ONE_ENCODER, 2, 50, False),
    ("klein-base-9b", _ONE_ENCODER, 2, 50, True),
    ("flux1-dev", _TWO_ENCODERS, 2, 25, False),
    ("flux1-schnell", _TWO_ENCODERS, 2, 4, False),
    ("krea-dev", _TWO_ENCODERS, 2, 28, False),
    ("z-image", _ONE_ENCODER, 2, 50, False),
    ("qwen", _ONE_ENCODER, 2, 50, True),
    ("qwen-2512", _ONE_ENCODER, 2, 50, True),
]


@pytest.mark.parametrize(
    ("variant", "encoders", "encodes", "steps", "released"), _VARIANTS, ids=[v[0] for v in _VARIANTS]
)
def test_only_denoising_and_decoding_are_timed(
    work: _Work,
    built: list[Any],
    capsys: pytest.CaptureFixture[str],
    variant: str,
    encoders: list[str],
    encodes: int,
    steps: int,
    released: bool,
) -> None:
    """Bugs: weights or the prompt are evaluated inside the timed span, or never by name; the warm-up is missing, not
    4 steps, or counted in; the transformer is loaded while the encoders still hold their memory, or the encoders go
    before the prompt is evaluated; they are kept on a variant that needs the room, or released on one whose peak must
    stay that of a normal run; the guards are installed after the build; the build is left out of the load seconds; the
    system's paging counters are read on the clock, or around more than the timed run."""
    result = _run_worker(capsys, variant)

    # Sorted, because mflux may evaluate each prompt right after encoding it, or leave them all to the script.
    start = len(["caps", "watchdog", "build", *encoders])
    end = start + 2 * encodes
    assert [*work.done[:start], *sorted(work.done[start:end]), *work.done[end:]] == [
        *["caps", "watchdog", "build"],
        *encoders,
        *["encode"] * encodes,
        *["evaluate prompt"] * encodes,
        *["release"] * released,
        "load transformer",
        "load vae",
        "reset peak",
        *["step"] * 4,
        "decode",
        "vm_stat",
        *["step"] * steps,
        "decode",
        "vm_stat",
    ]
    assert result["load_seconds"] == _BUILD + (len(encoders) + 2) * _LOAD
    assert result["encode_seconds"] == encodes * (_ENCODE + _EVALUATE)
    assert result["warmup_seconds"] == 4 * _STEP + _DECODE
    assert result["elapsed_s"] == steps * _STEP + _DECODE

    (flux,) = built
    kept = [
        name for name in ("clip_text_encoder", "t5_text_encoder", "text_encoder") if getattr(flux, name, None)
    ]
    assert kept == ([] if released else [name.removeprefix("load ") for name in encoders])
    assert result["encoders_released"] is released


def test_the_memory_guards_get_the_runs_limits(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: a guard is not installed; Qwen-Image 2512 gets the 2 GB cache pool of the smaller models; the headroom
    stays at its default; the abort line does not name the chunk that was lost; the limits set are not in the chunk."""
    result = _run_worker(capsys, "qwen-2512", headroom_gib=5.5, rep=2)
    assert work.guards["caps"] == {"wired_gb": 18, "soft_gb": 20, "cache_gb": 1.0}
    assert work.guards["watchdog"]["headroom_gib"] == 5.5
    limits = {key: result.get(key) for key in ("wired_limit_bytes", "soft_limit_bytes", "cache_limit_bytes")}
    assert limits == {
        "wired_limit_bytes": 17 * _GIB,
        "soft_limit_bytes": 19 * _GIB,
        "cache_limit_bytes": _GIB,
    }
    work.guards["watchdog"]["on_abort"]({"resident_bytes": 2, "ceiling_bytes": 1})
    aborted = bs._parse_worker_line(capsys.readouterr().out)
    assert aborted is not None
    assert (aborted["variant"], aborted["condition"], aborted["rep"]) == ("qwen-2512", "vanilla", 2)


@pytest.mark.parametrize(
    ("encoder", "warm_up", "timed", "whole", "generation"),
    [(16.0, 13.0, 12.0, 16.0, 13.0), (5.0, 9.0, 12.0, 12.0, 12.0)],
    ids=["the encoder is largest", "the timed run is largest"],
)
def test_the_generation_has_a_memory_peak_of_its_own(
    work: _Work,
    built: list[Any],
    capsys: pytest.CaptureFixture[str],
    encoder: float,
    warm_up: float,
    timed: float,
    whole: float,
    generation: float,
) -> None:
    """Bugs: one lifetime peak, so Qwen-Image's 16 GB encoder hides what the generation needs; the larger phase is not
    the whole run's peak; the warm-up is left out of the generation's; the counter is reset while the GPU still holds
    the buffers of the load."""
    work.holds = {"load text_encoder": [encoder], "decode": [warm_up, timed]}
    result = _run_worker(capsys, "qwen")
    assert result["generation_peak_memory_gb"] == generation
    assert result["peak_memory_gb"] == whole


def test_the_timed_image_replaces_the_one_of_an_earlier_run(
    built: list[Any], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Bugs: the image is not saved, or lands beside the old one as vanilla_1.png; the warm-up's (black) is saved; the
    chunk does not say where it is, or names one when none was written."""
    from PIL import Image

    saved = tmp_path / "vanilla.png"
    Image.new("RGB", (8, 8), "red").save(saved)
    result = _run_worker(capsys, "klein-4b", save_to=str(saved))
    assert result["image"] == str(saved.resolve())
    assert [path.name for path in tmp_path.iterdir()] == ["vanilla.png"]
    with Image.open(saved) as image:
        assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
    assert _run_worker(capsys, "klein-4b")["image"] is None


def test_a_worker_that_did_not_release_the_encoders_stops_before_it_generates(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: a release that finds nothing to free is measured, and one arm runs with less room than the others."""
    monkeypatch.setattr(bs, "release_text_encoders", lambda _flux: [])
    with pytest.raises(SystemExit, match="klein-9b wants the text encoders released"):
        _run_worker(capsys, "klein-9b")
    assert "step" not in work.done


def test_a_chunk_carries_what_the_system_paged_during_the_timed_run(
    built: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Bugs: the counters since the last restart are recorded, or what the warm-up swapped is counted in."""
    result = _run_worker(capsys, "klein-4b")
    assert (result["swapouts"], result["pageouts"]) == (1000, 8)


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("vm_stat"),
        subprocess.CalledProcessError(1, "vm_stat"),
        subprocess.TimeoutExpired("vm_stat", 5),
    ],
    ids=lambda failure: type(failure).__name__,
)
def test_paging_that_cannot_be_read_is_unknown_and_stops_nothing(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    """Bugs: a failed vm_stat throws away a measurement of minutes, or is written as 0."""
    work.vm_stat_fails = failure
    result = _run_worker(capsys, "klein-4b")
    assert (result["swapouts"], result["pageouts"]) == (None, None)
    assert result["elapsed_s"] == 8 * _STEP + _DECODE


def test_a_chunk_carries_the_recipe_it_was_measured_under(
    built: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: the worker measures one recipe and stamps another (the portrait option or an override is dropped)."""
    result = _run_worker(capsys, "klein-base-9b", portrait=True, num_inference_steps=6, guidance=3.0)
    want = br.recipe_stamp(
        bs._recipe_for("klein-base-9b", portrait=True, num_inference_steps=6, guidance=3.0)
    )
    assert {key: result[key] for key in want} == want


def test_a_chunk_records_the_libraries_and_the_code_that_measured_it(
    built: list[Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: a field is left out or swapped, so the orchestrator has nothing to compare a later sitting with."""
    monkeypatch.setattr(bs, "_mflux_version", lambda: "0.25.0")
    monkeypatch.setattr(bs, "mlx_version", lambda: "0.32.5")
    monkeypatch.setattr(bs, "_git_revision", lambda _root: {"git_commit": "c" * 40, "git_dirty": True})
    monkeypatch.setattr(bs, "code_digest", lambda _root: "d" * 64, raising=False)
    monkeypatch.setattr(bs, "_macos_sysctl", {"machdep.cpu.brand_string": "Apple M1 Max"}.get)
    monkeypatch.setattr(bs.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bs.platform, "release", lambda: "27.3.0")
    machine = {**mx.device_info(), "memory_size": 48 * _GIB}
    monkeypatch.setattr(mx, "device_info", lambda: machine)
    result = _run_worker(capsys, "klein-4b")
    want = {
        "mflux_version": "0.25.0",
        "mlx_version": "0.32.5",
        "git_commit": "c" * 40,
        "code_digest": "d" * 64,
        "os": "Darwin 27.3.0",
        "chip": "Apple M1 Max",
        "physical_memory_bytes": 48 * _GIB,
    }
    assert {key: result.get(key) for key in want} == want


def test_a_worker_that_cannot_name_its_commit_stops_before_the_build(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: the chunk is measured and saved without a commit, and every later start refuses the whole set for it."""
    monkeypatch.setattr(bs, "_git_revision", lambda _root: {"git_commit": None})
    with pytest.raises(SystemExit, match="git gives no commit"):
        _run_worker(capsys, "klein-4b")
    assert work.done == ["caps", "watchdog"]


@pytest.mark.parametrize(
    "folder",
    ["/models/klein", "/hub/models--org--model/snapshots/main"],
    ids=["a local folder", "no commit"],
)
def test_a_worker_that_cannot_name_its_weights_stops_before_it_measures(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str], folder: str
) -> None:
    """Bug: weights nobody can identify later are measured, and agree with each other as None and None."""
    work.weights_folder = Path(folder)
    with pytest.raises(SystemExit, match="which weights"):
        _run_worker(capsys, "klein-4b")
    assert work.done == ["caps", "watchdog", "build"]


def test_the_image_is_drawn_at_the_recipes_size(
    built: list[Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: the portrait run is stamped 1024x768 but the generation still gets 512x512, or width and height swap."""
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

    calls: list[dict[str, Any]] = []
    generate = Flux2Klein.generate_image

    def seen(self: Any, **kw: Any) -> Any:
        calls.append(kw)
        return generate(self, **kw)

    monkeypatch.setattr(Flux2Klein, "generate_image", seen)
    _run_worker(capsys, "klein-base-9b", portrait=True)
    sizes = [(c["height"], c["width"], c["num_inference_steps"], c["guidance"], c["seed"]) for c in calls]
    assert sizes == [(1024, 768, 4, 4.0, 42), (1024, 768, 50, 4.0, 42)]
    assert {c["prompt"][:46] for c in calls} == {"Portrait of a young woman with auburn hair and"}


def test_a_worker_that_read_other_weights_stops_before_it_measures(
    work: _Work, built: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: a resumed run finds out only at the report that the cache now holds another commit."""
    mine = {
        "model_name": "black-forest-labs/FLUX.1-dev",
        "base_model": None,
        "weights_repo": "org/model",
        "model_revision": "a" * 40,
    }
    other = {**mine, "model_revision": "b" * 40}
    with pytest.raises(SystemExit, match="other weights"):
        _run_worker(capsys, "flux1-dev", expect_checkpoint=json.dumps(other))
    assert work.done == ["caps", "watchdog", "build"]
    accepted = _run_worker(capsys, "flux1-dev", expect_checkpoint=json.dumps(mine))
    assert accepted["model_revision"] == "a" * 40


# ----- TeaCache: the real lifecycle and gate on a small FLUX.1 -----


def _small_flux1(alias: str, work: _Work, monkeypatch: pytest.MonkeyPatch) -> Any:
    from tests._variant_fakes import make_flux1_fake

    flux = make_flux1_fake(alias)
    flux.model_config.base_model = None
    flux.prompt_cache = {}
    flux.tokenizers = dict.fromkeys(("t5", "clip"), SimpleNamespace(tokenize=_tokenize))
    for name in ("t5_text_encoder", "clip_text_encoder"):
        setattr(flux, name, _Encoder(name, work))
    flux.vae = _Vae("vae", work)
    flux.transformer.parameters = dict

    def load(_variant: str) -> Any:
        _resolve_weights()
        return flux

    monkeypatch.setattr(bs, "_load_flux", load)
    return flux


@pytest.mark.filterwarnings("ignore::mlx_teacache.errors.TeaCacheDisabledWarning")
@pytest.mark.filterwarnings("ignore:variant 'flux1-schnell' runs a distilled few-step schedule")
@pytest.mark.parametrize("condition", ["wrapper_nogate", "wrapper"])
@pytest.mark.parametrize(
    ("variant", "alias", "steps", "threshold"),
    [
        ("flux1-dev", "dev", 25, 0.20),
        ("flux1-schnell", "schnell", 4, 0.20),
        ("krea-dev", "krea-dev", 28, 0.30),
    ],
)
def test_teacache_counts_are_those_of_the_timed_generation(
    work: _Work,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variant: str,
    alias: str,
    steps: int,
    threshold: float,
    condition: str,
) -> None:
    """Bugs: the 4 warm-up steps are added to the counts; the no-gate run is measured with the default threshold; the
    warm-up runs without TeaCache, or warns of too few steps as if it were the run (a warning fails the test)."""
    small_flux1 = _small_flux1(alias, work, monkeypatch)
    generate = small_flux1.generate_image
    patched_steps: list[tuple[int, bool]] = []

    def seen(**kw: Any) -> Any:
        patched_steps.append((kw["num_inference_steps"], hasattr(small_flux1, "_teacache_handle")))
        return generate(**kw)

    small_flux1.generate_image = seen
    stats = _run_worker(capsys, variant, condition=condition)["stats_summary"]
    assert patched_steps == [(4, True), (steps, True)]
    assert stats["rel_l1_thresh_used"] == (threshold if condition == "wrapper" else 0.0)
    assert len(stats["skip_pattern"]) == steps
    assert stats["skipped_count"] == stats["skip_pattern"].count("S")
    forced = 0 if condition == "wrapper_nogate" else 2
    assert stats["skipped_count"] + stats["computed_count"] + forced == steps
    assert not hasattr(small_flux1, "_teacache_handle")


# ----- TeaCache on mflux's own FLUX.2, Z-Image and Qwen-Image pipelines, with tiny real transformers -----


def _tiny_flux2() -> Any:
    from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer

    return Flux2Transformer(
        in_channels=128,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=8,
        timestep_guidance_channels=32,
        axes_dims_rope=(4, 4, 4, 4),
    )


def _tiny_z_image() -> Any:
    from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer

    return ZImageTransformer(
        dim=64,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        cap_feat_dim=8,
        axes_dims=[8, 12, 12],
        axes_lens=[64, 32, 32],
    )


def _tiny_qwen() -> Any:
    from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer

    return QwenTransformer(num_layers=1, attention_head_dim=128, num_attention_heads=1, joint_attention_dim=8)


@pytest.mark.filterwarnings("ignore::mlx_teacache.errors.TeaCacheDisabledWarning")
@pytest.mark.filterwarnings("ignore::mlx_teacache.errors.TeaCacheNoBenefitWarning")
@pytest.mark.parametrize("condition", ["wrapper_nogate", "wrapper"])
@pytest.mark.parametrize(
    ("variant", "transformer", "steps", "threshold"),
    [
        ("klein-4b", _tiny_flux2, 8, 0.20),
        ("klein-9b", _tiny_flux2, 8, 0.20),
        ("klein-base-4b", _tiny_flux2, 50, 0.17),
        ("klein-base-9b", _tiny_flux2, 50, 0.17),
        ("z-image", _tiny_z_image, 50, 0.12),
        ("qwen", _tiny_qwen, 50, 0.30),
        ("qwen-2512", _tiny_qwen, 50, 0.25),
    ],
)
def test_the_warm_up_and_the_timed_run_share_one_handle_on_every_pipeline(
    work: _Work,
    built: list[Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    transformer: Callable[[], Any],
    steps: int,
    threshold: float,
    condition: str,
) -> None:
    """Bugs: the warm-up is too short for a variant's step window, or for the gate to measure a distance, which then
    happens for the first time on the clock; the second generation keeps the first one's step count; the variant's own
    default threshold is not the one used."""
    monkeypatch.setitem(bs._VARIANT_RESOLUTION, variant, (64, 64))
    load = bs._load_flux

    def load_with_transformer(name: str) -> Any:
        flux = load(name)
        flux.transformer = transformer()
        flux.transformer.set_dtype(mx.bfloat16)
        return flux

    monkeypatch.setattr(bs, "_load_flux", load_with_transformer)
    stats = _run_worker(capsys, variant, condition=condition)["stats_summary"]

    loop = [what for what in work.done if what in ("step", "decode")]
    assert loop == [*["step"] * 4, "decode", *["step"] * steps, "decode"]
    warm_up = work.done[: work.done.index("decode")]
    assert ("distance" in warm_up) is (condition == "wrapper")
    assert stats["rel_l1_thresh_used"] == (threshold if condition == "wrapper" else 0.0)
    assert len(stats["skip_pattern"]) == steps
    assert stats["skipped_count"] == stats["skip_pattern"].count("S")
    forced = 2 if condition == "wrapper" else 0
    assert stats["skipped_count"] + stats["computed_count"] == steps - forced
