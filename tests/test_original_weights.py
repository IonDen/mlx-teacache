"""The measuring scripts load the original weights and record what was really read.

From mflux 0.25 a build with ``quantize=N`` and no ``model_path`` can load a pre-quantized copy of the model while its
config still names the original. These tests run mflux's own resolution, initializers and loader on a made-up Hub cache
that holds both, with the weight files, tokenizers and modules stubbed: no model, no download."""

import json
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _original_weights import (  # noqa: E402
    one_weights_record,
    original_repo,
    watch_weights,
)

_MADE_UP_COMMIT = "c0ffee" + "0" * 34
_COPY_COMMIT = "beef" + "1" * 36
_Z_IMAGE_COMMIT = "04cc4abb7c5069926f75c9bfde9ef43d49423021"  # the commit mflux pins for Tongyi-MAI/Z-Image


def _cache_snapshot(hub: Path, repo: str, commit: str) -> Path:
    """A complete snapshot, both as an original and as an mflux-save copy: one shard and its index per component."""
    snapshot = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    for part in ("vae", "transformer", "text_encoder", "text_encoder_2"):
        (snapshot / part).mkdir(parents=True)
        (snapshot / part / "0.safetensors").write_bytes(b"")
        index = {"weight_map": {"w": "0.safetensors"}}
        (snapshot / part / "model.safetensors.index.json").write_text(json.dumps(index))
    return snapshot


def _cache_original_and_copies(hub: Path, repo: str) -> str:
    """Cache ``repo`` and, where the installed mflux knows one, its pre-quantized copies. Returns the original's commit."""
    from mflux.models.common.config.model_config import ModelConfig

    commit = _pinned(repo)
    _cache_snapshot(hub, repo, commit)
    stem = getattr(ModelConfig.from_name(repo), "mflux_repo_stem", None)
    if stem is not None:
        for level in (4, 8):
            _cache_snapshot(hub, f"mflux-community/{stem}-mflux-q{level}", _COPY_COMMIT)
    return commit


def _pinned(repo: str) -> str:
    from mflux.models.common.resolution.model_revisions import ModelRevisions

    return ModelRevisions.get(repo) or _MADE_UP_COMMIT


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty Hub cache for mflux; a download attempt fails the test."""
    from mflux.models.common.resolution import path_resolution

    def no_download(**kwargs: Any) -> str:
        raise AssertionError(f"mflux tried to download {kwargs.get('repo_id')}")

    folder = tmp_path / "hub"
    folder.mkdir()
    monkeypatch.setattr(path_resolution, "HF_HUB_CACHE", str(folder))
    monkeypatch.setattr(path_resolution, "snapshot_download", no_download)
    return folder


class _FakeImage:
    def __init__(self) -> None:
        from PIL import Image

        self.image = Image.new("RGB", (16, 16), "red")

    def save(self, path: str, **_kwargs: Any) -> None:
        self.image.save(path)


@pytest.fixture
def weightless_mflux(hub: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The four real mflux pipeline classes, whose initializers resolve and "load" from ``hub`` without weights."""
    import mlx.nn as nn
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.flux.flux_initializer import FluxInitializer
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.models.flux2.flux2_initializer import Flux2Initializer
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.qwen.qwen_initializer import QwenImageInitializer
    from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
    from mflux.models.z_image.variants.z_image import ZImage
    from mflux.models.z_image.z_image_initializer import ZImageInitializer

    class Part(nn.Module):  # type: ignore[misc]
        def set_float32(self, _enabled: bool) -> None: ...

    def add_parts(model: Any, *_args: Any, **_kwargs: Any) -> None:
        for name in ("transformer", "vae", "text_encoder", "t5_text_encoder", "clip_text_encoder"):
            setattr(model, name, Part())

    def nothing(*_args: Any, **_kwargs: Any) -> None: ...

    monkeypatch.setattr(WeightLoader, "_load_component", staticmethod(lambda *_a, **_k: ({}, None, None)))
    for initializer in (FluxInitializer, Flux2Initializer, ZImageInitializer, QwenImageInitializer):
        monkeypatch.setattr(initializer, "_init_models", staticmethod(add_parts))
        for step in ("_init_tokenizers", "_apply_weights", "_apply_lora"):
            monkeypatch.setattr(initializer, step, staticmethod(nothing))
    for pipeline in (Flux1, Flux2Klein, ZImage, QwenImage):
        monkeypatch.setattr(pipeline, "generate_image", lambda _self, **_kwargs: _FakeImage())
    return hub


# ----- the helper: which weights to ask for -----


def test_original_repo_is_the_configs_full_repo_id() -> None:
    """Bug: the base model or an alias is returned, so mflux loads another checkpoint."""
    config = SimpleNamespace(
        model_name="Qwen/Qwen-Image", base_model="Qwen/Qwen-Image-2512", aliases=["qwen-image"]
    )
    assert original_repo(config) == "Qwen/Qwen-Image"


@pytest.mark.parametrize("name", [None, ""])
def test_original_repo_refuses_a_config_without_a_name(name: str | None) -> None:
    """Bug: an empty model_path reaches mflux, which reads it as "not given" and may load the copy."""
    with pytest.raises(ValueError, match="model_name"):
        original_repo(SimpleNamespace(model_name=name))


# ----- the helper: what was read -----


@pytest.mark.mflux
def test_the_commit_comes_from_the_folder_for_a_repo_mflux_does_not_pin(weightless_mflux: Path) -> None:
    """Bug: the commit is looked up in mflux's pin table, which has none for Qwen/Qwen-Image."""
    from _qwen_config import qwen_original_config
    from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

    _cache_snapshot(weightless_mflux, "Qwen/Qwen-Image", _MADE_UP_COMMIT)
    with watch_weights() as weights:
        QwenImage(quantize=4, model_config=qwen_original_config(), model_path="Qwen/Qwen-Image")
    assert weights.record() == {"weights_repo": "Qwen/Qwen-Image", "model_revision": _MADE_UP_COMMIT}


@pytest.mark.mflux
def test_the_original_is_read_although_the_copy_is_cached_too(weightless_mflux: Path) -> None:
    """Bug: the repo is taken from the config, so a build that read the copy is recorded as the original."""
    pytest.importorskip(
        "mflux.models.common.resolution.prequantized_resolution", reason="mflux 0.24 has no copies"
    )
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.z_image.variants.z_image import ZImage

    _cache_snapshot(weightless_mflux, "Tongyi-MAI/Z-Image", _Z_IMAGE_COMMIT)
    _cache_snapshot(weightless_mflux, "mflux-community/z-image-base-mflux-q8", _COPY_COMMIT)
    config = ModelConfig.z_image()
    with watch_weights() as unasked:
        ZImage(quantize=8, model_config=config)
    with watch_weights() as asked:
        ZImage(quantize=8, model_config=config, model_path=original_repo(config))
    assert unasked.record() == {
        "weights_repo": "mflux-community/z-image-base-mflux-q8",
        "model_revision": _COPY_COMMIT,
    }
    assert asked.record() == {"weights_repo": "Tongyi-MAI/Z-Image", "model_revision": _Z_IMAGE_COMMIT}


@pytest.mark.mflux
def test_a_local_folder_has_no_repo_and_no_commit(weightless_mflux: Path, tmp_path: Path) -> None:
    """Bug: a local copy of the weights is given a commit nobody can check, or its path lands in the record."""
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.z_image.variants.z_image import ZImage

    local = tmp_path / "my-z-image"
    _cache_snapshot(weightless_mflux, "Tongyi-MAI/Z-Image", _Z_IMAGE_COMMIT).rename(local)
    with watch_weights() as weights:
        ZImage(quantize=8, model_config=ModelConfig.z_image(), model_path=str(local))
    assert weights.record() == {"weights_repo": None, "model_revision": None}


_SNAPSHOTS = "/hub/models--Qwen--Qwen-Image/snapshots"


@pytest.mark.mflux
@pytest.mark.parametrize(
    ("folders", "repo", "commit"),
    [
        ([], None, None),
        ([f"{_SNAPSHOTS}/{_MADE_UP_COMMIT}"] * 2, "Qwen/Qwen-Image", _MADE_UP_COMMIT),
        ([f"{_SNAPSHOTS}/{_MADE_UP_COMMIT}", f"{_SNAPSHOTS}/{_COPY_COMMIT}"], None, None),
        ([f"{_SNAPSHOTS}/main"], "Qwen/Qwen-Image", None),
        ([f"{_SNAPSHOTS}/{_MADE_UP_COMMIT[:-1]}"], "Qwen/Qwen-Image", None),
        ([f"/hub/models--Qwen--Qwen-Image/other/{_MADE_UP_COMMIT}"], None, None),
        ([f"/hub/Qwen--Qwen-Image/snapshots/{_MADE_UP_COMMIT}"], None, None),
    ],
    ids=[
        "nothing read",
        "read twice",
        "two commits",
        "a branch name",
        "39 digits",
        "no snapshots",
        "no models--",
    ],
)
def test_only_a_single_snapshot_folder_names_a_commit(
    monkeypatch: pytest.MonkeyPatch, folders: list[str], repo: str | None, commit: str | None
) -> None:
    """Bug: any last folder name counts as a commit, or the first of two different folders is recorded."""
    from mflux.models.common.resolution.path_resolution import PathResolution

    monkeypatch.setattr(PathResolution, "resolve", staticmethod(lambda path: Path(path)))
    with watch_weights() as weights:
        for folder in folders:
            assert PathResolution.resolve(folder) == Path(folder)
    assert weights.record() == {"weights_repo": repo, "model_revision": commit}


@pytest.mark.mflux
def test_watching_ends_with_the_block_even_after_a_failed_build(hub: Path) -> None:
    """Bug: the patched resolver stays on mflux, so a later load is added to an earlier record."""
    from mflux.models.common.resolution.path_resolution import PathResolution

    before = PathResolution.__dict__["resolve"]
    with pytest.raises(RuntimeError, match="build failed"), watch_weights():
        assert PathResolution.__dict__["resolve"] is not before
        raise RuntimeError("build failed")
    assert PathResolution.__dict__["resolve"] is before


# ----- the helper: one record for many chunks -----

_ORIGINAL = {"weights_repo": "Tongyi-MAI/Z-Image", "model_revision": _Z_IMAGE_COMMIT}
_COPY = {"weights_repo": "mflux-community/z-image-base-mflux-q8", "model_revision": _COPY_COMMIT}


def test_chunks_of_one_checkpoint_share_its_record() -> None:
    """Bug: the aggregate drops the weights, or a null commit is taken for "not recorded"."""
    assert one_weights_record([{"idx": 0, **_ORIGINAL}, {"idx": 1, **_ORIGINAL}]) == _ORIGINAL
    unknown = {"weights_repo": None, "model_revision": None}
    assert one_weights_record([{"idx": 0, **unknown}]) == unknown


def test_chunks_from_before_the_record_add_no_claim() -> None:
    """Bug: an older chunk set, which says nothing about its weights, gets a made-up or null record."""
    assert one_weights_record([{"idx": 0}, {"idx": 1}]) == {}


@pytest.mark.parametrize(
    "other",
    [_COPY, {**_ORIGINAL, "model_revision": _MADE_UP_COMMIT}, {**_ORIGINAL, "weights_repo": "a/b"}, {}],
    ids=["the copy", "another commit", "another repo", "not recorded"],
)
def test_chunks_of_different_weights_are_refused(other: dict[str, str]) -> None:
    """Bug: a resumed run mixes two weight sets into one number, or only one of the two fields is compared."""
    with pytest.raises(SystemExit, match="different weights"):
        one_weights_record([{"idx": 0, **_ORIGINAL}, {"idx": 1, **other}])


# ----- detection with model_path set -----

_BUILDS = [
    ("flux1", "dev", "black-forest-labs/FLUX.1-dev", "flux1-dev"),
    ("flux1", "schnell", "black-forest-labs/FLUX.1-schnell", "flux1-schnell"),
    ("flux1", "krea_dev", "black-forest-labs/FLUX.1-Krea-dev", "flux1-krea-dev"),
    ("flux2", "flux2_klein_4b", "black-forest-labs/FLUX.2-klein-4B", "flux2-klein-4b"),
    ("flux2", "flux2_klein_9b", "black-forest-labs/FLUX.2-klein-9B", "flux2-klein-9b"),
    ("flux2", "flux2_klein_base_4b", "black-forest-labs/FLUX.2-klein-base-4B", "flux2-klein-base-4b"),
    ("flux2", "flux2_klein_base_9b", "black-forest-labs/FLUX.2-klein-base-9B", "flux2-klein-base-9b"),
    ("z_image", "z_image", "Tongyi-MAI/Z-Image", "z-image-base"),
    ("qwen", "Qwen/Qwen-Image", "Qwen/Qwen-Image", "qwen-image"),
    ("qwen", "Qwen/Qwen-Image-2512", "Qwen/Qwen-Image-2512", "qwen-image-2512"),
]


@pytest.mark.mflux
@pytest.mark.parametrize(
    ("family", "config_name", "repo", "variant_id"), _BUILDS, ids=[b[3] for b in _BUILDS]
)
def test_a_model_built_from_the_original_repo_keeps_its_variant(
    weightless_mflux: Path, family: str, config_name: str, repo: str, variant_id: str
) -> None:
    """Bug: with model_path set, mflux or the detector takes another config (Qwen/Qwen-Image read as 2512)."""
    from _qwen_config import qwen_config
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
    from mflux.models.z_image.variants.z_image import ZImage

    from mlx_teacache import match_variant

    pipelines = {"flux1": Flux1, "flux2": Flux2Klein, "z_image": ZImage, "qwen": QwenImage}
    config = qwen_config(config_name) if family == "qwen" else getattr(ModelConfig, config_name)()
    commit = _cache_original_and_copies(weightless_mflux, repo)
    with watch_weights() as weights:
        flux = pipelines[family](quantize=4, model_config=config, model_path=original_repo(config))
    info = match_variant(flux.model_config, type(flux))
    assert info is not None
    assert (info.variant_id, info.calibrated) == (variant_id, True)
    assert weights.record() == {"weights_repo": repo, "model_revision": commit}


# ----- what each script loads and writes, with the real worker code -----


@pytest.fixture
def unguarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """No memory caps and no watchdog thread: they would outlive the worker in the test process."""
    import _mlx_caps
    import _mlx_watchdog
    import bench_klein_base_vs_distilled
    import bench_speedup

    monkeypatch.setattr(_mlx_caps, "install_caps", lambda **_kwargs: (1, 1, 1))
    for module in (_mlx_watchdog, bench_speedup, bench_klein_base_vs_distilled):
        monkeypatch.setattr(module, "arm_mlx_watchdog", lambda **_kwargs: None)


class _Captured:
    """Stands in for a calibration script's reducer after a full capture."""

    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.pairs: list[tuple[float, float]] = []

    def push(self, *_arrays: Any) -> None: ...

    def chunk_series(self) -> dict[str, list[float]]:
        return {"xs": [], "ys": []}

    def series(self, _signal: str) -> tuple[list[float], list[float]]:
        xs = [0.1 * (k + 1) for k in range(6)]
        return xs, [2 * x for x in xs]


def _printed(capsys: pytest.CaptureFixture[str], sentinel: str) -> dict[str, Any]:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(sentinel)]
    return dict(json.loads(lines[-1].removeprefix(sentinel)))


Run = Callable[[Path, pytest.MonkeyPatch, pytest.CaptureFixture[str]], dict[str, Any]]


def _bench_speedup(variant: str) -> Run:
    def run(_tmp: Path, _patch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
        import bench_speedup as script

        # no tokenizer and no encoder to encode with; test_bench_speedup_worker.py covers the encoding
        for step in ("precompute_prompt", "assert_prompt_cache_hit"):
            _patch.setattr(script, step, lambda *_a: None)
        script._worker_main(
            SimpleNamespace(  # type: ignore[arg-type]
                variant=variant,
                portrait=False,
                expect_checkpoint=None,
                condition="vanilla",
                rep=0,
                cap_gb=20,
                headroom_gib=4.0,
                num_inference_steps=None,
                guidance=None,
                save_to=None,
            )
        )
        return _printed(capsys, script.WORKER_RESULT_SENTINEL)

    return run


def _bench_klein(condition: str) -> Run:
    def run(_tmp: Path, _patch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
        import bench_klein_base_vs_distilled as script

        script._worker_main(
            SimpleNamespace(  # type: ignore[arg-type]
                size="4b",
                condition=condition,
                rep=0,
                quantize="4",
                height=512,
                width=512,
                wired_cap_gb=18,
                headroom_gib=4.0,
                save_to=None,
            )
        )
        return _printed(capsys, script.WORKER_RESULT_SENTINEL)

    return run


def _calibrate_flux1_capture(
    tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import calibrate_flux1 as script

    patch.setattr(script, "_Flux1PairReducer", lambda: _Captured(steps=25))
    script._capture_worker("dev", 0, chunk_dir=tmp, dry_run=False)
    return dict(json.loads((tmp / script._chunk_filename("dev", 0)).read_text()))


def _calibrate_flux1_sweep(
    tmp: Path, _patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import calibrate_flux1 as script

    script._sweep_worker("krea-dev", "vanilla", chunk_dir=tmp, dry_run=False)
    return dict(json.loads((tmp / script._sweep_chunk_filename("krea-dev", "vanilla")).read_text()))


def _calibrate_flux2(
    tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import calibrate_flux2 as script

    patch.setattr(script, "_capture_one_prompt", lambda *_a, **_k: _Captured(steps=4))
    script._run_worker(
        variant="klein-9b", idx=0, guidance=1.0, num_inference_steps=4, chunk_dir=tmp, dry_run=False
    )
    return dict(json.loads((tmp / script._chunk_filename("klein-9b", 0)).read_text()))


def _calibrate_z_image(
    tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import calibrate_z_image as script

    patch.setattr(sys, "argv", ["calibrate_z_image.py"])
    patch.setattr(script, "OUTPUT_JSON", str(tmp / "calibration.json"))
    patch.setattr(script, "_capture_one_prompt", lambda *_a, **_k: _Captured(steps=50))
    script.main()
    return dict(json.loads((tmp / "calibration.json").read_text()))


def _calibrate_qwen(model: str) -> Run:
    def run(tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
        import calibrate_qwen as script

        patch.setattr(script, "_register_memory_saver", lambda *_a: None)
        patch.setattr(script, "_capture_one_prompt", lambda *_a, **_k: _Captured(steps=2))
        script._run_worker(0, steps=2, chunk_dir=tmp, dry_run=False, model=model)
        return dict(json.loads((tmp / script._chunk_filename(0)).read_text()))

    return run


def _sweep_klein(tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    import sweep_threshold_klein_base_4b as script

    patch.setattr(script, "OUT_DIR", tmp / "images")
    script._run_worker("vanilla", chunk_dir=tmp, dry_run=False)
    return dict(json.loads((tmp / script._chunk_filename("vanilla")).read_text()))


def _sweep_z_image(
    tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import sweep_threshold_z_image as script

    patch.setattr(script, "OUT_DIR", tmp)
    patch.setattr(script, "THRESHOLDS", [])
    script.main()
    return dict(json.loads((tmp / "results_z_image.json").read_text()))


def _sweep_qwen(model: str) -> Run:
    def run(tmp: Path, patch: pytest.MonkeyPatch, _capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
        import sweep_threshold_qwen as script

        patch.setattr(script, "OUT_DIR", tmp / "images")
        patch.setattr(script, "_make_memory_saver", lambda *_a: SimpleNamespace())
        script._run_worker("vanilla", chunk_dir=tmp, dry_run=False, plain_q4=True, model=model)
        return dict(json.loads((tmp / script._chunk_filename("vanilla")).read_text()))

    return run


def _validate_klein(
    tmp: Path, _patch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    import validate_klein_base_9b as script

    script._worker("vanilla", tmp / "vanilla.png", 22)
    return _printed(capsys, script.WORKER_RESULT_SENTINEL)


_FLUX1 = "black-forest-labs/FLUX.1-"
_KLEIN = "black-forest-labs/FLUX.2-klein-"
_WORKERS: list[tuple[str, Run, str]] = [
    ("bench_speedup klein-4b", _bench_speedup("klein-4b"), _KLEIN + "4B"),
    ("bench_speedup klein-9b", _bench_speedup("klein-9b"), _KLEIN + "9B"),
    ("bench_speedup klein-base-4b", _bench_speedup("klein-base-4b"), _KLEIN + "base-4B"),
    ("bench_speedup klein-base-9b", _bench_speedup("klein-base-9b"), _KLEIN + "base-9B"),
    ("bench_speedup flux1-dev", _bench_speedup("flux1-dev"), _FLUX1 + "dev"),
    ("bench_speedup flux1-schnell", _bench_speedup("flux1-schnell"), _FLUX1 + "schnell"),
    ("bench_speedup krea-dev", _bench_speedup("krea-dev"), _FLUX1 + "Krea-dev"),
    ("bench_speedup z-image", _bench_speedup("z-image"), "Tongyi-MAI/Z-Image"),
    ("bench_speedup qwen", _bench_speedup("qwen"), "Qwen/Qwen-Image"),
    ("bench_speedup qwen-2512", _bench_speedup("qwen-2512"), "Qwen/Qwen-Image-2512"),
    ("bench_klein distilled", _bench_klein("distilled"), _KLEIN + "4B"),
    ("bench_klein base", _bench_klein("base"), _KLEIN + "base-4B"),
    ("calibrate_flux1 capture", _calibrate_flux1_capture, _FLUX1 + "dev"),
    ("calibrate_flux1 sweep", _calibrate_flux1_sweep, _FLUX1 + "Krea-dev"),
    ("calibrate_flux2", _calibrate_flux2, _KLEIN + "9B"),
    ("calibrate_z_image", _calibrate_z_image, "Tongyi-MAI/Z-Image"),
    ("calibrate_qwen", _calibrate_qwen("Qwen/Qwen-Image"), "Qwen/Qwen-Image"),
    ("calibrate_qwen --model", _calibrate_qwen("Qwen/Qwen-Image-2512"), "Qwen/Qwen-Image-2512"),
    ("calibrate_qwen --model alias", _calibrate_qwen("qwen-image-2512"), "Qwen/Qwen-Image-2512"),
    ("sweep_klein", _sweep_klein, _KLEIN + "base-4B"),
    ("sweep_z_image", _sweep_z_image, "Tongyi-MAI/Z-Image"),
    ("sweep_qwen", _sweep_qwen("Qwen/Qwen-Image"), "Qwen/Qwen-Image"),
    ("sweep_qwen --model", _sweep_qwen("Qwen/Qwen-Image-2512"), "Qwen/Qwen-Image-2512"),
    ("validate_klein_base_9b", _validate_klein, _KLEIN + "base-9B"),
]


@pytest.mark.mflux
@pytest.mark.usefixtures("unguarded")
@pytest.mark.parametrize(("run", "repo"), [w[1:] for w in _WORKERS], ids=[w[0] for w in _WORKERS])
def test_a_worker_reads_the_original_and_writes_it_down(
    weightless_mflux: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    run: Run,
    repo: str,
) -> None:
    """Bug: the script loads another repo than the one it is meant to measure, or its record does not say which."""
    commit = _cache_original_and_copies(weightless_mflux, repo)
    out = tmp_path / "out"
    out.mkdir()
    record = run(out, monkeypatch, capsys)
    assert (record.get("weights_repo"), record.get("model_revision")) == (repo, commit)


def _flux1_threshold_unit(tmp: Path) -> Path:
    import calibrate_flux1 as script

    for unit in ("vanilla", "t0.250"):
        script._sweep_worker("krea-dev", unit, chunk_dir=tmp, dry_run=False)
    return tmp / script._sweep_chunk_filename("krea-dev", "t0.250")


def _klein_threshold_unit(tmp: Path) -> Path:
    import sweep_threshold_klein_base_4b as script

    for unit in ("vanilla", "t0.250"):
        script._run_worker(unit, chunk_dir=tmp, dry_run=False)
    return tmp / script._chunk_filename("t0.250")


def _qwen_threshold_unit(tmp: Path) -> Path:
    import sweep_threshold_qwen as script

    for unit in ("vanilla", "t0.250"):
        script._run_worker(unit, chunk_dir=tmp, dry_run=False, plain_q4=True, model="Qwen/Qwen-Image")
    return tmp / script._chunk_filename("t0.250")


@pytest.mark.mflux
@pytest.mark.usefixtures("unguarded")
@pytest.mark.parametrize(
    ("run", "repo"),
    [
        (_flux1_threshold_unit, _FLUX1 + "Krea-dev"),
        (_klein_threshold_unit, _KLEIN + "base-4B"),
        (_qwen_threshold_unit, "Qwen/Qwen-Image"),
    ],
)
def test_a_threshold_unit_writes_its_weights_down_too(
    weightless_mflux: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[Path], Path],
    repo: str,
) -> None:
    """Bug: only the vanilla chunk of a sweep is recorded, so the summary refuses its own complete run."""
    import sweep_threshold_klein_base_4b
    import sweep_threshold_qwen

    import mlx_teacache

    stats = SimpleNamespace(skipped_count=0, computed_count=2, last_generation=None)
    handle = SimpleNamespace(stats=stats, variant_id="made-up")
    monkeypatch.setattr(mlx_teacache, "apply_teacache", lambda _flux, **_kwargs: nullcontext(handle))
    monkeypatch.setattr(sweep_threshold_qwen, "_make_memory_saver", lambda *_a: SimpleNamespace())
    images = tmp_path / "a" / "b" / "c" / "images"
    for script in (sweep_threshold_klein_base_4b, sweep_threshold_qwen):
        monkeypatch.setattr(script, "OUT_DIR", images)
    commit = _cache_original_and_copies(weightless_mflux, repo)
    chunk = json.loads(run(tmp_path).read_text())
    assert chunk["threshold"] == 0.25
    assert (chunk.get("weights_repo"), chunk.get("model_revision")) == (repo, commit)


_LOADERS = {
    "flux1-dev": _FLUX1 + "dev",
    "flux1-krea-dev": _FLUX1 + "Krea-dev",
    "klein-base-4b": _KLEIN + "base-4B",
    "klein-base-9b": _KLEIN + "base-9B",
    "z-image-base": "Tongyi-MAI/Z-Image",
    "qwen-image": "Qwen/Qwen-Image",
}


@pytest.mark.mflux
@pytest.mark.parametrize(("slug", "repo"), _LOADERS.items())
def test_every_comparison_recipe_loads_the_original(weightless_mflux: Path, slug: str, repo: str) -> None:
    """Bug: one loader of the comparison harness still leaves the choice of weights to mflux."""
    from _comparison_models import load_model
    from _comparison_recipes import recipe_for

    commit = _cache_original_and_copies(weightless_mflux, repo)
    with watch_weights() as weights:
        load_model(recipe_for(slug))
    assert weights.record() == {"weights_repo": repo, "model_revision": commit}


# ----- the report built from the chunks -----

Aggregate = Callable[[Path, pytest.MonkeyPatch, list[dict[str, str]]], dict[str, Any]]


def _add(path: Path, weights: dict[str, str]) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **weights}))


def _flux1_calibration(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import calibrate_flux1 as script

    for idx, record in enumerate(weights):
        script._capture_worker("dev", idx, chunk_dir=tmp, dry_run=True)
        _add(tmp / script._chunk_filename("dev", idx), record)
    script._run_capture(
        "dev", chunk_dir=tmp, n_prompts=2, max_prompts=None, fit_mode="origin", score=None, dry_run=True
    )
    return dict(json.loads((tmp / "calibration.json").read_text()))


def _flux1_sweep(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import calibrate_flux1 as script

    for unit, record in zip(("vanilla", "t0.200"), weights, strict=True):
        script._sweep_worker("dev", unit, chunk_dir=tmp, dry_run=True)
        _add(tmp / script._sweep_chunk_filename("dev", unit), record)
    script._run_sweep("dev", [0.2], chunk_dir=tmp, max_units=None, dry_run=True)
    return dict(json.loads((tmp / "sweep_summary.json").read_text()))


def _flux2_calibration(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import calibrate_flux2 as script

    patch.setattr(script, "CALIBRATION_PROMPTS", ("one", "two"))
    recipe: dict[str, Any] = {"guidance": 1.0, "num_inference_steps": 8, "chunk_dir": tmp, "dry_run": True}
    for idx, record in enumerate(weights):
        script._run_worker(variant="klein-4b", idx=idx, **recipe)
        _add(tmp / script._chunk_filename("klein-4b", idx), record)
    script._run_orchestrator(variant="klein-4b", fit_mode="origin", fit_branch_policy="worst", **recipe)
    return dict(json.loads(script._aggregate_path(tmp, "klein-4b", dry_run=True).read_text()))


def _qwen_calibration(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import calibrate_qwen as script

    patch.setattr(script, "N_HELDOUT", 1)
    recipe: dict[str, Any] = {"steps": 8, "chunk_dir": tmp, "dry_run": True, "model": "Qwen/Qwen-Image"}
    for idx, record in enumerate(weights):
        script._run_worker(idx, **recipe)
        _add(tmp / script._chunk_filename(idx), record)
    script._run_orchestrator(n_prompts=2, fit_mode="origin", **recipe)
    return dict(json.loads((tmp / "_calibration_qwen.json").read_text()))


def _klein_sweep(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import sweep_threshold_klein_base_4b as script

    patch.setattr(script, "THRESHOLDS", [0.17])
    for unit, record in zip(("vanilla", "t0.170"), weights, strict=True):
        script._run_worker(unit, chunk_dir=tmp, dry_run=True)
        _add(tmp / script._chunk_filename(unit), record)
    script._run_orchestrator(chunk_dir=tmp, dry_run=True)
    return dict(json.loads((tmp / "results.json").read_text()))


def _qwen_sweep(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import sweep_threshold_qwen as script

    for unit, record in zip(("vanilla", "t0.200"), weights, strict=True):
        script._run_worker(unit, chunk_dir=tmp, dry_run=True)
        _add(tmp / script._chunk_filename(unit), record)
    script._run_orchestrator(chunk_dir=tmp, dry_run=True, thresholds=[0.2])
    return dict(json.loads((tmp / "results_qwen.json").read_text()))


def _klein_bench(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import bench_klein_base_vs_distilled as script

    rep = {"elapsed_s": 9.0, "num_inference_steps": 4, "peak_memory_gb": 7.0}
    return script.aggregate_condition([{**rep, **record} for record in weights])


def _speedup_bench(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import bench_speedup as script

    model = {"model_name": "Tongyi-MAI/Z-Image", "base_model": None}
    vanilla, wrapper = ({"rep": 0, **model, **record} for record in weights)
    return script._report_checkpoint({"vanilla": [vanilla], "wrapper": [wrapper]})


def _klein_validation(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import validate_klein_base_9b as script

    result = {
        "rel_l1_thresh_used": 0.2,
        "elapsed_seconds": 9.0,
        "peak_memory_gb": 7.0,
        "wrapper_skipped": 1,
        "wrapper_computed": 3,
    }
    by_condition = dict(zip(("vanilla", "wrapper"), weights, strict=True))
    patch.setattr(script, "_check_memory_pressure", lambda: None)
    patch.setattr(script, "_detect_hardware", lambda: {})
    patch.setattr(script, "_compute_ssim", lambda *_a: 0.99)
    patch.setattr(script, "_spawn_worker", lambda condition, *_a: {**result, **by_condition[condition]})
    args = SimpleNamespace(mlx_memory_cap_gb=22, save_images_dir=None, output=tmp / "report.json")
    script._orchestrator_main(args)  # type: ignore[arg-type]
    return dict(json.loads((tmp / "report.json").read_text()))


def _comparison_result(condition: str, weights: dict[str, str]) -> dict[str, Any]:
    gib = 1024**3
    memory = {"peak_resident_bytes": gib, "peak_footprint_bytes": gib, "min_host_free_pct": 50.0}
    return {
        "condition": condition,
        "width": 512,
        "height": 512,
        "load_seconds": 1.0,
        "encode_seconds": 1.0,
        "generation_seconds": 4.0,
        "compute_seconds": [1.0, 1.0],
        "preview_seconds": [0.1, 0.1],
        "mlx_peak_load_bytes": gib,
        "mlx_peak_encode_bytes": gib,
        "mlx_peak_generation_bytes": gib,
        "memory": memory,
        "frames": 2,
        "released_encoders": [],
        "stamp": {"prompt_sha256": "p"},
        "git_sha": "abc1234",
        "mlx_teacache_version": "0.18.2",
        "rel_l1_thresh": 0.2,
        "decision_kinds": ["computed", "computed"],
        "skipped": 0,
        "computed": 2,
        "max_consecutive_skips": 0,
        "skip_pattern": "CC",
        **weights,
    }


def _comparison_entry(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import bench_comparison as script
    from _comparison_recipes import recipe_for

    a, b = (_comparison_result(c, w) for c, w in zip("ab", weights, strict=True))
    return script.assemble_entry(
        recipe_for("z-image-base"), a, b, ssim=1.0, provenance={}, mflux_compiles_on_this_chip=False
    )


def _comparison_probe(tmp: Path, patch: pytest.MonkeyPatch, weights: list[dict[str, str]]) -> dict[str, Any]:
    import bench_comparison as script
    from _comparison_recipes import recipe_for

    a, b = (_comparison_result(c, w) for c, w in zip("ab", weights, strict=True))
    versions = {"mflux": "0.25.0", "mlx": "0.32.5", "mlx_taef": "0.8.3"}
    return script.probe_record_from_worker(
        recipe_for("z-image-base"),
        script.merge_probe_results(a, b),
        working_set_bytes=24 * 1024**3,
        versions=versions,
    )


_AGGREGATES: list[Any] = [
    _flux1_calibration,
    _flux1_sweep,
    _flux2_calibration,
    _qwen_calibration,
    pytest.param(_klein_sweep, marks=pytest.mark.mflux),  # these two scripts import Pillow and scikit-image
    pytest.param(_qwen_sweep, marks=pytest.mark.mflux),
    _klein_bench,
    _speedup_bench,
    _klein_validation,
    _comparison_entry,
    _comparison_probe,
]


@pytest.mark.parametrize("aggregate", _AGGREGATES)
def test_a_report_names_the_weights_of_its_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aggregate: Aggregate
) -> None:
    """Bug: the chunks say what was read, but the report people quote does not."""
    report = aggregate(tmp_path, monkeypatch, [_ORIGINAL, _ORIGINAL])
    assert (report.get("weights_repo"), report.get("model_revision")) == (
        "Tongyi-MAI/Z-Image",
        _Z_IMAGE_COMMIT,
    )


@pytest.mark.parametrize("aggregate", _AGGREGATES)
def test_a_report_refuses_chunks_of_different_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aggregate: Aggregate
) -> None:
    """Bug: a resumed run mixes the original and the copy in one report."""
    with pytest.raises(SystemExit, match=r"different (weights|checkpoints)"):
        aggregate(tmp_path, monkeypatch, [_ORIGINAL, _COPY])


@pytest.mark.parametrize("aggregate", _AGGREGATES)
def test_chunks_from_before_the_record_still_make_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aggregate: Aggregate
) -> None:
    """Bug: an older chunk set crashes the report, or the report names weights nobody recorded."""
    report = aggregate(tmp_path, monkeypatch, [{}, {}])
    assert (report.get("weights_repo"), report.get("model_revision")) == (None, None)


def test_a_quality_probe_record_names_the_weights() -> None:
    """Bug: the one-image probe record, used to pick a setting, does not say which weights drew the image."""
    import bench_comparison as script
    from _comparison_recipes import recipe_for

    versions = {"mflux": "0.25.0", "mlx": "0.32.5", "mlx_taef": "0.8.3"}
    result = _comparison_result("a", _ORIGINAL)
    record = script.quality_probe_record(
        "probe", recipe_for("z-image-base"), overrides={}, result=result, versions=versions
    )
    assert (record["weights_repo"], record["model_revision"]) == ("Tongyi-MAI/Z-Image", _Z_IMAGE_COMMIT)
