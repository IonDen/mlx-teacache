"""Every script and real-weights test that builds an mflux model names the original repo as ``model_path``.

Without it, mflux 0.25+ can load a pre-quantized copy for ``quantize=N``, and the numbers would belong to other weights
than the report says. The rule is read from the parsed source, one build at a time, so a comment cannot satisfy it."""

import ast
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py"))
REAL_WEIGHTS_TESTS = [
    *sorted((ROOT / "tests").glob("test_parity_*.py")),
    *sorted((ROOT / "tests").glob("test_image_quality_*.py")),
    ROOT / "tests" / "test_api.py",
    ROOT / "tests" / "generate_references.py",
    ROOT / "tests" / "variants" / "flux1_dev" / "test_integration_smoke.py",
]

_PIPELINES = frozenset({"Flux1", "Flux2Klein", "ZImage", "QwenImage"})
_PIPELINE_MODULE = re.compile(r"mflux\.models\..+\.variants\b")
# Functions that build a model for their caller; the caller watches the build.
_LOADERS = frozenset({"load_model", "_load_flux", "_load_klein"})


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _pipelines(tree: ast.Module) -> frozenset[str]:
    """The known pipeline classes, and whatever else the file imports from an mflux ``variants`` module."""
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and _PIPELINE_MODULE.match(node.module or "")
        for alias in node.names
    }
    return _PIPELINES | imported


def _builds(tree: ast.Module) -> Iterator[ast.Call]:
    """Every ``Pipeline(...)`` and ``Pipeline.from_name(...)`` call. ``Pipeline.__new__`` makes a fake without weights."""
    pipelines = _pipelines(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            method = (
                node.func if isinstance(node.func, ast.Attribute) and node.func.attr != "__new__" else None
            )
            if _name(node.func) in pipelines or (method is not None and _name(method.value) in pipelines):
                yield node


def _names_the_configs_repo(path: ast.expr, config: ast.expr, repo_of: Callable[[str], str] | None) -> bool:
    if isinstance(path, ast.Call) and _name(path.func) == "original_repo" and len(path.args) == 1:
        return ast.dump(path.args[0]) == ast.dump(config)
    if isinstance(path, ast.Attribute) and path.attr == "model_name":
        return ast.dump(path.value) == ast.dump(config)
    if repo_of is not None and isinstance(path, ast.Constant) and isinstance(config, ast.Call):
        return path.value == repo_of(str(_name(config.func)))
    return False


def _unnamed(source: str, repo_of: Callable[[str], str] | None = None) -> list[int]:
    """Lines of the builds whose ``model_path`` is not the repo of their own ``model_config``. A repo written out as a
    string counts only with ``repo_of``, which gives the repo of a ``ModelConfig`` factory."""
    lines = []
    for build in _builds(ast.parse(source)):
        given = {kw.arg: kw.value for kw in build.keywords}
        path, config = given.get("model_path"), given.get("model_config")
        if path is None or config is None or not _names_the_configs_repo(path, config, repo_of):
            lines.append(build.lineno)
    return sorted(lines)


def _unwatched(source: str) -> list[int]:
    """Lines of the model loads outside a ``with watch_weights()`` block: builds, and calls of a loader function."""
    tree = ast.parse(source)
    allowed: set[ast.AST] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.FunctionDef) and node.name in _LOADERS) or (
            isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Call) and _name(item.context_expr.func) == "watch_weights"
                for item in node.items
            )
        ):
            allowed.update(ast.walk(node))
    loads = [
        *_builds(tree),
        *(n for n in ast.walk(tree) if isinstance(n, ast.Call) and _name(n.func) in _LOADERS),
    ]
    return sorted(node.lineno for node in loads if node not in allowed)


def _build_count(files: list[Path]) -> int:
    return sum(len(list(_builds(ast.parse(path.read_text())))) for path in files)


# ----- the rule, on small sources -----


@pytest.mark.parametrize(
    "build",
    [
        "ZImage(quantize=8, model_config=ModelConfig.z_image())",
        "Flux1.from_name('dev', quantize=4)",
        "variants.ZImage(quantize=8, model_config=cfg)",
        "ZImage(quantize=8, model_config=cfg, model_path=None)",
        "ZImage(quantize=8, model_config=cfg, model_path='mflux-community/z-image-base-mflux-q8')",
        "ZImage(quantize=8, model_config=cfg, model_path=original_repo(other))",
        "ZImage(quantize=8, model_path=original_repo(cfg))",
        "ZImage(quantize=8, model_config=cfg)  # model_path=original_repo(cfg)",
    ],
)
def test_a_build_without_its_configs_repo_is_found(build: str) -> None:
    """Bug: the check accepts a missing path, a path of another model, or one that is only in a comment."""
    assert _unnamed(f"\nflux = {build}\n") == [2]


def test_a_pipeline_class_the_check_does_not_know_by_name_is_found() -> None:
    """Bug: a script for a new model family is not looked at, because only four class names are known."""
    source = (
        "from mflux.models.krea2.variants.txt2img.krea2 import Krea2 as K\nK(quantize=4, model_config=cfg)\n"
    )
    assert _unnamed(source) == [2]


def test_a_build_with_its_configs_repo_passes() -> None:
    """Bug: the check rejects the form the scripts and the tests use, so it can only be switched off."""
    assert _unnamed("ZImage(quantize=8, model_config=c.z(), model_path=original_repo(c.z()))\n") == []
    assert _unnamed("ZImage(quantize=8, model_config=cfg, model_path=cfg.model_name)\n") == []
    assert _unnamed("fake = ZImage.__new__(ZImage)\n") == []


def test_a_written_out_repo_must_be_the_configs_own() -> None:
    """Bug: a mistyped repo id in a test loads another checkpoint, or a string passes where nothing can check it."""
    source = "ZImage(quantize=8, model_config=ModelConfig.z_image(), model_path='org/z')\n"
    assert _unnamed(source, {"z_image": "org/z"}.__getitem__) == []
    assert _unnamed(source, {"z_image": "org/other"}.__getitem__) == [1]
    assert _unnamed(source) == [1]


def test_a_load_outside_the_watched_block_is_found() -> None:
    """Bug: a script loads a model and records nothing, or a loader function that its caller watches is reported."""
    source = (
        "def _load_flux():\n"
        "    return ZImage(quantize=8)\n"
        "with watch_weights() as weights:\n"
        "    flux = _load_flux()\n"
        "flux = _load_flux()\n"
        "with open('x') as f:\n"
        "    flux = ZImage(quantize=8)\n"
    )
    assert _unwatched(source) == [5, 7]


# ----- the repository -----


def test_every_script_names_the_original_weights() -> None:
    """Bug: a script builds a model with ``quantize=`` and no ``model_path``, so mflux may load the copy."""
    assert _build_count(SCRIPTS) >= 19, "the check no longer sees the model builds in scripts/"
    unnamed = [f"{path.name}:{line}" for path in SCRIPTS for line in _unnamed(path.read_text())]
    assert unnamed == []


def test_every_script_watches_what_it_loads() -> None:
    """Bug: a script loads a model outside ``watch_weights``, so it has nothing true to record."""
    unwatched = [f"{path.name}:{line}" for path in SCRIPTS for line in _unwatched(path.read_text())]
    assert unwatched == []


@pytest.mark.mflux
def test_every_real_weights_test_names_the_original_weights() -> None:
    """Bug: a parity or image-quality run compares TeaCache with the copy, not with the calibrated checkpoint, or the
    reference latents are regenerated from the copy."""
    from mflux.models.common.config.model_config import ModelConfig

    def repo_of(factory: str) -> str:
        return str(getattr(ModelConfig, factory)().model_name)

    assert _build_count(REAL_WEIGHTS_TESTS) >= 33, "the check no longer sees the model builds in tests/"
    unnamed = [
        f"{path.name}:{line}" for path in REAL_WEIGHTS_TESTS for line in _unnamed(path.read_text(), repo_of)
    ]
    assert unnamed == []


def _records_in(source: str, function: str) -> int:
    """How often ``function`` spreads ``weights.record()`` into a dict it builds."""
    want = ast.dump(ast.parse("weights.record()", mode="eval").body)
    return sum(
        key is None and ast.dump(value) == want
        for outer in ast.walk(ast.parse(source))
        if isinstance(outer, ast.FunctionDef) and outer.name == function
        for node in ast.walk(outer)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
    )


def test_the_comparison_worker_writes_its_weights_into_the_result() -> None:
    """Bug: ``_run_generation``, which only runs with a real model, drops the record it watched."""
    source = (ROOT / "scripts" / "bench_comparison.py").read_text()
    assert _records_in(source, "_run_generation") == 1
    assert _records_in("def f():\n    # {**weights.record()}\n    return {'a': weights.record()}\n", "f") == 0
