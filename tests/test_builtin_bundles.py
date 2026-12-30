"""Each variant keeps its built-in calibration (polynomial, provenance, default threshold, calibrated range) in one
bundle, `BUILTIN` in its config.py. The bundle agrees with itself and with the constants next to it, apply() gates
with it, and the registry refuses a variant whose bundle is missing or disagrees. Pure-core: no mflux, no weights."""

import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit
from mlx_teacache.errors import CalibrationError
from mlx_teacache.variants import _REGISTRY, _build_one
from tests._fakes import FaithfulCallbackRegistry

_COEFFS = (1.0, 2.0, 3.0, 4.0, 0.0)


def _config(variant_id: str) -> ModuleType:
    return importlib.import_module(f"mlx_teacache.variants.{variant_id.replace('-', '_')}.config")


@pytest.mark.parametrize("variant_id", sorted(_REGISTRY))
def test_every_variant_ships_one_bundle(variant_id: str) -> None:
    """Bug: the registry entry reports another default threshold than the bundle apply() gates with."""
    config = _config(variant_id)
    bundle = getattr(config, "BUILTIN", None)
    assert isinstance(bundle, BuiltinFit)
    assert bundle.provenance.source == "builtin"
    assert bundle.coefficients == config.COEFFICIENTS
    assert bundle.calibrated_range == getattr(config, "CALIBRATED_RANGE", None)
    assert bundle.default_thresh == config.DEFAULT_THRESH
    assert bundle.provenance.default_thresh == config.DEFAULT_THRESH
    assert _REGISTRY[variant_id]["default_thresh"] == config.DEFAULT_THRESH


def test_no_two_variants_share_a_provenance_revision() -> None:
    """Bug: a variant that reuses another's polynomial (Klein base 9B, FLUX.1 schnell) takes over its provenance
    too, so its handle claims the other variant's calibration record."""
    revisions = [_config(variant_id).BUILTIN.provenance.revision for variant_id in sorted(_REGISTRY)]
    assert None not in revisions
    assert len(set(revisions)) == len(revisions)


@pytest.mark.parametrize("variant_id", sorted(_REGISTRY))
def test_apply_records_the_bundle(variant_id: str) -> None:
    """Bug: an integration still builds its own copy of the calibration, so an edit to the config's bundle never
    reaches the patched model. A verbatim copy compares equal, so the provenance, the coefficients and the
    calibrated range are checked by identity."""
    bundle = _config(variant_id).BUILTIN
    model = SimpleNamespace(
        transformer=SimpleNamespace(name="real-transformer"),
        callbacks=FaithfulCallbackRegistry(),
        generate_image=lambda **kw: "image",
    )
    handle: Any = _REGISTRY[variant_id]["load_integration"]()(model)
    try:
        assert handle.provenance is bundle.provenance
        assert handle.coefficients is bundle.coefficients
        assert handle._session.calibrated_range is bundle.calibrated_range
        # 0.20 is the package fallback for a variant that ships no default of its own.
        assert handle.rel_l1_thresh == (0.20 if bundle.default_thresh is None else bundle.default_thresh)
    finally:
        handle.restore()


@pytest.mark.parametrize(
    ("provenance", "default_thresh", "fragment"),
    [
        pytest.param(Provenance(source="user", default_thresh=0.17), 0.17, "source", id="user-source"),
        pytest.param(
            Provenance(source="builtin", default_thresh=0.25), 0.17, "default_thresh", id="another-default"
        ),
        pytest.param(Provenance(source="builtin"), 0.17, "default_thresh", id="provenance-without-default"),
        pytest.param(
            Provenance(source="builtin", default_thresh=0.17),
            None,
            "default_thresh",
            id="fit-without-default",
        ),
    ],
)
def test_a_bundle_refuses_a_provenance_that_disagrees(
    provenance: Provenance, default_thresh: float | None, fragment: str
) -> None:
    """Bug: one clause of the bundle's check is dropped, so a handle can report a user provenance, or a default
    threshold the model does not gate with, for built-in coefficients."""
    with pytest.raises(ValueError, match=fragment):
        BuiltinFit(
            coefficients=_COEFFS, provenance=provenance, default_thresh=default_thresh, calibrated_range=None
        )


@pytest.mark.parametrize("default_thresh", [0.17, 0.0, None])
def test_a_bundle_accepts_a_provenance_that_agrees(default_thresh: float | None) -> None:
    """Bug: the check refuses a variant without a default threshold (distilled Klein) or reads 0.0 as missing."""
    bundle = BuiltinFit(
        coefficients=_COEFFS,
        provenance=Provenance(source="builtin", default_thresh=default_thresh),
        default_thresh=default_thresh,
        calibrated_range=None,
    )
    assert bundle.default_thresh == default_thresh


_PHANTOM_CONFIG = """
from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit

META = {{
    "variant_id": "phantom-id",
    "display_name": "Phantom",
    "license": "L",
    "non_distilled": True,
    "hf_model_id": "someone/phantom",
}}
COEFFICIENTS = (1.0, 2.0, 3.0, 4.0, 0.0)
DEFAULT_THRESH = 0.17


def bundle(coefficients=COEFFICIENTS, default_thresh=0.17, provenance_default=0.17, calibrated_range=None):
    return BuiltinFit(
        coefficients=coefficients,
        provenance=Provenance(source="builtin", default_thresh=provenance_default),
        default_thresh=default_thresh,
        calibrated_range=calibrated_range,
    )


{last_lines}
"""
_PHANTOM_DETECT = """
MODEL_NAMES = ("phantom",)


def matches(flux):
    return False


def matches_config(model_config, pipeline_class):
    return False
"""


@pytest.fixture
def phantom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Writes an otherwise valid variant package named `phantom_variant` whose config.py ends with the given lines."""
    package = tmp_path / "phantom_variant"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "detect.py").write_text(_PHANTOM_DETECT, encoding="utf-8")

    def write(last_lines: str) -> None:
        (package / "config.py").write_text(_PHANTOM_CONFIG.format(last_lines=last_lines), encoding="utf-8")
        monkeypatch.syspath_prepend(tmp_path)

    yield write
    for name in [m for m in sys.modules if m.split(".")[0] == "phantom_variant"]:
        del sys.modules[name]


def test_a_bundle_whose_provenance_disagrees_fails_at_registry_build(phantom: Callable[[str], None]) -> None:
    """Bug: the bundle's own check is gone, so a variant whose provenance names another default threshold registers."""
    phantom("BUILTIN = bundle(provenance_default=0.25)")
    with pytest.raises(CalibrationError, match="default_thresh") as caught:
        _build_one("phantom_variant", "phantom_variant")
    assert caught.value.variant_id == "phantom_variant"


@pytest.mark.parametrize(
    ("last_lines", "fragment"),
    [
        pytest.param("", "BUILTIN", id="no-bundle"),
        pytest.param(
            "BUILTIN = {'coefficients': COEFFICIENTS, 'default_thresh': 0.17}", "BUILTIN", id="not-a-bundle"
        ),
        pytest.param(
            "BUILTIN = bundle(coefficients=(1.0, 2.0, 3.0, 4.5, 0.0))",
            "COEFFICIENTS",
            id="other-coefficients",
        ),
        pytest.param(
            "BUILTIN = bundle(default_thresh=0.25, provenance_default=0.25)",
            "DEFAULT_THRESH",
            id="other-default",
        ),
        pytest.param(
            "CALIBRATED_RANGE = (0.1, 0.2)\nBUILTIN = bundle()", "CALIBRATED_RANGE", id="range-left-out"
        ),
        pytest.param(
            "BUILTIN = bundle(calibrated_range=(0.1, 0.2))", "CALIBRATED_RANGE", id="range-not-declared"
        ),
    ],
)
def test_the_registry_refuses_a_bundle_that_is_not_the_configs(
    phantom: Callable[[str], None], last_lines: str, fragment: str
) -> None:
    """Bug: a variant whose bundle is missing, is no bundle, or drifted from the constants beside it registers, and
    apply() then gates with numbers the config does not show."""
    phantom(last_lines)
    with pytest.raises(CalibrationError, match=fragment) as caught:
        _build_one("phantom_variant", "phantom_variant")
    assert caught.value.variant_id == "phantom-id"


def test_a_matching_bundle_registers_with_its_default(phantom: Callable[[str], None]) -> None:
    """Bug: the registry check refuses a good bundle, or the entry loses the default threshold."""
    phantom("BUILTIN = bundle()")
    variant_id, entry = _build_one("phantom_variant", "phantom_variant")
    assert variant_id == "phantom-id"
    assert entry["default_thresh"] == 0.17


@pytest.mark.parametrize(
    ("last_lines", "fragment"),
    [
        pytest.param("del COEFFICIENTS", "COEFFICIENTS attribute is missing", id="missing"),
        pytest.param("COEFFICIENTS = (1.0, 2.0)", "must have length 5", id="too-short"),
    ],
)
def test_a_bad_coefficients_constant_is_reported_before_the_bundle(
    phantom: Callable[[str], None], last_lines: str, fragment: str
) -> None:
    """Bug: the bundle check runs first, so a variant with broken COEFFICIENTS and no bundle is told about the bundle
    instead of the broken constant."""
    phantom(last_lines)
    with pytest.raises(CalibrationError, match=fragment) as caught:
        _build_one("phantom_variant", "phantom_variant")
    assert caught.value.variant_id == "phantom-id"
