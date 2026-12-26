"""The variant registry must isolate each variant's import + metadata so a single
malformed variant fails `import mlx_teacache` with a CalibrationError that NAMES
the offending subpackage — not an opaque ImportError / AttributeError / KeyError
(backlog 0031 #4). v0.8.0 already validated COEFFICIENTS; these pin the import
isolation + META-key validation that were still missing.
"""

import importlib
import types

import pytest

from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit
from mlx_teacache.errors import CalibrationError
from mlx_teacache.variants import _build_one, _validate_meta


def test_validate_meta_rejects_non_dict() -> None:
    with pytest.raises(CalibrationError) as ei:
        _validate_meta(None, subname="ghost")
    assert ei.value.variant_id == "ghost"


def test_validate_meta_rejects_missing_required_key() -> None:
    with pytest.raises(CalibrationError) as ei:
        _validate_meta({"display_name": "X", "license": "Y"}, subname="ghost")
    assert "variant_id" in ei.value.reason


def test_validate_meta_accepts_complete_meta() -> None:
    meta = {"variant_id": "v", "display_name": "D", "license": "L", "non_distilled": True}
    assert _validate_meta(meta, subname="v") is meta


def test_build_one_wraps_import_failure_in_named_calibration_error(monkeypatch) -> None:
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "mlx_teacache.variants.phantom.config":
            raise RuntimeError("boom in config")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(CalibrationError) as ei:
        _build_one("mlx_teacache.variants.phantom", "phantom")
    assert ei.value.variant_id == "phantom"


_VALID_CONFIG = types.SimpleNamespace(
    META={"variant_id": "phantom", "display_name": "Phantom", "license": "L", "non_distilled": True},
    COEFFICIENTS=(0.0, 0.0, 0.0, 1.0, 0.0),
    DEFAULT_THRESH=0.2,
    BUILTIN=BuiltinFit(
        coefficients=(0.0, 0.0, 0.0, 1.0, 0.0),
        provenance=Provenance(source="builtin", default_thresh=0.2),
        default_thresh=0.2,
        calibrated_range=None,
    ),
)


@pytest.mark.parametrize(
    ("detect", "fragment"),
    [
        (types.SimpleNamespace(matches=lambda f: False, MODEL_NAMES=("p",)), "matches_config"),
        (
            types.SimpleNamespace(matches=lambda f: False, matches_config=lambda c, k: False, MODEL_NAMES=()),
            "MODEL_NAMES",
        ),
        (
            types.SimpleNamespace(
                matches=lambda f: False, matches_config=lambda c, k: False, MODEL_NAMES=["p"]
            ),
            "MODEL_NAMES",
        ),
        (
            types.SimpleNamespace(
                matches=lambda f: False, matches_config=lambda c, k: False, MODEL_NAMES=("",)
            ),
            "MODEL_NAMES",
        ),
        (
            types.SimpleNamespace(
                matches=lambda f: False,
                matches_config=lambda c, k: False,
                MODEL_NAMES=("p",),
                is_calibrated_checkpoint=lambda c, name: True,
            ),
            "hf_model_id",
        ),
    ],
)
def test_build_one_requires_the_config_level_detector(monkeypatch, detect, fragment) -> None:
    """Bug: a variant without matches_config or usable MODEL_NAMES (missing, a list, an empty name a user could never
    type), or with a checkpoint check but no META["hf_model_id"] to check against, registers, and match_variant then
    fails with a KeyError or AttributeError for every caller instead of the import naming the broken variant."""
    modules = {
        "mlx_teacache.variants.phantom.config": _VALID_CONFIG,
        "mlx_teacache.variants.phantom.detect": detect,
    }
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *a, **k: modules.get(name) or real_import(name, *a, **k)
    )
    with pytest.raises(CalibrationError, match=fragment) as caught:
        _build_one("mlx_teacache.variants.phantom", "phantom")
    assert caught.value.variant_id == "phantom"


@pytest.mark.parametrize(
    ("meta_extra", "fragment"),
    [
        ({}, "non_distilled"),
        ({"non_distilled": None}, "non_distilled"),
        ({"non_distilled": 0}, "non_distilled"),
        ({"non_distilled": "False"}, "non_distilled"),
    ],
)
def test_non_distilled_is_required_and_boolean(meta_extra, fragment) -> None:
    """Bug: a new variant without META["non_distilled"] (or with a truthy/falsy non-bool) silently counts as
    non-distilled, so apply_teacache never tells its callers the gate skips nothing."""
    meta = {"variant_id": "v", "display_name": "D", "license": "L", **meta_extra}
    with pytest.raises(CalibrationError, match=fragment) as caught:
        _validate_meta(meta, subname="ghost")
    assert caught.value.variant_id == "v"


@pytest.mark.parametrize("flag", [True, False])
def test_build_one_carries_non_distilled_into_the_entry(monkeypatch, flag) -> None:
    """Bug: the registry entry drops META["non_distilled"], so the apply-time check reads a default."""
    config = types.SimpleNamespace(
        META={**_VALID_CONFIG.META, "non_distilled": flag, "hf_model_id": "someone/phantom"},
        COEFFICIENTS=_VALID_CONFIG.COEFFICIENTS,
        DEFAULT_THRESH=0.2,
        BUILTIN=_VALID_CONFIG.BUILTIN,
    )
    detect = types.SimpleNamespace(
        matches=lambda f: False, matches_config=lambda c, k: False, MODEL_NAMES=("p",)
    )
    modules = {
        "mlx_teacache.variants.phantom.config": config,
        "mlx_teacache.variants.phantom.detect": detect,
    }
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *a, **k: modules.get(name) or real_import(name, *a, **k)
    )
    _, entry = _build_one("mlx_teacache.variants.phantom", "phantom")
    assert entry["non_distilled"] is flag
