"""The Qwen apply core reads every per-checkpoint value from the calibration it is given, so a second
checkpoint can reuse the forward with its own fit. Mflux lane: the fake comes from the variant fakes."""

import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlx_teacache import apply_teacache
from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache.errors import TeaCacheUncalibratedCheckpointWarning
from mlx_teacache.integrations.mflux.forward_qwen import QwenCalibration, apply_qwen
from tests._fakes import FaithfulCallbackRegistry
from tests._variant_fakes import fake_for_variant

_COEFFS = (1.0, 2.0, 3.0, 4.0, 0.0)


def _calibration(hf_model_id: str = "Qwen/Qwen-Image") -> QwenCalibration:
    return QwenCalibration(
        variant_id="qwen-test",
        coefficients=_COEFFS,
        calibrated_range=(0.1, 0.2),
        default_thresh=0.42,
        provenance=Provenance(
            source="builtin",
            revision="test-revision",
            calibration_dataset="test",
            fit_metric="test",
            fit_metric_value=0.5,
            reference_url="https://example.invalid/test",
            default_thresh=0.42,
        ),
        hf_model_id=hf_model_id,
    )


def _gate_handle(flux):
    return next(cb for cb in flux.callbacks.before_loop if hasattr(cb, "_handle"))._handle


def test_apply_qwen_uses_the_calibration_it_is_given():
    """Bug: apply_qwen still reads the original variant's module-level coefficients, range or default
    threshold instead of the calibration argument."""
    flux = fake_for_variant("qwen-image")
    handle = apply_qwen(flux, _calibration())
    assert handle.coefficients == _COEFFS
    assert handle.rel_l1_thresh == 0.42
    assert handle.provenance.revision == "test-revision"
    assert _gate_handle(flux).calibrated_range == (0.1, 0.2)
    handle.restore()


def test_caller_coefficients_override_the_calibration_and_drop_its_range():
    """Bug: the calibration's range clamps a caller's own polynomial."""
    flux = fake_for_variant("qwen-image")
    handle = apply_qwen(flux, _calibration(), coefficients=(0.0, 0.0, 0.0, 1.0, 0.0))
    assert handle.coefficients == (0.0, 0.0, 0.0, 1.0, 0.0)
    assert handle.rel_l1_thresh == 0.20
    assert _gate_handle(flux).calibrated_range is None
    handle.restore()


@pytest.mark.parametrize(
    ("provenance", "fragment"),
    [
        pytest.param(Provenance(source="user", default_thresh=0.42), "source", id="user-source"),
        pytest.param(
            Provenance(source="builtin", default_thresh=0.25), "default_thresh", id="another-default"
        ),
    ],
)
def test_a_provenance_that_disagrees_is_refused_before_the_model_is_patched(provenance, fragment):
    """Bug: apply_qwen patches with a calibration whose provenance is not built-in or records another default
    threshold, or refuses it only after the transformer, generate_image or the callbacks were touched."""
    flux = _loaded("Qwen/Qwen-Image")
    before = dict(vars(flux))
    with pytest.raises(ValueError, match=fragment):
        apply_qwen(flux, replace(_calibration(), provenance=provenance))
    assert vars(flux).keys() == before.keys()
    assert all(vars(flux)[name] is value for name, value in before.items())
    assert not any(vars(flux.callbacks).values())


def _loaded(model_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        transformer=SimpleNamespace(name="real-qwen-transformer"),
        callbacks=FaithfulCallbackRegistry(),
        generate_image=lambda **kw: "image",
        model_config=SimpleNamespace(model_name=model_name, base_model=None, aliases=["qwen-image"]),
    )


def test_apply_qwen_leaves_the_checkpoint_check_to_apply_teacache():
    """Bug: the Qwen-only check stays in apply_qwen after apply_teacache took it over for every variant, so a Qwen
    model on another checkpoint warns twice (filterwarnings = error turns this one into a failure)."""
    apply_qwen(_loaded("Qwen/Qwen-Image"), _calibration("Qwen/Qwen-Image-2512"), rel_l1_thresh=0.25).restore()


def test_the_warning_points_at_the_caller_of_apply_teacache():
    """Bug: the extra apply_qwen frame shifts the warning onto mlx_teacache internals (api.py or the
    variant's apply) instead of the user's call."""
    flux = _loaded("Qwen/Qwen-Image-2512")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        handle = apply_teacache(flux, rel_l1_thresh=0.25)
    handle.restore()
    ours = [w for w in record if issubclass(w.category, TeaCacheUncalibratedCheckpointWarning)]
    assert len(ours) == 1
    assert Path(ours[0].filename).resolve() == Path(__file__).resolve()
