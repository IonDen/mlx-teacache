"""Qwen-Image-2512 integration. Uses the Qwen-Image proxy and forward through `apply_qwen`; only the calibration
differs. mflux imported lazily (the registry loads this only after detect.matches() wins)."""

from typing import Any

from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.integrations.mflux.forward_qwen import QwenCalibration, apply_qwen

from .config import BUILTIN, META

# The Qwen forward needs both values; BuiltinFit allows None for either.
assert BUILTIN.calibrated_range is not None
assert BUILTIN.default_thresh is not None

CALIBRATION_2512 = QwenCalibration(
    variant_id=META["variant_id"],
    coefficients=BUILTIN.coefficients,
    calibrated_range=BUILTIN.calibrated_range,
    default_thresh=BUILTIN.default_thresh,
    provenance=BUILTIN.provenance,
    hf_model_id=META["hf_model_id"],
)


def apply(
    flux: Any,
    *,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, float, float, float, float] | None = None,
    skip_first_n_steps: int = 1,
    skip_last_n_steps: int = 1,
) -> TeaCacheHandle:
    """Qwen-Image-2512 apply: the shared Qwen apply with this checkpoint's calibration.

    A one-line delegator on purpose: apply_qwen's uncalibrated-checkpoint warning uses a stacklevel that assumes
    exactly one wrapper frame between it and apply_teacache."""
    return apply_qwen(
        flux,
        CALIBRATION_2512,
        rel_l1_thresh=rel_l1_thresh,
        coefficients=coefficients,
        skip_first_n_steps=skip_first_n_steps,
        skip_last_n_steps=skip_last_n_steps,
    )
