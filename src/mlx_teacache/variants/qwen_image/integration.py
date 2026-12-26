"""Qwen-Image integration: ORIGINAL_CALIBRATION and apply(), which runs the
shared Qwen-Image apply (integrations/mflux/forward_qwen.py) with this checkpoint's calibration.

mflux is never imported at module level (the registry loads this only after detect.matches() wins).
"""

from typing import Any

from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.integrations.mflux.forward_qwen import QwenCalibration, apply_qwen

from .config import BUILTIN, META

# The Qwen forward needs both values; BuiltinFit allows None for either.
assert BUILTIN.calibrated_range is not None
assert BUILTIN.default_thresh is not None

ORIGINAL_CALIBRATION = QwenCalibration(
    variant_id="qwen-image",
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
    """Qwen-Image apply. Proxies flux.transformer; lifecycle-callback driven."""
    return apply_qwen(
        flux,
        ORIGINAL_CALIBRATION,
        rel_l1_thresh=rel_l1_thresh,
        coefficients=coefficients,
        skip_first_n_steps=skip_first_n_steps,
        skip_last_n_steps=skip_last_n_steps,
    )
