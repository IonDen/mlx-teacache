"""FLUX.2 Klein base 4B configuration. mflux-free."""

from typing import Any

from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit

# Origin-constrained polyfit, derived in-repo on 2026-05-17 from
# flux2-klein-base-4B at 25-step schedule (non-distilled). The trailing
# 0.0 reflects the origin constraint (poly(0) = 0). Coefficient values
# read from scripts/_calibration_flux2_klein_base_4b.json's
# coefficients_c4_to_c0 field. R^2 is low (0.106) — much lower than
# FLUX.1-family or Klein 9B. The polynomial output range [0.144, 0.233]
# straddles the package default rel_l1_thresh=0.20, so the gate is
# structurally capable of engaging (unlike distilled Klein 4B/9B where
# the polynomial never dips below 0.20). The bench in v0.4.0's release
# gate confirms engagement empirically.
#
# Stored verbatim; do not hand-edit. New calibrations bump revision.
COEFFICIENTS: tuple[float, float, float, float, float] = (
    -1841.022165607874,
    848.4417137572868,
    -131.3554469956159,
    8.179509586828413,
    0.0,
)

# The rel_l1 range the fit above was made on (scripts/_calibration_flux2_klein_base_4b.json: x_min, x_max).
# The gate clamps the measured delta into it before evaluating the polynomial:
# this fit is origin-constrained (p(0) = 0), so extrapolating below x_min would
# price a tiny delta as almost no change although no calibrated step changed
# that little. Stored verbatim; must move with the coefficients.
CALIBRATED_RANGE: tuple[float, float] = (0.028261402621865273, 0.21984468400478363)

DEFAULT_THRESH: float = 0.17

# The fit, where it came from and its operating point, as one record: what apply() gates with.
BUILTIN: BuiltinFit = BuiltinFit(
    coefficients=COEFFICIENTS,
    provenance=Provenance(
        source="builtin",
        revision="in-repo-2026-05-17-origin",
        calibration_dataset=(
            "10 prompts × 25 steps × seed=42, M1 Max 32GB, bf16, 512x512, "
            "guidance=1.0, origin-constrained polyfit"
        ),
        fit_metric="constrained-LSQ R^2 on consecutive-step (mod_in, body_out) rel-L1 pairs (poly(0)=0)",
        fit_metric_value=0.10643408169124158,
        reference_url="https://github.com/IonDen/mlx-teacache/blob/main/scripts/calibrate_flux2.py",
        default_thresh=DEFAULT_THRESH,
    ),
    default_thresh=DEFAULT_THRESH,
    calibrated_range=CALIBRATED_RANGE,
)

RECIPES: dict[str, dict[str, Any]] = {
    "default": {"num_inference_steps": 50, "guidance": 4.0},
    "low_step": {"num_inference_steps": 25, "guidance": 1.0},
}

LICENSE: str = "Apache-2.0"

META: dict[str, Any] = {
    "variant_id": "flux2-klein-base-4b",
    "display_name": "FLUX.2 Klein base 4B",
    "hf_model_id": "black-forest-labs/FLUX.2-klein-base-4B",
    "non_distilled": True,
    "recipes": RECIPES,
    "license": LICENSE,
    "license_url": "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B",
}
