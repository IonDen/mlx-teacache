"""FLUX.1 Krea [dev] configuration. mflux-free.

Krea [dev] is a FLUX.1-dev-architecture finetune published by Black Forest Labs
with Krea (``black-forest-labs/FLUX.1-Krea-dev``); mflux exposes it through the
same FLUX.1 loader as ``dev``. It shares the transformer, so the gate taps the
same modulated block-0 input and the variant reuses the FLUX.1 proxy strategy.

COEFFICIENTS are Krea's own fit. FLUX.1-dev's vendored tuple was scored on
Krea's calibration pairs by ``scripts/calibrate_flux1.py`` and does not
transfer: a finetune shifts the per-step change distribution the polynomial
was fit on (see the note above the tuple), so a Krea-specific fit ships.
"""

from typing import Any

from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit

# Krea's own fit, read verbatim from scripts/_calibration_flux1_krea_dev.json
# (free fit over 10 prompts x 27 consecutive-step pairs at 28 steps / g=4.5 /
# 512x512 / q4 / seed 42; R^2 0.6817). FLUX.1-dev's vendored tuple was
# scored on the same pairs and does NOT transfer: R^2 -496.3 — its
# 499*x^4 term explodes at Krea's per-step changes (rel-L1 up to ~0.66, roughly
# three times dev's). Do not hand-edit; a new calibration bumps the provenance.
COEFFICIENTS: tuple[float, float, float, float, float] = (
    24.18037744588824,
    -45.41912128506917,
    26.20213376107934,
    -3.579234954660995,
    0.40140693642366004,
)

# From scripts/calibrate_flux1.py --model krea-dev --sweep (record:
# _artifacts/sweeps/flux1-krea-dev_2026-09-05.json; red-apple prompt, 28 steps,
# g=4.5, 512x512, q4, seed 42): SSIM vs vanilla 0.990 at 0.30 with 10 of
# 26 active steps skipped and no two skips in a row; 0.890 at 0.35, 0.888 at 0.40,
# 0.866 at 0.60, 0.863 at 0.80. The knee is sharp, so 0.30 ships. The polynomial's
# intercept (~0.40 predicted change per step, minimum ~0.26 over the calibration
# trajectories) means the package fallback 0.20 would skip nothing on this model.
DEFAULT_THRESH: float = 0.30

# The fit, where it came from and its operating point, as one record: what apply() gates with.
BUILTIN: BuiltinFit = BuiltinFit(
    coefficients=COEFFICIENTS,
    provenance=Provenance(
        source="builtin",
        revision="in-repo-2026-09-05",
        calibration_dataset=(
            "10 prompts x 28 steps x seed=42, M1 Max 32GB, bf16, q4, 512x512, guidance=4.5 "
            "(scripts/calibrate_flux1.py --model krea-dev); FLUX.1-dev's vendored tuple scored R^2 -496 "
            "on the same pairs, so Krea ships its own fit"
        ),
        fit_metric="numpy.polyfit R^2 on 270 consecutive-step (mod_in, body_out) rel-L1 pairs",
        fit_metric_value=0.6817,
        reference_url="https://github.com/IonDen/mlx-teacache/blob/main/scripts/calibrate_flux1.py",
        default_thresh=DEFAULT_THRESH,
    ),
    default_thresh=DEFAULT_THRESH,
    calibrated_range=None,
)

# Black Forest Labs' published recipe for Krea [dev]: 28 steps, guidance 4.5.
RECIPES: dict[str, dict[str, Any]] = {
    "default": {"num_inference_steps": 28, "guidance": 4.5},
}

LICENSE: str = "FLUX.1-dev Non-Commercial License"

META: dict[str, Any] = {
    "variant_id": "flux1-krea-dev",
    "display_name": "FLUX.1 Krea [dev]",
    "hf_model_id": "black-forest-labs/FLUX.1-Krea-dev",
    "non_distilled": True,
    "recipes": RECIPES,
    "license": LICENSE,
    "license_url": "https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev",
}
