"""Qwen-Image base configuration. mflux-free.

COEFFICIENTS are the SIGNAL A fit (modulated block-0 image input rel-L1 ->
worst-branch body_out rel-L1), origin-constrained, read verbatim from
scripts/_calibration_qwen.json["signals"]["A"]["coefficients_c4_to_c0"]
(2026-06-17 chunked calibration: 10 prompts / 7 fit + 3 held-out, 50 steps, q4,
768x768, guidance=4.0 CFG, seed=42; fit R^2 0.8490, held-out 0.8451).

Signal A (the integration's gate signal) was kept over Signal B (first-block
residual, R^2 0.8809) despite B's marginally higher fit: A is caption-independent
(so the shared CFG gate decision is exact) and cheaper on a skip step (no extra
block-0 run). Qwen-Image is FLUX-shaped, so the FLUX-canonical modulated-input
signal calibrates well (R^2 ~0.85, vs Z-Image's 0.40 and FLUX.2's 0.11-0.47). The
R^2 is lower than the prior 512x512/20-step fit (0.9464) because the heavier
768x768/50-step recipe samples a finer, noisier per-step rel-L1 distribution.

DEFAULT_THRESH = 0.30 is set from scripts/sweep_threshold_qwen.py at the
768x768/50-step recipe (red-apple, seed 42, Signal A). Re-swept on stock q4 under
the v0.10.0 consecutive-delta gate (record:
_artifacts/sweeps/qwen-image_plain-q4_2026-09-06.json; the date is the file's
time): 0.15 -> 24 of 48 active steps
skipped, SSIM 0.980, longest streak 2; 0.20 -> 26 / 0.980 / 2; 0.25 -> 30 / 0.976 / 3;
0.30 -> 33 / 0.967 / 4. SSIM degrades gracefully with NO cliff and every point
clears the 0.95 parity floor, so 0.30 stays: the fastest point that still holds
visual equivalence (the 0.9.x quality point is back at 0.20). It supersedes an
earlier sweep under the 0.9.x gate; no record of it was committed, so its figures
are not given. The sweep's single-run speeds are measured against its own plain
run, which was slower than the multi-rep bench's plain median; the headline
speedup comes from the multi-rep bench.
"""

from typing import Any

from mlx_teacache._kernel.coefficients import Provenance
from mlx_teacache._kernel.resolve import BuiltinFit

# Origin-constrained fit (trailing 0.0 = poly(0) = 0). Signal A, read verbatim
# from scripts/_calibration_qwen.json; do not hand-edit. A new calibration bumps
# the provenance revision in BUILTIN below.
COEFFICIENTS: tuple[float, float, float, float, float] = (
    -12.954226906135869,
    8.883805167578382,
    -0.9363839862290331,
    1.4538816050570036,
    0.0,
)

# The rel_l1 range the fit above was made on (scripts/_calibration_qwen.json, signal A: x_min, x_max).
# The gate clamps the measured delta into it before evaluating the polynomial:
# this fit is origin-constrained (p(0) = 0), so extrapolating below x_min would
# price a tiny delta as almost no change although no calibrated step changed
# that little. Stored verbatim; must move with the coefficients.
CALIBRATED_RANGE: tuple[float, float] = (0.04675976472922664, 0.587799896108221)

# From scripts/sweep_threshold_qwen.py (768x768/50, Signal A, stock q4, v0.10.0 gate,
# 2026-09-06): SSIM degrades gracefully with no cliff (0.980 at 0.20, 0.976 at 0.25,
# 0.967 at 0.30); 33/48 active steps skipped at 0.30, longest streak 4. Reaffirmed.
DEFAULT_THRESH: float = 0.30

# The fit, where it came from and its operating point, as one record: what apply() gates with.
BUILTIN: BuiltinFit = BuiltinFit(
    coefficients=COEFFICIENTS,
    provenance=Provenance(
        source="builtin",
        revision="in-repo-2026-06-17-origin-signalA-768-50",
        calibration_dataset=(
            "10 prompts (7 fit / 3 held-out) x 50 steps x seed=42, M1 Max 32GB, q4, "
            "768x768, guidance=4.0 (CFG), origin-constrained polyfit, chunked per-prompt"
        ),
        fit_metric=(
            "constrained-LSQ R^2 on consecutive-step Signal-A (modulated block-0 input, "
            "worst-branch body_out) rel-L1 pairs (poly(0)=0)"
        ),
        fit_metric_value=0.8490,
        reference_url="https://github.com/IonDen/mlx-teacache/blob/main/scripts/calibrate_qwen.py",
        default_thresh=DEFAULT_THRESH,
    ),
    default_thresh=DEFAULT_THRESH,
    calibrated_range=CALIBRATED_RANGE,
)

RECIPES: dict[str, dict[str, Any]] = {
    "default": {"num_inference_steps": 50, "guidance": 4.0},
}

LICENSE: str = "Apache-2.0"

META: dict[str, Any] = {
    "variant_id": "qwen-image",
    "display_name": "Qwen-Image",
    "hf_model_id": "Qwen/Qwen-Image",
    "non_distilled": True,
    "recipes": RECIPES,
    "license": LICENSE,
    "license_url": "https://huggingface.co/Qwen/Qwen-Image",
}
