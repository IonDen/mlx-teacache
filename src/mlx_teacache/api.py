# src/mlx_teacache/api.py
"""Public entry point. Variant dispatch via _REGISTRY.

The 4-kwarg public signature (rel_l1_thresh, coefficients,
skip_first_n_steps, skip_last_n_steps) is preserved exactly from v0.5.x.
Each variant's apply() accepts all four; the dispatcher forwards them.
"""

import numbers
import warnings
from collections.abc import Sequence
from typing import Any

from mlx_teacache import _mflux_versions
from mlx_teacache._kernel.coefficients import validate_custom
from mlx_teacache._kernel.resolve import resolve_thresh
from mlx_teacache._kernel.window import validate_step_count
from mlx_teacache._mflux_versions import warn_if_untested_mflux
from mlx_teacache.errors import (
    AlreadyPatchedError,
    IncompatibleModelError,
    TeaCacheDisabledWarning,
    TeaCacheNoBenefitWarning,
    TeaCacheUncalibratedCheckpointWarning,
    TeaCacheValueError,
    _SsdStreamError,
)
from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.variants import _REGISTRY, checkpoint_is_calibrated


def _release_cache_arrays(handle: TeaCacheHandle) -> None:
    """Drop the cached arrays a torn-down handle would otherwise keep alive
    through its session. A handle with no session patches nothing and holds
    no arrays."""
    if handle._session is not None:
        handle._session.release_arrays()


def _validate_thresh(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TeaCacheValueError(f"rel_l1_thresh must be a real number in [0.0, 1.0], got {value!r}")
    as_float = float(value)
    if not (0.0 <= as_float <= 1.0):  # also rejects NaN
        raise TeaCacheValueError(f"rel_l1_thresh must be in [0.0, 1.0], got {value}")
    return as_float


def apply_teacache(
    flux: Any,
    *,
    rel_l1_thresh: float | None = None,
    coefficients: Sequence[float] | None = None,
    skip_first_n_steps: int = 1,
    skip_last_n_steps: int = 1,
) -> TeaCacheHandle:
    """Enable TeaCache step-skipping on a supported mflux FLUX, Qwen-Image, or Z-Image model.

    Walks the variant registry; the first variant whose matches(flux) returns
    True wins, then its integration module is loaded lazily and dispatched with
    all four public kwargs.

    When rel_l1_thresh is left as None it resolves to the variant's default:
      - flux1-dev, flux1-schnell ......... 0.20 (the package fallback)
      - flux2-klein-base-4b, -base-9b .... 0.17
      - z-image-base ..................... 0.12
      - qwen-image ....................... 0.30
      - qwen-image-2512 .................. 0.25
      - flux1-krea-dev ................... 0.30
      - flux2-klein-4b, flux2-klein-9b ... no per-variant default; fall back to
        0.20 (these distilled 4-8 step schedules skip 0 steps at any reasonable
        threshold — see the "When to use" section of the README).
    When you pass your own `coefficients` without `rel_l1_thresh`, `flux1-krea-dev` uses
    0.30 and every other variant 0.20, and a `FutureWarning` says so; mlx-teacache 1.0 will
    require `rel_l1_thresh` with `coefficients`.
    Pass rel_l1_thresh=<float> to override. The resolved effective threshold is
    available afterwards as handle.rel_l1_thresh.

    Higher rel_l1_thresh = more steps skipped (larger speedup, some quality
    trade-off). rel_l1_thresh=0.0 disables caching entirely — every step
    computes, no speedup is gained, and a TeaCacheDisabledWarning is emitted.

    On an mflux release newer than the newest one this version was verified on, a
    TeaCacheUntestedMfluxWarning is emitted once per process; the model is still patched.

    coefficients: any 5-element sequence of finite floats (list, tuple, etc.),
    coerced to a tuple before dispatch. nan or inf raises TeaCacheValueError.

    Returns a TeaCacheHandle (context-manager compatible; handle.restore()
    undoes the patch)."""
    # --- Static validation (model-independent) ---
    skip_first_n_steps = validate_step_count("skip_first_n_steps", skip_first_n_steps)
    skip_last_n_steps = validate_step_count("skip_last_n_steps", skip_last_n_steps)
    if coefficients is not None:
        coefficients = validate_custom(coefficients)
    if rel_l1_thresh is not None:
        rel_l1_thresh = _validate_thresh(rel_l1_thresh)
    if rel_l1_thresh == 0.0:
        warnings.warn(
            "rel_l1_thresh=0.0 disables TeaCache caching (every step computes; "
            "no speedup). Higher threshold = more skips. Pass a positive value to enable.",
            TeaCacheDisabledWarning,
            stacklevel=2,
        )

    # --- Already-patched sentinel check ---
    existing = getattr(flux, "_teacache_handle", None)
    if existing is not None:
        raise AlreadyPatchedError(
            variant_id=getattr(existing, "variant_id", "unknown"),
            rel_l1_thresh=existing.rel_l1_thresh,
        )

    for variant_id, entry in _REGISTRY.items():
        if entry["matches"](flux):
            # mflux 0.25.0 can build a model with SSD streaming (each transformer block's weights loaded around its
            # call); TeaCache is not verified with it. Refused for every variant before anything is patched and
            # before any variant-level warning. getattr: releases before the option (0.24) have no such attribute.
            if getattr(flux, "ssd_stream", False):
                raise _SsdStreamError(
                    actual_type=type(flux).__name__,
                    actual_model_name=getattr(getattr(flux, "model_config", None), "model_name", None),
                    supported=[variant_id],
                )
            warn_if_untested_mflux()
            # The warning describes the *builtin* polynomial on a few-step
            # schedule; a caller supplying coefficients is experimenting on
            # purpose and must not be blocked under filterwarnings=error.
            if entry["non_distilled"] is False and coefficients is None:
                warnings.warn(
                    TeaCacheNoBenefitWarning(
                        f"variant {variant_id!r} runs a distilled few-step schedule where the "
                        "polynomial gate skips nothing; apply_teacache adds per-step overhead "
                        "and gives no speedup from step-skipping"
                    ),
                    stacklevel=2,
                )
            # Raised before the integration loads, so a refusal under an error filter
            # leaves the model unpatched and a retry with a threshold works.
            if coefficients is not None and rel_l1_thresh is None:
                resolved = resolve_thresh(
                    caller=None,
                    default=entry["default_thresh"],
                    coefficients=coefficients,
                    policy=entry["thresh_policy"],
                )
                warnings.warn(
                    f"apply_teacache got coefficients without rel_l1_thresh, so variant {variant_id!r} uses "
                    f"rel_l1_thresh={resolved:.2f}. A threshold is tuned for one polynomial; mlx-teacache 1.0 "
                    "will raise an error here. Pass rel_l1_thresh together with your coefficients (the "
                    "threshold-sweep scripts at https://github.com/IonDen/mlx-teacache/tree/main/scripts "
                    "find one).",
                    FutureWarning,
                    stacklevel=2,
                )
            # The built-in polynomial was fitted on one checkpoint (META["hf_model_id"]). A config that names
            # another one without declaring it as its base gets that polynomial unverified, so say so; raised
            # before the integration loads, like the warnings above.
            model_config = getattr(flux, "model_config", None)
            if coefficients is None and not checkpoint_is_calibrated(entry, model_config):
                warnings.warn(
                    TeaCacheUncalibratedCheckpointWarning(
                        f"variant {variant_id!r} loaded {getattr(model_config, 'model_name', None)!r}, but its "
                        f"coefficients were calibrated on {entry['hf_model_id']!r}; skip counts and image quality "
                        "on this checkpoint are not verified. If this is a mirror of the calibrated checkpoint, "
                        "load it with that base model declared, or silence it with warnings.filterwarnings("
                        '"ignore", category=TeaCacheUncalibratedCheckpointWarning); otherwise pass '
                        "coefficients= from your own calibration."
                    ),
                    stacklevel=2,
                )
            apply = entry["load_integration"]()
            handle: TeaCacheHandle = apply(
                flux,
                rel_l1_thresh=rel_l1_thresh,
                coefficients=coefficients,
                skip_first_n_steps=skip_first_n_steps,
                skip_last_n_steps=skip_last_n_steps,
            )
            # Record dispatcher-level facts in the handle's private storage (the
            # public properties are read-only or warn on write). The integration
            # already recorded the coefficients it resolved.
            handle._variant_id = variant_id
            handle._skip_first_n_steps = skip_first_n_steps
            handle._skip_last_n_steps = skip_last_n_steps
            handle._mflux_version = _mflux_versions.installed_mflux_version()

            # Set the sentinel so AlreadyPatchedError fires on double-apply.
            # Clear it only after every teardown action succeeds, preventing a
            # re-apply from nesting on a half-restored model.
            flux._teacache_handle = handle

            def _clear_sentinel(_flux: Any = flux, _handle: Any = handle) -> None:
                if getattr(_flux, "_teacache_handle", None) is _handle:
                    delattr(_flux, "_teacache_handle")

            def _release_arrays(_handle: TeaCacheHandle = handle) -> None:
                _release_cache_arrays(_handle)

            handle._patch.on_restored.append(_release_arrays)
            handle._patch.on_restored.append(_clear_sentinel)
            return handle

    model_config = getattr(flux, "model_config", None)
    model_name = getattr(model_config, "model_name", None)
    raise IncompatibleModelError(
        actual_type=type(flux).__name__,
        actual_model_name=model_name,
        supported=sorted(_REGISTRY.keys()),
    )
