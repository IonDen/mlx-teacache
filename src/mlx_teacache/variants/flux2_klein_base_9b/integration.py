"""FLUX.2 Klein base 9B integration. Uses the shared FLUX.2 forward + factory
(the same code as flux2_klein_base_4b). The 9B variant uses the SAME forward
path (both no-CFG at low_step recipe and CFG-per-branch at the canonical
50-step + g=4.0 recipe). What differs is the built-in calibration in config.py:
base 4B's polynomial, range and default threshold with this variant's own provenance.
"""

from typing import Any

from mlx_teacache._kernel.resolve import resolve_rule
from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.integrations.mflux.forward_flux2 import make_teacache_predict_factory
from mlx_teacache.integrations.mflux.patch import install_predict_patch

from .config import BUILTIN


def apply(
    flux: Any,
    *,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, float, float, float, float] | None = None,
    skip_first_n_steps: int = 1,
    skip_last_n_steps: int = 1,
) -> TeaCacheHandle:
    """FLUX.2 Klein base 9B apply. Mirrors flux2_klein_base_4b.apply() but
    with this variant's own BUILTIN calibration."""
    # Caller > the variant default with the built-in coefficients > the package fallback 0.20. A custom polynomial
    # gets the fallback because the default was tuned for the bundled one.
    rule = resolve_rule(
        rel_l1_thresh=rel_l1_thresh,
        coefficients=coefficients,
        builtin=BUILTIN,
        policy="fallback-for-caller-coefficients",
    )
    return install_predict_patch(
        flux,
        make_factory=make_teacache_predict_factory,
        rule=rule,
        skip_first_n_steps=skip_first_n_steps,
        skip_last_n_steps=skip_last_n_steps,
    )
