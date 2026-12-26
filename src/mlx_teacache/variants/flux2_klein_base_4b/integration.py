"""FLUX.2 Klein base 4B integration: apply(), which installs the shared
FLUX.2 `_predict` replacement (integrations/mflux/forward_flux2.py).

mflux is never imported at module level. The registry loads this
lazily, after detect.matches() wins.
"""

from typing import Any

from mlx_teacache._kernel.resolve import resolve_rule
from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.integrations.mflux.forward_flux2 import make_teacache_predict_factory
from mlx_teacache.integrations.mflux.patch import install_predict_patch

from .config import BUILTIN

# ---------- apply() — translated from v0.5.x api.py::apply_teacache FLUX.2 branch ----------


def apply(
    flux: Any,
    *,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, float, float, float, float] | None = None,
    skip_first_n_steps: int = 1,
    skip_last_n_steps: int = 1,
) -> TeaCacheHandle:
    """Patch a FLUX.2 Klein base 4B model (the other Klein variants call this too).

    FLUX.2 wraps flux._predict (not flux.transformer). VariantPatch rollback
    deletes the _predict instance attribute; finalizer unsubscribes callback.
    No stats finalize in either."""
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
