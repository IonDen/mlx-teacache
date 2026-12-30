"""FLUX.1 Krea [dev] integration. Uses the shared FLUX.1 proxy and forward;
the code is shared. Krea is a FLUX.1-dev-architecture finetune, so the transformer,
the gate signal and the patch strategy are the same. What differs is in config.py:
the built-in calibration (Krea's own fit and default threshold) and the recipe.
"""

from typing import Any

from mlx_teacache._kernel.resolve import resolve_rule
from mlx_teacache.handle import TeaCacheHandle
from mlx_teacache.integrations.mflux.forward_flux1 import ProxyFlux1Transformer
from mlx_teacache.integrations.mflux.patch import install_proxy_patch

from .config import BUILTIN


def apply(
    flux: Any,
    *,
    rel_l1_thresh: float | None = None,
    coefficients: tuple[float, float, float, float, float] | None = None,
    skip_first_n_steps: int = 1,
    skip_last_n_steps: int = 1,
) -> TeaCacheHandle:
    """FLUX.1 Krea [dev] apply. Same mechanics as FLUX.1 dev: proxy the
    transformer, register the lifecycle callback, wrap generate_image."""
    # FLUX.1 keeps its default threshold whatever the coefficients.
    rule = resolve_rule(
        rel_l1_thresh=rel_l1_thresh, coefficients=coefficients, builtin=BUILTIN, policy="variant-default"
    )
    return install_proxy_patch(
        flux,
        make_proxy=ProxyFlux1Transformer,
        rule=rule,
        skip_first_n_steps=skip_first_n_steps,
        skip_last_n_steps=skip_last_n_steps,
    )
