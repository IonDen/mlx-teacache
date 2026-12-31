"""mflux model loading for the comparison and speedup harnesses: staged eager load, pre-encoded prompts, encoders freed.

mflux loads weights lazily (mx.load mmap + nn.quantize, no eval), so the harness evaluates them before its timers.
The order matters for memory: text encoders first, then the prompt is encoded and evaluated, then (where the recipe
frees encoders) the encoders are released, and only then the transformer and VAE are evaluated. Evaluating
everything at once would hold Qwen's bf16 text encoder (~16 GB, never quantized) and its transformer together.
"""

import gc
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from _comparison_recipes import Recipe
from _original_weights import original_repo
from _qwen_config import qwen_original_config

ENCODER_ATTRS: tuple[str, ...] = ("clip_text_encoder", "t5_text_encoder", "text_encoder")
DENOISER_ATTRS: tuple[str, ...] = ("transformer", "vae")
_FLUX1_LOADERS = ("flux1-dev", "flux1-krea-dev", "flux1-schnell")
_KLEIN_LOADERS = ("klein-4b", "klein-9b", "klein-base-4b", "klein-base-9b")
_QWEN_LOADERS = ("qwen-image-original", "qwen-image-2512")
_CACHE_LOADERS = (*_FLUX1_LOADERS, *_QWEN_LOADERS)


class PromptRecipe(Protocol):
    """What the prompt helpers below read: a comparison ``Recipe``, or the recipe of ``bench_speedup.py``."""

    @property
    def slug(self) -> str: ...
    @property
    def loader(self) -> str: ...
    @property
    def guidance(self) -> float: ...
    @property
    def negative_prompt(self) -> str | None: ...


def load_model(recipe: Recipe) -> Any:
    from mflux.models.common.config.model_config import ModelConfig

    if recipe.loader in ("flux1-dev", "flux1-krea-dev"):
        from mflux.models.flux.variants.txt2img.flux import Flux1

        config = ModelConfig.dev() if recipe.loader == "flux1-dev" else ModelConfig.krea_dev()
        flux = Flux1(quantize=recipe.quantize, model_config=config, model_path=original_repo(config))
    elif recipe.loader in ("klein-base-4b", "klein-base-9b"):
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

        config = (
            ModelConfig.flux2_klein_base_4b()
            if recipe.loader == "klein-base-4b"
            else ModelConfig.flux2_klein_base_9b()
        )
        flux = Flux2Klein(quantize=recipe.quantize, model_config=config, model_path=original_repo(config))
    elif recipe.loader == "z-image":
        from mflux.models.z_image.variants.z_image import ZImage

        config = ModelConfig.z_image()
        flux = ZImage(quantize=recipe.quantize, model_config=config, model_path=original_repo(config))
    elif recipe.loader == "qwen-image-original":
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

        flux = QwenImage(
            quantize=recipe.quantize,
            model_config=qwen_original_config(),
            model_path=original_repo(qwen_original_config()),
        )
    else:
        raise ValueError(f"unknown loader {recipe.loader!r}")
    flux.freeze()
    return flux


def evaluate_modules(
    flux: Any,
    names: Sequence[str],
    *,
    batch_bytes: int = 256 * 1024**2,
    eval_fn: Callable[[list[Any]], None] | None = None,
    clear_fn: Callable[[], None] | None = None,
) -> None:
    """Evaluate each present module's parameters in byte-budgeted batches, clearing the cache between modules.

    Qwen/Qwen-Image weights are bf16 on the Hub and mflux quantizes them lazily, so evaluating a whole module
    in one ``mx.eval`` call can hold a large share of the ~41 GB bf16 source in memory at once. ``batch_bytes``
    counts the already-quantized output (``array.nbytes`` on each parameter mflux's lazy graph will produce),
    not the bf16 source each of those arrays is read and quantized from; evaluating one batch touches several
    times that many bf16 bytes while it runs. Batching still keeps the peak bounded by a few × ``batch_bytes``
    instead of by the module's total size — it is not a hard ceiling at exactly ``batch_bytes``."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    do_eval = eval_fn or mx.eval
    do_clear = clear_fn or mx.clear_cache

    for name in names:
        module = getattr(flux, name, None)
        if module is None:
            continue
        batch: list[Any] = []
        batch_size = 0
        for _, array in tree_flatten(module.parameters()):
            batch.append(array)
            batch_size += array.nbytes
            if batch_size >= batch_bytes:
                do_eval(batch)
                batch = []
                batch_size = 0
        if batch:
            do_eval(batch)
        do_clear()


def _cached_call(result: Any, key: dict[str, Any], label: str) -> Callable[..., Any]:
    def _call(**kwargs: Any) -> Any:
        if kwargs != key:
            raise RuntimeError(f"{label}: prompt-encoding cache miss (got {kwargs!r})")
        return result

    return _call


_NEGATIVE_PROMPT_GENERATE_LOADERS: tuple[str, ...] = ("z-image", *_QWEN_LOADERS)


def generate_kwargs_for(recipe: PromptRecipe) -> dict[str, Any]:
    """``generate_image`` kwargs carrying the recipe's negative prompt.

    Only Z-Image's and Qwen's ``generate_image`` accept ``negative_prompt``. FLUX.1/Krea's signature accepts
    the parameter too but never wires it to anything (``precompute_prompt`` below already raises before this
    is reached if such a recipe sets one, so a silently-ignored negative can never leave this harness). Klein's
    ``generate_image`` has no such parameter at all -- passing one would raise a TypeError at call time."""
    if recipe.loader in _NEGATIVE_PROMPT_GENERATE_LOADERS:
        return {"negative_prompt": recipe.negative_prompt}
    return {}


_NO_NEGATIVE_ROUTE_LOADERS: tuple[str, ...] = _FLUX1_LOADERS


def negative_used_for(recipe: PromptRecipe) -> bool:
    """Whether the recipe's negative prompt, if any, actually reaches the model.

    False when unset. Qwen-Image's own combine (``neg + guidance * (pos - neg)``) always runs both
    branches, so its negative matters whenever ``guidance != 1.0`` (including below 1.0), unlike the CFG-
    gated loaders below. For every other loader, false when ``guidance <= 1.0`` (mflux drops a CFG-only
    negative below that threshold -- Klein's own ``_encode_prompt_pair`` gates on exactly this), or when the
    loader's ``generate_image`` has no route for a negative at all (FLUX.1/Krea; ``precompute_prompt``
    already raises before generation if such a recipe sets one, so this loader branch is otherwise
    unreachable in a real run)."""
    if not recipe.negative_prompt:
        return False
    if recipe.loader in _QWEN_LOADERS:
        return recipe.guidance != 1.0
    if recipe.guidance <= 1.0:
        return False
    return recipe.loader not in _NO_NEGATIVE_ROUTE_LOADERS


def precompute_prompt(flux: Any, recipe: PromptRecipe, prompt: str) -> None:
    """Encode ``prompt`` now, so that every later ``generate_image`` with it finds the result: in mflux's own prompt
    cache (FLUX.1, Qwen-Image) or behind the pipeline's encode method (FLUX.2 Klein, Z-Image)."""
    import mlx.core as mx

    if recipe.loader in _FLUX1_LOADERS:
        if recipe.negative_prompt is not None:
            raise ValueError(f"{recipe.slug}: a negative prompt is not supported for FLUX.1/Krea")
        from mflux.models.flux.model.flux_text_encoder.prompt_encoder import PromptEncoder

        embeds = PromptEncoder.encode_prompt(
            prompt=prompt,
            prompt_cache=flux.prompt_cache,
            t5_tokenizer=flux.tokenizers["t5"],
            clip_tokenizer=flux.tokenizers["clip"],
            t5_text_encoder=flux.t5_text_encoder,
            clip_text_encoder=flux.clip_text_encoder,
        )
        mx.eval(embeds)
    elif recipe.loader in _KLEIN_LOADERS:
        # mflux always calls _encode_prompt_pair(negative_prompt=" ") (hard-coded in Flux2Klein.generate_image). We
        # encode with the recipe's real negative but key the override on what mflux will actually call with,
        # so the real negative's embeddings are served under that call.
        encode_key = {
            "prompt": prompt,
            "negative_prompt": recipe.negative_prompt or " ",
            "guidance": recipe.guidance,
        }
        result = flux._encode_prompt_pair(**encode_key)
        mx.eval([x for x in result if x is not None])
        override_key = {"prompt": prompt, "negative_prompt": " ", "guidance": recipe.guidance}
        flux._encode_prompt_pair = _cached_call(result, override_key, recipe.slug)
    elif recipe.loader == "z-image":
        key = {
            "prompt": prompt,
            "negative_prompt": recipe.negative_prompt,
            "guidance": recipe.guidance,
        }  # as ZImage.generate_image calls it
        result = flux._encode_prompts(**key)
        mx.eval([x for x in result if x is not None])
        flux._encode_prompts = _cached_call(result, key, recipe.slug)
    elif recipe.loader in _QWEN_LOADERS:
        from mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder import QwenPromptEncoder

        embeds = QwenPromptEncoder.encode_prompt(
            prompt=prompt,
            negative_prompt=recipe.negative_prompt or " ",
            prompt_cache=flux.prompt_cache,
            qwen_tokenizer=flux.tokenizers["qwen"],
            qwen_text_encoder=flux.text_encoder,
        )
        mx.eval(embeds)
    else:
        raise ValueError(f"unknown loader {recipe.loader!r}")


def assert_prompt_cache_hit(flux: Any, recipe: PromptRecipe) -> None:
    if recipe.loader in _CACHE_LOADERS:
        n = len(flux.prompt_cache)
        if n != 1:
            raise RuntimeError(
                f"{recipe.slug}: prompt cache holds {n} entries; generation re-encoded the prompt"
            )


def release_text_encoders(flux: Any) -> list[str]:
    import mlx.core as mx

    released = [name for name in ENCODER_ATTRS if getattr(flux, name, None) is not None]
    for name in released:
        setattr(flux, name, None)
    gc.collect()
    mx.clear_cache()
    return released
