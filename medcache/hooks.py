"""Attach MedCache to a denoising network by wrapping its ``forward``."""

from __future__ import annotations

from typing import Any

import torch

from .cache import MedCache
from .config import MedCacheConfig


def attach(
    module: torch.nn.Module,
    config: MedCacheConfig | MedCache | None = None,
    *,
    latent_arg: str = "x",
) -> MedCache:
    """Wrap ``module.forward`` so every call goes through a :class:`MedCache`.

    The noisy latent is read from the keyword ``latent_arg`` or, if absent,
    from the first positional argument. It can be a ``[B, C, T, H, W]`` tensor
    (Cosmos style) or a list of ``[C, T, H, W]`` tensors (WAN style); the
    network must return the same structure and shape. Call
    ``module.medcache.reset(prompt=...)`` before each generation.

    Returns:
        The controller, also available as ``module.medcache``.
    """
    if hasattr(module, "_medcache_original_forward"):
        raise RuntimeError("MedCache is already attached to this module; call detach() first.")
    cache = config if isinstance(config, MedCache) else MedCache(config)
    original_forward = module.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        x = kwargs[latent_arg] if latent_arg in kwargs else args[0]
        if isinstance(x, (list, tuple)):
            # WAN style: a batch is a list of [C, T, H, W] latents and the network returns a list.
            def compute() -> torch.Tensor:
                return torch.stack(list(original_forward(*args, **kwargs)))

            return list(cache.step(torch.stack(list(x)), compute).unbind(0))
        return cache.step(x, lambda: original_forward(*args, **kwargs))

    module._medcache_original_forward = original_forward
    module.forward = forward
    module.medcache = cache
    return cache


def detach(module: torch.nn.Module) -> None:
    """Undo :func:`attach`."""
    original = getattr(module, "_medcache_original_forward", None)
    if original is None:
        return
    module.forward = original
    del module._medcache_original_forward
    del module.medcache
