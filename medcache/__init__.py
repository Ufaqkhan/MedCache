"""MedCache: training-free spatially aware caching for video diffusion models.

Quick use::

    from medcache import MedCacheConfig, attach

    cache = attach(denoiser, MedCacheConfig(num_steps=35))
    cache.reset(prompt=prompt)          # once per generation
    video = pipeline(prompt)            # every denoiser call now goes through MedCache
    print(cache.last_summary["reuse_rate"])
"""

from .cache import MedCache
from .config import MedCacheConfig
from .hooks import attach, detach
from .prior import DOMAIN_GROUPS, DomainPrior, domain_prior
from .risk import risk_map, spatial_cues

__version__ = "1.0.0"

__all__ = [
    "DOMAIN_GROUPS",
    "DomainPrior",
    "MedCache",
    "MedCacheConfig",
    "attach",
    "detach",
    "domain_prior",
    "risk_map",
    "spatial_cues",
    "__version__",
]
