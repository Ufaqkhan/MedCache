"""MedCache configuration.

Defaults are the settings given in the paper (Appendix A.6). The symbol at
the start of a help text (tau, kappa, beta, ...) is the paper's notation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any


def _setting(default: Any, help: str) -> Any:
    """A config field whose help text is shared by every command-line integration."""
    return field(default=default, metadata={"help": help})


@dataclass(frozen=True)
class MedCacheConfig:
    """Settings of the MedCache controller.

    Counting convention: ``num_steps`` and ``warmup_steps`` count visible
    denoising steps. With sequential classifier-free guidance every step runs
    ``cfg_passes = 2`` network passes (conditional, then unconditional); the
    controller decides on the conditional pass and the unconditional pass
    follows that decision.
    """

    # Schedule.
    num_steps: int = _setting(35, "Visible denoising steps of the sampler.")
    cfg_passes: int = _setting(2, "Network passes per denoising step: 2 for sequential CFG (cond, then uncond), 1 without CFG.")
    warmup_steps: int = _setting(6, "W0: the first denoising steps always run the network.")
    final_steps: int = _setting(2, "The last denoising steps always run the network.")

    # Reuse threshold.
    thresh: float = _setting(0.095, "tau: base threshold on the accumulated error.")
    over_thresh_scale: float = _setting(1.10, "kappa: an accumulated error of at least kappa * tau_eff always recomputes.")

    # Latent-derived spatial risk map and risk-weighted drift.
    risk_beta: float = _setting(6.0, "beta: weight of the spatial risk map in the drift (0 disables spatial weighting).")
    structure_weight: float = _setting(1.0, "alpha_S: weight of the structural (Sobel) cue.")
    frequency_weight: float = _setting(0.75, "alpha_F: weight of the high-frequency (Laplacian) cue.")
    motion_weight: float = _setting(1.25, "alpha_M: weight of the relative-motion cue.")
    risk_downsample: int = _setting(2, "Average-pooling factor applied before the risk map is computed.")
    risk_refresh_interval: int = _setting(1, "Recompute the risk map after every N computed conditional passes.")

    # Optional lazy high-frequency guard.
    guard_enabled: bool = _setting(True, "Enable the optional lazy high-frequency guard.")
    guard_lazy_frac: float = _setting(0.20, "eta: the guard runs only once the accumulated error exceeds eta * tau_eff.")
    guard_topk_ratio: float = _setting(0.12, "K: fraction of highest-risk locations checked by the guard.")
    guard_max_ratio: float = _setting(1.50, "rho: the guard forces a recompute above this Laplacian-energy ratio.")

    # Optional prompt-derived domain prior.
    domain_prior: bool = _setting(True, "Enable the optional prompt-derived domain prior (tau_eff = sigma * tau).")

    # Diagnostics.
    trace: bool = _setting(False, "Record one row per network pass in the generation summary.")

    def __post_init__(self) -> None:
        checks = {
            "num_steps": self.num_steps >= 1,
            "cfg_passes": self.cfg_passes in (1, 2),
            "warmup_steps": self.warmup_steps >= 0,
            "final_steps": self.final_steps >= 0,
            "thresh": self.thresh >= 0.0,
            "over_thresh_scale": self.over_thresh_scale >= 1.0,
            "risk_beta": self.risk_beta >= 0.0,
            "risk_downsample": self.risk_downsample >= 1,
            "risk_refresh_interval": self.risk_refresh_interval >= 1,
            "guard_lazy_frac": 0.0 <= self.guard_lazy_frac <= 1.0,
            "guard_topk_ratio": 0.0 < self.guard_topk_ratio <= 1.0,
            "guard_max_ratio": self.guard_max_ratio > 0.0,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            values = ", ".join(f"{name}={getattr(self, name)!r}" for name in bad)
            raise ValueError(f"Invalid MedCache configuration: {values}")

    @staticmethod
    def help(name: str) -> str:
        """Help text of a setting (used by the command-line integrations)."""
        return next(f.metadata["help"] for f in fields(MedCacheConfig) if f.name == name)

    @property
    def num_passes(self) -> int:
        """Network passes in one generation."""
        return self.num_steps * self.cfg_passes

    def replace(self, **changes: Any) -> "MedCacheConfig":
        """Return a copy with the given fields changed."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "MedCacheConfig":
        """Build a config from a dict, rejecting unknown keys."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise KeyError(f"Unknown MedCache setting(s): {', '.join(unknown)}")
        return cls(**values)

    @classmethod
    def from_prefixed(cls, source: Any, prefix: str = "medcache_", **overrides: Any) -> "MedCacheConfig":
        """Build a config from attributes named ``<prefix><field>`` on ``source``.

        Integrations use this to map command-line arguments such as
        ``medcache_thresh`` onto the config. Missing attributes keep defaults.
        """
        values = {}
        for f in fields(cls):
            name = prefix + f.name
            if hasattr(source, name):
                values[f.name] = getattr(source, name)
        values.update(overrides)
        return cls(**values)
