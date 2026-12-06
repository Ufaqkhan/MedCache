"""MedCache controller: training-free, probe-free residual caching.

The controller wraps one network pass at a time. For every pass it either runs
the network or reuses the cached residual of the same CFG branch:

    output = cache.step(x, lambda: network(x, ...))

Decision rule (paper Sec. 4), evaluated on the conditional pass of each step:

    d        = mean_{C,T} |x_n - x_prev|                        (per location)
    delta_n  = E_hw[(1 + beta r) d] / (1 + beta E_hw[r])        (risk-weighted drift)
    E_n     += k * delta_n / mean|y_last|                       (accumulated error)

    E_n <= eta * tau_eff                  -> reuse
    eta * tau_eff < E_n < kappa * tau_eff  -> run the lazy guard, reuse unless it vetoes
    E_n >= kappa * tau_eff                -> run the network, reset E_n

where x_prev is the conditional input of the previous step, y_last the last
computed conditional output, k the ratio of output change to input change
between the last two computed conditional passes, r the latent-derived risk
map and tau_eff = sigma * tau (sigma from the optional prompt prior). A reuse
accepted with E_n >= tau_eff resets E_n, so borderline reuses cannot pile up.
The first ``warmup_steps`` and last ``final_steps`` denoising steps always run
the network. The unconditional pass of a step follows the final decision of
the conditional pass (including a guard veto) and reuses its own cached
residual.

All decision state stays on the device; the only host synchronisations per
step are the threshold comparisons, as in EasyCache.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from .config import MedCacheConfig
from .prior import NEUTRAL_DOMAIN, NEUTRAL_SCALE, DomainPrior, domain_prior
from .risk import masked_laplacian_energy, risk_map, topk_mask

Tensor = torch.Tensor


def _autocast_off(x: Tensor) -> torch.autocast:
    return torch.autocast(device_type=x.device.type, enabled=False)


class MedCache:
    """Per-pass cache controller. Create one per model; call :meth:`reset` per sample."""

    def __init__(self, config: MedCacheConfig | None = None, **overrides: Any) -> None:
        config = config or MedCacheConfig()
        self.config = config.replace(**overrides) if overrides else config
        self.prior = DomainPrior(NEUTRAL_DOMAIN, NEUTRAL_SCALE)
        self.sample_name = ""
        self.last_summary: dict[str, Any] = {}
        self.completed: list[dict[str, Any]] = []
        """Summaries of the generations finished since the last :meth:`reset` (one per chunk)."""
        self._device: torch.device | None = None
        self._clear_state()

    # ------------------------------------------------------------------ setup
    def reset(self, prompt: str | None = None, sample_name: str = "", num_steps: int | None = None) -> DomainPrior:
        """Start a new generation.

        Args:
            prompt: text prompt; drives the optional domain prior.
            sample_name: stored in the summary.
            num_steps: denoising steps of this generation, if different from the config.
        Returns:
            The domain prior used for this generation (neutral when disabled or unmatched).
        """
        if num_steps is not None and num_steps != self.config.num_steps:
            self.config = self.config.replace(num_steps=int(num_steps))
        self.sample_name = sample_name
        self.completed = []
        if self.config.domain_prior:
            self.prior = domain_prior(prompt)
        else:
            self.prior = DomainPrior(NEUTRAL_DOMAIN, NEUTRAL_SCALE)
        self._clear_state()
        return self.prior

    @property
    def tau_eff(self) -> float:
        return self.config.thresh * self.prior.scale

    def _clear_state(self) -> None:
        self.pass_index = 0
        self.skipped = 0
        self.guard_vetoes = 0
        self._k: Tensor | None = None
        self._error: Tensor | None = None
        self._compute_this_step = True
        self._phase = "warmup"
        self._borderline = False
        self._prev_input: Tensor | None = None
        self._prev_prev_input: Tensor | None = None
        self._prev_output: Tensor | None = None
        self._residuals: list[Tensor | None] = [None] * self.config.cfg_passes
        self._risk: Tensor | None = None
        self._computed_since_refresh = 0
        self._trace: list[dict[str, Any]] = []
        self._thresholds: dict[str, Tensor] = {}

    def _prepare(self, device: torch.device) -> None:
        """Create the device-resident scalars at the first pass of a generation."""
        if self._error is None or self._error.device != device:
            self._error = torch.zeros((), device=device, dtype=torch.float32)
        tau = self.tau_eff
        self._thresholds = {
            "tau_eff": torch.tensor(tau, device=device, dtype=torch.float32),
            "tau_over": torch.tensor(tau * self.config.over_thresh_scale, device=device, dtype=torch.float32),
            "guard_max": torch.tensor(self.config.guard_max_ratio, device=device, dtype=torch.float32),
        }
        self._device = device

    # ------------------------------------------------------------------ main entry
    def step(self, x: Tensor, compute: Callable[[], Tensor]) -> Tensor:
        """Process one network pass.

        Args:
            x: network input latent, shaped [B, C, T, H, W].
            compute: zero-argument callable that runs the network on ``x`` and
                returns an output with the same shape as ``x``.
        Returns:
            The network output, either computed or reused from the cache.
        """
        if self.pass_index == 0:
            self._prepare(x.device)
        branch = self.pass_index % self.config.cfg_passes
        is_cond = branch == 0
        # The cache arithmetic runs in the latent's own dtype, also when the
        # caller samples under autocast; only ``compute`` sees the autocast.
        with _autocast_off(x):
            compute_now, phase, weighted_change, previous_cond_input = self._decide(x, is_cond)
            if not compute_now:
                reused = self._try_reuse(x, branch, is_cond, phase, weighted_change)
                if reused is not None:
                    return reused

        output = compute()
        if output.shape != x.shape:
            raise ValueError(
                f"MedCache needs the network output to match its input shape; got {tuple(output.shape)} "
                f"for input {tuple(x.shape)}"
            )
        with _autocast_off(x):
            self._update_after_compute(x, output, branch, is_cond, previous_cond_input)
            self._record(x, "compute", phase, is_cond, weighted_change, guard_ratio=None)
        return self._advance(output)

    __call__ = step

    # ------------------------------------------------------------------ internals
    def _decide(self, x: Tensor, is_cond: bool) -> tuple[bool, str, Tensor | None, Tensor | None]:
        """Reuse-or-compute decision. The conditional pass decides; the unconditional pass follows."""
        cfg = self.config
        if not is_cond:
            return self._compute_this_step, self._phase, None, None
        warmup_end = cfg.warmup_steps * cfg.cfg_passes
        final_start = max(0, cfg.num_passes - cfg.final_steps * cfg.cfg_passes)
        phase = "decision"
        weighted_change = None
        compute_now = True
        if self.pass_index < warmup_end or self.pass_index >= final_start:
            phase = "warmup" if self.pass_index < warmup_end else "final"
            self._error.zero_()
            self._borderline = False
        elif self._prev_input is not None and self._prev_output is not None:
            delta = (x - self._prev_input).abs().mean(dim=(1, 2)).unsqueeze(1)  # [B, 1, H, W]
            if self._risk is not None and cfg.risk_beta != 0.0:
                beta = cfg.risk_beta
                weighted_change = (delta * (1.0 + beta * self._risk)).mean() / (
                    (1.0 + beta * self._risk.mean()).clamp_min(1e-6)
                )
            else:
                weighted_change = delta.mean()
            if self._k is not None:
                output_scale = self._prev_output.abs().mean().clamp_min(1e-8)
                self._error.add_(self._k * (weighted_change / output_scale))
                if bool(self._error < self._thresholds["tau_over"]):
                    compute_now = False
                    self._borderline = bool(self._error >= self._thresholds["tau_eff"])
                else:
                    self._error.zero_()
                    self._borderline = False
            else:
                self._borderline = False
        previous_cond_input = self._prev_input
        self._prev_input = x.detach().clone()
        self._compute_this_step = compute_now
        self._phase = phase
        return compute_now, phase, weighted_change, previous_cond_input

    def _try_reuse(self, x: Tensor, branch: int, is_cond: bool, phase: str, weighted_change) -> Tensor | None:
        residual = self._residuals[branch]
        if residual is None:
            return None
        candidate = x + residual
        cfg = self.config
        guard_ratio = None
        borderline = self._borderline and is_cond
        if cfg.guard_enabled and is_cond and self._risk is not None and self._prev_output is not None:
            # Lazy guard: always checked in the borderline band, otherwise only
            # once E_n exceeds eta * tau_eff.
            run_guard = borderline or bool(self._error > self._thresholds["tau_eff"] * cfg.guard_lazy_frac)
            if run_guard:
                mask = topk_mask(self._risk, cfg.guard_topk_ratio)
                current = masked_laplacian_energy(candidate.mean(dim=(1, 2)).unsqueeze(1), mask)
                previous = masked_laplacian_energy(self._prev_output.mean(dim=(1, 2)).unsqueeze(1), mask)
                guard_ratio = (current / (previous + 1e-6)).mean()
                if bool(guard_ratio > self._thresholds["guard_max"]):
                    # Veto: run the network for this step. The unconditional
                    # pass follows the final decision of the conditional pass.
                    self._error.zero_()
                    self.guard_vetoes += 1
                    self._compute_this_step = True
                    return None
        if borderline:
            self._error.zero_()
        self.skipped += 1
        self._record(x, "reuse", phase, is_cond, weighted_change, guard_ratio)
        return self._advance(candidate)

    def _update_after_compute(
        self, x: Tensor, output: Tensor, branch: int, is_cond: bool, previous_cond_input: Tensor | None
    ) -> None:
        self._residuals[branch] = output - x
        if not is_cond:
            return
        cfg = self.config
        if self._prev_output is not None and self._prev_prev_input is not None:
            output_change = (output - self._prev_output).abs().mean()
            input_change = (self._prev_input - self._prev_prev_input).abs().mean().clamp_min(1e-8)
            self._k = output_change / input_change
        self._prev_prev_input = self._prev_input.clone() if self._prev_input is not None else None
        self._prev_output = output.clone()
        self._computed_since_refresh += 1
        if self._risk is None or self._computed_since_refresh >= cfg.risk_refresh_interval:
            with torch.no_grad():
                self._risk = risk_map(
                    x,
                    previous_cond_input,
                    structure_weight=cfg.structure_weight,
                    frequency_weight=cfg.frequency_weight,
                    motion_weight=cfg.motion_weight,
                    downsample=cfg.risk_downsample,
                ).detach()
            self._computed_since_refresh = 0

    def _advance(self, output: Tensor) -> Tensor:
        self.pass_index += 1
        if self.pass_index >= self.config.num_passes:
            self.last_summary = self.summary()
            self.completed.append(self.last_summary)
            prior, name = self.prior, self.sample_name
            self._clear_state()
            self.prior, self.sample_name = prior, name
        return output

    # ------------------------------------------------------------------ reporting
    def _record(self, x: Tensor, decision: str, phase: str, is_cond: bool, weighted_change, guard_ratio) -> None:
        if not self.config.trace:
            return
        zero = torch.zeros((), device=x.device)
        self._trace.append(
            {
                "pass": self.pass_index,
                "branch": "cond" if is_cond else "uncond",
                "phase": phase,
                "decision": decision,
                "weighted_change": (weighted_change if weighted_change is not None else zero).detach().clone(),
                "accumulated_error": self._error.detach().clone(),
                "k": self._k.detach().clone() if self._k is not None else zero,
                "risk_mean": self._risk.mean().detach() if self._risk is not None else zero,
                "guard_ratio": (guard_ratio if guard_ratio is not None else zero).detach().clone(),
            }
        )

    def summary(self) -> dict[str, Any]:
        """Statistics of the current (or just finished) generation."""
        passes = self.config.num_passes
        rows = [
            {key: (float(value) if isinstance(value, torch.Tensor) else value) for key, value in row.items()}
            for row in self._trace
        ]
        return {
            "sample_name": self.sample_name,
            "domain": self.prior.domain,
            "domain_scale": self.prior.scale,
            "tau_eff": self.tau_eff,
            "num_passes": passes,
            "reused_passes": self.skipped,
            "computed_passes": passes - self.skipped,
            "reuse_rate": self.skipped / max(1, passes),
            "guard_vetoes": self.guard_vetoes,
            "k_final": float(self._k) if self._k is not None else None,
            "config": self.config.to_dict(),
            "trace": rows,
        }
