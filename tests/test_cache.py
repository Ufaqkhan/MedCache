import pytest
import torch

from medcache import MedCache, MedCacheConfig, attach, detach

STEPS = 12


class ToyDenoiser(torch.nn.Module):
    """Small 3D conv network with the Cosmos calling convention: forward(x, t, cond) -> same shape as x."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv3d(4, 4, 3, padding=1)
        self.calls = 0

    def forward(self, x, t, cond):
        self.calls += 1
        return 0.3 * self.conv(x) * (1.0 + t) + cond


class ToyListDenoiser(ToyDenoiser):
    """WAN calling convention: forward(list of [C, T, H, W], t, cond) -> list."""

    def forward(self, x, t, cond):
        return [super(ToyListDenoiser, self).forward(u[None], t, cond)[0] for u in x]


def sample(net, steps=STEPS, guidance=3.0, as_list=False, cfg=True):
    x = torch.randn(1, 4, 3, 16, 16, generator=torch.Generator().manual_seed(1))
    outputs = []
    with torch.no_grad():
        for i in range(steps):
            t = torch.tensor(1.0 - i / steps)
            if as_list:
                vc = net([x[0]], t, torch.tensor(0.1))[0][None]
                vu = net([x[0]], t, torch.tensor(0.0))[0][None] if cfg else vc
            else:
                vc = net(x, t, torch.tensor(0.1))
                vu = net(x, t, torch.tensor(0.0)) if cfg else vc
            outputs += [vc, vu] if cfg else [vc]
            x = x - (1.0 / steps) * (vu + guidance * (vc - vu))
    return x, outputs


def cached(config, as_list=False, cfg=True, prompt=None):
    net = ToyListDenoiser() if as_list else ToyDenoiser()
    cache = attach(net, config)
    cache.reset(prompt=prompt)
    x, outputs = sample(net, as_list=as_list, cfg=cfg)
    return net, cache, x, outputs


FAST = dict(num_steps=STEPS, warmup_steps=2, thresh=0.6, trace=True)


@pytest.mark.parametrize("as_list", [False, True])
def test_threshold_zero_reproduces_the_uncached_run(as_list):
    reference = ToyListDenoiser() if as_list else ToyDenoiser()
    x_ref, out_ref = sample(reference, as_list=as_list)
    net, cache, x, outputs = cached(MedCacheConfig(num_steps=STEPS, warmup_steps=2, thresh=0.0), as_list=as_list)
    assert torch.equal(x, x_ref) and all(torch.equal(a, b) for a, b in zip(outputs, out_ref))
    assert cache.last_summary["reused_passes"] == 0 and net.calls == 2 * STEPS


@pytest.mark.parametrize("as_list", [False, True])
def test_reuse_schedule(as_list):
    net, cache, _, _ = cached(MedCacheConfig(**FAST), as_list=as_list)
    s = cache.last_summary
    assert s["reused_passes"] > 0
    assert net.calls == s["computed_passes"] == s["num_passes"] - s["reused_passes"]
    rows = s["trace"]
    assert len(rows) == 2 * STEPS
    for cond, uncond in zip(rows[0::2], rows[1::2]):
        assert (cond["branch"], uncond["branch"]) == ("cond", "uncond")
        assert cond["decision"] == uncond["decision"]  # the unconditional pass follows
        assert cond["phase"] == uncond["phase"]
    phases = [row["phase"] for row in rows[0::2]]
    assert phases[:2] == ["warmup"] * 2 and phases[-2:] == ["final"] * 2
    assert all(row["decision"] == "compute" for row in rows if row["phase"] != "decision")


def test_guard_veto_recomputes_both_branches():
    config = MedCacheConfig(**FAST, guard_lazy_frac=0.0, guard_max_ratio=1e-9)  # every guarded reuse is vetoed
    net, cache, _, _ = cached(config)
    s = cache.last_summary
    assert s["guard_vetoes"] > 0 and s["reused_passes"] == 0 and net.calls == 2 * STEPS


def test_guard_disabled_or_permissive_never_vetoes():
    for config in (MedCacheConfig(**FAST, guard_enabled=False), MedCacheConfig(**FAST, guard_max_ratio=1e9)):
        _, cache, _, _ = cached(config)
        assert cache.last_summary["guard_vetoes"] == 0 and cache.last_summary["reused_passes"] > 0


def test_borderline_reuse_resets_the_accumulated_error():
    config = MedCacheConfig(**{**FAST, "thresh": 0.05}, over_thresh_scale=50.0, guard_enabled=False)
    _, cache, _, _ = cached(config)
    tau = cache.tau_eff
    reuses = [r for r in cache.last_summary["trace"] if r["branch"] == "cond" and r["decision"] == "reuse"]
    assert reuses and all(r["accumulated_error"] < tau for r in reuses)
    assert any(r["accumulated_error"] == 0.0 for r in reuses)  # a borderline reuse happened and reset E


def test_without_cfg_every_pass_decides():
    _, cache, _, _ = cached(MedCacheConfig(**FAST, cfg_passes=1), cfg=False)
    s = cache.last_summary
    assert s["num_passes"] == STEPS and s["reused_passes"] > 0
    assert {row["branch"] for row in s["trace"]} == {"cond"}


def test_domain_prior_scales_the_threshold():
    cache = MedCache(MedCacheConfig(thresh=0.1))
    prior = cache.reset(prompt="Laparoscopic surgery of the gallbladder.")
    assert prior.domain == "intervention" and cache.tau_eff == pytest.approx(0.07)
    assert cache.reset(prompt="A city street.").scale == 1.0 and cache.tau_eff == pytest.approx(0.1)
    cache = MedCache(MedCacheConfig(thresh=0.1, domain_prior=False))
    assert cache.reset(prompt="Laparoscopic surgery.").domain == "neutral" and cache.tau_eff == pytest.approx(0.1)


def test_consecutive_generations_are_collected_until_reset():
    net = ToyDenoiser()
    cache = attach(net, MedCacheConfig(**FAST))
    cache.reset(prompt="surgery", sample_name="clip")
    sample(net)
    sample(net)  # e.g. a second autoregressive chunk without a reset
    assert len(cache.completed) == 2 and all(s["sample_name"] == "clip" for s in cache.completed)
    assert cache.completed[0]["reused_passes"] == cache.completed[1]["reused_passes"]
    cache.reset(num_steps=6)
    assert cache.completed == [] and cache.config.num_steps == 6 and cache.pass_index == 0


def test_attach_and_detach():
    net = ToyDenoiser()
    original = net.forward
    cache = attach(net, MedCacheConfig(num_steps=STEPS))
    assert net.medcache is cache
    with pytest.raises(RuntimeError):
        attach(net)
    detach(net)
    assert net.forward == original and not hasattr(net, "medcache")
    shared = MedCache(MedCacheConfig(num_steps=STEPS))
    assert attach(ToyDenoiser(), shared) is shared


def test_output_shape_must_match_input():
    cache = MedCache(MedCacheConfig(num_steps=2, warmup_steps=0, final_steps=0))
    x = torch.zeros(1, 4, 2, 8, 8)
    with pytest.raises(ValueError):
        cache.step(x, lambda: torch.zeros(1, 4, 2, 8, 4))


def _cpu_autocast_enabled():
    return torch.is_autocast_enabled("cpu")


def test_cache_arithmetic_runs_outside_autocast(monkeypatch):
    """Under autocast only the network runs in low precision; the risk map and decisions do not."""
    import medcache.cache as cache_module

    risk_calls, net_calls = [], []
    risk_map = cache_module.risk_map

    def recording_risk_map(*args, **kwargs):
        risk_calls.append(_cpu_autocast_enabled())
        return risk_map(*args, **kwargs)

    monkeypatch.setattr(cache_module, "risk_map", recording_risk_map)
    net = ToyDenoiser()
    forward = net.forward

    def recording_forward(*args, **kwargs):
        net_calls.append(_cpu_autocast_enabled())
        return forward(*args, **kwargs)

    net.forward = recording_forward
    cache = attach(net, MedCacheConfig(**FAST))
    cache.reset()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sample(net)
    assert risk_calls and not any(risk_calls)
    assert net_calls and all(net_calls)
    assert cache.last_summary["reused_passes"] > 0
