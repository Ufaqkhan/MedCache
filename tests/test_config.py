import argparse
from dataclasses import fields

import pytest

from medcache import MedCacheConfig
from medcache.cli import INTEGRATION_FIELDS, add_arguments


def test_defaults_are_the_paper_settings():
    c = MedCacheConfig()
    assert (c.thresh, c.over_thresh_scale, c.guard_lazy_frac) == (0.095, 1.10, 0.20)  # tau, kappa, eta
    assert c.risk_beta == 6.0
    assert (c.structure_weight, c.frequency_weight, c.motion_weight) == (1.0, 0.75, 1.25)
    assert (c.guard_topk_ratio, c.guard_max_ratio) == (0.12, 1.50)  # K, rho
    assert (c.warmup_steps, c.final_steps, c.risk_downsample, c.risk_refresh_interval) == (6, 2, 2, 1)
    assert c.guard_enabled and c.domain_prior and not c.trace
    assert c.num_passes == c.num_steps * c.cfg_passes


@pytest.mark.parametrize("bad", [{"thresh": -1.0}, {"over_thresh_scale": 0.9}, {"cfg_passes": 3},
                                 {"guard_topk_ratio": 0.0}, {"risk_downsample": 0}, {"guard_lazy_frac": 1.5}])
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        MedCacheConfig(**bad)


def test_dict_round_trip_and_unknown_keys():
    c = MedCacheConfig(thresh=0.2, trace=True)
    assert MedCacheConfig.from_dict(c.to_dict()) == c
    with pytest.raises(KeyError):
        MedCacheConfig.from_dict({"tresh": 0.2})


def test_every_setting_has_help_text():
    for f in fields(MedCacheConfig):
        assert MedCacheConfig.help(f.name).strip().endswith(".")


def test_cli_flags_map_onto_the_config():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    defaults = parser.parse_args([])
    assert defaults.medcache_enabled is False
    assert MedCacheConfig.from_prefixed(defaults) == MedCacheConfig()
    for name in INTEGRATION_FIELDS:
        assert not hasattr(defaults, f"medcache_{name}")

    args = parser.parse_args(["--medcache_enabled", "--medcache_thresh", "0.2", "--no-medcache_guard_enabled", "--medcache_trace",
                              "--medcache_warmup_steps", "4"])
    c = MedCacheConfig.from_prefixed(args, num_steps=50, cfg_passes=2)
    assert args.medcache_enabled and c.thresh == 0.2 and not c.guard_enabled and c.trace
    assert c.warmup_steps == 4 and c.num_steps == 50
