"""Command-line flags for argparse-based inference scripts.

    parser = argparse.ArgumentParser()
    medcache.cli.add_arguments(parser)          # --medcache_enabled, --medcache_thresh, ...
    args = parser.parse_args()
    if args.medcache_enabled:
        config = MedCacheConfig.from_prefixed(args, num_steps=steps, cfg_passes=2)

Every field of :class:`MedCacheConfig` except ``num_steps`` and ``cfg_passes``
(which the integration takes from its sampler) becomes ``--medcache_<field>``,
with the paper default and the same help text as the config. Boolean settings
are switches: ``--medcache_trace`` turns one on, ``--no-medcache_guard_enabled``
turns one off.
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from .config import MedCacheConfig

PREFIX = "medcache_"
INTEGRATION_FIELDS = ("num_steps", "cfg_passes")
"""Settings an integration sets from its sampler; they are not exposed as flags."""


def add_arguments(parser: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Add ``--medcache_enabled`` and one ``--medcache_<field>`` flag per setting."""
    group = parser.add_argument_group("MedCache", "Training-free spatially aware caching (paper defaults).")
    group.add_argument(f"--{PREFIX}enabled", action="store_true", default=False, help="Enable MedCache.")
    defaults = MedCacheConfig()
    for f in fields(MedCacheConfig):
        if f.name in INTEGRATION_FIELDS:
            continue
        default = getattr(defaults, f.name)
        help_text = f"{f.metadata['help']} (default: {default})"
        if isinstance(default, bool):  # --medcache_<field> / --no-medcache_<field>, as in the Cosmos CLI
            group.add_argument(f"--{PREFIX}{f.name}", action=argparse.BooleanOptionalAction, default=default,
                               help=help_text)
        else:
            group.add_argument(f"--{PREFIX}{f.name}", type=type(default), default=default, help=help_text)
    return group
