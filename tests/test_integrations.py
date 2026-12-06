"""Static checks that the bundled model integrations stay consistent with the core.

These tests parse the model code instead of importing it, so they run without
the (GPU-only) model dependencies installed.
"""

import ast
import json
import re
from dataclasses import fields
from pathlib import Path

import pytest

from medcache import MedCacheConfig
from medcache.cli import INTEGRATION_FIELDS

ROOT = Path(__file__).resolve().parents[1]
COSMOS = ["Cosmos-H-Surgical", "Cosmos-Predict2.5"]
FLAGS = [f.name for f in fields(MedCacheConfig) if f.name not in INTEGRATION_FIELDS]


def medcache_fields(path: Path) -> dict[str, tuple[str, str, str]]:
    """``medcache_*`` fields of SetupArguments: name -> (annotation, default source, docstring)."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SetupArguments")
    found = {}
    for node, nxt in zip(cls.body, cls.body[1:] + [None]):
        if isinstance(node, ast.AnnAssign) and node.target.id.startswith("medcache_"):
            doc = nxt.value.value if isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant) else ""
            found[node.target.id] = (ast.unparse(node.annotation), ast.unparse(node.value), doc)
    return found


@pytest.mark.parametrize("model", COSMOS)
def test_cosmos_flags_mirror_the_config(model):
    found = medcache_fields(ROOT / "Models" / model / "cosmos_predict2" / "config.py")
    assert found.pop("medcache_enabled") == ("bool", "False", "Enable MedCache.")
    assert list(found) == [f"medcache_{name}" for name in FLAGS]
    defaults = MedCacheConfig()
    for name in FLAGS:
        annotation, default, doc = found[f"medcache_{name}"]
        assert annotation == type(getattr(defaults, name)).__name__
        assert default == f"_MEDCACHE.{name}"
        assert doc == f"[MedCache] {MedCacheConfig.help(name)}"


def compact(text: str) -> str:
    """Text without whitespace, so code checks do not depend on line wrapping."""
    return re.sub(r"\s+", "", text)


def medcache_lines(path: Path) -> list[str]:
    text = path.read_text()
    return [line.strip() for line in text.splitlines() if re.search(r"medcache|MedCache|latency", line)]


def test_cosmos_integrations_are_identical():
    first, second = (medcache_lines(ROOT / "Models" / m / "cosmos_predict2" / "inference.py") for m in COSMOS)
    assert first == second


@pytest.mark.parametrize("model", COSMOS)
def test_cosmos_wiring(model):
    text = compact((ROOT / "Models" / model / "cosmos_predict2" / "inference.py").read_text())
    for snippet in (
        "MedCacheConfig.from_prefixed(args, cfg_passes=2)",
        'attach(self.pipe.model.net, medcache_config, latent_arg="x_B_C_T_H_W")',
        "self.medcache.reset(prompt=sample.prompt, sample_name=sample.name, num_steps=sample.num_steps)",
        '_medcache.json"',
        '_latency.json"',
    ):
        assert compact(snippet) in text


def test_wan_wiring():
    text = compact((ROOT / "Models" / "WAN2.1" / "generate.py").read_text())
    for snippet in (
        "add_medcache_arguments(parser)",
        "MedCacheConfig.from_prefixed(args, num_steps=args.sample_steps, cfg_passes=2)",
        'attach(pipeline.model, config, latent_arg="x")',
        "_setup_medcache(args, wan_t2v, world_size)",
        "_setup_medcache(args, wan_i2v, world_size)",
        '"_medcache.json"',
        '"_latency.json"',
    ):
        assert compact(snippet) in text


def test_no_research_leftovers():
    pattern = re.compile(r"\bmcache|MCache|easycache|worldcache|dicache|fastercache|/(?:home|share_?\d*|scratch|mnt)/", re.IGNORECASE)
    offenders = []
    for path in [*ROOT.glob("medcache/*.py"), *ROOT.glob("Evaluation/**/*.py"), *ROOT.glob("Models/*/generate.py"),
                 *ROOT.glob("Models/*/cosmos_predict2/config.py"), *ROOT.glob("Models/*/cosmos_predict2/inference.py")]:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if pattern.search(line) and "EasyCache" not in line:  # the cache docstring credits EasyCache
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_med_vbench_prompts():
    rows = [json.loads(line) for line in (ROOT / "Evaluation" / "Med-VBench" / "prompts.jsonl").read_text().splitlines()]
    assert len(rows) == 200 and len({r["name"] for r in rows}) == 200
    assert all(r["inference_type"] == "text2world" and r["prompt"].strip() for r in rows)
