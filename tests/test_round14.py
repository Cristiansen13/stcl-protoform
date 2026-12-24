"""Round 14 plans: every generated line parses with the trainer's own parser (a typo must not cost a GPU job)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import r14_plans  # noqa: E402
import run_plan  # noqa: E402
from protorec.train import build_parser  # noqa: E402


@pytest.mark.parametrize("name", ["r14_pilot", "r14a_protorom", "r14a_sinitic_rom", "r14a_families"])
def test_plans_parse(name):
    path = ROOT / "cluster" / "plans" / f"{name}.tsv"
    runs = run_plan.read_plan(path)
    assert runs
    outs = set()
    for out, args in runs:
        a = build_parser().parse_args(args + ["--out", out])
        assert a.device == "cuda" and a.epochs >= 2
        assert out.endswith(f"_b{a.batch}_s{a.seed}")
        outs.add(out)
    assert len(outs) == len(runs)  # no two runs share an output folder


def test_arch_names_match_models():
    for name, args in r14_plans.ARCH.items():
        a = build_parser().parse_args(args.split() + ["--dataset", "purus_r0"])
        assert a.model == {"g": "gru", "t": "transformer"}[name[0]]
