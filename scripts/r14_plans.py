"""Round 14 plans: GPU-scale reconstructors (HANDOFF §4, ROADMAP §1). Writes cluster/plans/*.tsv for run_plan.py.

    python scripts/r14_plans.py pilot      # 2 epochs of every config on ProtoRom: seconds per epoch, before the sweep
    python scripts/r14_plans.py sweep      # 14a: 6 architectures x 2 batch sizes, seed 0, 200-300 epochs, dev-selected
    python scripts/r14_plans.py seeds      # 14b: the dev-best GRU and Transformer per dataset, 5 seeds
                                           #      (families: 5 re-splits x 5 seeds), read from results/r14/sweep.json

Every neural number up to round 12 is a 12-80-epoch CPU budget at d_model 128, and its learning curves
were still rising. 14a asks how much of that is budget (the same architecture at 200 epochs: g128, t128)
and how much is size (g256/g512, t256/t512); batch 8 is the regime of Kim et al. (2023) and Dinu et al.
(2024). Selection is by dev accuracy only (r14_report.py), test is read once at the end.
Outputs: results/r14/<dataset>/<config>_b<batch>_s<seed>/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "cluster" / "plans"

ARCH = {  # name -> protorec.train arguments
    "g128": "--model gru --d_model 128 --hidden 128 --layers 1 --dropout 0.2 --lr 0.002 --warmup_epochs 2",
    "g256": "--model gru --d_model 256 --hidden 256 --layers 2 --dropout 0.3 --lr 0.001 --warmup_epochs 3",
    "g512": "--model gru --d_model 256 --hidden 512 --layers 2 --dropout 0.3 --lr 0.001 --warmup_epochs 3",
    "t128": "--model transformer --d_model 128 --layers 2 --heads 8 --ff 256 --dropout 0.1 --lr 0.002 --warmup_epochs 2",
    "t256": "--model transformer --d_model 256 --layers 3 --heads 8 --ff 1024 --dropout 0.2 --lr 0.001 --warmup_epochs 5",
    "t512": "--model transformer --d_model 512 --layers 4 --heads 8 --ff 2048 --dropout 0.3 --lr 0.0005 --warmup_epochs 10",
}
FAMILIES = ["purus", "karen", "bai", "lalo", "burmish"]
# dataset -> (extra arguments: the best data recipe of rounds 1-4, batch sizes, epochs, patience)
DATA = {
    # batch 16, not 8: the pilot (job 336554, 4 runs in parallel) measured 136-164 s/epoch for the GRUs at batch 8,
    # 7.6-9.1 h per 200 epochs; batch 16 halves that. 15k+ training rows: patience 20 is enough.
    "protorom_raw": ("--augment 0.3 --extra_train protorom_single_raw", (16, 32), 200, 20),
    "wikihan": ("", (8, 32), 200, 30),
    "romphon": ("", (8, 32), 200, 30),
    "romorth": ("", (8, 32), 200, 30),
    "hou": ("", (8, 32), 200, 30),
    **{f"{f}_r0": ("--augment 0.3", (4, 16), 300, 50) for f in FAMILIES},
}
GROUPS = {"protorom": ["protorom_raw"], "sinitic_rom": ["wikihan", "romphon", "romorth", "hou"],
          "families": [f"{f}_r0" for f in FAMILIES]}


# longest first, so that the slow runs start at the beginning of a job (pilot: GRU >> Transformer, small batch >> large)
COST = {"g512": 6, "g256": 5, "g128": 4, "t512": 3, "t256": 2, "t128": 1}


def ordered(ds: str, batches) -> list[tuple[str, int]]:
    return sorted(((a, b) for a in ARCH for b in batches), key=lambda ab: (ab[1], -COST[ab[0]]))


def line(ds: str, arch: str, batch: int, seed: int, epochs: int, patience: int, extra: str, tag: str = "") -> str:
    out = f"results/r14{tag}/{ds}/{arch}_b{batch}_s{seed}"
    args = f"--dataset {ds} {ARCH[arch]} --batch {batch} --epochs {epochs} --patience {patience} --seed {seed} " \
           f"--beam 5 --device cuda {extra}".strip()
    return f"{out}\t{args}"


def write(name: str, lines: list[str], header: str):
    PLANS.mkdir(parents=True, exist_ok=True)
    p = PLANS / f"{name}.tsv"
    p.write_text(f"# {header}\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(ROOT)}: {len(lines)} runs")


def pilot():
    extra, batches, _, _ = DATA["protorom_raw"]
    lines = [line("protorom_raw", a, b, 0, 2, 2, extra, tag="_pilot") for a in ARCH for b in batches]
    write("r14_pilot", lines, "2 epochs per config on ProtoRom (seconds per epoch under 4 parallel runs)")


def sweep():
    for g, dss in GROUPS.items():
        lines = []
        for ds in dss:
            extra, batches, ep, pat = DATA[ds]
            lines += [line(ds, a, b, 0, ep, pat, extra) for a, b in ordered(ds, batches)]
        write(f"r14a_{g}", lines, f"round 14a sweep, {g}: seed 0, dev-selected")


def seeds():
    sw = ROOT / "results" / "r14" / "sweep.json"
    if not sw.exists():
        sys.exit(f"{sw.relative_to(ROOT)} missing: run scripts/r14_report.py after the sweep")
    best = json.loads(sw.read_text(encoding="utf-8"))["best"]  # {dataset: {"gru": cfg, "transformer": cfg}}
    for g, dss in GROUPS.items():
        lines = []
        for ds in dss:
            extra, _, ep, pat = DATA[ds]
            targets = [f"{ds[:-3]}_r{r}" for r in range(5)] if ds.endswith("_r0") else [ds]
            for model, cfg in best.get(ds, {}).items():
                arch, b = cfg.rsplit("_b", 1)
                for t in targets:
                    for s in range(5):
                        if t == ds and s == 0:
                            continue  # the sweep run itself
                        lines.append(line(t, arch, int(b), s, ep, pat, extra))
        write(f"r14b_{g}", lines, f"round 14b, {g}: dev-best GRU and Transformer, 5 seeds")


if __name__ == "__main__":
    {"pilot": pilot, "sweep": sweep, "seeds": seeds}[sys.argv[1] if len(sys.argv) > 1 else "sweep"]()
