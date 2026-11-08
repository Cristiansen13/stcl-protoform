"""Build the train/dev/test splits for every dataset variant and dump dataset
statistics used in the data-analysis section of the paper.

Usage:  python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protorec.data import (DATA, DATASETS, ROMANCE_LANGS, WIKIHAN_LANGS, load_cmu, load_protorom,
                           load_wikihan, split_protorom, split_wikihan, write_splits)
from protorec.metrics import ned, ped


def stats(sets, langs):
    n = len(sets)
    cov = {l: sum(l in s.daughters for s in sets) for l in langs}
    per_n = Counter(s.meta["n"] for s in sets)
    tgt_len = [len(s.target) for s in sets]
    d_len = {l: [len(s.daughters[l]) for s in sets if l in s.daughters] for l in langs}
    # how far is each daughter from the protoform (conservativeness)
    d_ned = {l: sum(ned(s.daughters[l], s.target) for s in sets if l in s.daughters) / max(1, cov[l]) for l in langs}
    d_identical = {l: 100 * sum(s.daughters[l] == s.target for s in sets if l in s.daughters) / max(1, cov[l]) for l in langs}
    vocab_t = Counter(t for s in sets for t in s.target)
    vocab_d = Counter(t for s in sets for d in s.daughters.values() for t in d)
    return {
        "n_sets": n,
        "coverage": cov,
        "sets_by_n_daughters": dict(sorted(per_n.items())),
        "target_len_mean": sum(tgt_len) / n,
        "target_len_max": max(tgt_len),
        "daughter_len_mean": {l: (sum(v) / len(v) if v else None) for l, v in d_len.items()},
        "daughter_ned_to_target": d_ned,
        "daughter_identical_pct": d_identical,
        "n_target_types": len(vocab_t),
        "n_daughter_types": len(vocab_d),
        "unique_targets": len({"".join(s.target) for s in sets}),
    }


def main():
    out = {}
    # ---- ProtoRom (lemmas, >=2 cognates) ------------------------------------
    pr = load_protorom("protorom2", use_lemma=True)
    splits = split_protorom(pr, seed=0)
    write_splits(splits, "protorom")
    out["protorom"] = {sp: stats(v, ROMANCE_LANGS) for sp, v in splits.items()}
    out["protorom"]["all"] = stats(pr, ROMANCE_LANGS)
    # nested all5 split (full 5-tuples only)
    all5 = {sp: [s for s in v if s.meta["n"] == 5] for sp, v in splits.items()}
    write_splits(all5, "protorom_all5")
    out["protorom_all5"] = {sp: stats(v, ROMANCE_LANGS) for sp, v in all5.items()}
    out["protorom_all5"]["all"] = stats([s for v in all5.values() for s in v], ROMANCE_LANGS)
    # ---- preprocessing variants (same split membership by id) ---------------
    ids = {sp: {s.id for s in v} for sp, v in splits.items()}
    raw = load_protorom("protorom2", use_lemma=False)
    write_splits({sp: [s for s in raw if s.id in ids[sp]] for sp in ids}, "protorom_raw")
    nodia = load_protorom("protorom2", use_lemma=True, strip=True)
    write_splits({sp: [s for s in nodia if s.id in ids[sp]] for sp in ids}, "protorom_nodia")
    out["protorom_raw"] = {"all": stats(raw, ROMANCE_LANGS)}
    out["protorom_nodia"] = {"all": stats(nodia, ROMANCE_LANGS)}
    # single-reflex rows of the full database (ignored by Dinu et al.): extra training-only data,
    # excluding every etymon that occurs in our dev/test splits
    held = {s.meta["etymon"] for sp in ("dev", "test") for s in splits[sp]}
    for use_lemma, name in ((True, "protorom_single"), (False, "protorom_single_raw")):
        full = load_protorom("protorom", use_lemma=use_lemma)
        main_ids = {s.id for s in pr}
        single = [s for s in full if s.meta["n"] == 1 and s.id not in main_ids and s.meta["etymon"] not in held]
        write_splits({"train": single, "dev": [], "test": []}, name)
        out[name] = {"train": stats(single, ROMANCE_LANGS)}
        print(name, len(single), "extra training sets")
    # all5 versions of the preprocessing variants (cheap CRF comparison)
    write_splits({sp: [s for s in raw if s.id in ids[sp] and s.meta["n"] == 5] for sp in ids}, "protorom_all5_raw")
    write_splits({sp: [s for s in nodia if s.id in ids[sp] and s.meta["n"] == 5] for sp in ids}, "protorom_all5_nodia")
    # ---- WikiHan (own character-grouped split from the CC0 TSV) --------------
    wh = load_wikihan()
    wsplits = split_wikihan(wh, seed=0)
    write_splits(wsplits, "wikihan_own")
    out["wikihan_own"] = {sp: stats(v, WIKIHAN_LANGS) for sp, v in wsplits.items()}
    out["wikihan_own"]["all"] = stats(wh, WIKIHAN_LANGS)
    # ---- CMU pre-split datasets ---------------------------------------------
    for name in ("wikihan", "romphon", "romorth", "hou"):
        try:
            cmu = load_cmu(name)
        except FileNotFoundError as e:
            print("skipping", name, e)
            continue
        write_splits(cmu, name)
        langs = DATASETS[name]["langs"]
        out[name] = {sp: stats(v, langs) for sp, v in cmu.items()}
        out[name]["all"] = stats([s for v in cmu.values() for s in v], langs)

    DATA.mkdir(exist_ok=True)
    (DATA / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, d in out.items():
        print(name, {sp: v["n_sets"] for sp, v in d.items()})
    for name in out:
        if "all" in out[name]:
            print(f"{name} daughter NED to proto:",
                  {l: round(v, 3) for l, v in list(out[name]["all"]["daughter_ned_to_target"].items())[:8]})


if __name__ == "__main__":
    main()
