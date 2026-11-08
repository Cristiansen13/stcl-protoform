"""Round 12 diagnostic: why the words reconstructed do not follow the B-cubed F.

The gold group of the five families is the cognate id, but the target is the proto-form, and the proto-forms
are coarse (Proto-Lalo *a¹ stands for seven sets).  A set that merges two cognate ids with the same proto-form
is a B-cubed error and a reconstruction success: the reconstructor sees more reflexes of one form.  For the
final test assemblies of rounds 8 and 12 this script counts, per re-split, the sets by kind (pure; mixed of
kept groups that share one proto-form, "homophonous"; mixed with a distractor; mixed otherwise) with the
kept words and the words right in each, and how coarse the proto-forms of the test list are.

    python scripts/analyze_sca_chain.py --family purus,karen,bai,lalo,burmish
    -> results/families_iter/sca_word_diagnostic.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
from families_cognates import RES8  # noqa: E402
from iterate_cognates import read_sets, wid_parts  # noqa: E402
from protorec.cognates import Word, bcubed  # noqa: E402

KINDS = ["pure", "mixed_homophonous", "mixed_distractor", "mixed_other"]


def diagnose(name: str, r: int, tag: str) -> dict | None:
    path = RES8 / f"{name}_r{r}" / f"sets_test_{tag}.jsonl"
    if not path.exists():
        return None
    splits, _ = fc.load_family_splits(name, r)
    targets = {s.id: tuple(s.target) for s in splits["test"]}
    sets = read_sets(path)
    n_sets, n_words, ok = Counter(), Counter(), Counter()
    for s in sets:
        groups = {wid_parts(w)[0] for w in s.meta["members"]}
        kept_groups = {g for g in groups if g in targets}
        if len(groups) == 1:
            kind = "pure"
        elif len(kept_groups) < len(groups):
            kind = "mixed_distractor"
        elif len({targets[g] for g in kept_groups}) == 1:
            kind = "mixed_homophonous"
        else:
            kind = "mixed_other"
        n_sets[kind] += 1
        pred = tuple(s.meta.get("pred") or [])
        for w in s.meta["members"]:
            g = wid_parts(w)[0]
            if g in targets:
                n_words[kind] += 1
                ok[kind] += pred == targets[g]
    # B-cubed against the proto-form instead of the cognate id: kept words grouped by their target (a distractor keeps its own group)
    words, clusters = [], []
    for s in sets:
        cl = []
        for w in s.meta["members"]:
            g, l, f = wid_parts(w)
            cl.append(len(words))
            words.append(Word(w, "T:" + "".join(targets[g]) if g in targets else g, l, list(f), []))
        clusters.append(cl)
    bt = bcubed(words, clusters)
    keep = [w.set_id.startswith("T:") for w in words]
    btk = fc.bcubed_masked(words, clusters, keep)
    by_target = Counter(targets.values())
    return {"n_sets": sum(n_sets.values()), "n_gold_groups": len(targets), "n_distinct_targets": len(by_target),
            "groups_sharing_a_target": sum(c for c in by_target.values() if c > 1),
            "bcubed_by_target": bt["f"], "bcubed_by_target_kept": btk["f"],
            "kinds": {k: {"n_sets": n_sets[k], "n_words": n_words[k], "n_ok": ok[k], "acc": 100 * ok[k] / n_words[k] if n_words[k] else None} for k in KINDS},
            "word_acc": 100 * sum(ok.values()) / max(1, sum(n_words.values()))}


def word_kinds(name: str, r: int, tag: str) -> dict[str, tuple[str, bool, int]] | None:
    """kept word -> (kind of its set, reconstructed right?, number of distractor words in its set)."""
    path = RES8 / f"{name}_r{r}" / f"sets_test_{tag}.jsonl"
    if not path.exists():
        return None
    splits, _ = fc.load_family_splits(name, r)
    targets = {s.id: tuple(s.target) for s in splits["test"]}
    out = {}
    for s in read_sets(path):
        groups = {wid_parts(w)[0] for w in s.meta["members"]}
        kept_groups = {g for g in groups if g in targets}
        n_dis = sum(wid_parts(w)[0] not in targets for w in s.meta["members"])
        kind = "pure" if len(groups) == 1 else ("mixed_distractor" if n_dis else "mixed_other")
        pred = tuple(s.meta.get("pred") or [])
        for w in s.meta["members"]:
            g = wid_parts(w)[0]
            if g in targets:
                out[w] = (kind, pred == targets[g], n_dis)
    return out


def paired(name: str, tag_a: str, tag_b: str, resplits) -> dict | None:
    """Word by word between two assemblies: by the kind of the word's set in A, how many words are right in
    both, in A only, in B only, in neither (summed over the re-splits)."""
    table = defaultdict(Counter)
    n = 0
    for r in resplits:
        A, B = word_kinds(name, r, tag_a), word_kinds(name, r, tag_b)
        if A is None or B is None:
            return None
        for w, (ka, oa, da) in A.items():
            kb, ob, db = B.get(w, ("missing", False, 0))
            table[ka][("both" if oa and ob else "A only" if oa else "B only" if ob else "neither")] += 1
            table[ka]["n"] += 1
            n += 1
    out = {k: dict(v) for k, v in table.items()}
    out["total"] = {"n": n, "A only": sum(v["A only"] for v in table.values()), "B only": sum(v["B only"] for v in table.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="purus,karen,bai,lalo,burmish")
    ap.add_argument("--tags", default="con_all,sca_word,sca_word_sca,sca_word_s2none")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    a = ap.parse_args()
    out = {}
    for name in a.family.split(","):
        out[name] = {}
        for tag in a.tags.split(","):
            per = {r: diagnose(name, int(r), tag) for r in a.resplits.split(",")}
            per = {r: d for r, d in per.items() if d}
            if not per:
                continue
            agg = {"n_resplits": len(per), "word_acc": fc.mean_sd([d["word_acc"] for d in per.values()]),
                   "bcubed_by_target": fc.mean_sd([d["bcubed_by_target"] for d in per.values()]),
                   "bcubed_by_target_kept": fc.mean_sd([d["bcubed_by_target_kept"] for d in per.values()]),
                   "groups_sharing_a_target_pct": fc.mean_sd([100 * d["groups_sharing_a_target"] / d["n_gold_groups"] for d in per.values()]),
                   "kinds": {}}
            for k in KINDS:
                ns = sum(d["kinds"][k]["n_sets"] for d in per.values())
                nw = sum(d["kinds"][k]["n_words"] for d in per.values())
                nok = sum(d["kinds"][k]["n_ok"] for d in per.values())
                agg["kinds"][k] = {"sets_per_list": ns / len(per), "words_per_list": nw / len(per), "acc": 100 * nok / nw if nw else None,
                                   "words_pct": 100 * nw / max(1, sum(d["kinds"][kk]["n_words"] for d in per.values() for kk in KINDS))}
            out[name][tag] = {"mean": agg, "resplits": per}
            ks = agg["kinds"]
            print(f"[{name} {tag}] words right {agg['word_acc']['mean']:.2f}; B3F by proto-form {agg['bcubed_by_target']['mean']:.1f} (kept words {agg['bcubed_by_target_kept']['mean']:.1f}); "
                  f"groups sharing a proto-form {agg['groups_sharing_a_target_pct']['mean']:.1f}%; "
                  + "; ".join(f"{k}: {ks[k]['sets_per_list']:.1f} sets, {ks[k]['words_pct']:.1f}% of the words, {ks[k]['acc'] if ks[k]['acc'] is None else round(ks[k]['acc'], 1)} right" for k in KINDS), flush=True)
        tags = a.tags.split(",")
        if len(tags) >= 2:
            pr = paired(name, tags[0], tags[1], [int(r) for r in a.resplits.split(",")])
            if pr:
                out[name]["paired"] = {"a": tags[0], "b": tags[1], **pr}
                print(f"[{name} {tags[0]} vs {tags[1]}] " + "; ".join(f"{k}: n {v['n']}, both {v.get('both', 0)}, A only {v.get('A only', 0)}, "
                      f"B only {v.get('B only', 0)}, neither {v.get('neither', 0)}" for k, v in pr.items() if k != "total")
                      + f"; total A only {pr['total']['A only']} B only {pr['total']['B only']} of {pr['total']['n']}", flush=True)
    (RES8 / "sca_word_diagnostic.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
