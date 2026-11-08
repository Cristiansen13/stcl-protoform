"""Round 11: the LingPy baselines on the project's own lists, scored exactly as the project's chains are.

Word level (the round-8 lists).  One LingPy wordlist per family: every (cognate set, doculect) morpheme of
the family's source word list, the words the round-8 lists are made of, with the round-8 word id.  The
LexStat scorer is computed on the whole list (unsupervised: it sees no label), and the methods SCA, LexStat
(UPGMA), LexStat + Infomap, the normalised edit distance and Turchin's consonant classes cluster the words
concept by concept at every threshold of a grid.  The partition induced on the dev / test word list of each
re-split (the held-out sets' words and the distractors) is scored as in round 8: B-cubed over all the words,
the sets with a proto-form recovered exactly, pairwise precision / recall / F1 over all pairs.  The threshold
is chosen on the pooled dev lists of the five re-splits without the groups of the test list it is applied
to, as the round-8 chain chooses its own; the published default thresholds are reported too.  The assembly
at the chosen threshold goes through the family's own reconstructor (the round-4 ensemble with CRF
re-ranking, the decode cache of the re-split) for the word accuracy.

Morpheme level (the round-9 lists).  LingPy's Partial (List, Lopez & Bapteste 2016) on the rows of the
family with '+' between the morphemes, partial cognate ids per morpheme at the thresholds of the grid, the
partition induced on the morpheme lists of round 9 scored as rounds 9-10 (B-cubed over all the morphemes,
the exact sets and the word accuracy over the first morphemes = the round-8 words).  Partial clusters inside
a concept slot, and 48% of the gold pairs of Burmish cross the slots, so a glossless cross-semantic
extension is tried as well: two partial sets merge when a language has the same morpheme (NED <= m) in
both; m is tuned on dev jointly with the threshold (no merge = Partial as published).

    python scripts/lingpy_baselines.py --family purus,karen,bai,lalo,burmish --level word
    python scripts/lingpy_baselines.py --family burmish,karen --level morpheme
    -> results/families_iter/<family>/lingpy_<level>.json
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import partial_cognates as pc  # noqa: E402
from families_cognates import bcubed_masked, gold_word_id, mean_sd  # noqa: E402
from iterate_cognates import Gold, make_set  # noqa: E402
from partial_cognates import exact_first, is_first, word_acc_first  # noqa: E402
from protorec.cognates import CognateDetector, bcubed, group_of, ned, pairwise_eval  # noqa: E402

logging.getLogger("lingpy").setLevel(logging.ERROR)

GRID11 = [round(0.05 * k, 2) for k in range(1, 20)]          # 0.05 .. 0.95
MERGE_GRID = [None, 0.0, 0.25, 0.5]                           # the cross-semantic merge: no merge, identical morphemes, NED <= m
# tag -> (LingPy method, cluster method, the published default threshold)
METHODS = {"sca": ("sca", "upgma", 0.45), "lexstat": ("lexstat", "upgma", 0.55), "lexstat_infomap": ("lexstat", "infomap", 0.60),
           "edit": ("edit-dist", "upgma", 0.75), "turchin": ("turchin", "upgma", 0.5),
           "singletons": ("singletons", "-", 0.5), "slot": ("slot", "-", 0.5)}        # the two trivial partitions
MORPHEME_METHODS = ["sca", "lexstat", "lexstat_infomap", "singletons", "slot"]


# ----------------------------------------------------------------------------- LingPy's input
def family_wordlist(name: str, langs: list[str]) -> dict:
    """Every (cognate set, doculect) morpheme of the family's source list, with the round-8 word id."""
    D = {0: ["doculect", "concept", "tokens", "wid"]}
    for n, ((sid, doc), (concept, toks)) in enumerate(sorted(fc.parse_rows(name).items()), 1):
        if doc in langs:
            D[n] = [doc, concept, list(toks), f"{sid}:{doc}:{''.join(toks)}"]
    return D


def family_morpheme_wordlist(name: str, langs: list[str]) -> dict:
    """Every row of the family's source list with '+' between its morphemes, and the round-9 morpheme ids."""
    by_row = defaultdict(list)
    for m in pc.morpheme_rows(name):
        if m["lang"] in langs:
            by_row[m["row"]].append(m)
    D = {0: ["doculect", "concept", "tokens", "wids"]}
    for n, (row, mm) in enumerate(sorted(by_row.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]), 1):
        mm.sort(key=lambda m: m["k"])
        toks: list[str] = []
        for q, m in enumerate(mm):
            if q:
                toks.append("+")
            toks += m["tokens"]
        D[n] = [mm[0]["lang"], mm[0]["concept"], toks, [pc.word_id(m) for m in mm]]
    return D


def make_lexstat(D: dict, runs: int, seed: int, partial: bool = False):
    """The LexStat (or Partial) object with its scorer from the whole list (no label is used)."""
    from lingpy import LexStat
    from lingpy.compare.partial import Partial
    random.seed(seed)
    np.random.seed(seed)
    try:
        import igraph
        igraph.set_random_number_generator(random)
    except ImportError:
        pass
    import lingpy.log
    lingpy.log.get_logger().setLevel(logging.ERROR)          # the per-concept INFO lines
    lex = (Partial if partial else LexStat)(D, check=True, apply_checks=True)
    lingpy.log.get_logger().setLevel(logging.ERROR)
    if partial:
        lex.get_partial_scorer(runs=runs)
    else:
        lex.get_scorer(runs=runs)
    return lex


def assignments(lex, tag: str, method: str, cm: str, grid: list[float], partial: bool = False) -> dict[float, dict[str, int]]:
    """word id -> cluster id at every threshold of the grid (LingPy clusters the whole list concept by concept)."""
    out = {}
    if method in ("singletons", "slot"):                      # every word its own set / one set per concept slot
        a, n = {}, 0
        for k in lex:
            for wid in (lex[k, "wids"] if partial else [lex[k, "wid"]]):
                n += 1
                a[wid] = n if method == "singletons" else hash(lex[k, "concept"])
        return {t: a for t in grid}
    for t in grid:
        ref = f"{tag}_{int(round(100 * t))}"
        if partial:
            lex.partial_cluster(method=method, threshold=t, ref=ref, cluster_method=cm)
            a = {}
            for k in lex:
                ids, wids = lex[k, ref], lex[k, "wids"]
                assert len(ids) == len(wids), (k, ids, wids)
                for wid, c in zip(wids, ids):
                    a[wid] = int(c)
        else:
            lex.cluster(method=method, threshold=t, ref=ref, cluster_method=cm)
            a = {lex[k, "wid"]: int(lex[k, ref]) for k in lex}
        out[t] = a
    return out


def merge_same_morphemes(assign: dict[str, int], forms: dict[str, tuple[str, list[str]]], max_ned: float | None) -> dict[str, int]:
    """The glossless cross-semantic extension: the partial sets of two morphemes of one language within
    max_ned of each other are merged (transitively); None leaves the assignment as it is."""
    if max_ned is None:
        return assign
    parent = {c: c for c in set(assign.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    by_lang = defaultdict(list)
    for wid, (lang, toks) in forms.items():
        if wid in assign:
            by_lang[lang].append((wid, toks))
    for lang, items in by_lang.items():
        if max_ned <= 0:
            by_form = defaultdict(list)
            for wid, toks in items:
                by_form[" ".join(toks)].append(wid)
            for wids in by_form.values():
                for w in wids[1:]:
                    union(assign[wids[0]], assign[w])
        else:
            for x in range(len(items)):
                wx, tx = items[x]
                for y in range(x + 1, len(items)):
                    wy, ty = items[y]
                    if abs(len(tx) - len(ty)) <= max_ned * max(len(tx), len(ty)) and ned(tx, ty) <= max_ned:
                        union(assign[wx], assign[wy])
    return {wid: find(c) for wid, c in assign.items()}


# ----------------------------------------------------------------------------- scoring an induced partition
def induced(words, assign: dict[str, int]) -> tuple[list[list[int]], int]:
    """The clusters of the list's words under the family-wide assignment (a word LingPy dropped is a singleton)."""
    by = defaultdict(list)
    miss = 0
    for i, w in enumerate(words):
        c = assign.get(w.id)
        if c is None:
            miss += 1
            by[("miss", i)].append(i)
        else:
            by[c].append(i)
    return [sorted(c) for c in by.values()], miss


def exact_of(words, clusters, groups: dict[str, frozenset]) -> float:
    have = {frozenset(words[i].id for i in c) for c in clusters}
    return 100 * sum(m in have for m in groups.values()) / max(1, len(groups))


def pairs_of(clusters) -> dict:
    return {(i, j): 1.0 for c in clusters for p, i in enumerate(c) for j in c[p + 1:]}


def tune(lists, parts: dict, keys: list) -> tuple:
    """lists: [(words, keep)]; parts: key -> [assignment]; the key with the best B-cubed F pooled over the kept
    words of all lists (word-weighted, each list clustered on its own), ties to the earlier key."""
    best = None
    for k in keys:
        P = R = 0.0
        n = 0
        for words, keep in lists:
            b = bcubed_masked(words, induced(words, parts[k])[0], keep)
            P += b["p"] * b["n"]
            R += b["r"] * b["n"]
            n += b["n"]
        P, R = P / max(1, n), R / max(1, n)
        f = 2 * P * R / (P + R) if P + R else 0.0
        if best is None or f > best[1]["f"] + 1e-9:
            best = (k, {"p": P, "r": R, "f": f, "n_words": n})
    return best


# ----------------------------------------------------------------------------- the lists of a family
class Lists:
    """The dev and test lists of the five re-splits (round 8 at the word level, round 9 at the morpheme
    level) with their gold bookkeeping, and the family's reconstructor per re-split."""

    def __init__(self, name: str, a, level: str):
        self.name, self.level = name, level
        self.R = [(pc.MorphResplit if level == "morpheme" else fc.Resplit)(name, r, a) for r in a.resplits]
        self.langs = self.R[0].langs
        det = CognateDetector(self.langs, feature_set="surface")        # the forms only: no CRF, no reconstruction
        self.lists: dict[tuple[int, str], dict] = {}
        for rs in self.R:
            for sp in ("dev", "test"):
                sets = rs.sets_of(sp, a)
                words, concept_of = rs.word_list(det, sets, True)
                targets = {group_of(s): s.target for s in sets}
                gold = Gold(sets)
                if level == "morpheme":
                    for w in words:                     # every morpheme of a reconstructable set is scored
                        if w.set_id in targets and w.id not in gold.target:
                            gold.target[w.id] = targets[w.set_id]
                    groups = pc.group_members(words, {group_of(s) for s in sets})
                    groups_first = {g: frozenset(w for w in m if is_first(w)) for g, m in groups.items()}
                else:
                    groups = {group_of(s): frozenset(gold_word_id(s, l) for l in s.daughters if l in self.langs and s.daughters[l]) for s in sets}
                    groups_first = groups
                self.lists[(rs.r, sp)] = {"words": words, "concept_of": concept_of, "tokens_of": {w.id: w.tokens for w in words}, "targets": targets,
                                          "gold": gold, "groups": groups, "groups_first": groups_first, "test_groups": {w.set_id for w in words},
                                          "n_kept_words": sum(w.set_id in rs.kept for w in words)}

    def gold_eval(self, rs, sp: str) -> dict:
        L = self.lists[(rs.r, sp)]
        gold_sets = [make_set(g, sorted(m), L["tokens_of"], L["targets"]) for g, m in L["groups"].items()]
        gr = rs.dec.decode(gold_sets)
        ev = L["gold"].evaluate(gold_sets, gr)
        ev["word_acc_first"], ev["n_first_words"] = word_acc_first(gold_sets, gr, L["gold"])
        return ev

    def score(self, rs, sp: str, assign: dict, reconstruct: bool) -> dict:
        L = self.lists[(rs.r, sp)]
        words = L["words"]
        clusters, miss = induced(words, assign)
        rec = {**bcubed(words, clusters), "exact_kept": exact_of(words, clusters, L["groups"]), "n_missing": miss,
               "pairwise": pairwise_eval(words, pairs_of(clusters), 0.5), "n_words": len(words), "n_kept_words": L["n_kept_words"],
               "n_cross_slot_sets": sum(len({L["concept_of"][words[i].id] for i in c}) > 1 for c in clusters),
               "n_multi_sets": sum(len({words[i].lang for i in c}) < len(c) for c in clusters)}
        if self.level == "morpheme":
            csets = [make_set(f"c{k}", [words[i].id for i in c], L["tokens_of"], {}) for k, c in enumerate(clusters)]
            rec["exact_first"] = exact_first(csets, L["groups_first"])
        if reconstruct:
            sets = [make_set(f"lp{k}", [words[i].id for i in c], L["tokens_of"], L["targets"]) for k, c in enumerate(clusters)]
            recons = rs.dec.decode(sets)
            ev = L["gold"].evaluate(sets, recons)
            rec.update({k: v for k, v in ev.items() if k not in rec})
            if self.level == "morpheme":
                rec["word_acc_first"], rec["n_first_words"] = word_acc_first(sets, recons, L["gold"])
        return rec


# ----------------------------------------------------------------------------- one family
def aggregate(per_r: dict, variants: list[str]) -> dict:
    rows = list(per_r.values())
    agg = {}
    for v in variants:
        for k in ("f", "p", "r", "exact_kept", "exact_first", "word_acc", "word_acc_first", "set_acc", "mixed_sets_pct", "n_clusters",
                  "n_cross_slot_sets", "n_multi_sets", "n_missing"):
            vals = [x[v].get(k) for x in rows if v in x and x[v].get(k) is not None]
            if vals:
                agg[f"{v}_{k}"] = mean_sd(vals)
        for k in ("f1", "precision", "recall"):
            vals = [x[v]["pairwise"][k] for x in rows if v in x]
            if vals:
                agg[f"{v}_pair_{k}"] = mean_sd(vals)
        vals = [x[v]["threshold"] for x in rows if v in x]
        if vals:
            agg[f"{v}_threshold"] = mean_sd(vals)
        vals = [x[v].get("merge") for x in rows if v in x and x[v].get("merge") is not None]
        agg[f"{v}_merge"] = mean_sd(vals) if vals else {"mean": None, "sd": None, "n": 0}
    return agg


def run_family(name: str, a) -> dict:
    t_start = time.time()
    level = a.level
    partial = level == "morpheme"
    Ls = Lists(name, a, level)
    D = (family_morpheme_wordlist if partial else family_wordlist)(name, Ls.langs)
    t0 = time.time()
    lex = make_lexstat(D, a.runs, a.seed, partial)
    n_entries = len(D) - 1
    print(f"[{name}] {level} level: {n_entries} LingPy entries, {len(Ls.langs)} languages, scorer in {time.time() - t0:.0f}s; "
          f"test lists " + ", ".join(f"r{rs.r} {len(Ls.lists[(rs.r, 'test')]['words'])}" for rs in Ls.R), flush=True)
    forms = {}
    if partial:
        for k in lex:
            toks, q = lex[k, "tokens"], 0
            parts = [[]]
            for t in toks:
                if t == "+":
                    parts.append([])
                else:
                    parts[-1].append(t)
            for wid, p in zip(lex[k, "wids"], parts):
                forms[wid] = (lex[k, "doculect"], p)
    gold = {rs.r: {sp: Ls.gold_eval(rs, sp) for sp in ("test",)} for rs in Ls.R}
    out = {"family": name, "level": level, "n_entries": n_entries, "langs": Ls.langs, "runs": a.runs, "grid": GRID11,
           "merge_grid": MERGE_GRID if partial else None, "methods": {}, "gold": gold,
           "gold_word_acc": mean_sd([gold[rs.r]["test"]["word_acc"] for rs in Ls.R]),
           "gold_word_acc_first": mean_sd([gold[rs.r]["test"].get("word_acc_first") for rs in Ls.R]),
           "n_words": mean_sd([len(Ls.lists[(rs.r, "test")]["words"]) for rs in Ls.R]),
           "n_kept_words": mean_sd([Ls.lists[(rs.r, "test")]["n_kept_words"] for rs in Ls.R])}
    methods = [m for m in a.methods.split(",") if m in METHODS] if a.methods != "all" else (MORPHEME_METHODS if partial else list(METHODS))
    for tag in methods:
        method, cm, t_default = METHODS[tag]
        t0 = time.time()
        grid = [0.5] if method in ("turchin", "singletons", "slot") else GRID11
        parts = assignments(lex, tag, method, cm, grid, partial)
        keys = [(t, None) for t in grid]
        if partial:
            keys = [(t, m) for t in grid for m in MERGE_GRID]
            full = {(t, m): merge_same_morphemes(parts[t], forms, m) for t, m in keys}
        else:
            full = {(t, None): parts[t] for t in grid}
        t_lp = time.time() - t0
        per_r = {}
        for rs in Ls.R:
            tg = Ls.lists[(rs.r, "test")]["test_groups"]
            pooled = [(Ls.lists[(o.r, "dev")]["words"], [w.set_id not in tg for w in Ls.lists[(o.r, "dev")]["words"]]) for o in Ls.R]
            rec = {}
            plain = [k for k in keys if k[1] is None]
            (t_best, _), dev_b = tune(pooled, full, plain)
            rec["default"] = {"threshold": t_default, "merge": None, **Ls.score(rs, "test", full[(t_default, None)], reconstruct=False)}
            rec["tuned"] = {"threshold": t_best, "merge": None, "dev_pooled": dev_b, **Ls.score(rs, "test", full[(t_best, None)], reconstruct=True)}
            if partial:
                (t_m, m_best), dev_m = tune(pooled, full, keys)
                rec["merged"] = {"threshold": t_m, "merge": m_best, "dev_pooled": dev_m, **Ls.score(rs, "test", full[(t_m, m_best)], reconstruct=True)}
            per_r[rs.r] = rec
            line = f"[{rs.dataset}] {tag}: default t={t_default} B3F {rec['default']['f']:.1f}; tuned t={t_best} B3F {rec['tuned']['f']:.1f} " \
                   f"(dev pooled {dev_b['f']:.1f}) exact {rec['tuned']['exact_kept']:.1f} pair F1 {rec['tuned']['pairwise']['f1']:.1f} " \
                   f"words {rec['tuned']['word_acc']:.2f} (gold {gold[rs.r]['test']['word_acc']:.2f})"
            if partial:
                line += f"; merged t={t_m} m={m_best} B3F {rec['merged']['f']:.1f} exact1st {rec['merged']['exact_first']:.1f} " \
                        f"wacc1st {rec['merged']['word_acc_first']:.2f} ({rec['merged']['n_cross_slot_sets']} cross-slot sets)"
            print(line, flush=True)
        variants = ["default", "tuned"] + (["merged"] if partial else [])
        out["methods"][tag] = {"method": method, "cluster_method": cm, "default_threshold": t_default, "resplits": per_r,
                               "mean": aggregate(per_r, variants), "seconds_lingpy": t_lp, "seconds": time.time() - t0}
        m = out["methods"][tag]["mean"]
        print(f"== {name} {level} {tag}: test B3F default {m['default_f']['mean']:.1f}, tuned {m['tuned_f']['mean']:.1f} "
              f"(t {m['tuned_threshold']['mean']:.2f}), exact {m['tuned_exact_kept']['mean']:.1f}, pair F1 {m['tuned_pair_f1']['mean']:.1f}, "
              f"words {m['tuned_word_acc']['mean']:.2f} (gold {out['gold_word_acc']['mean']:.2f})"
              + (f"; merged {m['merged_f']['mean']:.1f} (m {m['merged_merge']['mean']}) words-1st {m['merged_word_acc_first']['mean']:.2f}" if partial else "")
              + f"; {time.time() - t0:.0f}s", flush=True)
    out["seconds"] = time.time() - t_start
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="purus", help="one of the five families, or a comma-separated list")
    ap.add_argument("--level", default="word", choices=["word", "morpheme"])
    ap.add_argument("--methods", default="all", help="comma-separated tags among " + ",".join(METHODS) + ", or all")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--runs", type=int, default=1000, help="permutations of the LexStat scorer")
    ap.add_argument("--max_per_lang", type=int, default=4)
    ap.add_argument("--same", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of dev and test")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--add", action="store_true", help="add the methods to an existing results file instead of replacing it")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    if a.tag is None:
        a.tag = f"lingpy_{a.level}" + ("_limit" if a.limit else "")
    for name in a.family.split(","):
        out = run_family(name, a)
        d = fc.RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{a.tag}.json"
        if a.add and path.exists():
            prev = json.loads(path.read_text(encoding="utf-8"))
            prev["methods"].update(out["methods"])
            prev["seconds"] = prev.get("seconds", 0) + out["seconds"]
            out = prev
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
