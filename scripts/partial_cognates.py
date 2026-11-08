"""Round 9: partial, morpheme-level cognates (Burmish).

Round 8 ran the two-stage assembly on word lists with one morpheme per cognate set and language (the
loader's first row), blocked on the concept slot, and Burmish was out of reach of both stages: its cognate
ids are morpheme-level and cross-semantic (10% of them span several concepts: 'snap / break (a stick)' and
"blow (one's nose)" share a morpheme, 'level / flat', 'scar' and 'age' another), so 43% of the gold pairs of
a round-8 list, and half of those of a full morpheme list, join words of different concept slots, which
the concept block never scores and the surface blocking reaches only a third of.  Round 9 makes the
morpheme the unit and lets the block follow the morphemes:
  (1) the word list of a split holds EVERY morpheme of every source row in the list's concept slots: the
      round-8 words plus the other occurrences of the same morpheme ("<group>:<lang>:<form>@<row>.<k>");
      the gold group is the cognate id, so a group may hold several morphemes of one language (the same
      morpheme in 'water' and in 'tear'), and every morpheme of a reconstructable set is scored by the
      proto-form of the set it ends up in (word_acc; word_acc_first = over the round-8 words only);
  (2) candidates of the first stage: the cross-language pairs of a concept slot (round 8); with
      --block morpheme also the cross-slot pairs that pass the round-4 blocking (surface NED <= 0.6 or
      single-word CRF reconstructions within 0.5); with --same the same-language pairs within NED
      --same_ned (the same morpheme in two words; the first stage scores them 1 - NED) and the candidates
      PROPAGATED through them: if A:x ~ A:x' and (A:x, B:y) is a candidate at p, (A:x', B:y) is one at
      p * (1 - NED(x, x'));
  (3) clustering with up to --max_per_lang morphemes of one language in a set, a same-language pair
      admitted only above a doublet threshold (round 7's gate), tuned on dev jointly with the clustering
      threshold;
  (4) the second stage of round 6 unchanged: its candidates add the pairs inside a set and between sets
      whose reconstructions agree (across the slots with --block morpheme) and, with --same, the
      same-language pairs of those sets, all scored by the same model (round 7); pooled over the
      re-splits as in round 8 (--pool all) or trained on the own dev list (--pool same).
Variants (tags): morph_concept_<pool> (round 8 on the morpheme list), morph_concept_same_<pool>,
morph_morpheme_<pool> (cross-slot candidates, one morpheme per language), morph_morpheme_same_<pool>
(the full treatment).  Results: results/families_iter/<family>/<tag>.json and <family>_r<k>/sets_test_<tag>.jsonl.
    python scripts/partial_cognates.py --family burmish --block morpheme --same --pool all
    python scripts/partial_cognates.py --family burmish --block concept --pool all        # round 8, morpheme list
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
from families_cognates import (GRID8, RES8, Gold, Word, bcubed, bcubed_masked, concept_pair_probs, exact_kept, group_of,  # noqa: E402
                               make_set, pair_counts, pairwise_eval, topk_pairs, wid_parts)
from protorec.cognates import CognateDetector, ned  # noqa: E402
from protorec.data import EXTERNAL, LISTREC  # noqa: E402
from reassemble_cognates import SetView, candidate_pairs, candidate_recall, featurise  # noqa: E402

DGRID9 = [0.2, 0.3, 0.5, 0.7, 0.9]       # doublet (same-language) thresholds tried on dev, jointly with GRID8
FMT8 = fc.fmt                             # the round-8 line (fc.fmt is replaced by fmt9 in main)
CFG = {"same": False, "mpl": 1}          # read by the pooled tuner, which run_family calls without the arguments


# ----------------------------------------------------------------------------- the morphemes
def morpheme_rows(name: str) -> list[dict]:
    """Every morpheme of every row of the family's word list (the proto-language rows left out): row id and
    position, cognate set id, doculect, concept, tokens (normalised as the loader does it), and whether it
    is the loader's word for that set and doculect (the first row with a non-empty morpheme)."""
    file, proto = LISTREC[name]
    path = EXTERNAL / "listrec" / "supervised-reconstruction-paper" / "data" / f"{file}.tsv"
    df = pd.read_csv(path, sep="\t", keep_default_na=False, encoding="utf-8", dtype=str)
    out, seen = [], set()
    for _, r in df.iterrows():
        cogids = str(r["COGIDS"]).split()
        morphs: list[list[str]] = [[] for _ in cogids]
        k = 0
        for t in str(r["TOKENS"]).split():
            if t == "+":
                k += 1
                continue
            if k < len(morphs):
                morphs[k].append(t.split("/")[-1] if "/" in t and len(t) > 1 else t)
        doc = str(r["DOCULECT"])
        for k, (cid, m) in enumerate(zip(cogids, morphs)):
            if m:
                sid = f"{name}{cid}"
                first = (sid, doc) not in seen
                seen.add((sid, doc))
                if doc != proto:
                    out.append({"row": str(r["ID"]), "k": k, "sid": sid, "lang": doc, "concept": str(r["CONCEPT"]), "tokens": m, "first": first})
    return out


def word_id(m: dict) -> str:
    form = "".join(m["tokens"])
    return f"{m['sid']}:{m['lang']}:{form}" if m["first"] else f"{m['sid']}:{m['lang']}:{form}@{m['row']}.{m['k']}"


def is_first(wid: str) -> bool:
    return "@" not in wid_parts(wid)[2]


def key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def group_members(words, groups) -> dict[str, frozenset]:
    by = defaultdict(set)
    for w in words:
        if w.set_id in groups:
            by[w.set_id].add(w.id)
    return {g: frozenset(m) for g, m in by.items()}


# ----------------------------------------------------------------------------- candidates that follow the morphemes
def same_language_sims(words, max_ned: float) -> dict[tuple[int, int], float]:
    """(i, j) -> 1 - NED for the same-language pairs within max_ned: the same morpheme in two words."""
    by = defaultdict(list)
    for i, w in enumerate(words):
        by[w.lang].append(i)
    out = {}
    for ids in by.values():
        for x in range(len(ids)):
            tx = words[ids[x]].tokens
            for y in range(x + 1, len(ids)):
                ty = words[ids[y]].tokens
                if abs(len(tx) - len(ty)) <= max_ned * max(len(tx), len(ty)):
                    d = ned(tx, ty)
                    if d <= max_ned:
                        out[key(ids[x], ids[y])] = 1.0 - d
    return out


def propagate(words, probs: dict, same: dict) -> dict:
    """The block follows the morphemes: if A:x and A:x' are (nearly) the same morpheme and (A:x, B:y) is a
    candidate at p, then (A:x', B:y) is a candidate at p * sim(x, x') (the larger value if it existed)."""
    nb = defaultdict(list)
    for (i, j), s in same.items():
        nb[i].append((j, s))
        nb[j].append((i, s))
    out = dict(probs)
    for (i, j), p in probs.items():
        for i2, s in nb.get(i, ()):
            k = key(i2, j)
            out[k] = max(out.get(k, 0.0), p * s)
        for j2, s in nb.get(j, ()):
            k = key(i, j2)
            out[k] = max(out.get(k, 0.0), p * s)
    return out


def tune9(det, lists, same: bool, mpl: int, grid=GRID8, dgrid=DGRID9):
    """families_cognates.tune_pooled with, under --same, the doublet threshold tuned jointly with the
    clustering threshold (up to mpl morphemes of one language in a set); the pair threshold as before."""
    best = None
    for d in (dgrid if same else [None]):
        for t in grid:
            P = R = 0.0
            n = ex = ng = 0
            for words, pdict, keep in lists:
                b = bcubed_masked(words, det.cluster(words, pdict, t, mpl if same else 1, d), keep)
                P += b["p"] * b["n"]
                R += b["r"] * b["n"]
                n += b["n"]
                ex += b["exact"]
                ng += b["n_gold"]
            P, R = P / max(1, n), R / max(1, n)
            f = 2 * P * R / (P + R) if P + R else 0.0
            if best is None or f > best[2]["f"]:
                best = (t, d, {"p": P, "r": R, "f": f, "exact_sets": 100 * ex / max(1, ng), "n_words": n})
    bp = None
    for t in grid:
        tp = pr = g = 0
        for words, pdict, keep in lists:
            x, y, z = pair_counts(words, pdict, t, keep)
            tp, pr, g = tp + x, pr + y, g + z
        prec, rec = (tp / pr if pr else 0.0), (tp / g if g else 0.0)
        f1 = 200 * prec * rec / (prec + rec) if prec + rec else 0.0
        if bp is None or f1 > bp[1]["f1"]:
            bp = (t, {"precision": 100 * prec, "recall": 100 * rec, "f1": f1, "n_gold_pairs": g})
    return best[0], best[1], best[2], bp[0], bp[1]


def tune_pooled9(det, lists, grid=GRID8):
    """Stands in for families_cognates.tune_pooled inside run_family: the threshold comes back as (t, d)."""
    t, d, b, tp, pw = tune9(det, lists, CFG["same"], CFG["mpl"], grid)
    return (t, d), b, tp, pw


# ----------------------------------------------------------------------------- metrics over the round-8 words
def exact_first(sets, groups_first: dict[str, frozenset]) -> float:
    """exact_kept over the round-8 words only (a set is right when its first morphemes are the group's)."""
    have = {frozenset(w for w in s.meta["members"] if is_first(w)) for s in sets}
    return 100 * sum(m in have for m in groups_first.values()) / max(1, len(groups_first))


def word_acc_first(sets, recons, gold) -> tuple[float, int]:
    n = ok = 0
    for s, r in zip(sets, recons):
        for w in s.meta["members"]:
            if w in gold.target and is_first(w):
                n += 1
                ok += r["pred"] == gold.target[w]
    return 100 * ok / max(1, n), n


def fmt9(h) -> str:
    return (FMT8(h) + f", exact1st {h['exact_first']:.1f}%, wacc1st {h['word_acc_first']:.2f}, "
            f"{h['n_multi_sets']} multi, {h['n_cross_slot_sets']} cross-slot" + (f", gate {h['doublet_threshold']}" if h.get("doublet_threshold") is not None else ""))


# ----------------------------------------------------------------------------- one re-split, morpheme level
class MorphResplit(fc.Resplit):
    """families_cognates.Resplit with morpheme-level word lists, candidates that follow the morphemes, and
    the clustering gate for same-language pairs."""

    def __init__(self, name: str, r: int, a):
        super().__init__(name, r, a)
        self.morphs = morpheme_rows(name)
        self.a9 = a
        self.mpl = a.max_per_lang if a.same else 1

    def word_list(self, det, sets, distractors: bool):
        """Every morpheme of every source row in the concept slots of the held-out sets: the sets' own
        morphemes (first rows and the other occurrences) and, with distractors, the morphemes of the
        cognate sets that are not reconstructable."""
        ids = {s.id for s in sets}
        slots = {m["concept"] for m in self.morphs if m["sid"] in ids and m["first"] and m["lang"] in self.langs}
        words, concept_of = [], {}
        for m in self.morphs:
            if m["lang"] not in self.langs or m["concept"] not in slots:
                continue
            if m["sid"] in ids or (distractors and m["sid"] not in self.kept):
                w = Word(word_id(m), m["sid"], m["lang"], list(m["tokens"]), det.reconstruct_alone(m["lang"], m["tokens"]))
                words.append(w)
                concept_of[w.id] = m["concept"]
        words.sort(key=lambda w: w.id)
        return words, concept_of

    def stage1_probs(self, det, words, concept_of, same: dict) -> dict:
        a = self.a9
        probs = {key(i, j): p for (i, j), p in concept_pair_probs(det, words, concept_of).items()}
        if a.block == "morpheme":
            for (i, j), p in det.pair_probs(words).items():
                k = key(i, j)
                probs[k] = max(probs.get(k, 0.0), p)
        if a.same:
            probs = propagate(words, probs, same)
            probs.update(same)
        if a.oracle:                                   # diagnostic ceilings: the new pairs (or all) scored by the gold
            for (i, j) in list(probs):
                wi, wj = words[i], words[j]
                new_pair = wi.lang == wj.lang or concept_of[wi.id] != concept_of[wj.id]
                if a.oracle == "all" or new_pair:
                    probs[(i, j)] = 1.0 if wi.set_id == wj.set_id else 0.0
        return probs

    def first_stage(self, a):
        t0 = time.time()
        self.stage1, cand = {}, {}
        for fs in a.stage1.split(","):
            det = CognateDetector(self.langs, crf=self.crf, feature_set=fs).fit(self.splits["train"], n_anchor=a.anchors, verbose=False)
            rep = {"seconds_fit": time.time() - t0}
            thr = dthr = tpair = None
            for sp in ("dev", "test"):
                sets = self.sets_of(sp, a)
                words, concept_of = self.word_list(det, sets, not a.no_distractors)
                same = same_language_sims(words, a.same_ned) if a.same else {}
                probs = self.stage1_probs(det, words, concept_of, same)
                if sp == "dev":
                    thr, dthr, _, tpair, _ = tune9(det, [(words, probs, [True] * len(words))], a.same, self.mpl)
                clusters = det.cluster(words, probs, thr, self.mpl, dthr)
                groups = group_members(words, {group_of(s) for s in sets})
                groups_first = {g: frozenset(w for w in m if is_first(w)) for g, m in groups.items()}
                tokens_of = {w.id: w.tokens for w in words}
                csets = [make_set(f"c{k}", [words[i].id for i in c], tokens_of, {}) for k, c in enumerate(clusters)]
                rep[sp] = {"n_words": len(words), "n_kept_words": sum(w.set_id in self.kept for w in words),
                           "n_first_words": sum(w.set_id in self.kept and is_first(w.id) for w in words), "n_gold_sets": len(sets),
                           "n_candidates": len(probs), "n_same_candidates": len(same),
                           "n_cross_slot_candidates": sum(1 for (i, j) in probs if words[i].lang != words[j].lang
                                                          and concept_of[words[i].id] != concept_of[words[j].id]),
                           "threshold": thr, "doublet_threshold": dthr, "threshold_pairwise": tpair,
                           "pairwise": pairwise_eval(words, probs, tpair), "candidates": candidate_recall(words, set(probs)),
                           **bcubed(words, clusters), "exact_kept": exact_kept(csets, groups), "exact_first": exact_first(csets, groups_first)}
                cand[(fs, sp)] = (det, words, concept_of, probs, clusters, groups, groups_first, same)
            rep["seconds"] = time.time() - t0
            t0 = time.time()
            self.stage1[fs] = rep
        best_fs = self.choose_stage1(a)
        self.stage1["chosen"] = best_fs
        for sp in ("dev", "test"):
            det, words, concept_of, probs, clusters, groups, groups_first, same = cand[(best_fs, sp)]
            sets = self.sets_of(sp, a)
            targets = {group_of(s): s.target for s in sets}
            gold = Gold(sets)
            for w in words:                                   # every morpheme of a reconstructable set is scored
                if w.set_id in targets and w.id not in gold.target:
                    gold.target[w.id] = targets[w.set_id]
            idx = {w.id: i for i, w in enumerate(words)}
            pairs4 = {f"{words[i].id}|{words[j].id}": p for (i, j), p in topk_pairs(words, probs, a.topk).items()}
            st = self.state[sp] = {"det": det, "words": words, "idx": idx, "tokens_of": {w.id: w.tokens for w in words}, "targets": targets,
                                   "gold": gold, "concept_of": concept_of, "groups": {w.set_id for w in words}, "groups_kept": groups,
                                   "groups_first": groups_first, "same": same, "pairs4": pairs4,
                                   "pairs4_idx": {key(idx[k.split("|")[0]], idx[k.split("|")[1]]) for k in pairs4},
                                   "threshold": self.stage1[best_fs]["dev"]["threshold"], "doublet_threshold": self.stage1[best_fs]["dev"]["doublet_threshold"],
                                   "threshold_pairwise": self.stage1[best_fs]["dev"]["threshold_pairwise"], "deriv_cache": {}, "ok_at": {}, "probs": probs}
            st["sets"] = [make_set(f"auto{k}", [words[i].id for i in c], st["tokens_of"], st["targets"]) for k, c in enumerate(clusters)]

    def record(self, st, it, sets, recons, thr, tpair, n_pairs, changed, pdict, cr=None) -> dict:
        t, d = thr if isinstance(thr, (tuple, list)) else (thr, None)
        h = super().record(st, it, sets, recons, t, tpair, n_pairs, changed, pdict, cr)
        h["doublet_threshold"] = d
        h["exact_first"] = exact_first(sets, st["groups_first"])
        h["word_acc_first"], h["n_first_words"] = word_acc_first(sets, recons, st["gold"])
        h["n_multi_sets"] = sum(bool(s.meta["extra_same_language"]) for s in sets)
        h["n_cross_slot_sets"] = sum(len({st["concept_of"][w] for w in s.meta["members"]}) > 1 for s in sets)
        return h

    def start(self, a):
        """Iteration 0: the first-stage assembly reconstructed; the gold groups (every morpheme) through the
        same reconstructor, one form per language fed (make_set), every morpheme scored."""
        for sp in ("dev", "test"):
            st = self.state[sp]
            st["recons"] = self.dec.decode(st["sets"])
            st["hist"] = [self.record(st, 0, st["sets"], st["recons"], (st["threshold"], st["doublet_threshold"]), st["threshold_pairwise"],
                                      len(st["probs"]), 0, st["probs"])]
            st["sets_at"] = {0: (st["sets"], st["recons"])}
            st["ok_at"][0] = self.word_ok(st["sets"], st["recons"], st["gold"])
            gold_sets = [make_set(g, sorted(m), st["tokens_of"], st["targets"]) for g, m in st["groups_kept"].items()]
            gr = self.dec.decode(gold_sets)
            st["gold_eval"] = st["gold"].evaluate(gold_sets, gr)
            st["gold_eval"]["word_acc_first"], st["gold_eval"]["n_first_words"] = word_acc_first(gold_sets, gr, st["gold"])
            del st["probs"]

    def featurise(self, sp: str, a):
        st = self.state[sp]
        view = SetView(self.crf, st["sets"], st["recons"], self.langs, st["deriv_cache"], 1, st["tokens_of"])
        cands = candidate_pairs(st["words"], st["idx"], st["pairs4"], view, a.agree, 1, a.same, set(st["same"]) if a.same else None)
        if a.block == "concept":                     # no new cross-slot links: only what the first stage proposed or a set holds
            co, words, of = st["concept_of"], st["words"], view.of
            cands = {(i, j): v for (i, j), v in cands.items()
                     if words[i].lang == words[j].lang or co[words[i].id] == co[words[j].id] or (i, j) in st["pairs4_idx"]
                     or of[words[i].id] == of[words[j].id]}
        keys, X, y = featurise(st["words"], cands, view)
        return keys, X, y, candidate_recall(st["words"], cands)

    def apply(self, sp: str, it: int, keys, pdict, thr, tpair, cr):
        st = self.state[sp]
        words = st["words"]
        t, d = thr if isinstance(thr, (tuple, list)) else (thr, None)
        clusters = st["det"].cluster(words, pdict, t, self.mpl, d)
        new_sets = [make_set(f"r{it}_{k}", [words[i].id for i in c], st["tokens_of"], st["targets"]) for k, c in enumerate(clusters)]
        changed = fc.partition_delta(st["sets"], new_sets)
        recons = self.dec.decode(new_sets)
        st["hist"].append(self.record(st, it, new_sets, recons, (t, d), tpair, len(keys), changed, pdict, cr))
        st["sets"], st["recons"] = new_sets, recons
        st["sets_at"][it] = (new_sets, recons)
        st["ok_at"][it] = self.word_ok(new_sets, recons, st["gold"])
        return changed


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="burmish", help="one of " + ",".join(LISTREC) + ", or a comma-separated list")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--block", default="morpheme", choices=["concept", "morpheme"],
                    help="concept: the round-8 block; morpheme: cross-slot pairs through the round-4 blocking as well")
    ap.add_argument("--same", action="store_true", help="same-language candidates (the same morpheme in two words) and propagation")
    ap.add_argument("--max_per_lang", type=int, default=4, help="with --same: morphemes of one language a set may hold")
    ap.add_argument("--same_ned", type=float, default=0.5, help="with --same: the surface distance of a same-language candidate")
    ap.add_argument("--no_distractors", action="store_true")
    ap.add_argument("--pool", default="all", choices=["same", "all"])
    ap.add_argument("--stage1", default="all,nocrf,surface")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--agree", type=float, default=0.2)
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--oracle", default=None, choices=["cross", "all"],
                    help="diagnostic: score the cross-slot and same-language candidates (cross) or every candidate (all) by the gold")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    a.concepts = a.block == "concept"
    assert "all" in a.stage1.split(",")
    if a.tag is None:
        a.tag = f"morph_{a.block}" + ("_same" if a.same else "") + f"_{a.pool}" + ("_nodis" if a.no_distractors else "") + (f"_oracle_{a.oracle}" if a.oracle else "") + ("_limit" if a.limit else "")
    CFG.update(same=a.same, mpl=a.max_per_lang if a.same else 1)
    fc.Resplit, fc.tune_pooled, fc.fmt = MorphResplit, tune_pooled9, fmt9
    for name in a.family.split(","):
        out = fc.run_family(name, a)
        rows = list(out["resplits"].values())
        m = out["mean"]
        for k in ("exact_first", "word_acc_first", "n_multi_sets", "n_cross_slot_sets"):
            m[f"it0_{k}"] = fc.mean_sd([x["test"][0][k] for x in rows])
            m[f"final_{k}"] = fc.mean_sd([x["test_final"][k] for x in rows])
        m["gold_word_acc_first"] = fc.mean_sd([x["gold"]["test"]["word_acc_first"] for x in rows])
        m["n_first_words"] = fc.mean_sd([x["stage1"]["all"]["test"]["n_first_words"] for x in rows])
        for fs in a.stage1.split(","):
            m["stage1"][fs]["exact_first"] = fc.mean_sd([x["stage1"][fs]["test"]["exact_first"] for x in rows])
            for k in ("recall_cross", "recall_same", "recall_all"):
                m["stage1"][fs][f"cand_{k}"] = fc.mean_sd([x["stage1"][fs]["test"]["candidates"][k] for x in rows])
        out.update({"block": a.block, "same": a.same, "max_per_lang": a.max_per_lang, "same_ned": a.same_ned, "oracle": a.oracle, "round": 9})
        d = RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"== {name} [{a.tag}] exact1st {m['it0_exact_first']['mean']:.1f} -> {m['final_exact_first']['mean']:.1f}, "
              f"wacc1st {m['it0_word_acc_first']['mean']:.2f} -> {m['final_word_acc_first']['mean']:.2f} (gold {m['gold_word_acc_first']['mean']:.2f})", flush=True)


if __name__ == "__main__":
    main()
