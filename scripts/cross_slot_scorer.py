"""Round 10: a scorer for the cross-slot pairs (partial cognates on Burmish).

Round 9 found the candidates of the morpheme-level assembly (95% of the gold pairs once the block follows
the morphemes) and showed with an oracle that the sets are in them (B-cubed F 88.7 with the new pairs
scored by the gold against 72.1 by the chain), but neither stage scored the new pairs: the first stage
only knows the surface, the PMI and the CRF agreement of the two forms, the second stage only the
reconstructions of the two current sets.  Round 10 gives the second stage what a cross-slot or
same-language pair can be judged by (R10_FEATS, appended to the 21 features of rounds 6-7):
  detector    p_det: the first-stage probability of the pair itself (computed for every candidate, the
              blocking aside), surf_ned, in_slot, same_lang;
  propagation prop: the best propagated score through a same-language link (p of the in-slot partner
              pair times the similarity of the link), link_sim: that link's similarity;
  support     support: how many languages of the list have (nearly) the same morpheme in both concept
              slots of the pair, a colexification signal read off the list itself, without labels;
              support_both: whether the pair's own two languages are among them;
  structure   n_morph_a/b: morphemes of the two source words, pos_a/b: the position of the morpheme in
              its word, multi_both, sib: the best first-stage probability between the OTHER morphemes of
              the two words (the rest of a compound is cognate too), for same-language pairs the best
              surface similarity between them.
Everything else is round 9 (morpheme-level lists, candidates that follow the morphemes, the gate, pooled
training on the dev lists of the re-splits with the test groups masked, iterations chosen by the pooled
dev word accuracy).  --feats selects feature groups for an ablation.  Results in
results/families_iter/<family>/r10_<tag>.json.
    python scripts/cross_slot_scorer.py --family burmish --block morpheme --same --pool all
    python scripts/cross_slot_scorer.py --family burmish --block morpheme --same --feats detector,support
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import families_cognates as fc  # noqa: E402
import partial_cognates as pc  # noqa: E402
import reassemble_cognates as rc  # noqa: E402
from families_cognates import RES8, concept_pair_probs  # noqa: E402
from partial_cognates import key, word_id  # noqa: E402
from protorec.cognates import ned  # noqa: E402
from protorec.data import LISTREC  # noqa: E402

R10_FEATS = ["p_det", "prop", "in_slot", "same_lang", "support", "support_both", "n_morph_a", "n_morph_b", "pos_a", "pos_b",
             "multi_both", "sib", "link_sim", "surf_ned"]
GROUPS = {"detector": ["p_det", "surf_ned", "in_slot", "same_lang"], "propagation": ["prop", "link_sim"],
          "support": ["support", "support_both"], "structure": ["n_morph_a", "n_morph_b", "pos_a", "pos_b", "multi_both", "sib"]}
ALL_FEATS = rc.FEATS + R10_FEATS
CFG10 = {"cols": list(range(len(ALL_FEATS)))}


# ----------------------------------------------------------------------------- the features of a pair
class Scorer:
    """The round-10 features of the candidate pairs of one word list."""

    def __init__(self, det, words, concept_of: dict, info: dict, same: dict, base: dict, pdet_fn=None):
        self.det, self.words, self.co, self.info, self.same, self.base = det, words, concept_of, info, same, base
        self.pdet_fn = pdet_fn
        self.links: dict[int, list] = defaultdict(list)
        self.support: dict[tuple[str, str], set] = defaultdict(set)
        for (i, j), s in same.items():
            self.links[i].append((j, s))
            self.links[j].append((i, s))
            ci, cj = concept_of[words[i].id], concept_of[words[j].id]
            if ci != cj:
                self.support[(ci, cj)].add(words[i].lang)
                self.support[(cj, ci)].add(words[i].lang)
        self.by_row: dict[str, list[int]] = defaultdict(list)
        for i, w in enumerate(words):
            self.by_row[info[w.id][0]].append(i)
        self.pdet: dict[tuple[int, int], float] = {}

    def p_det(self, pairs) -> None:
        """The first-stage probability of every pair asked for (cached)."""
        todo = [k for k in pairs if k not in self.pdet]
        if not todo:
            return
        if self.pdet_fn is not None:
            for i, j in todo:
                self.pdet[(i, j)] = float(self.pdet_fn(self.words[i], self.words[j]))
            return
        X = np.array([self.det.features(self.words[i], self.words[j]) for i, j in todo], dtype=float)
        p = self.det.clf.predict_proba(X)[:, 1]
        for k, v in zip(todo, p):
            self.pdet[k] = float(v)

    def prop(self, i: int, j: int) -> tuple[float, float]:
        """The best propagated score of (i, j) through a same-language link of i or of j, and that link."""
        best, sim = 0.0, 0.0
        for i2, s in self.links.get(i, ()):
            p = self.base.get(key(i2, j), 0.0) * s
            if p > best:
                best, sim = p, s
        for j2, s in self.links.get(j, ()):
            p = self.base.get(key(i, j2), 0.0) * s
            if p > best:
                best, sim = p, s
        return best, sim

    def features(self, keys) -> np.ndarray:
        words, co, info = self.words, self.co, self.info
        self.p_det(keys)
        sib_pairs = []
        for i, j in keys:
            oi = [x for x in self.by_row[info[words[i].id][0]] if x != i]
            oj = [x for x in self.by_row[info[words[j].id][0]] if x != j]
            if words[i].lang != words[j].lang:
                sib_pairs += [key(x, y) for x in oi for y in oj if words[x].lang != words[y].lang]
        self.p_det(set(sib_pairs))
        X = np.zeros((len(keys), len(R10_FEATS)), dtype=float)
        for n, (i, j) in enumerate(keys):
            wi, wj = words[i], words[j]
            ci, cj = co[wi.id], co[wj.id]
            same_lang = wi.lang == wj.lang
            ri, ki, ni = info[wi.id]
            rj, kj, nj = info[wj.id]
            prop, link = self.prop(i, j) if not same_lang else (0.0, self.same.get(key(i, j), 0.0))
            sup = self.support.get((ci, cj), set()) if ci != cj else set()
            oi = [x for x in self.by_row[ri] if x != i]
            oj = [x for x in self.by_row[rj] if x != j]
            if same_lang:
                sib = max([1.0 - ned(words[x].tokens, words[y].tokens) for x in oi for y in oj] or [0.0])
            else:
                sib = max([self.pdet.get(key(x, y), 0.0) for x in oi for y in oj if words[x].lang != words[y].lang] or [0.0])
            X[n] = [self.pdet[(i, j)], prop, float(ci == cj), float(same_lang), float(len(sup)),
                    float(wi.lang in sup) + float(wj.lang in sup), float(ni), float(nj),
                    ki / max(1, ni - 1) if ni > 1 else 0.0, kj / max(1, nj - 1) if nj > 1 else 0.0,
                    float(ni > 1 and nj > 1), sib, link, ned(wi.tokens, wj.tokens)]
        return X


def pair_kinds(words, concept_of, pdict: dict, t: float) -> dict:
    """Pairwise precision / recall / F1 by kind of pair: cross-language inside a slot, cross-language across
    slots, same-language."""
    def kind(i, j):
        if words[i].lang == words[j].lang:
            return "same_language"
        return "in_slot" if concept_of[words[i].id] == concept_of[words[j].id] else "cross_slot"
    by = defaultdict(list)
    for i, w in enumerate(words):
        by[w.set_id].append(i)
    gold = defaultdict(set)
    for ids in by.values():
        for p in range(len(ids)):
            for q in range(p + 1, len(ids)):
                gold[kind(ids[p], ids[q])].add(key(ids[p], ids[q]))
    pred = defaultdict(set)
    for (i, j), p in pdict.items():
        if p >= t:
            pred[kind(i, j)].add(key(i, j))
    out = {}
    for k in ("in_slot", "cross_slot", "same_language"):
        tp = len(gold[k] & pred[k])
        prec = tp / len(pred[k]) if pred[k] else 0.0
        rec = tp / len(gold[k]) if gold[k] else 0.0
        out[k] = {"n_gold": len(gold[k]), "n_pred": len(pred[k]), "precision": 100 * prec, "recall": 100 * rec,
                  "f1": 200 * prec * rec / (prec + rec) if prec + rec else 0.0}
    return out


# ----------------------------------------------------------------------------- the second stage with the new columns
def fit10(X, y, seed=0):
    """The round-6 model over the selected columns of the 35 features (a constant for one class)."""
    cols = CFG10["cols"]
    if len(y) == 0 or y.min() == y.max():
        return ("const", float(y[0]) if len(y) else 0.0)
    from sklearn.ensemble import HistGradientBoostingClassifier
    pair = ALL_FEATS.index("pair")
    cat = [cols.index(pair)] if pair in cols else None
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed, categorical_features=cat)
    return clf.fit(X[:, cols], y), cols


def predict10(model, X):
    if model[0] == "const":
        return np.full(len(X), model[1])
    clf, cols = model
    return clf.predict_proba(X[:, cols])[:, 1]


def select_cols(feats: str) -> list[int]:
    """The 21 round-6/7 columns plus the round-10 groups named (comma-separated; 'all' = every group)."""
    names = list(rc.FEATS)
    for g in (GROUPS if feats == "all" else feats.split(",")):
        names += GROUPS[g]
    return [ALL_FEATS.index(n) for n in names]


# ----------------------------------------------------------------------------- one re-split
class ScoredResplit(pc.MorphResplit):
    def __init__(self, name: str, r: int, a):
        super().__init__(name, r, a)
        row_n = Counter(m["row"] for m in self.morphs)
        self.minfo = {word_id(m): (m["row"], m["k"], row_n[m["row"]]) for m in self.morphs}

    def scorer(self, sp: str) -> Scorer:
        st = self.state[sp]
        if "scorer" not in st:
            det, words, co = st["det"], st["words"], st["concept_of"]
            base = {key(i, j): p for (i, j), p in concept_pair_probs(det, words, co).items()}
            if self.a9.block == "morpheme":
                for (i, j), p in det.pair_probs(words).items():
                    base[key(i, j)] = max(base.get(key(i, j), 0.0), p)
            st["scorer"] = Scorer(det, words, co, self.minfo, st["same"], base)
        return st["scorer"]

    def featurise(self, sp: str, a):
        keys, X, y, cr = super().featurise(sp, a)
        X10 = self.scorer(sp).features(keys)
        return keys, np.hstack([X, X10]), y, cr

    def record(self, st, it, sets, recons, thr, tpair, n_pairs, changed, pdict, cr=None) -> dict:
        h = super().record(st, it, sets, recons, thr, tpair, n_pairs, changed, pdict, cr)
        h["pairs_by_kind"] = pair_kinds(st["words"], st["concept_of"], pdict, tpair)
        return h


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="burmish", help="one of " + ",".join(LISTREC) + ", or a comma-separated list")
    ap.add_argument("--resplits", default="0,1,2,3,4")
    ap.add_argument("--block", default="morpheme", choices=["concept", "morpheme"])
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--max_per_lang", type=int, default=4)
    ap.add_argument("--same_ned", type=float, default=0.5)
    ap.add_argument("--feats", default="all", help="round-10 feature groups: all, or some of " + ",".join(GROUPS) + " (none = round 9)")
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
    ap.add_argument("--tag", default=None)
    ap.add_argument("--oracle", default=None, choices=["cross", "all"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.resplits = [int(x) for x in a.resplits.split(",")]
    a.concepts = a.block == "concept"
    assert "all" in a.stage1.split(",")
    if a.tag is None:
        a.tag = (f"r10_{a.block}" + ("_same" if a.same else "") + f"_{a.pool}" + ("_nodis" if a.no_distractors else "")
                 + (f"_{a.feats.replace(',', '+')}" if a.feats != "all" else "") + ("_limit" if a.limit else ""))
    CFG10["cols"] = select_cols(a.feats) if a.feats != "none" else list(range(len(rc.FEATS)))
    pc.CFG.update(same=a.same, mpl=a.max_per_lang if a.same else 1)
    fc.Resplit, fc.tune_pooled, fc.fmt, fc.fit8, fc.predict8 = ScoredResplit, pc.tune_pooled9, pc.fmt9, fit10, predict10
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
        def agg_kinds(when):
            hs = [(r["test"][0] if when == "it0" else r["test_final"])["pairs_by_kind"] for r in rows]
            return {kind: {k: fc.mean_sd([h[kind][k] for h in hs]) for k in ("precision", "recall", "f1", "n_gold", "n_pred")}
                    for kind in ("in_slot", "cross_slot", "same_language")}
        m["pairs_by_kind"] = {"it0": agg_kinds("it0"), "final": agg_kinds("final")}
        out.update({"block": a.block, "same": a.same, "max_per_lang": a.max_per_lang, "same_ned": a.same_ned, "feats": a.feats,
                    "columns": [ALL_FEATS[c] for c in CFG10["cols"]], "round": 10})
        d = RES8 / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        pk = m["pairs_by_kind"]
        print(f"== {name} [{a.tag}] exact1st {m['it0_exact_first']['mean']:.1f} -> {m['final_exact_first']['mean']:.1f}, wacc1st "
              f"{m['it0_word_acc_first']['mean']:.2f} -> {m['final_word_acc_first']['mean']:.2f} (gold {m['gold_word_acc_first']['mean']:.2f}); "
              f"pair F1 in-slot {pk['it0']['in_slot']['f1']['mean']:.1f} -> {pk['final']['in_slot']['f1']['mean']:.1f}, cross-slot "
              f"{pk['it0']['cross_slot']['f1']['mean']:.1f} -> {pk['final']['cross_slot']['f1']['mean']:.1f}, same-language "
              f"{pk['it0']['same_language']['f1']['mean']:.1f} -> {pk['final']['same_language']['f1']['mean']:.1f}", flush=True)


if __name__ == "__main__":
    main()
