"""Round 6: the set-level reconstruction as a feature of the cognate detector itself.

Round 5 corrected the round-4 assembly with two local moves (a member split out of its set, two whole sets
merged).  Here the assembly is *re-done*.  A second-stage detector scores every candidate pair of words
from the round-4 probability and from what the reconstructions of the sets that currently contain the two
words say about them: whether each word's reflex can be derived (per-language CRF) from the reconstruction
of the *other* word's set and from its own, whether the two reconstructions agree (exactly, in each
other's top 3, by edit distance), how confident they are (ensemble score, lexicon membership), and the
shape of the two sets.  The words are then re-clustered from these scores with the constrained average
linkage of round 4, every changed set is re-decoded with the final system, and the cycle repeats.  The
candidate pairs are those of round 4 plus every cross-language pair inside a current set and every pair
between sets whose reconstructions agree, so that the second stage can reach what the round-5 merge could.

The second stage is trained on the assembled dev word list (one model per iteration; label = same
etymon), its clustering threshold is tuned there by the B-cubed F of a clustering of *out-of-fold*
probabilities (two folds by etymon group), and the dev trajectory reported is that out-of-fold one.  The
test word list is touched once with the full-dev models and the dev thresholds.  Optionally the round-5
loop runs on the result (--then_loop), or the re-assembly starts from the round-5 result (--start round5).

    python scripts/reassemble_cognates.py --dev                     # -> results/protorom_iter/reassemble_dev.json
    python scripts/reassemble_cognates.py --test                    # -> reassemble_test.json, sets_test_reassembled.jsonl
    python scripts/reassemble_cognates.py --dev --test --then_loop  # round 6 followed by the round-5 loop
    python scripts/reassemble_cognates.py --dev --test --start round5

Round 7: what the candidate set and the one-word-per-language constraint leave out.  (1) --nbest N widens
the candidate pairs with the n-best lists of the reconstructions: two sets are also linked when they share
a candidate among their top N, or when a top-N candidate of one is within the agreement distance of the
first candidate of the other; the second stage sees the closest pair of candidates across the two lists,
the number of shared candidates and the best rank sum of a shared candidate, and the surface distance of
the two forms.  (2) --doublets lets two words of one language share a set (PT ala / asa): same-language
pairs become candidates too (inside a set, between linked sets, and within a surface distance), the second
stage scores them like any pair, and the clustering admits a second word of a language only when that
same-language pair's probability passes a doublet threshold tuned on dev with the clustering threshold.
--sweep tries several configurations on dev at iteration one (set-level metrics, out of fold).

    python scripts/reassemble_cognates.py --dev --sweep 1,3,5,10,1d,5d   # which N, with / without doublets
    python scripts/reassemble_cognates.py --dev --test --nbest 5 --doublets --ablation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
from iterate_cognates import ITER, make_set, read_sets, run_loop, wid_parts  # noqa: E402
from protorec.cognates import CognateDetector, Word, bcubed, ned, pairwise_eval  # noqa: E402
from protorec.data import DATASETS  # noqa: E402
from rerank_crf import crf_logprob  # noqa: E402

FEATS6 = ["p4", "p4_known", "same_set", "cross_min", "cross_max", "cross_min_norm", "self_min", "self_max",
          "recon_ned", "recon_exact", "recon_top3", "size_min", "size_max", "lang_overlap", "ens_min", "lex_min", "pair"]
R7_FEATS = ["nb_ned", "nb_shared", "nb_rank", "surf_ned"]   # round 7: the n-best lists of the two sets, the two forms
FEATS = FEATS6 + R7_FEATS
SUBSETS = {"round-4 probability": ["p4", "p4_known", "pair"],
           "+ agreement of the set reconstructions": ["p4", "p4_known", "pair", "recon_ned", "recon_exact", "recon_top3", "ens_min", "lex_min"],
           "+ derivability of each reflex from the other set": ["p4", "p4_known", "pair", "recon_ned", "recon_exact", "recon_top3", "ens_min", "lex_min",
                                                                 "cross_min", "cross_max", "cross_min_norm", "self_min", "self_max"],
           "+ the current sets (all round-6 features)": FEATS6,
           "+ the n-best lists and the surface distance (all features)": FEATS}
FLOOR = math.log(1e-6)                                   # derivability when a set has no reconstruction
GRID = [round(0.05 + 0.05 * i, 2) for i in range(18)]    # clustering thresholds tried on dev (0.05-0.90)
DGRID = [round(0.2 + 0.1 * i, 1) for i in range(8)]     # doublet thresholds tried on dev (round 7; 0.2-0.9)


# ----------------------------------------------------------------------------- the assembly seen from the words
class SetView:
    """The current assembly: the set of every word, the reconstruction of every set, and the derivability of
    any reflex from any reconstruction (per-language CRF log-probability, memoised across iterations)."""

    def __init__(self, crf, sets, recons, langs, deriv_cache=None, nbest: int = 1, tokens_of: dict | None = None):
        self.crf, self.sets, self.recons, self.nbest = crf, sets, recons, nbest
        self.of = {w: k for k, s in enumerate(sets) for w in s.meta["members"]}
        self.tokens_of = tokens_of or {w: list(wid_parts(w)[2]) for w in self.of}
        self.langs_of = [set(s.daughters) for s in sets]
        self.pair_id = {}
        k = 0
        for i, la in enumerate(langs):
            for lb in langs[i + 1:]:
                self.pair_id[(la, lb)] = self.pair_id[(lb, la)] = k
                k += 1
        for i, la in enumerate(langs):                 # a same-language pair (a doublet candidate) has an id of its own
            self.pair_id[(la, la)] = k + i
        self.deriv_cache = {} if deriv_cache is None else deriv_cache
        self.nb_cache = {}

    def deriv(self, w: str, k: int) -> float:
        p = self.recons[k]["pred"]
        if not p:
            return FLOOR
        key = (w, tuple(p))
        v = self.deriv_cache.get(key)
        if v is None:
            v = crf_logprob(self.crf, wid_parts(w)[1], self.tokens_of[w], p)
            self.deriv_cache[key] = v
        return v

    def nb_features(self, ka: int, kb: int) -> list[float]:
        """The n-best lists of two sets: the closest pair of candidates across them (NED), the number of
        candidates they share, and the smallest rank sum of a shared candidate (2n when none)."""
        key = (min(ka, kb), max(ka, kb))
        v = self.nb_cache.get(key)
        if v is None:
            n = self.nbest
            A = [tuple(c) for c in self.recons[ka]["cands"][:n] if c]
            B = [tuple(c) for c in self.recons[kb]["cands"][:n] if c]
            if A and B:
                closest = min(ned(x, y) for x in A for y in B)
                rank_b = {c: j for j, c in reversed(list(enumerate(B)))}
                shared = [i + rank_b[c] for i, c in enumerate(A) if c in rank_b]
                v = [closest, float(len(shared)), float(min(shared) if shared else 2 * n)]
            else:
                v = [1.0, 0.0, float(2 * n)]
            self.nb_cache[key] = v
        return v

    def features(self, a: Word, b: Word, p4: float, known: float) -> list[float]:
        ka, kb = self.of[a.id], self.of[b.id]
        ra, rb = self.recons[ka], self.recons[kb]
        ca, cb = self.deriv(a.id, kb), self.deriv(b.id, ka)        # each reflex from the other word's set
        sa, sb = self.deriv(a.id, ka), self.deriv(b.id, kb)        # each reflex from its own set
        pa, pb = ra["pred"], rb["pred"]
        both = bool(pa) and bool(pb)
        same = float(ka == kb)
        na, nb = len(self.sets[ka].meta["members"]), len(self.sets[kb].meta["members"])
        overlap = 0.0 if ka == kb else float(len(self.langs_of[ka] & self.langs_of[kb]))
        ens = [r["scores"][0] / max(1, len(r["pred"])) if r["scores"] and r["pred"] else -5.0 for r in (ra, rb)]
        lex = [r["lex"][0] if r["lex"] else 0.0 for r in (ra, rb)]
        return [p4, known, same, min(ca, cb), max(ca, cb), min(ca / max(1, len(a.tokens)), cb / max(1, len(b.tokens))),
                min(sa, sb), max(sa, sb),
                ned(pa, pb) if both else 1.0, float(both and pa == pb),
                float(both and pa in rb["cands"][:3] and pb in ra["cands"][:3]),
                float(min(na, nb)), float(max(na, nb)), overlap, min(ens), min(lex),
                float(self.pair_id.get((a.lang, b.lang), -1))] + self.nb_features(ka, kb) + [ned(a.tokens, b.tokens)]


def words_of(sets) -> tuple[list[Word], dict[str, int]]:
    """The words of an assembly as detector records (set_id = the gold etymon group, for B-cubed); the
    tokens are the form of the id, so that a second word of a language in a set keeps its own form."""
    words = []
    for s in sets:
        for w in s.meta["members"]:
            g, l, f = wid_parts(w)
            words.append(Word(w, g, l, list(f), []))
    words.sort(key=lambda w: w.id)
    return words, {w.id: i for i, w in enumerate(words)}


def linked_sets(view: SetView, agree: float = 0.2, nbest: int = 1) -> set[tuple[int, int]]:
    """Pairs of sets whose reconstructions agree: first candidates within a normalised edit distance
    (blocked on the first token; round 6) and, with nbest > 1, sets that share a candidate among their top
    n, or a top-n candidate of one of which is within the distance of the first candidate of the other."""
    recs = view.recons
    by_first = defaultdict(list)
    for k, r in enumerate(recs):
        if r["pred"]:
            by_first[r["pred"][0]].append(k)
    linked = set()
    for ks in by_first.values():
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                if ned(recs[ks[x]]["pred"], recs[ks[y]]["pred"]) <= agree:
                    linked.add((ks[x], ks[y]))
    if nbest > 1:
        by_cand = defaultdict(list)
        for k, r in enumerate(recs):
            for c in r["cands"][:nbest]:
                if c:
                    by_cand[tuple(c)].append(k)
        for ks in by_cand.values():
            for x in range(len(ks)):
                for y in range(x + 1, len(ks)):
                    linked.add((ks[x], ks[y]))
        for k, r in enumerate(recs):
            for c in r["cands"][1:nbest]:
                for k2 in (by_first.get(c[0], ()) if c else ()):
                    key = (min(k, k2), max(k, k2))
                    if k != k2 and key not in linked and ned(c, recs[k2]["pred"]) <= agree:
                        linked.add(key)
    return linked


def same_language_pairs(words, max_ned: float = 0.6) -> set[tuple[int, int]]:
    """Doublet candidates from the surface: same-language pairs within a normalised edit distance
    (computed once; they do not depend on the assembly)."""
    by_lang = defaultdict(list)
    for i, w in enumerate(words):
        by_lang[w.lang].append(i)
    out = set()
    for ids in by_lang.values():
        for x in range(len(ids)):
            tx = words[ids[x]].tokens
            for y in range(x + 1, len(ids)):
                ty = words[ids[y]].tokens
                if abs(len(tx) - len(ty)) <= max_ned * max(len(tx), len(ty)) and ned(tx, ty) <= max_ned:
                    out.add((ids[x], ids[y]))
    return out


def candidate_pairs(words, idx, pairs4: dict, view: SetView, agree: float = 0.2, nbest: int = 1,
                    doublets: bool = False, surface: set | None = None) -> dict[tuple[int, int], tuple[float, float]]:
    """(i, j) -> (round-4 probability, 1 if the pair was a round-4 candidate else 0): the round-4 candidates,
    every cross-language pair inside a current set, and every cross-language pair between two linked sets
    (reconstructions that agree; with nbest > 1 also through the n-best lists, see linked_sets).  With
    doublets, the same-language pairs of those sets too, and the surface-similar same-language pairs."""
    cands = {}
    for key, p in pairs4.items():
        a, b = key.split("|")
        if a in idx and b in idx:
            i, j = idx[a], idx[b]
            cands[(min(i, j), max(i, j))] = (float(p), 1.0)

    def add(i, j):
        if doublets or words[i].lang != words[j].lang:
            cands.setdefault((min(i, j), max(i, j)), (0.0, 0.0))
    for s in view.sets:
        ids = [idx[w] for w in s.meta["members"]]
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                add(ids[x], ids[y])
    for x, y in linked_sets(view, agree, nbest):
        for a in view.sets[x].meta["members"]:
            for b in view.sets[y].meta["members"]:
                add(idx[a], idx[b])
    if doublets and surface:
        for i, j in surface:
            cands.setdefault((i, j), (0.0, 0.0))
    return cands


def candidate_recall(words, cands) -> dict:
    """How many gold pairs the candidate set contains, for the cross-language and the same-language
    (doublet) pairs separately."""
    gold = defaultdict(list)
    for i, w in enumerate(words):
        gold[w.set_id].append(i)
    n = {"cross": 0, "same": 0}
    hit = {"cross": 0, "same": 0}
    for ids in gold.values():
        for p in range(len(ids)):
            for q in range(p + 1, len(ids)):
                kind = "same" if words[ids[p]].lang == words[ids[q]].lang else "cross"
                n[kind] += 1
                hit[kind] += (min(ids[p], ids[q]), max(ids[p], ids[q])) in cands
    return {"n_candidates": len(cands), "n_same_language": sum(1 for i, j in cands if words[i].lang == words[j].lang),
            "gold_cross": n["cross"], "gold_same": n["same"],
            "recall_cross": 100 * hit["cross"] / max(1, n["cross"]), "recall_same": 100 * hit["same"] / max(1, n["same"]),
            "recall_all": 100 * (hit["cross"] + hit["same"]) / max(1, n["cross"] + n["same"])}


def featurise(words, cands, view):
    keys = list(cands)
    X = np.array([view.features(words[i], words[j], *cands[(i, j)]) for i, j in keys], dtype=float)
    y = np.array([words[i].set_id == words[j].set_id for i, j in keys], dtype=int)
    return keys, X, y


def fit(X, y, cols=None, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cols = list(range(len(FEATS))) if cols is None else cols
    cat = [cols.index(FEATS.index("pair"))] if FEATS.index("pair") in cols else None
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed, categorical_features=cat)
    return clf.fit(X[:, cols], y), cols


def predict(model, X):
    clf, cols = model
    return clf.predict_proba(X[:, cols])[:, 1]


def fold_of(group: str) -> int:
    return int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 2


def out_of_fold(words, keys, X, y, cols=None, seed=0):
    """Probabilities of every pair from the model trained on the other fold (folds by etymon group)."""
    folds = np.array([fold_of(words[i].set_id) for i, j in keys])
    oof = np.zeros(len(keys))
    for k in (0, 1):
        m = fit(X[folds != k], y[folds != k], cols, seed)
        oof[folds == k] = predict(m, X[folds == k])
    return oof


def best_threshold(det, words, keys, probs, grid=GRID, dgrid=None) -> tuple[float, float | None, dict]:
    """The clustering threshold (and, with a doublet grid, the doublet threshold) with the best B-cubed F."""
    pdict = {k: float(p) for k, p in zip(keys, probs)}
    best = None
    for d in (dgrid or [None]):
        for t in grid:
            b = bcubed(words, det.cluster(words, pdict, t, 2 if d is not None else 1, d))
            if best is None or b["f"] > best[2]["f"]:
                best = (t, d, b)
    return best


def best_pair_threshold(words, pdict, grid=GRID) -> tuple[float, dict]:
    """The pair threshold with the best pairwise F1 (as round 4 chose its own on dev)."""
    best = None
    for t in grid:
        pw = pairwise_eval(words, pdict, t)
        if best is None or pw["f1"] > best[1]["f1"]:
            best = (t, pw)
    return best


def partition_delta(old_sets, new_sets) -> int:
    old = {frozenset(s.meta["members"]) for s in old_sets}
    return sum(frozenset(s.meta["members"]) not in old for s in new_sets)


def fmt6(h):
    bk = h["by_kind"]
    pw = h["pairwise"]
    d = f", doublets at {h['doublet_threshold']}" if h.get("doublet_threshold") is not None else ""
    return (f"{h['n_sets']} sets ({h['changed_sets']} new), pairs {h['n_pairs']} (cand. recall {pw['candidate_recall']:.1f}; "
            f"P {pw['precision']:.1f} R {pw['recall']:.1f} F1 {pw['f1']:.1f} at {h['threshold_pairwise']}; clustering at {h['threshold']}{d}), "
            f"B3F {h['bcubed_f']:.1f} (P {h['bcubed_p']:.1f} R {h['bcubed_r']:.1f}), "
            f"exact {h['exact_sets']:.1f}%, mixed {h['mixed_sets_pct']:.1f}%, set acc {h['set_acc']:.1f}, word acc {h['word_acc']:.2f} "
            f"(mixed {bk.get('mixed', {}).get('acc', 0):.1f}, partial {bk.get('partial', {}).get('acc', 0):.1f}, "
            f"complete {bk.get('complete', {}).get('acc', 0):.1f})")


def parse_sweep(spec: str) -> list[tuple[int, bool]]:
    """"1,3,5,10,1d,5d" -> [(1, False), (3, False), ..., (1, True), (5, True)]."""
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok:
            out.append((int(tok.rstrip("d")), tok.endswith("d")))
    return out


# ----------------------------------------------------------------------------- the re-assembly
def reassemble(sp: str, a, models: list | None = None):
    """Dev (models None): train one second-stage model per iteration and tune its threshold, out-of-fold.
    Test: apply the dev models and thresholds in order."""
    gold, sets, tokens_of, targets, pairs4 = ic.load_split(a, sp)
    dec, crf = ic.make_decoder(a, sets, sp)
    cfg5 = json.loads((ITER / "iterate_dev.json").read_text(encoding="utf-8"))["config"]
    if a.start == "round5":
        if sp == "dev" or a.limit:
            _, sets, _ = run_loop(sets, dec, crf, gold, cfg5, pairs4, tokens_of, targets, max_iter=3, verbose=False)
        else:
            sets = read_sets(ITER / "sets_test_final.jsonl")
    recons = dec.decode(sets)
    words, idx = words_of(sets)
    tokens_of = {w.id: w.tokens for w in words}
    langs = DATASETS[a.dataset]["langs"]
    det = CognateDetector(langs)
    deriv_cache = {}
    surface = same_language_pairs(words, a.surface) if a.doublets or a.sweep else None
    p4 = {}
    for key, p in pairs4.items():
        x, y = key.split("|")
        if x in idx and y in idx:
            p4[(idx[x], idx[y])] = float(p)
    c4 = ic.RES / "protorom" / "cognates.json"
    t0_pair = json.loads(c4.read_text(encoding="utf-8"))["detectors"]["all"].get("threshold_pairwise", 0.5) if c4.exists() else 0.5
    hist = [dict(iteration=0, threshold=a.threshold, doublet_threshold=None, threshold_pairwise=t0_pair, n_pairs=len(p4), changed_sets=0,
                 pairwise=pairwise_eval(words, p4, t0_pair), **gold.evaluate(sets, recons))]
    print(f"== {sp}, start {a.start}, nbest {a.nbest}, doublets {a.doublets}: it 0: {fmt6(hist[-1])}", flush=True)
    trained, ablation, sweep = [], None, None
    sets_at = {0: (sets, recons)}
    n_iter = a.max_iter if models is None else min(a.max_iter, len(models))
    if models is None and a.sweep:          # round 7: which candidate set (dev, iteration 1, set level, out of fold)
        sweep = {}
        for nb, dbl in parse_sweep(a.sweep):
            t1 = time.time()
            v = SetView(crf, sets, recons, langs, deriv_cache, nb, tokens_of)
            c = candidate_pairs(words, idx, pairs4, v, a.agree, nb, dbl, surface)
            k, X, y = featurise(words, c, v)
            oof = out_of_fold(words, k, X, y, None, a.seed)
            t, d, b = best_threshold(det, words, k, oof, dgrid=DGRID if dbl else None)
            tp, pw = best_pair_threshold(words, {kk: float(p) for kk, p in zip(k, oof)})
            name = f"nbest {nb}" + (", doublets" if dbl else "")
            sweep[name] = {"nbest": nb, "doublets": dbl, "threshold": t, "doublet_threshold": d, "threshold_pairwise": tp,
                           "candidates": candidate_recall(words, c), **b, "pairwise": pw, "seconds": time.time() - t1}
            cr = sweep[name]["candidates"]
            print(f"    sweep [{name}]: {cr['n_candidates']} candidates ({cr['n_same_language']} same-language), recall cross {cr['recall_cross']:.1f} "
                  f"same {cr['recall_same']:.1f} all {cr['recall_all']:.1f}; thr {t}{'' if d is None else f' / {d}'}, pairwise F1 {pw['f1']:.1f} "
                  f"(P {pw['precision']:.1f} R {pw['recall']:.1f} at {tp}), B3F {b['f']:.1f} (P {b['p']:.1f} R {b['r']:.1f}), "
                  f"exact {b['exact_sets']:.1f}%  [{time.time() - t1:.0f}s]", flush=True)
    for it in range(1, n_iter + 1):
        t0 = time.time()
        view = SetView(crf, sets, recons, langs, deriv_cache, a.nbest, tokens_of)
        cands = candidate_pairs(words, idx, pairs4, view, a.agree, a.nbest, a.doublets, surface)
        keys, X, y = featurise(words, cands, view)
        cr = candidate_recall(words, cands)
        print(f"  it {it}: {len(keys)} candidate pairs ({int(y.sum())} positive; {cr['n_same_language']} same-language; recall cross "
              f"{cr['recall_cross']:.1f} same {cr['recall_same']:.1f}), features in {time.time() - t0:.0f}s", flush=True)
        dgrid = DGRID if a.doublets else None
        if models is None:
            if it == 1 and a.ablation:
                ablation = {}
                for name, feats in SUBSETS.items():
                    cols = [FEATS.index(f) for f in feats]
                    oof = out_of_fold(words, keys, X, y, cols, a.seed)
                    t, d, b = best_threshold(det, words, keys, oof, dgrid=dgrid)
                    tp, pw = best_pair_threshold(words, {k: float(p) for k, p in zip(keys, oof)})
                    ablation[name] = {"threshold": t, "doublet_threshold": d, "threshold_pairwise": tp, **b, "pairwise": pw}
                    print(f"    ablation [{name}]: thr {t}{'' if d is None else f' / {d}'}, pairwise F1 {pw['f1']:.1f} (P {pw['precision']:.1f} "
                          f"R {pw['recall']:.1f} at {tp}), B3F {b['f']:.1f} (P {b['p']:.1f} R {b['r']:.1f}), exact {b['exact_sets']:.1f}%", flush=True)
            oof = out_of_fold(words, keys, X, y, None, a.seed)
            thr, dthr, _ = best_threshold(det, words, keys, oof, dgrid=dgrid)
            t_pair, _ = best_pair_threshold(words, {k: float(p) for k, p in zip(keys, oof)})
            trained.append({"model": fit(X, y, None, a.seed), "threshold": thr, "doublet_threshold": dthr, "threshold_pairwise": t_pair})
            probs = oof
        else:
            thr, dthr, t_pair = models[it - 1]["threshold"], models[it - 1].get("doublet_threshold"), models[it - 1]["threshold_pairwise"]
            probs = predict(models[it - 1]["model"], X)
        pdict = {k: float(p) for k, p in zip(keys, probs)}
        if not a.limit:
            (ITER / f"reassemble_pairs_{sp}{a.tag}_it{it}.json").write_text(
                json.dumps({f"{words[i].id}|{words[j].id}": round(p, 4) for (i, j), p in pdict.items()}), encoding="utf-8")
        clusters = det.cluster(words, pdict, thr, 2 if dthr is not None else 1, dthr)
        new_sets = [make_set(f"r{it}_{k}", [words[i].id for i in c], tokens_of, targets) for k, c in enumerate(clusters)]
        changed = partition_delta(sets, new_sets)
        recons = dec.decode(new_sets)
        hist.append(dict(iteration=it, threshold=thr, doublet_threshold=dthr, threshold_pairwise=t_pair, n_pairs=len(keys), changed_sets=changed,
                         candidates=cr, n_doublet_sets=sum(bool(s.meta["extra_same_language"]) for s in new_sets),
                         pairwise=pairwise_eval(words, pdict, t_pair), **gold.evaluate(new_sets, recons)))
        print(f"  it {it}: {fmt6(hist[-1])}; {hist[-1]['n_doublet_sets']} sets with a doublet  [{time.time() - t0:.0f}s]", flush=True)
        sets = new_sets
        sets_at[it] = (sets, recons)
        if changed == 0:
            break
    best_iter = len(hist) - 1
    if models is None:          # the number of iterations is chosen on dev by word accuracy (earliest best)
        best_iter = max(range(len(hist)), key=lambda k: (round(hist[k]["word_acc"], 6), -k))
        print(f"  best iteration on dev: {best_iter} (word acc {hist[best_iter]['word_acc']:.2f})", flush=True)
        if best_iter < len(hist) - 1:
            sets, recons = sets_at[best_iter]
    loop_hist, loop_sets = None, None
    if a.then_loop:
        print(f"== {sp}: the round-5 loop on the re-assembled sets ({cfg5})", flush=True)
        loop_hist, loop_sets, loop_recons = run_loop(sets, dec, crf, gold, cfg5, pairs4, tokens_of, targets, max_iter=3)
        loop_sets = (loop_sets, loop_recons)
    out = {"start": a.start, "agree": a.agree, "nbest": a.nbest, "doublets": a.doublets, "surface": a.surface, "iterations": hist,
           "best_iter": best_iter, "loop": loop_hist, "ablation": ablation, "sweep": sweep, "config5": cfg5, "decoded_sets": dec.decoded,
           "thresholds": [m["threshold"] for m in (models or trained)],
           "doublet_thresholds": [m.get("doublet_threshold") for m in (models or trained)]}
    return out, (sets, recons), loop_sets, trained[:best_iter]


def write_sets(path: Path, sets, recons):
    with open(path, "w", encoding="utf-8") as f:
        for s, r in zip(sets, recons):
            s.meta["pred"] = r["pred"]
            s.meta["cands"] = r["cands"][:5]
            f.write(s.to_json() + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--iter", default="protorom_iter")
    ap.add_argument("--pairs", default="", help="suffix of the first-stage pair files in results/protorom_iter (round 12: _sca)")
    ap.add_argument("--crf", default="results/protorom_raw/classic/crf.pkl")
    ap.add_argument("--lexicon", default="data/latin_lexicon.json")
    ap.add_argument("--threshold", type=float, default=0.7, help="the round-4 clustering threshold (iteration 0)")
    ap.add_argument("--start", default="round4", choices=["round4", "round5"], help="assembly the re-assembly starts from")
    ap.add_argument("--agree", type=float, default=0.2, help="NED between set reconstructions that makes their words candidates")
    ap.add_argument("--nbest", type=int, default=1, help="round 7: link sets through their top-N reconstructions (1 = round 6)")
    ap.add_argument("--doublets", action="store_true", help="round 7: score same-language pairs and admit doublets")
    ap.add_argument("--surface", type=float, default=0.6, help="NED between two forms of one language that makes them doublet candidates")
    ap.add_argument("--sweep", default="", help="dev, iteration 1: candidate configurations to compare, e.g. 1,3,5,10,1d,5d")
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablation", action="store_true", help="feature subsets at iteration 1 on dev (B-cubed only)")
    ap.add_argument("--then_loop", action="store_true", help="run the round-5 loop on the re-assembled sets")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of the split")
    ap.add_argument("--tag", default=None, help="suffix of the result files (default: from --start / --nbest / --doublets / --limit)")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.tag is None:
        a.tag = (("_" + a.start if a.start != "round4" else "") + (f"_nb{a.nbest}" if a.nbest > 1 else "")
                 + ("_dbl" if a.doublets else "") + ("_limit" if a.limit else ""))
    tag = a.tag
    if a.dev:
        out, (sets, recons), loop, trained = reassemble("dev", a)
        (ITER / f"reassemble_dev{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        with open(ITER / f"reassemble_models{tag}.pkl", "wb") as f:
            pickle.dump(trained, f)
        if not a.limit:
            write_sets(ITER / f"sets_dev_reassembled{tag}.jsonl", sets, recons)
        print(f"dev done: {out['decoded_sets']} sets decoded beyond the cache; thresholds {out['thresholds']} "
              f"(doublets {out['doublet_thresholds']}), {len(trained)} model(s) kept for the test", flush=True)
    if a.test:
        with open(ITER / f"reassemble_models{tag}.pkl", "rb") as f:
            models = pickle.load(f)
        out, (sets, recons), loop, _ = reassemble("test", a, models)
        (ITER / f"reassemble_test{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        write_sets(ITER / f"sets_test_reassembled{tag}.jsonl", sets, recons)
        if loop:
            write_sets(ITER / f"sets_test_reassembled{tag}_loop.jsonl", *loop)
        print(f"test done: {out['decoded_sets']} sets decoded beyond the cache", flush=True)


if __name__ == "__main__":
    main()
