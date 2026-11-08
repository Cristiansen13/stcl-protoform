"""Round 7: what the doublets do to the words.  Compares a doublet-aware re-assembly of the test word list
(--sets) with the round-6 one (--ref) word by word: the second forms of a language in a gold group (the
words a one-word-per-language assembly can never place), the sets that hold a doublet, the admissions
that were right or wrong, and the reconstruction of a doublet set when the *other* form is fed to the
reconstructor (an oracle over the forms, and a score rule: keep the variant whose top candidate scores
best under the final re-ranker).

    python scripts/analyze_doublets.py --sets results/protorom_iter/sets_test_reassembled_nb5_dbl.jsonl \
                                       --ref results/protorom_iter/sets_test_reassembled_r6.jsonl
    -> results/protorom_iter/doublets_analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_cognates as ic  # noqa: E402
from iterate_cognates import ITER, LAM, MU, read_sets, wid_parts  # noqa: E402
from protorec.data import CognateSet  # noqa: E402


def objective(r: dict) -> float:
    """The final re-ranker's score of the chosen candidate (ensemble + lambda CRF + mu lexicon)."""
    if not r["pred"]:
        return float("-inf")
    j = r["cands"].index(r["pred"])
    return r["scores"][j] + LAM * r["crf"][j] + MU * (r["lex"][j] if r["lex"] else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--iter", default="protorom_iter")
    ap.add_argument("--crf", default="results/protorom_raw/classic/crf.pkl")
    ap.add_argument("--lexicon", default="data/latin_lexicon.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sets", default="results/protorom_iter/sets_test_reassembled_nb5_dbl.jsonl")
    ap.add_argument("--ref", default="results/protorom_iter/sets_test_reassembled_r6.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/protorom_iter/doublets_analysis.json")
    a = ap.parse_args()
    gold, sets0, tokens_of, targets, _ = ic.load_split(a, a.split)
    sets = read_sets(ROOT / a.sets)
    ref = read_sets(ROOT / a.ref) if (ROOT / a.ref).exists() else None

    def correct(ss):
        return {w: (s.meta["pred"] == gold.target[w]) for s in ss for w in s.meta["members"] if w in gold.target}
    ok7, ok6 = correct(sets), (correct(ref) if ref else {})
    # the words: first forms vs second forms of a language in a gold group
    by_gl = defaultdict(list)
    for w in sorted(ok7):
        g, l, f = wid_parts(w)
        by_gl[(g, l)].append(w)
    second = {w for ws in by_gl.values() for w in ws[1:]}
    first = set(ok7) - second
    out = {"n_words": len(ok7), "n_second_forms": len(second),
           "word_acc": {"round7": 100 * sum(ok7.values()) / len(ok7), "round6": 100 * sum(ok6.values()) / len(ok6) if ok6 else None},
           "second_forms_acc": {"round7": 100 * sum(ok7[w] for w in second) / len(second),
                                "round6": 100 * sum(ok6[w] for w in second) / len(second) if ok6 else None},
           "first_forms_acc": {"round7": 100 * sum(ok7[w] for w in first) / len(first),
                               "round6": 100 * sum(ok6[w] for w in first) / len(first) if ok6 else None}}
    # the doublet sets: admissions, their reconstruction, and the words in them
    dbl = [s for s in sets if s.meta.get("extra_same_language")]
    adm = Counter()
    words_in_dbl = []
    for s in dbl:
        fed = {wid_parts(w)[1]: w for w in s.meta["members"] if w not in s.meta["extra_same_language"]}
        for w in s.meta["extra_same_language"]:
            adm["right" if wid_parts(w)[0] == wid_parts(fed[wid_parts(w)[1]])[0] else "wrong"] += 1
        words_in_dbl += [w for w in s.meta["members"] if w in ok7]
    out["doublet_sets"] = {"n": len(dbl), "admissions_right": adm["right"], "admissions_wrong": adm["wrong"],
                           "set_acc": 100 * sum(s.meta["pred"] == s.target for s in dbl) / max(1, len(dbl)),
                           "pure": sum(s.meta["pure"] for s in dbl),
                           "words": len(words_in_dbl),
                           "word_acc": {"round7": 100 * sum(ok7[w] for w in words_in_dbl) / max(1, len(words_in_dbl)),
                                        "round6": 100 * sum(ok6[w] for w in words_in_dbl) / max(1, len(words_in_dbl)) if ok6 else None}}
    # where the second forms went: alone, in a set with the first form (right), in another set
    where = Counter()
    of = {w: s for s in sets for w in s.meta["members"]}
    for w in second:
        g, l, f = wid_parts(w)
        s = of[w]
        mates = [v for v in s.meta["members"] if v != w]
        if not mates:
            where["alone"] += 1
        elif any(wid_parts(v)[0] == g for v in mates):
            where["with its group"] += 1
        else:
            where["in a foreign set"] += 1
    out["second_forms_where"] = dict(where)
    if ref:
        where6 = Counter()
        of6 = {w: s for s in ref for w in s.meta["members"]}
        for w in second:
            g = wid_parts(w)[0]
            mates = [v for v in of6[w].meta["members"] if v != w]
            where6["alone" if not mates else ("with its group" if any(wid_parts(v)[0] == g for v in mates) else "in a foreign set")] += 1
        out["second_forms_where_round6"] = dict(where6)
    # the form fed to the reconstructor: the other form, an oracle, and the score rule
    todo = dbl[:a.limit] if a.limit else dbl
    dec, crf = ic.make_decoder(a, sets0, a.split)
    variants = []
    for s in todo:
        base = dec.decode([s])[0]
        alts = []
        for w in s.meta["extra_same_language"]:
            l = wid_parts(w)[1]
            v = CognateSet(id=s.id + "~" + w, target=s.target, daughters=dict(s.daughters),
                           meta={**s.meta, "extra_same_language": sorted(set(s.meta["extra_same_language"]) - {w}
                                                                           | {x for x in s.meta["members"] if wid_parts(x)[1] == l and x != w and x not in s.meta["extra_same_language"]})})
            v.daughters[l] = list(tokens_of[w])
            alts.append((w, v))
        t0 = time.time()
        rs = dec.decode([v for _, v in alts])
        variants.append((s, base, [(w, v, r) for (w, v), r in zip(alts, rs)]))
    n = len(variants)
    res = Counter()
    for s, base, alts in variants:
        b_ok = base["pred"] == s.target
        a_ok = [r["pred"] == s.target for _, _, r in alts]
        res["base right"] += b_ok
        res["changes the reconstruction"] += any(r["pred"] != base["pred"] for _, _, r in alts)
        res["oracle right"] += b_ok or any(a_ok)
        res["other form right, fed form wrong"] += (not b_ok) and any(a_ok)
        res["fed form right, other form wrong"] += b_ok and not all(a_ok)
        best = max([(objective(base), b_ok)] + [(objective(r), o) for (_, _, r), o in zip(alts, a_ok)], key=lambda x: x[0])
        res["score rule right"] += best[1]
    out["fed_form"] = {"n_sets": n, **{k: v for k, v in res.items()},
                       "acc": {k: 100 * res[k] / max(1, n) for k in ("base right", "oracle right", "score rule right")},
                       "decoded": dec.decoded}
    (ROOT / a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
