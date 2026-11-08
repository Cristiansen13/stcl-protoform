"""Build a Latin word-form lexicon from Whitaker's Words (DICTLINE.GEN) for lexicon-aware re-ranking.

ProtoRom etymons are cited in several conventions: classical nominatives (cirrus, augurium), infinitives
(constituere) and Proto-Romance oblique forms without the final consonant (oculu, flore, vicinitate).
For every dictionary entry we therefore generate the citation forms that the database may use:

  nouns       nominative, accusative and the accusative without -m (decl. 1-5)
  adjectives  the same for the masculine/neuter and feminine forms
  verbs       active and passive infinitives (the latter for deponents)
  other       the entry itself (adverbs, numerals, prepositions, ...)

The lexicon is written to data/latin_lexicon.json together with coverage statistics over the ProtoRom
splits, and the script reports how many remaining errors of a run could be repaired by the lexicon.

    python scripts/latin_lexicon.py --run results/protorom_raw/gru_all_s0 --preds predictions_test_tta_rerank_crf.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.data import read_splits  # noqa: E402

DICT = ROOT / "external" / "whitakers" / "DICTLINE.GEN"
OUT = ROOT / "data" / "latin_lexicon.json"

INF_ACTIVE = {"1": "are", "2": "ere", "3": "ere", "4": "ire", "5": "esse", "6": "ire", "7": "are", "8": "are"}
INF_PASSIVE = {"1": "ari", "2": "eri", "3": "i", "4": "iri", "5": "", "6": "iri", "7": "ari", "8": "ari"}


def parse_line(line: str):
    stems = [line[i:i + 19].strip() for i in (0, 19, 38, 57)]
    rest = line[76:].split()
    if not rest:
        return None
    pos = rest[0]
    return stems, pos, rest[1:]


def noun_forms(stems, args):
    s1, s2 = stems[0], stems[1] or stems[0]
    decl = args[0] if args else "9"
    var = args[1] if len(args) > 1 else "1"
    f = set()
    if decl == "1":
        f |= {s1 + "a", s1 + "am"}
    elif decl == "2":
        if var == "2":
            f |= {s1 + "um", s1 + "u"}
        elif var == "3":                       # puer, ager: nominative = stem 1
            f |= {s1, s2 + "um", s2 + "u"}
        elif var == "4":                       # -ius / -ium
            f |= {s1 + "ius", s1 + "ium", s1 + "iu", s1 + "i"}
        else:
            f |= {s1 + "us", s1 + "um", s1 + "u", s1 + "er", s1}
    elif decl == "3":
        f |= {s1, s2 + "em", s2 + "e", s2 + "is"}
    elif decl == "4":
        f |= {s1 + "us", s1 + "um", s1 + "u"}
    elif decl == "5":
        f |= {s1 + "es", s1 + "em", s1 + "e"}
    else:
        f |= {s1}
    return f


def adj_forms(stems, args):
    s1, s2 = stems[0], stems[1] or stems[0]
    decl = args[0] if args else "9"
    var = args[1] if len(args) > 1 else "1"
    f = set()
    if decl == "1":
        if var == "2":                         # pulcher, -chra, -chrum: nominative = stem 1
            f |= {s1, s2 + "a", s2 + "um", s2 + "u"}
        else:
            f |= {s1 + "us", s1 + "a", s1 + "um", s1 + "u"}
    elif decl == "3":
        f |= {s1, s1 + "is", s1 + "e", s2 + "is", s2 + "e", s2 + "em"}
    else:
        f |= {s1}
    return f


def verb_forms(stems, args):
    s2 = stems[1] or stems[0]
    conj = args[0] if args else "1"
    var = args[1] if len(args) > 1 else "1"
    kind = args[2] if len(args) > 2 else ""
    f = set()
    act, pas = INF_ACTIVE.get(conj, "ere"), INF_PASSIVE.get(conj, "i")
    if conj == "3" and var == "4":             # capio, capere (-io verbs of the 3rd conjugation)
        act, pas = "ere", "i"
    if act:
        f.add(s2 + act)
    if pas and kind in ("DEP", "SEMIDEP"):
        f.add(s2 + pas)
    # productive derivations that the database cites as etymons: present and perfect participles,
    # -tio / -tor / -tura / -tivus nouns and adjectives on the supine stem
    pres = "ans" if conj in ("1", "7", "8") else "ens"
    f |= {s2 + pres, s2 + pres[:-1] + "te"}
    s4 = stems[3]
    if s4 and s4 != "zzz":
        f |= {s4 + e for e in ("us", "u", "um", "a", "io", "ione", "or", "ore", "ura", "ivus", "ivu")}
    return f


def build() -> dict:
    forms: set[str] = set()
    n_entries = Counter()
    with open(DICT, encoding="latin-1") as fh:
        for line in fh:
            p = parse_line(line.rstrip("\n"))
            if not p:
                continue
            stems, pos, args = p
            stems = [s for s in stems]
            if not stems[0] or stems[0] == "zzz":
                continue
            if pos == "N":
                f = noun_forms(stems, args)
            elif pos == "ADJ":
                f = adj_forms(stems, args)
            elif pos == "V":
                f = verb_forms(stems, args)
            else:
                f = {stems[0]}
            f = {x.lower() for x in f if x and "zzz" not in x and x.isalpha()}
            forms |= f
            n_entries[pos] += 1
    return {"forms": sorted(forms), "n_entries": dict(n_entries)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--run", default=None, help="run directory with a predictions file to diagnose")
    ap.add_argument("--preds", default="predictions_test.jsonl")
    a = ap.parse_args()
    lex = build()
    forms = set(lex["forms"])
    print(f"{len(forms):,} word forms from {sum(lex['n_entries'].values()):,} entries {lex['n_entries']}")
    splits = read_splits(a.dataset)
    cov = {}
    for sp, sets in splits.items():
        golds = ["".join(s.target) for s in sets]
        hit = sum(g in forms for g in golds)
        cov[sp] = {"n": len(golds), "in_lexicon": hit, "pct": round(100 * hit / len(golds), 2)}
        print(f"{sp:5s} gold etymons in lexicon: {hit}/{len(golds)} ({100 * hit / len(golds):.1f}%)")
    lex["coverage"] = cov
    OUT.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    print("written", OUT)
    if a.run:
        rows = [json.loads(l) for l in open(Path(a.run) / a.preds, encoding="utf-8")]
        err = [r for r in rows if r["pred"] != r["gold"]]
        g_in = sum("".join(r["gold"]) in forms for r in err)
        p_in = sum("".join(r["pred"]) in forms for r in err)
        fixable = sum("".join(r["gold"]) in forms and "".join(r["pred"]) not in forms
                      and any(c == r["gold"] for c in r["cands"]) for r in err)
        ok_p_in = sum("".join(r["pred"]) in forms for r in rows if r["pred"] == r["gold"])
        print(f"{a.preds}: {len(err)} errors; gold in lexicon {g_in}, prediction in lexicon {p_in}; "
              f"gold in lexicon & prediction not & gold in n-best: {fixable}; "
              f"correct predictions in lexicon: {ok_p_in}/{len(rows) - len(err)}")


if __name__ == "__main__":
    main()
