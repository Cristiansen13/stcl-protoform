"""Sound-correspondence rule books mined from alignments.

A rule book is a model-free, fully interpretable summary of what a language did to the proto-forms:
for every proto token y it records, in every context (left / right proto neighbour, or their
vowel / consonant / tone class), what the daughter language has in its place (a token, a sequence of
tokens, or nothing).  It is used

* to print the "sound laws" of a language with their reliability (how often the context predicts
  the outcome) and the exceptions,
* to score how regular a reflex is with respect to a candidate proto-form (every correspondence gets
  the probability of its outcome under the most specific context with enough support), which the web
  demo shows next to the reconstruction and which links reconstruction errors to irregular reflexes.

Alignments are the same Needleman-Wunsch alignments as everywhere else in the project.
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from .align import GAP, nw_align

VOWELS = set("aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýāăēĕīĭōŏūŭąęįųỹɑɐɒɛɜɞəɘɤɨɪɯɵœɶɔøʉʊʌʏ")
TONE_CHARS = set("˥˦˧˨˩⁰¹²³⁴⁵⁶⁷⁸⁹")
BOUNDARY = "#"
NONE = "∅"
# context levels from the most to the least specific; the first with enough support decides
LEVELS = ("lr", "l", "r", "LR", "L", "R", "")


def tclass(tok: str) -> str:
    """Coarse class of a token: boundary, tone, vowel or consonant."""
    if tok == BOUNDARY:
        return BOUNDARY
    if tok and all(c in TONE_CHARS for c in tok):
        return "T"
    base = unicodedata.normalize("NFD", tok)[:1].lower()
    return "V" if base in VOWELS else "C"


def correspondences(daughter: Sequence[str], proto: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    """Align a reflex with a proto-form and return one (proto token, daughter outcome) per proto token;
    daughter tokens with no proto counterpart are attached to the previous proto token's outcome."""
    da, pa, _ = nw_align(list(daughter), list(proto))
    units: list[list] = []
    lead: list[str] = []
    for x, y in zip(da, pa):
        if y == GAP:
            if units:
                units[-1][1].append(x)
            else:
                lead.append(x)
        else:
            units.append([y, [] if x == GAP else [x]])
    if not units:
        return []
    units[0][1] = lead + units[0][1]
    return [(y, tuple(xs)) for y, xs in units]


def contexts(proto: Sequence[str], i: int) -> dict[str, str]:
    left = proto[i - 1] if i > 0 else BOUNDARY
    right = proto[i + 1] if i + 1 < len(proto) else BOUNDARY
    return {"lr": f"{left}|{right}", "l": left, "r": right, "LR": f"{tclass(left)}|{tclass(right)}",
            "L": tclass(left), "R": tclass(right), "": ""}


class RuleBook:
    def __init__(self, langs: list[str], min_count: int = 5):
        self.langs = list(langs)
        self.min_count = min_count
        # counts[lang][proto token][level][context][outcome] = n
        self.counts: dict = {l: defaultdict(lambda: {lv: defaultdict(Counter) for lv in LEVELS}) for l in langs}
        self.n_units: Counter = Counter()

    # ----------------------------------------------------------------- fit
    def add(self, lang: str, daughter: Sequence[str], proto: Sequence[str]):
        units = correspondences(daughter, proto)
        for i, (y, out) in enumerate(units):
            o = " ".join(out) if out else NONE
            ctx = contexts(proto, i)
            for lv in LEVELS:
                self.counts[lang][y][lv][ctx[lv]][o] += 1
            self.n_units[lang] += 1

    def fit(self, sets, verbose: bool = False) -> "RuleBook":
        for s in sets:
            for l, d in s.daughters.items():
                if l in self.counts and d and s.target:
                    self.add(l, d, s.target)
        if verbose:
            print({l: self.n_units[l] for l in self.langs})
        return self

    # --------------------------------------------------------------- query
    def outcome(self, lang: str, y: str, ctx: dict[str, str]) -> tuple[Counter, str, int]:
        """Outcome distribution of proto token y under the most specific context with enough support."""
        table = self.counts[lang].get(y)
        if not table:
            return Counter(), "unseen", 0
        for lv in LEVELS:
            c = table[lv].get(ctx[lv])
            if c and sum(c.values()) >= self.min_count:
                return c, lv, sum(c.values())
        c = table[""].get("", Counter())
        return c, "", sum(c.values())

    def explain(self, lang: str, daughter: Sequence[str], proto: Sequence[str]) -> list[dict]:
        """Per proto token: the outcome in this reflex, its probability under the rule book, the context
        level that decided it and the expected outcome.  p < 0.1 (or unseen) marks an irregular
        correspondence."""
        units = correspondences(daughter, proto)
        rows = []
        for i, (y, out) in enumerate(units):
            o = " ".join(out) if out else NONE
            ctx = contexts(proto, i)
            dist, lv, n = self.outcome(lang, y, ctx)
            p = dist[o] / n if n else 0.0
            expected = dist.most_common(1)[0][0] if dist else "?"
            rows.append({"proto": y, "outcome": o, "left": ctx["l"], "right": ctx["r"], "p": round(p, 3),
                         "level": lv, "n": n, "expected": expected, "regular": p >= 0.1})
        return rows

    def regularity(self, lang: str, daughter: Sequence[str], proto: Sequence[str]) -> float:
        """Mean log-probability per correspondence (floored at 1e-3): a reflex-level regularity score."""
        import math
        rows = self.explain(lang, daughter, proto)
        if not rows:
            return 0.0
        return sum(math.log(max(r["p"], 1e-3)) for r in rows) / len(rows)

    # ---------------------------------------------------------------- rules
    def rules(self, lang: str, min_count: int | None = None, min_p: float = 0.6, top: int = 12) -> list[dict]:
        """Readable rules of a language: for every proto token the default outcome, and the conditioned
        outcomes (contexts whose majority outcome differs from the default) with their reliability."""
        mc = min_count or self.min_count
        out = []
        for y, table in self.counts[lang].items():
            base = table[""].get("", Counter())
            n = sum(base.values())
            if n < mc:
                continue
            default, nd = base.most_common(1)[0]
            rule = {"proto": y, "n": n, "default": default, "p_default": round(nd / n, 3), "conditioned": []}
            seen: set = set()
            for lv in ("L", "R", "LR", "l", "r", "lr"):  # general classes first, so specific rules add detail
                for ctx, c in table[lv].items():
                    tot = sum(c.values())
                    o, no = c.most_common(1)[0]
                    if tot < mc or o == default or no / tot < min_p:
                        continue
                    # a context already explained by a more general accepted rule with the same outcome adds nothing
                    parts = ctx.split("|")
                    if lv == "LR":
                        covered = [("L", parts[0]), ("R", parts[1])]
                    elif lv == "l":
                        covered = [("L", tclass(ctx))]
                    elif lv == "r":
                        covered = [("R", tclass(ctx))]
                    elif lv == "lr":
                        covered = [("l", parts[0]), ("r", parts[1]), ("L", tclass(parts[0])), ("R", tclass(parts[1])),
                                   ("LR", f"{tclass(parts[0])}|{tclass(parts[1])}")]
                    else:
                        covered = []
                    if any((cl, cc, o) in seen for cl, cc in covered):
                        continue
                    seen.add((lv, ctx, o))
                    rule["conditioned"].append({"level": lv, "context": ctx, "outcome": o, "p": round(no / tot, 3), "n": tot})
            rule["conditioned"].sort(key=lambda r: -r["n"])
            rule["conditioned"] = rule["conditioned"][:top]
            out.append(rule)
        out.sort(key=lambda r: -r["n"])
        return out

    # --------------------------------------------------------------- save
    def to_json(self) -> dict:
        return {"langs": self.langs, "min_count": self.min_count, "n_units": dict(self.n_units),
                "counts": {l: {y: {lv: {ctx: dict(c) for ctx, c in d.items()} for lv, d in t.items()}
                               for y, t in tab.items()} for l, tab in self.counts.items()}}

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.to_json(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RuleBook":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        rb = cls(d["langs"], d["min_count"])
        rb.n_units = Counter(d["n_units"])
        for l, tab in d["counts"].items():
            for y, t in tab.items():
                for lv, dd in t.items():
                    for ctx, c in dd.items():
                        rb.counts[l][y][lv][ctx] = Counter(c)
        return rb


def format_ctx(level: str, ctx: str) -> str:
    """'a|#' at level lr -> 'a _ #'; 'V' at level L -> 'V _'."""
    if level in ("l", "L"):
        return f"{ctx} _"
    if level in ("r", "R"):
        return f"_ {ctx}"
    if level in ("lr", "LR"):
        a, b = ctx.split("|")
        return f"{a} _ {b}"
    return "elsewhere"
