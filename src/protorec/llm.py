"""Large-language-model components (local models served by Ollama).

Three uses, each with a specific justification:

1. ``reconstruct``  – in-context proto-word reconstruction.  The prompt
   contains k retrieved training cognate sets (nearest neighbours by edit
   distance of the reflexes) with their gold protoforms, so the LLM acts as a
   retrieval-augmented analogical reconstructor.  Zero-shot and random-shot
   prompts are the controls that isolate the value of retrieval.
2. ``rerank``       – choose among the n-best candidates of a trained
   seq2seq model.  The LLM contributes prior knowledge of Latin / Middle
   Chinese word shapes that the small supervised model cannot have.
3. ``categorise``   – linguist-style error categorisation.  Dinu et al. (2024)
   had Romance linguists hand-label every error; we approximate that
   annotation with an LLM and validate it against a deterministic rule-based
   categoriser.

All calls go through the local HTTP API (http://localhost:11434), so the
experiments are reproducible offline with the open models listed below.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import requests

from .baselines import KNNReconstructor
from .data import CognateSet
from .metrics import ned

OLLAMA = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"

LANG_NAMES = {"IT": "Italian", "FR": "French", "RO": "Romanian", "ES": "Spanish", "PT": "Portuguese"}


def generate(prompt: str, model: str = DEFAULT_MODEL, system: str | None = None, temperature: float = 0.0,
             max_tokens: int = 48, seed: int = 0, timeout: int = 600, retries: int = 3) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False, "keep_alive": "30m",
               "options": {"temperature": temperature, "num_predict": max_tokens, "seed": seed}}
    if system:
        payload["system"] = system
    for attempt in range(retries):
        try:
            r = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()["response"]
        except Exception as e:  # pragma: no cover
            if attempt == retries - 1:
                raise
            time.sleep(5)
    return ""


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #
def fmt_set(s: CognateSet, family: str, with_target: bool) -> str:
    if family == "romance":
        parts = [f"{LANG_NAMES.get(l, l)}: {''.join(t)}" for l, t in s.daughters.items()]
    else:
        parts = [f"{l}: {''.join(t)}" for l, t in s.daughters.items()]
    line = "; ".join(parts) + " => "
    if with_target:
        line += "".join(s.target)
    return line


SYSTEM = {
    "romance": (
        "You are an expert historical linguist specialising in Romance languages and Latin etymology. "
        "Given cognate words from modern Romance languages (lemmas as found in dictionaries), reconstruct "
        "their common Latin etymon. Write the etymon in lowercase as it appears in Romance etymological "
        "dictionaries: nouns and adjectives are usually given in an accusative-based form without final -m "
        "(e.g. 'retributione', 'adamantinu', 'absentia'), verbs in the infinitive (e.g. 'abundare'). "
        "Answer with the reconstructed etymon only, no explanation."
    ),
    "sinitic": (
        "You are an expert in Chinese historical phonology. Given the modern pronunciations (IPA) of a "
        "character in several Sinitic varieties, reconstruct its Middle Chinese reading in the IPA-style "
        "notation of Baxter & Sagart (2014), ending with the tone number (¹ ping, ² shang, ³ qu, ⁴ ru). "
        "Answer with the reconstruction only, no explanation."
    ),
}


def build_prompt(s: CognateSet, examples: list[CognateSet], family: str) -> str:
    lines = []
    if examples:
        lines.append("Examples of cognate sets and their reconstructed proto-form:")
        for e in examples:
            lines.append(fmt_set(e, family, True))
        lines.append("")
    lines.append("Now reconstruct the proto-form of this cognate set. Answer with the proto-form only.")
    lines.append(fmt_set(s, family, False))
    return "\n".join(lines)


def parse_answer(text: str, family: str) -> str:
    t = text.strip().split("\n")[0]
    t = t.replace("*", "").replace("`", "").strip()
    t = re.sub(r"^(proto-form|protoform|latin|middle chinese|answer)\s*[:=]\s*", "", t, flags=re.I)
    t = t.strip(" .,;:\"'()[]")
    if family == "romance":
        t = t.lower()
        t = re.split(r"[\s/,(]", t)[0] if t else t
    else:
        t = t.split(" ")[0] if t else t
    return t


@dataclass
class LLMResult:
    id: str
    gold: str
    pred: str
    raw: str
    seconds: float
    prompt_chars: int


class LLMReconstructor:
    def __init__(self, train: list[CognateSet], family: str, model: str = DEFAULT_MODEL, k: int = 10,
                 mode: str = "retrieval", seed: int = 0):
        self.family = family
        self.model = model
        self.k = k
        self.mode = mode
        self.train = train
        self.knn = KNNReconstructor(train) if mode == "retrieval" else None
        import random
        self.rng = random.Random(seed)

    def examples_for(self, s: CognateSet) -> list[CognateSet]:
        if self.k == 0 or self.mode == "zero":
            return []
        if self.mode == "random":
            return self.rng.sample(self.train, self.k)
        # retrieval: nearest training sets by mean NED over shared languages
        cands = self.knn._candidates(s) or set(range(len(self.train)))
        scored = []
        for i in cands:
            t = self.train[i]
            shared = [l for l in s.daughters if l in t.daughters]
            if not shared:
                continue
            d = sum(ned(s.daughters[l], t.daughters[l]) for l in shared) / len(shared)
            d += 0.05 * (len(s.daughters) - len(shared))
            scored.append((d, i))
        scored.sort()
        ex = [self.train[i] for _, i in scored[: self.k]]
        return ex[::-1]  # most similar example last (closest to the query)

    def reconstruct(self, s: CognateSet) -> LLMResult:
        prompt = build_prompt(s, self.examples_for(s), self.family)
        t0 = time.time()
        raw = generate(prompt, self.model, SYSTEM[self.family])
        return LLMResult(s.id, "".join(s.target), parse_answer(raw, self.family), raw, time.time() - t0, len(prompt))


# --------------------------------------------------------------------------- #
# Re-ranking n-best candidates
# --------------------------------------------------------------------------- #
RERANK_SYSTEM = {
    "romance": "You are an expert historical linguist specialising in Latin and the Romance languages.",
    "sinitic": "You are an expert in Chinese historical phonology (Middle Chinese, Baxter & Sagart notation).",
}


def rerank(s: CognateSet, cands: list[str], family: str, model: str = DEFAULT_MODEL,
           examples: list[CognateSet] | None = None) -> tuple[str, str]:
    """Ask the LLM to pick the most plausible candidate. Returns (choice, raw)."""
    lines = []
    if examples:
        lines.append("Examples of cognate sets with their correct proto-form:")
        lines += [fmt_set(e, family, True) for e in examples]
        lines.append("")
    lines.append("Cognate set: " + fmt_set(s, family, False).rstrip(" =>"))
    lines.append("A reconstruction model proposed these candidate proto-forms (ranked by the model):")
    for i, c in enumerate(cands, 1):
        lines.append(f"{i}. {c}")
    lines.append("Which candidate is the correct proto-form? Answer with the number only.")
    raw = generate("\n".join(lines), model, RERANK_SYSTEM[family], max_tokens=8)
    m = re.search(r"\d+", raw)
    if m and 1 <= int(m.group()) <= len(cands):
        return cands[int(m.group()) - 1], raw
    return cands[0], raw


# --------------------------------------------------------------------------- #
# Error categorisation (LLM as linguist)
# --------------------------------------------------------------------------- #
ERROR_CATEGORIES = {
    "ending": "only the final inflectional ending differs (e.g. -us/-um/-u, -e/-em, -is/-e, -are/-ari, -a/-am)",
    "vowel": "one or more vowels of the stem differ (quality, length, diphthong vs monophthong, e.g. e/i, o/u, ae/e, au/o)",
    "consonant": "one or more stem consonants differ in a single feature (voicing b/p, d/t, g/c; gemination tt/t; c/k; h dropped)",
    "cluster": "a consonant cluster is simplified or added (ct/t, pt/t, ns/s, x/s, mn/n, ph/f, th/t)",
    "morphology": "the prediction is a different derivational form or prefix variant of the same root (e.g. different suffix -tione/-tor, missing or added prefix)",
    "other": "the prediction differs in several unrelated places or is a different word",
}

CATEGORISE_SYSTEM = (
    "You are a Romance historical linguist evaluating automatic Latin reconstructions. "
    "You answer strictly in JSON."
)


def describe_diff(pred: str, gold: str) -> str:
    """Deterministic description of the differences (alignment + edit operations), supplied to the
    LLM so that it only has to judge, not to compute, the differences."""
    from .align import nw_align, GAP
    pa, ga, _ = nw_align(list(pred), list(gold))
    lines = ["Alignment (prediction / gold, '-' = gap):",
             "  prediction: " + " ".join(x if x != GAP else "-" for x in pa),
             "  gold:       " + " ".join(y if y != GAP else "-" for y in ga)]
    ops = []
    for i, (x, y) in enumerate(zip(pa, ga)):
        if x == y:
            continue
        pos = "word-final" if i >= len(pa) - 2 else f"position {i + 1}"
        if x == GAP:
            ops.append(f"the prediction lacks '{y}' ({pos})")
        elif y == GAP:
            ops.append(f"the prediction has an extra '{x}' ({pos})")
        else:
            ops.append(f"'{x}' instead of '{y}' ({pos})")
    lines.append("Differences: " + ("; ".join(ops) if ops else "none"))
    return "\n".join(lines)


def categorise_prompt(s: CognateSet, pred: str, gold: str, family: str, prompt: str = "naive") -> str:
    cats = "\n".join(f"- {k}: {v}" for k, v in ERROR_CATEGORIES.items())
    head = (f"Cognate set: {fmt_set(s, family, False).rstrip(' =>')}\n"
            f"Dictionary etymon (gold): {gold}\n"
            f"Automatic reconstruction: {pred}\n")
    if prompt == "naive":
        return (
            head + "\n"
            "Classify the difference between the reconstruction and the gold etymon into exactly one category:\n"
            f"{cats}\n\n"
            "Also judge whether the reconstruction is an ACCEPTABLE variant of the etymon from the point of view "
            "of Proto-Romance / spoken Latin (for example accusative -um or -u instead of nominative -us, "
            "monophthongised au>o or ae>e, simplified geminates, dropped h), i.e. a form a historical linguist "
            "would consider equivalent or even more accurate for the Romance reflexes, versus a REAL error.\n"
            'Answer in JSON: {"category": "<one of the categories>", "acceptable": true|false, "reason": "<max 15 words>"}'
        )
    # diff-augmented prompt: the alignment is computed by the program, the LLM only judges
    return (
        head + describe_diff(pred, gold) + "\n\n"
        "Using ONLY the differences listed above, classify the error into exactly one category:\n"
        f"{cats}\n"
        "Rules: use 'ending' only when the stem is identical and only the final inflectional ending differs; "
        "use 'vowel' / 'consonant' / 'cluster' when one or two segments of the stem differ; use 'morphology' "
        "when a whole suffix or prefix differs; use 'other' when the differences are several and unrelated.\n\n"
        "Then decide acceptability. Mark acceptable=true ONLY if EVERY listed difference is one of: "
        "(a) final -m or -s dropped, or nominative -us replaced by -u/-um; (b) ae/oe written e, or au written o; "
        "(c) a double consonant simplified; (d) h dropped; (e) ph/th/ch written f/t/c, or y written i. "
        "Any other difference (a different stem vowel or consonant, a missing or extra stem segment, a different "
        "suffix, a different word) makes the reconstruction NOT acceptable (acceptable=false).\n"
        'Answer in JSON: {"category": "<one of the categories>", "acceptable": true|false, "reason": "<max 15 words>"}'
    )


def categorise(s: CognateSet, pred: str, gold: str, family: str = "romance", model: str = DEFAULT_MODEL,
               prompt: str = "naive") -> dict:
    raw = generate(categorise_prompt(s, pred, gold, family, prompt), model, CATEGORISE_SYSTEM, max_tokens=80)
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    out = {"category": "other", "acceptable": False, "reason": "", "raw": raw}
    if m:
        try:
            d = json.loads(m.group())
            cat = str(d.get("category", "other")).lower().strip()
            out["category"] = cat if cat in ERROR_CATEGORIES else "other"
            out["acceptable"] = bool(d.get("acceptable", False))
            out["reason"] = str(d.get("reason", ""))[:200]
        except Exception:
            pass
    return out


# --------------------------------------------------------------------------- #
# Deterministic rule-based categoriser (validation of the LLM annotation)
# --------------------------------------------------------------------------- #
ENDINGS = ["ione", "tione", "ator", "arius", "aria", "are", "ari", "ere", "ire", "ium", "ius", "ia", "um", "us", "u",
           "em", "is", "e", "a", "o", "i"]


def _strip_ending(w: str) -> tuple[str, str]:
    for e in sorted(ENDINGS, key=len, reverse=True):
        if w.endswith(e) and len(w) - len(e) >= 2:
            return w[: -len(e)], e
    return w, ""


def rule_category(pred: str, gold: str) -> str:
    """Deterministic error categoriser (same taxonomy as the LLM annotator)."""
    if pred == gold:
        return "correct"
    ps, pe = _strip_ending(pred)
    gs, ge = _strip_ending(gold)
    if ps == gs and pe != ge:
        return "ending"
    from .align import nw_align, GAP
    pa, ga, _ = nw_align(list(pred), list(gold))
    vowels = set("aeiouyāēīōūăĕĭŏŭ")
    ops = []  # (kind, pred_tok, gold_tok, index)
    for i, (x, y) in enumerate(zip(pa, ga)):
        if x != y:
            ops.append(("del" if x == GAP else "ins" if y == GAP else "sub", x, y, i))
    if len(ops) >= 3:
        if (pred[:3] == gold[:3]) and abs(len(pred) - len(gold)) >= 2:
            return "morphology"
        return "other"

    def is_v(t):
        return t != GAP and t in vowels

    def is_c(t):
        return t != GAP and t not in vowels

    if all((is_v(x) or x == GAP) and (is_v(y) or y == GAP) for _, x, y, _ in ops):
        return "vowel"
    if all((is_c(x) or x == GAP) and (is_c(y) or y == GAP) for _, x, y, _ in ops):
        # geminate simplification / doubling and h-dropping count as single-consonant changes
        def geminate(kind, x, y, i):
            seq = ga if kind == "del" else pa
            t = y if kind == "del" else x
            return (i > 0 and seq[i - 1] == t) or (i + 1 < len(seq) and seq[i + 1] == t)
        if all(kind == "sub" or geminate(kind, x, y, i) or (x if x != GAP else y) == "h" for kind, x, y, i in ops):
            return "consonant"
        return "cluster"
    return "other"
