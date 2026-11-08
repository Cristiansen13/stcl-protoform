"""Data loading, tokenisation and splitting for proto-word reconstruction.

Two language families are supported:
  * ProtoRom (Dinu et al., EMNLP 2024): Latin etymons from Romance reflexes
    (Italian, French, Romanian, Spanish, Portuguese), orthographic.
  * WikiHan (Chang et al., COLING 2022): Middle Chinese (Baxter & Sagart 2014)
    from eight Sinitic varieties, IPA.
"""
from __future__ import annotations

import json
import random
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "external"
DATA = ROOT / "data"

ROMANCE_LANGS = ["IT", "FR", "RO", "ES", "PT"]
WIKIHAN_LANGS = ["Cantonese", "Gan", "Hakka", "Jin", "Mandarin", "Hokkien", "Wu", "Xiang"]

MELONI_LANGS = ["Romanian", "French", "Italian", "Spanish", "Portuguese"]
HOU_LANGS: list[str] = []  # filled lazily from the pickle header (39 varieties)

DATASETS = {
    # Dinu et al. (2024) ProtoRom, orthographic, our etymon-grouped split
    "protorom": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_all5": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_raw": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_nodia": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_all5_raw": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_single": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_single_raw": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_all5_nodia": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    # test sets assembled automatically by the cognate detector (scripts/run_cognates.py), train/dev of protorom_raw
    "protorom_auto": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    "protorom_iter": dict(family="romance", langs=ROMANCE_LANGS, phonetic=False),
    # Meloni et al. (2021) public subset, splits of Kim et al. (2023)
    "romphon": dict(family="romance", langs=MELONI_LANGS, phonetic=True),
    "romorth": dict(family="romance", langs=MELONI_LANGS, phonetic=False),
    # Chang et al. (2022) WikiHan, official splits (as used by Lu et al., 2024)
    "wikihan": dict(family="sinitic", langs=WIKIHAN_LANGS, phonetic=True),
    # our own character-grouped WikiHan split from the CC0 TSV
    "wikihan_own": dict(family="sinitic", langs=WIKIHAN_LANGS, phonetic=True),
    # Hóu (2004) 39 Sinitic varieties, splits of Kim et al. (2023)
    "hou": dict(family="sinitic", langs=HOU_LANGS, phonetic=True),
}

# List, Forkel & Hill (ACL 2022) supervised-reconstruction datasets (CLDF / Lexibank, TSV conversion in
# external/listrec): five further families with a reconstructed proto-language; language lists are filled
# lazily from the data (the same mechanism as for Hóu) and the random re-splits are <name>_r<k>.
LISTREC = {
    "bai": ("wangbai", "ProtoBai"), "burmish": ("hillburmish", "ProtoBurmish"),
    "karen": ("ltkkaren", "ProtoKaren"), "lalo": ("yanglalo", "ProtoLalo"), "purus": ("carvalhopurus", "ProtoPurus"),
}
LISTREC_LANGS: dict[str, list[str]] = {k: [] for k in LISTREC}
for _k in LISTREC:
    DATASETS[_k] = dict(family=f"listrec_{_k}", langs=LISTREC_LANGS[_k], phonetic=True)
    for _r in range(10):
        DATASETS[f"{_k}_r{_r}"] = dict(family=f"listrec_{_k}", langs=LISTREC_LANGS[_k], phonetic=True)

CMU_PICKLES = {
    "romphon": EXTERNAL / "acl-2023" / "data" / "romance_ipa_meloni",
    "romorth": EXTERNAL / "acl-2023" / "data" / "romance_orto_meloni",
    "wikihan": EXTERNAL / "dpd" / "data" / "chinese_wikihan2022",
    "hou": EXTERNAL / "acl-2023" / "data" / "chinese_baxter",
}


@dataclass
class CognateSet:
    id: str
    target: list[str]
    daughters: dict[str, list[str]]
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "CognateSet":
        return cls(**json.loads(s))

    @property
    def langs(self) -> list[str]:
        return list(self.daughters)


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def strip_diacritics(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s)


def tokenize_orth(word: str, strip: bool = False, lower: bool = True) -> list[str]:
    """Character tokens for orthographic data (one token per NFC character)."""
    w = nfc(word.strip())
    if lower:
        w = w.lower()
    if strip:
        w = strip_diacritics(w)
    return [c for c in w if not c.isspace()]


TONE_LETTERS = set("˥˦˧˨˩")  # Chao tone letters
SUP_DIGITS = set("¹²³⁴⁵⁶⁷⁸⁹⁰")
TIE_BARS = {"͡", "͜"}
LENGTH_MARKS = {"ː", "ˑ"}


def tokenize_ipa(form: str) -> list[str]:
    """Segment an IPA string into phone tokens.

    A token is a base character plus all following combining marks (Mn) and
    modifier letters (Lm, e.g. aspiration, labialisation, length).  A tie bar
    glues the next base character to the current token (affricates such as
    t͡ɕʰ become one token).  A run of Chao tone letters (or superscript tone
    digits used for Middle Chinese) becomes a single tone token.  If several
    pronunciation variants are given separated by '/', the first is used
    (following Kim et al., 2023).
    """
    form = nfc(form.strip())
    if "/" in form:
        form = form.split("/")[0]
    toks: list[str] = []
    i, n = 0, len(form)
    while i < n:
        c = form[i]
        if c in TONE_LETTERS or c in SUP_DIGITS:
            j = i
            while j < n and (form[j] in TONE_LETTERS or form[j] in SUP_DIGITS):
                j += 1
            toks.append(form[i:j])
            i = j
            continue
        if c.isspace():
            i += 1
            continue
        seg = c
        i += 1
        while i < n:
            d = form[i]
            cat = unicodedata.category(d)
            if cat in ("Mn", "Lm") or d in LENGTH_MARKS:
                seg += d
                i += 1
                if d in TIE_BARS and i < n:
                    seg += form[i]
                    i += 1
            else:
                break
        toks.append(seg)
    return toks


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_protorom(which: str = "protorom2", use_lemma: bool = True, strip: bool = False,
                  min_daughters: int = 1) -> list[CognateSet]:
    """Load the ProtoRom database (Dinu et al., 2024).

    which: 'protorom' (all 39,973 rows), 'protorom2' (>=2 cognates, 19,222 rows)
           or 'protorom_all5' (full 5-tuples, 1,244 rows).
    use_lemma: use the lemmatised reflexes (as in the original paper) instead of
           the dictionary word forms.
    """
    path = EXTERNAL / "dinu-emnlp2024" / "data" / "protorom_database" / f"{which}.csv"
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8")
    sets: list[CognateSet] = []
    for i, row in df.iterrows():
        ety = row["etymon"].strip().lower()
        daughters: dict[str, list[str]] = {}
        for lang in ROMANCE_LANGS:
            col = f"word{lang}_lemma" if use_lemma else f"word{lang}"
            w = str(row[col]).strip()
            if w:
                daughters[lang] = tokenize_orth(w, strip=strip)
        if len(daughters) < min_daughters:
            continue
        sets.append(CognateSet(id=f"pr{i}", target=tokenize_orth(ety, strip=strip),
                               daughters=daughters,
                               meta={"etymon": ety, "n": len(daughters), "character": None}))
    return sets


def load_wikihan() -> list[CognateSet]:
    """Load WikiHan reconstruction subset (>=3 daughters) from the CC0 TSV."""
    path = EXTERNAL / "wikihan" / "wikihan-ipa-reconstruction.tsv"
    df = pd.read_csv(path, sep="\t", keep_default_na=False, encoding="utf-8")
    tgt_col = df.columns[1]
    sets: list[CognateSet] = []
    for i, row in df.iterrows():
        daughters = {}
        for lang in WIKIHAN_LANGS:
            v = str(row[lang]).strip()
            if v and v != "-":
                daughters[lang] = tokenize_ipa(v)
        tgt = str(row[tgt_col]).strip()
        if not tgt or tgt == "-" or not daughters:
            continue
        sets.append(CognateSet(id=f"wh{i}", target=tokenize_ipa(tgt), daughters=daughters,
                               meta={"character": row["Character"], "n": len(daughters),
                                     "etymon": tgt.split("/")[0]}))
    return sets


def load_listrec(name: str) -> list[CognateSet]:
    """One of the List, Forkel & Hill (2022) datasets: one cognate set per cognate id (morpheme level
    where the source codes partial cognacy, morphemes separated by '+'), keeping the sets that have a
    proto-form and at least two daughter reflexes, exactly as their prepare.py counts them.  Tokens are
    taken as segmented in the source; a 'source/target' token keeps the normalised right-hand side."""
    file, proto = LISTREC[name]
    path = EXTERNAL / "listrec" / "supervised-reconstruction-paper" / "data" / f"{file}.tsv"
    df = pd.read_csv(path, sep="\t", keep_default_na=False, encoding="utf-8", dtype=str)
    sets: dict[str, dict[str, list[str]]] = {}
    concepts: dict[str, str] = {}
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
        for cid, m in zip(cogids, morphs):
            d = sets.setdefault(cid, {})
            if m and r["DOCULECT"] not in d:
                d[r["DOCULECT"]] = m
                concepts.setdefault(cid, str(r["CONCEPT"]))
    out: list[CognateSet] = []
    for cid, d in sets.items():
        if proto in d and len(d) > 2:
            daughters = {l: t for l, t in d.items() if l != proto}
            out.append(CognateSet(id=f"{name}{cid}", target=d[proto], daughters=daughters,
                                  meta={"etymon": " ".join(d[proto]), "n": len(daughters), "concept": concepts[cid]}))
    langs = LISTREC_LANGS[name]
    if not langs:
        langs.extend(sorted({l for s in out for l in s.daughters}))
    return out


def split_random(sets: list[CognateSet], seed: int = 0, ratios=(0.8, 0.1, 0.1)) -> dict[str, list[CognateSet]]:
    """Plain random split by cognate set (the List et al. 2022 protocol uses 90/10 without a dev set; we
    hold out a further 10% of the training part for model selection)."""
    idx = list(range(len(sets)))
    random.Random(seed).shuffle(idx)
    n_test = int(round(ratios[2] * len(sets)))
    n_dev = int(round(ratios[1] * len(sets)))
    test, dev, train = idx[:n_test], idx[n_test:n_test + n_dev], idx[n_test + n_dev:]
    return {"train": [sets[i] for i in train], "dev": [sets[i] for i in dev], "test": [sets[i] for i in test]}


class _SafeUnpickler(__import__("pickle").Unpickler):
    """Unpickler that refuses every global: only builtin containers can be
    restored, so loading third-party pickles cannot execute code."""

    def find_class(self, module, name):
        raise __import__("pickle").UnpicklingError(f"refused global {module}.{name}")


def load_cmu(name: str) -> dict[str, list[CognateSet]]:
    """Load one of the pre-tokenised, pre-split datasets distributed with the
    CMU repositories (Kim et al., 2023; Lu et al., 2024).

    Each pickle holds (language_list, {key: {'protoform': {proto_lang: tokens},
    'daughters': {lang: tokens}}}).  Tokens are kept exactly as distributed so
    that our numbers are comparable with the published ones.
    """
    folder = CMU_PICKLES[name]
    out = {}
    for split in ("train", "dev", "test"):
        with open(folder / f"{split}.pickle", "rb") as f:
            langs, entries = _SafeUnpickler(f).load()
        proto_lang = langs[0]
        daughters_order = langs[1:]
        if name == "hou" and not HOU_LANGS:
            HOU_LANGS.extend(daughters_order)
        sets = []
        for key, e in entries.items():
            tgt = list(e["protoform"][proto_lang])
            daughters = {l: list(t) for l, t in e["daughters"].items() if t}
            if not daughters or not tgt:
                continue
            sets.append(CognateSet(id=f"{name}:{key}", target=tgt, daughters=daughters,
                                   meta={"etymon": "".join(tgt), "n": len(daughters), "character": key}))
        out[split] = sets
    return out


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def _assign_groups(groups: list[str], ratios=(0.8, 0.1, 0.1), seed: int = 0) -> dict[str, str]:
    groups = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_tr = int(round(ratios[0] * n))
    n_dev = int(round(ratios[1] * n))
    out = {}
    for g in groups[:n_tr]:
        out[g] = "train"
    for g in groups[n_tr:n_tr + n_dev]:
        out[g] = "dev"
    for g in groups[n_tr + n_dev:]:
        out[g] = "test"
    return out


def split_protorom(sets: list[CognateSet], seed: int = 0, ratios=(0.8, 0.1, 0.1)) -> dict[str, list[CognateSet]]:
    """Etymon-grouped 80/10/10 split.

    All cognate sets of a Latin etymon land in the same split (Dinu et al., 2024).
    The etymons that have a full 5-tuple are split first, so that the
    ProtoRom-all5 split is nested inside the ProtoRom split and no all5 test
    item is ever seen during ProtoRom training.
    """
    full = {s.meta["etymon"] for s in sets if s.meta["n"] == 5}
    rest = {s.meta["etymon"] for s in sets} - full
    assign = _assign_groups(list(full), ratios, seed)
    assign.update(_assign_groups(list(rest), ratios, seed + 1))
    out = {"train": [], "dev": [], "test": []}
    for s in sets:
        out[assign[s.meta["etymon"]]].append(s)
    return out


def split_wikihan(sets: list[CognateSet], seed: int = 0, ratios=(0.7, 0.1, 0.2)) -> dict[str, list[CognateSet]]:
    """Character-grouped 70/10/20 split (Kim et al., 2023 proportions).

    Heteronymic characters have several cognate sets; grouping by character
    prevents near-duplicate leakage between train and test.
    """
    assign = _assign_groups([s.meta["character"] for s in sets], ratios, seed)
    out = {"train": [], "dev": [], "test": []}
    for s in sets:
        out[assign[s.meta["character"]]].append(s)
    return out


def write_splits(splits: dict[str, list[CognateSet]], name: str) -> Path:
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    for sp, items in splits.items():
        with open(d / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for s in items:
                f.write(s.to_json() + "\n")
    return d


def read_split(name: str, split: str) -> list[CognateSet]:
    with open(DATA / name / f"{split}.jsonl", encoding="utf-8") as f:
        sets = [CognateSet.from_json(line) for line in f if line.strip()]
    if name == "hou" and not HOU_LANGS:  # recover the variety list for the Hóu dataset
        seen = []
        for s in sets:
            for l in s.daughters:
                if l not in seen:
                    seen.append(l)
        HOU_LANGS.extend(seen)
    info = DATASETS.get(name)
    if info is not None and not info["langs"]:  # language list known only from the data (List et al. sets)
        info["langs"].extend(sorted({l for s in sets for l in s.daughters}))
    return sets


def read_splits(name: str) -> dict[str, list[CognateSet]]:
    return {sp: read_split(name, sp) for sp in ("train", "dev", "test")}


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
class Vocab:
    PAD, BOS, EOS, UNK, SEP = "<pad>", "<bos>", "<eos>", "<unk>", "<sep>"

    def __init__(self, tokens: list[str], langs: list[str]):
        specials = [self.PAD, self.BOS, self.EOS, self.UNK, self.SEP]
        lang_tags = [f"<{l}>" for l in langs]
        self.itos = specials + lang_tags + sorted(set(tokens) - set(specials) - set(lang_tags))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.langs = langs
        self.lang2id = {l: i for i, l in enumerate(langs)}

    def __len__(self):
        return len(self.itos)

    @property
    def pad(self):
        return self.stoi[self.PAD]

    @property
    def bos(self):
        return self.stoi[self.BOS]

    @property
    def eos(self):
        return self.stoi[self.EOS]

    @property
    def sep(self):
        return self.stoi[self.SEP]

    def lang_tag(self, lang: str) -> int:
        return self.stoi[f"<{lang}>"]

    def encode(self, toks: list[str]) -> list[int]:
        unk = self.stoi[self.UNK]
        return [self.stoi.get(t, unk) for t in toks]

    def decode(self, ids: list[int]) -> list[str]:
        out = []
        for i in ids:
            t = self.itos[i]
            if t == self.EOS:
                break
            if t in (self.PAD, self.BOS):
                continue
            out.append(t)
        return out

    @classmethod
    def build(cls, sets: list[CognateSet], langs: list[str]) -> "Vocab":
        toks = Counter()
        for s in sets:
            toks.update(s.target)
            for d in s.daughters.values():
                toks.update(d)
        return cls(list(toks), langs)

    def save(self, path: Path):
        path.write_text(json.dumps({"itos": self.itos, "langs": self.langs}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        d = json.loads(path.read_text(encoding="utf-8"))
        v = cls([], d["langs"])
        v.itos = d["itos"]
        v.stoi = {t: i for i, t in enumerate(v.itos)}
        return v
