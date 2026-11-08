"""Classical (feature-based) reconstruction: sequence labelling with
conditional random fields, one model per daughter language, combined by a
confidence-weighted ensemble (after Ciobanu & Dinu, 2018 and Dinu et al., 2024).

Each daughter word is aligned to its protoform with Needleman–Wunsch; every
daughter character then receives as label the protoform material aligned to
it ('' for a deletion, 'es' for an insertion, ...).  A CRF trained on
windowed character features learns the sound/spelling correspondences of that
language; at test time each available reflex proposes a protoform with a
sequence probability, and the ensemble returns the candidate with the highest
weighted total probability.

A non-structured variant (per-position logistic regression on the same
features) is provided to isolate the contribution of the CRF transitions.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict

from .align import align_labels
from .data import CognateSet


def split_proto_tokens(joined: str, vocab: set | None, maxlen: int = 1) -> list[str]:
    """Split the concatenated proto material of the predicted labels back into proto tokens.

    Labels concatenate proto tokens without a separator (align_labels), which is lossless only when
    every proto token is one character (orthographic data).  For phonetic data (WikiHan 'ŋʷ', Karen
    tones '⁵¹', aspirates 'kʰ') the tokens are recovered by greedy longest match against the
    vocabulary of proto tokens seen in training; characters outside it stay single tokens.  Without a
    vocabulary (models trained before this fix) the string is split into characters."""
    if not vocab or maxlen <= 1:
        return list(joined)
    out, i = [], 0
    while i < len(joined):
        for n in range(min(maxlen, len(joined) - i), 0, -1):
            if joined[i:i + n] in vocab:
                out.append(joined[i:i + n])
                i += n
                break
        else:
            out.append(joined[i])
            i += 1
    return out


def proto_vocab(sets: list[CognateSet]) -> tuple[set, int]:
    vocab = {t for s in sets for t in (s.target or [])}
    return vocab, max((len(t) for t in vocab), default=1)


def token_features(toks: list[str], i: int, lang: str, window: int = 2) -> dict:
    n = len(toks)
    t = toks[i]
    f = {
        "bias": 1.0,
        "tok": t,
        "lang": lang,
        "first": i == 0,
        "last": i == n - 1,
        "pos": min(i, 6),
        "rpos": min(n - 1 - i, 6),
        "len": min(n, 12),
        "pre2": "".join(toks[:2]),
        "suf2": "".join(toks[-2:]),
        "suf3": "".join(toks[-3:]),
    }
    prev = [toks[i - k] if i - k >= 0 else "<s>" for k in range(1, window + 1)]
    nxt = [toks[i + k] if i + k < n else "</s>" for k in range(1, window + 1)]
    for k in range(window):
        f[f"p{k + 1}"] = prev[k]
        f[f"n{k + 1}"] = nxt[k]
    f["p1t"] = prev[0] + t
    f["tn1"] = t + nxt[0]
    f["p1tn1"] = prev[0] + t + nxt[0]
    if window >= 2:
        f["p2p1t"] = prev[1] + prev[0] + t
        f["tn1n2"] = t + nxt[0] + nxt[1]
    return f


def word_features(toks: list[str], lang: str, window: int) -> list[dict]:
    return [token_features(toks, i, lang, window) for i in range(len(toks))]


def _fit_crf_lang(args):
    """Train the CRF of one language (module-level so that it can run in a worker process)."""
    lang, pairs, window, c1, c2, max_iter, min_label_freq = args
    import sklearn_crfsuite
    X = [word_features(d, lang, window) for d, _ in pairs]
    Y = [align_labels(d, t) for d, t in pairs]
    if min_label_freq > 1:  # collapse rare labels: a rare multi-character label becomes its most common prefix
        cnt = Counter(l for y in Y for l in y)
        Y = [[l if cnt[l] >= min_label_freq else (l[:1] if l[:1] and cnt[l[:1]] >= min_label_freq else "")
              for l in y] for y in Y]
    t0 = time.time()
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter,
                               all_possible_transitions=False)
    crf.fit(X, Y)
    return lang, crf, len(X), time.time() - t0


class CRFReconstructor:
    def __init__(self, langs: list[str], window: int = 2, c1: float = 0.1, c2: float = 0.1,
                 max_iter: int = 100, min_label_freq: int = 1, workers: int = 1):
        self.langs = langs
        self.window = window
        self.c1, self.c2, self.max_iter = c1, c2, max_iter
        self.min_label_freq = min_label_freq
        self.workers = workers
        self.models: dict[str, object] = {}
        self.weights: dict[str, float] = {l: 1.0 for l in langs}
        self.train_time: dict[str, float] = {}

    # ----------------------------------------------------------------- train
    def fit(self, train: list[CognateSet], dev: list[CognateSet] | None = None, verbose: bool = True):
        jobs = []
        self.proto_vocab, self.proto_maxlen = proto_vocab(train)   # to re-split predicted labels into proto tokens
        for lang in self.langs:
            pairs = [(s.daughters[lang], s.target) for s in train if lang in s.daughters and s.daughters[lang]]
            if pairs:
                jobs.append((lang, pairs, self.window, self.c1, self.c2, self.max_iter, self.min_label_freq))
        if self.workers > 1 and len(jobs) > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(min(self.workers, len(jobs))) as ex:
                results = list(ex.map(_fit_crf_lang, jobs))
        else:
            results = [_fit_crf_lang(j) for j in jobs]
        for lang, crf, n, secs in results:
            self.models[lang] = crf
            self.train_time[lang] = secs
            if verbose:
                print(f"  CRF[{lang}] trained on {n} words, {len(crf.classes_)} labels, {secs:.0f}s", flush=True)
        if dev is not None:
            self.calibrate(dev)
        return self

    def calibrate(self, dev: list[CognateSet]):
        """Weight each language by its single-language dev accuracy."""
        for lang in self.models:
            items = [s for s in dev if lang in s.daughters]
            if not items:
                continue
            correct = sum(self.predict_lang(s, lang)[0] == s.target for s in items)
            self.weights[lang] = max(1e-3, correct / len(items))

    # --------------------------------------------------------------- predict
    def predict_lang(self, s: CognateSet, lang: str) -> tuple[list[str], float]:
        crf = self.models[lang]
        toks = s.daughters[lang]
        feats = word_features(toks, lang, self.window)
        labels = crf.predict_single(feats)
        tagger = crf.tagger_
        tagger.set(feats)
        prob = tagger.probability(labels)
        vocab = getattr(self, "proto_vocab", None)
        return split_proto_tokens("".join(labels), vocab, getattr(self, "proto_maxlen", 1)), prob

    def logprob(self, lang: str, daughter: list[str], proto: list[str]) -> float:
        """log P_CRF_L(label sequence that aligns daughter -> proto | daughter): how consistent a candidate
        proto-form is with the regular correspondences of language L (used by the re-rankers)."""
        import math
        from .align import align_labels
        crf = self.models[lang]
        labels = align_labels(daughter, proto)
        if any(lab not in crf.classes_ for lab in labels):   # unseen correspondence: very unlikely
            return math.log(1e-6)
        tagger = crf.tagger_
        tagger.set(word_features(daughter, lang, self.window))
        return math.log(max(tagger.probability(labels), 1e-12))

    def predict_one(self, s: CognateSet) -> tuple[list[str], list[tuple[list[str], float]]]:
        scores: dict[str, float] = defaultdict(float)
        forms: dict[str, list[str]] = {}
        for lang in s.daughters:
            if lang not in self.models or not s.daughters[lang]:
                continue
            form, p = self.predict_lang(s, lang)
            key = "".join(form)
            scores[key] += self.weights[lang] * p
            forms[key] = form
        if not scores:
            return [], []
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        cands = [(forms[k], sc) for k, sc in ranked]
        return cands[0][0], cands

    def predict(self, sets: list[CognateSet]) -> tuple[list[list[str]], list[list[list[str]]]]:
        preds, cands = [], []
        for s in sets:
            p, c = self.predict_one(s)
            preds.append(p)
            cands.append([f for f, _ in c])
        return preds, cands


def _fit_logreg_lang(args):
    lang, pairs, window, C, max_iter = args
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    X, Y = [], []
    for d, t in pairs:
        X.extend(word_features(d, lang, window))
        Y.extend(align_labels(d, t))
    t0 = time.time()
    vec = DictVectorizer()
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(C=C, max_iter=max_iter)
    clf.fit(Xv, Y)
    return lang, (vec, clf), len(X), time.time() - t0


class LogRegReconstructor:
    """Per-position multinomial logistic regression on the same features (no
    transition modelling) – a non-structured classical baseline."""

    def __init__(self, langs: list[str], window: int = 2, C: float = 1.0, max_iter: int = 200, workers: int = 1):
        self.langs = langs
        self.window = window
        self.C, self.max_iter = C, max_iter
        self.workers = workers
        self.models: dict[str, tuple] = {}
        self.weights: dict[str, float] = {l: 1.0 for l in langs}

    def fit(self, train: list[CognateSet], dev: list[CognateSet] | None = None, verbose: bool = True):
        jobs = []
        self.proto_vocab, self.proto_maxlen = proto_vocab(train)   # to re-split predicted labels into proto tokens
        for lang in self.langs:
            pairs = [(s.daughters[lang], s.target) for s in train if lang in s.daughters and s.daughters[lang]]
            if pairs:
                jobs.append((lang, pairs, self.window, self.C, self.max_iter))
        if self.workers > 1 and len(jobs) > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(min(self.workers, len(jobs))) as ex:
                results = list(ex.map(_fit_logreg_lang, jobs))
        else:
            results = [_fit_logreg_lang(j) for j in jobs]
        for lang, model, n, secs in results:
            self.models[lang] = model
            if verbose:
                print(f"  LogReg[{lang}] trained on {n} positions, {len(model[1].classes_)} labels, {secs:.0f}s",
                      flush=True)
        if dev is not None:
            for lang in self.models:
                items = [s for s in dev if lang in s.daughters]
                if items:
                    correct = sum(self.predict_lang(s, lang)[0] == s.target for s in items)
                    self.weights[lang] = max(1e-3, correct / len(items))
        return self

    def predict_lang(self, s: CognateSet, lang: str) -> tuple[list[str], float]:
        import numpy as np
        vec, clf = self.models[lang]
        feats = word_features(s.daughters[lang], lang, self.window)
        P = clf.predict_proba(vec.transform(feats))
        idx = P.argmax(1)
        labels = [clf.classes_[i] for i in idx]
        prob = float(np.prod(P[np.arange(len(idx)), idx]))
        vocab = getattr(self, "proto_vocab", None)
        return split_proto_tokens("".join(labels), vocab, getattr(self, "proto_maxlen", 1)), prob

    def predict_one(self, s: CognateSet):
        scores: dict[str, float] = defaultdict(float)
        forms: dict[str, list[str]] = {}
        for lang in s.daughters:
            if lang not in self.models or not s.daughters[lang]:
                continue
            form, p = self.predict_lang(s, lang)
            key = "".join(form)
            scores[key] += self.weights[lang] * p
            forms[key] = form
        if not scores:
            return [], []
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return forms[ranked[0][0]], [forms[k] for k, _ in ranked]

    def predict(self, sets: list[CognateSet]):
        preds, cands = [], []
        for s in sets:
            p, c = self.predict_one(s)
            preds.append(p)
            cands.append(c)
        return preds, cands
