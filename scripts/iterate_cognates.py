"""Round 5: iterate cognate-set assembly and reconstruction (the scheme of List et al. 2019, "Beyond
cognacy", realised with the round-4 detector and the round-3 pipeline).

Round 4 assembled cognate sets once (detector over surface, PMI and single-word CRF reconstruction
features) and reconstructed them once.  Here the reconstruction of the *assembled sets* feeds back into
the assembly:

* split: a member whose reflex cannot be derived from the set's reconstruction, by its per-language CRF
  (log P_CRF below a threshold; --split_signal crf) or by the reflex-prediction GRU of round 4
  (length-normalised log P_p2d(reflex | reconstruction); --split_signal p2d), is taken out of the set
  and becomes a set of its own (against the mixed sets of round 4: precision);
* merge: two sets with no language in common whose reconstructions agree (exactly, or each in the
  other's top-3, or within a normalised edit distance) are joined (against the partial sets of round 4:
  recall);

then every changed set is re-decoded with the final system (four-member decoding ensemble, test-time
augmentation, CRF + lexicon re-ranking with the round-3 weights) and the loop repeats.  Thresholds are
tuned on the dev word list; the test word list is touched once with the chosen configuration.  Decoded
sets are memoised on disk (results/protorom_iter/decode_cache.jsonl), so repeated runs are cheap.

    python scripts/iterate_cognates.py --assemble      # detector -> data/protorom_iter/{dev,test}.jsonl
    python scripts/ensemble_decode.py --runs <members> --dataset protorom_iter --splits dev --orders 5 \
        --out results/protorom_iter/gru_tr_ens4        # round-0 reconstructions of the dev sets (~25 min)
    python scripts/iterate_cognates.py --tune          # split / merge grid on dev, then the full loop
    python scripts/iterate_cognates.py --test          # chosen configuration on the test word list
    python scripts/iterate_cognates.py --tune --test --split_signal p2d    # the other split signal
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from protorec.cognates import CognateDetector, Word, bcubed, group_of, ned  # noqa: E402
from protorec.data import DATA, DATASETS, CognateSet, read_splits  # noqa: E402
from protorec.nn import EnsembleModel, collate, encode_set  # noqa: E402
from rerank_crf import crf_logprob, crf_scores, lex_scores, rerank  # noqa: E402
from rerank_p2d import load_model  # noqa: E402
from tta_decode import decode_orders  # noqa: E402

RES = ROOT / "results"
ITER = RES / "protorom_iter"
RUN = ITER / "gru_tr_ens4"
MEMBERS = ["results/protorom_raw/gru_all_s0", "results/protorom_raw/gru_all_s1", "results/protorom_raw/gru_all_s2",
           "results/protorom_raw/transformer_all_s0"]
LAM, MU, NCANDS, ORDERS, BEAM = 0.3, 8.0, 10, 5, 5     # the round-3 re-ranking weights and decoding settings


# ----------------------------------------------------------------------------- sets as records
def wid_parts(wid: str) -> tuple[str, str, str]:
    g, l, f = wid.rsplit(":", 2)
    return g, l, f


def majority_group(members) -> str:
    return Counter(wid_parts(w)[0] for w in members).most_common(1)[0][0]


def make_set(sid: str, members: list[str], tokens_of: dict, targets: dict) -> CognateSet:
    """An assembled set from member ids ("<group>:<lang>:<form>"); the gold target of the majority group
    is recorded (set-level inspection only) and a purity flag.  When a language has several members
    (a doublet, round 7), the reconstructor is fed the form closest on average to the other languages'
    forms and the rest are listed in meta["extra_same_language"]."""
    groups = Counter(wid_parts(w)[0] for w in members)
    maj = groups.most_common(1)[0][0]
    by_lang = defaultdict(list)
    for w in sorted(members):
        by_lang[wid_parts(w)[1]].append(w)
    daughters, extra = {}, []
    for l, ws in by_lang.items():
        if len(ws) > 1:
            others = [tokens_of[v] for v in members if wid_parts(v)[1] != l]
            ws = sorted(ws, key=lambda w: (sum(ned(tokens_of[w], o) for o in others) / len(others) if others else 0.0, w))
            extra += ws[1:]
        daughters[l] = list(tokens_of[ws[0]])
    return CognateSet(id=sid, target=targets.get(maj, []), daughters=daughters,
                      meta={"members": sorted(members), "extra_same_language": sorted(extra), "majority_group": maj,
                            "pure": len(groups) == 1})


def read_sets(path: Path) -> list[CognateSet]:
    return [CognateSet.from_json(l) for l in open(path, encoding="utf-8")]


# ----------------------------------------------------------------------------- decoding with a cache
class Decoder:
    """The final round-3 system applied to assembled sets, memoised on the member set (in memory and on
    disk, so that a second run or the other split signal does not decode the same sets again)."""

    def __init__(self, crf, forms, members=MEMBERS, cache_file: Path | None = None, lam: float = LAM, mu: float = MU):
        self.crf, self.forms = crf, forms
        self.lam, self.mu = lam, mu            # the re-ranking weights (round 8: per family, no lexicon)
        models = []
        for r in members:
            m, self.vocab, self.langs = load_model(ROOT / r)
            models.append(m)
        self.ens = EnsembleModel(models, mode="logprob")
        self.cache: dict[frozenset, dict] = {}
        self.decoded = 0
        self.cache_file = cache_file
        if cache_file and cache_file.exists():
            for line in open(cache_file, encoding="utf-8"):
                r = json.loads(line)
                self.cache[frozenset(r.pop("key").split("|"))] = r
            print(f"decode cache: {len(self.cache)} sets", flush=True)
        self._out = open(cache_file, "a", encoding="utf-8") if cache_file else None

    @staticmethod
    def key(s: CognateSet) -> frozenset:
        """The member set, plus a mark for every member *not* fed to the reconstructor (a second form of a
        language, round 7), so that the same members with another form fed are decoded again."""
        return frozenset(s.meta["members"]) | {"~" + w for w in s.meta.get("extra_same_language", [])}

    def preload(self, sets: list[CognateSet], pred_file: Path):
        """Round-0 reconstructions decoded by ensemble_decode.py (re-ranked here)."""
        rows = {}
        for line in open(pred_file, encoding="utf-8"):
            r = json.loads(line)
            rows[r["id"]] = r
        todo = [(s, rows[s.id]) for s in sets if s.id in rows and self.key(s) not in self.cache]
        print(f"re-ranking {len(todo)} round-0 reconstructions from {pred_file.name}...", flush=True)
        for s, r in todo:
            self._finish(s, [list(c) for c in r["cands"][:NCANDS]], r["scores"][:NCANDS])

    def _finish(self, s: CognateSet, cands, scores):
        row = {"cands": cands, "scores": scores, "daughters": s.daughters}
        cs = crf_scores([row], self.crf, NCANDS)[0] if cands else []
        lx = lex_scores([row], self.forms, NCANDS)[0] if cands else []
        pred = rerank([row], [cs], self.lam, NCANDS, [lx], self.mu)[0] if cands else []
        entry = {"cands": cands, "scores": scores, "crf": cs, "lex": lx, "pred": pred}
        key = self.key(s)
        self.cache[key] = entry
        if self._out:
            self._out.write(json.dumps({"key": "|".join(sorted(key)), **entry}, ensure_ascii=False) + "\n")
            self._out.flush()

    def decode(self, sets: list[CognateSet]) -> list[dict]:
        todo = [s for s in sets if self.key(s) not in self.cache]
        if todo:
            t0 = time.time()
            ranked = decode_orders(self.ens, self.vocab, self.langs, todo, ORDERS, BEAM, 0)
            for s, r in zip(todo, ranked):
                self._finish(s, [list(c) for c, _ in r[:NCANDS]], [sc for _, sc in r[:NCANDS]])
            self.decoded += len(todo)
            print(f"  decoded {len(todo)} sets in {time.time() - t0:.0f}s (total {self.decoded})", flush=True)
        return [self.cache[self.key(s)] for s in sets]


class P2DScorer:
    """The other derivability signal: length-normalised, teacher-forced log P(reflex | <L> reconstruction)
    under the reflex-prediction GRU of round 4 (the term of the re-ranker of Lu et al. 2024)."""

    def __init__(self, run: str):
        self.model, self.vocab, self.langs = load_model(ROOT / run)

    def __call__(self, lang: str, d, p) -> float:
        if lang not in self.vocab.lang2id or not d or not p:
            return 0.0
        s = CognateSet(id="x", target=list(d), daughters={lang: list(p)})
        batch = collate([encode_set(s, self.vocab, self.langs)], self.vocab.pad)
        with torch.no_grad():
            lp = self.model(batch)
        gold = batch["tgt"][:, 1:]
        tok = lp.gather(2, gold.unsqueeze(2)).squeeze(2)
        mask = gold != self.vocab.pad
        return float((tok * mask).sum(1)[0]) / max(1, len(d) + 1)


# ----------------------------------------------------------------------------- the two moves
def split_sets(sets, recons, crf, tau, tokens_of, targets, score=None):
    """Take out of a set every member whose reflex cannot be derived from the set's reconstruction
    (score(lang, reflex, reconstruction) < tau; by default the CRF log-probability of the label sequence);
    never empty a set.  Also counts the members that were indeed foreign to the set they left."""
    score = score or (lambda lang, d, p: crf_logprob(crf, lang, d, p))
    out, n_split, n_out, n_right = [], 0, 0, 0
    k = 0
    for s, r in zip(sets, recons):
        members = s.meta["members"]
        if tau is None or len(members) < 2 or not r["pred"]:
            out.append(s)
            continue
        sc = {w: score(wid_parts(w)[1], s.daughters[wid_parts(w)[1]], r["pred"]) for w in members}
        gone = [w for w in members if sc[w] < tau]
        if not gone or len(gone) == len(members):
            out.append(s)
            continue
        keep = [w for w in members if w not in gone]
        maj = majority_group(keep)
        n_split += 1
        n_out += len(gone)
        n_right += sum(wid_parts(w)[0] != maj for w in gone)
        out.append(make_set(f"{s.id}", keep, tokens_of, targets))
        for w in gone:
            out.append(make_set(f"{s.id}s{k}", [w], tokens_of, targets))
            k += 1
    return out, n_split, n_out, n_right


def compatible(ra: dict, rb: dict, criterion: str) -> bool:
    pa, pb = ra["pred"], rb["pred"]
    if not pa or not pb:
        return False
    if criterion == "exact":
        return pa == pb
    if criterion == "top3":
        return pa in rb["cands"][:3] and pb in ra["cands"][:3]
    if criterion.startswith("ned"):
        return ned(pa, pb) <= float(criterion[3:])
    raise ValueError(criterion)


def merge_sets(sets, recons, criterion, pairs, tokens_of, targets):
    """Join sets with no language in common whose reconstructions agree; when a set could join several
    sets of one language, the one with the strongest detector support (mean pair probability) wins, then
    the pair with more agreeing reflexes.  Also counts the merges that joined sets of one etymon."""
    if criterion is None:
        return sets, 0, 0
    n = len(sets)
    langs = [set(s.daughters) for s in sets]
    by_key = defaultdict(list)
    for i, r in enumerate(recons):
        if not r["pred"]:
            continue
        if criterion == "exact":
            by_key["".join(r["pred"])].append(i)
        elif criterion == "top3":
            for c in r["cands"][:3]:
                by_key["".join(c)].append(i)
        else:                                   # ned: block on the first token
            by_key[r["pred"][0]].append(i)
    cands = set()
    for ids in by_key.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if i != j and not (langs[i] & langs[j]) and compatible(recons[i], recons[j], criterion):
                    cands.add((min(i, j), max(i, j)))

    def support(i, j):
        tot, m = 0.0, 0
        for x in sets[i].meta["members"]:
            for y in sets[j].meta["members"]:
                tot += pairs.get(x + "|" + y, pairs.get(y + "|" + x, 0.0))
                m += 1
        return tot / m if m else 0.0
    # strongest detector support first, then the pair with more agreeing reflexes; deterministic after that
    scored = sorted(((support(i, j), len(sets[i].meta["members"]) + len(sets[j].meta["members"]), -i, -j)
                     for i, j in cands), reverse=True)
    parent = list(range(n))
    members = {i: list(sets[i].meta["members"]) for i in range(n)}
    clangs = {i: set(langs[i]) for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    n_merge = n_right = 0
    for _, _, i, j in scored:
        i, j = -i, -j
        ci, cj = find(i), find(j)
        if ci == cj or clangs[ci] & clangs[cj]:
            continue
        n_right += majority_group(members[ci]) == majority_group(members[cj])
        parent[cj] = ci
        members[ci] += members.pop(cj)
        clangs[ci] |= clangs.pop(cj)
        n_merge += 1
    out = []
    for i in range(n):
        if find(i) == i:
            out.append(sets[i] if len(members[i]) == len(sets[i].meta["members"])
                       else make_set(f"{sets[i].id}m", members[i], tokens_of, targets))
    return out, n_merge, n_right


# ----------------------------------------------------------------------------- evaluation
class Gold:
    def __init__(self, gold_sets: list[CognateSet]):
        self.target, self.langs_of_group = {}, defaultdict(set)
        for s in gold_sets:
            g = group_of(s)
            for l, d in s.daughters.items():
                self.target[f"{g}:{l}:{''.join(d)}"] = s.target
                self.langs_of_group[g].add(l)

    def evaluate(self, sets, recons) -> dict:
        words, clusters, idx = [], [], {}
        for s in sets:
            cl = []
            for w in s.meta["members"]:
                g, l, f = wid_parts(w)
                idx[w] = len(words)
                words.append(Word(w, g, l, list(s.daughters[l]), []))
                cl.append(idx[w])
            clusters.append(cl)
        b = bcubed(words, clusters)
        n = ok = 0
        by = defaultdict(lambda: [0, 0])
        set_ok = 0
        for s, r in zip(sets, recons):
            set_ok += r["pred"] == s.target
            g_members = Counter(wid_parts(w)[0] for w in s.meta["members"])
            pure = len(g_members) == 1
            complete = pure and set(s.daughters) >= self.langs_of_group[next(iter(g_members))]
            kind = "mixed" if not pure else ("complete" if complete else "partial")
            for w in s.meta["members"]:
                if w not in self.target:
                    continue
                c = r["pred"] == self.target[w]
                n += 1
                ok += c
                by[kind][0] += c
                by[kind][1] += 1
                if pure:
                    by["pure"][0] += c
                    by["pure"][1] += 1
        return {"n_sets": len(sets), "set_acc": 100 * set_ok / len(sets), "bcubed_f": b["f"], "bcubed_p": b["p"],
                "bcubed_r": b["r"], "exact_sets": b["exact_sets"], "mixed_sets_pct": 100 * sum(not s.meta["pure"] for s in sets) / len(sets),
                "n_words": n, "word_acc": 100 * ok / n,
                "by_kind": {k: {"n": v[1], "acc": 100 * v[0] / v[1]} for k, v in by.items()}}


def run_loop(sets, decoder, crf, gold, cfg, pairs, tokens_of, targets, max_iter=3, verbose=True, score=None):
    recons = decoder.decode(sets)
    hist = [dict(iteration=0, n_split=0, n_out=0, n_out_right=0, n_merge=0, n_merge_right=0, **gold.evaluate(sets, recons))]
    if verbose:
        print(f"  it 0: {fmt(hist[-1])}", flush=True)
    for it in range(1, max_iter + 1):
        sets2, n_split, n_out, n_out_right = split_sets(sets, recons, crf, cfg["tau"], tokens_of, targets, score)
        recons2 = decoder.decode(sets2)
        sets3, n_merge, n_merge_right = merge_sets(sets2, recons2, cfg["merge"], pairs, tokens_of, targets)
        recons3 = decoder.decode(sets3)
        hist.append(dict(iteration=it, n_split=n_split, n_out=n_out, n_out_right=n_out_right, n_merge=n_merge,
                         n_merge_right=n_merge_right, **gold.evaluate(sets3, recons3)))
        if verbose:
            print(f"  it {it}: {fmt(hist[-1])}", flush=True)
        sets, recons = sets3, recons3
        if n_split == 0 and n_merge == 0:
            break
    return hist, sets, recons


def fmt(h):
    bk = h["by_kind"]
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"   # noqa: E731
    return (f"{h['n_sets']} sets (split {h['n_split']}/{h['n_out']} words out, {pct(h['n_out_right'], h['n_out'])} foreign; "
            f"merged {h['n_merge']}, {pct(h['n_merge_right'], h['n_merge'])} same etymon), B3F {h['bcubed_f']:.1f} "
            f"(P {h['bcubed_p']:.1f} R {h['bcubed_r']:.1f}), exact {h['exact_sets']:.1f}%, mixed {h['mixed_sets_pct']:.1f}%, "
            f"set acc {h['set_acc']:.1f}, word acc {h['word_acc']:.2f} "
            f"(mixed {bk.get('mixed', {}).get('acc', 0):.1f}, partial {bk.get('partial', {}).get('acc', 0):.1f}, "
            f"complete {bk.get('complete', {}).get('acc', 0):.1f})")


# ----------------------------------------------------------------------------- phases
def assemble(a):
    info = DATASETS[a.dataset]
    splits = read_splits(a.dataset)
    with open(a.crf, "rb") as f:
        crf = pickle.load(f)
    t0 = time.time()
    det = CognateDetector(info["langs"], crf=crf, feature_set="all").fit(splits["train"], n_anchor=a.anchors)
    print(f"detector trained in {time.time() - t0:.0f}s", flush=True)
    out_dir = DATA / a.iter
    out_dir.mkdir(parents=True, exist_ok=True)
    ITER.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / a.dataset / "train.jsonl", out_dir / "train.jsonl")
    report = {}
    for sp in ("dev", "test"):
        words = det.words_of(splits[sp])
        probs = det.pair_probs(words)
        clusters = det.cluster(words, probs, a.threshold, 1)
        targets = {group_of(s): s.target for s in splits[sp]}
        tokens_of = {w.id: w.tokens for w in words}
        sets = [make_set(f"auto{k}", [words[i].id for i in c], tokens_of, targets) for k, c in enumerate(clusters)]
        with open(out_dir / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for s in sets:
                f.write(s.to_json() + "\n")
        (ITER / f"pairs_{sp}.json").write_text(json.dumps({f"{words[i].id}|{words[j].id}": round(p, 4) for (i, j), p in probs.items()}),
                                               encoding="utf-8")
        b = bcubed(words, clusters)
        report[sp] = {"n_words": len(words), "n_sets": len(sets), **b}
        print(f"{sp}: {len(words)} words -> {len(sets)} sets, B3F {b['f']:.1f} (P {b['p']:.1f} R {b['r']:.1f}), exact {b['exact_sets']:.1f}%", flush=True)
        if sp == "test" and (DATA / "protorom_auto" / "test.jsonl").exists():
            old = {frozenset(s.meta["members"]): s.id for s in read_sets(DATA / "protorom_auto" / "test.jsonl")}
            same = sum(frozenset(s.meta["members"]) in old for s in sets)
            report["test_same_as_round4"] = same
            print(f"test sets identical to round 4: {same}/{len(sets)}", flush=True)
            src = RES / "protorom_auto" / "gru_tr_ens4" / "predictions_test_tta.jsonl"
            if same == len(sets) and src.exists():      # reuse the round-4 reconstructions, re-keyed
                rows = {json.loads(l)["id"]: l for l in open(src, encoding="utf-8")}
                RUN.mkdir(parents=True, exist_ok=True)
                with open(RUN / "predictions_test_tta.jsonl", "w", encoding="utf-8") as f:
                    for s in sets:
                        r = json.loads(rows[old[frozenset(s.meta["members"])]])
                        r["id"] = s.id
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print("round-4 test reconstructions copied", flush=True)
    det.crf = None
    with open(ITER / "detector_all.pkl", "wb") as f:
        pickle.dump(det, f)
    (ITER / "assemble.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def load_split(a, sp):
    splits = read_splits(a.dataset)
    gold = Gold(splits[sp])
    sets = read_sets(DATA / a.iter / f"{sp}.jsonl")
    if a.limit:
        sets = sets[:a.limit]
    tokens_of = {w: list(wid_parts(w)[2]) for s in sets for w in s.meta["members"]}   # the form of the id, one token per character
    targets = {group_of(s): s.target for s in splits[sp]}
    pairs = json.loads((ITER / f"pairs_{sp}{getattr(a, 'pairs', '')}.json").read_text(encoding="utf-8"))   # round 12: another first stage
    return gold, sets, tokens_of, targets, pairs


def make_decoder(a, sets, sp):
    with open(a.crf, "rb") as f:
        crf = pickle.load(f)
    forms = set(json.loads(Path(a.lexicon).read_text(encoding="utf-8"))["forms"])
    dec = Decoder(crf, forms, cache_file=None if a.limit else ITER / "decode_cache.jsonl")
    dec.preload(sets, RUN / f"predictions_{sp}_tta.jsonl")
    return dec, crf


def scorer_for(a, signal):
    return P2DScorer(a.p2d) if signal == "p2d" else None


def tune(a):
    signal = a.split_signal
    sfx = "" if signal == "crf" else f"_{signal}"
    gold, sets, tokens_of, targets, pairs = load_split(a, "dev")
    dec, crf = make_decoder(a, sets, "dev")
    score = scorer_for(a, signal)
    out = {"signal": signal, "split": {}, "merge": {}, "loop": None}
    taus = [None] + [float(t) for t in (a.taus if signal == "crf" else a.thetas).split(",")]
    print(f"== split thresholds (signal {signal}; one iteration, no merge)", flush=True)
    best_tau, best = None, -1.0
    for tau in taus:
        h, _, _ = run_loop(sets, dec, crf, gold, {"tau": tau, "merge": None}, pairs, tokens_of, targets, max_iter=1, verbose=False, score=score)
        out["split"][str(tau)] = h
        print(f"tau={tau}: {fmt(h[-1])}", flush=True)
        if h[-1]["word_acc"] > best:
            best_tau, best = tau, h[-1]["word_acc"]
    print(f"== merge criteria (one iteration, tau={best_tau})", flush=True)
    best_merge = None
    for crit in [None] + a.merges.split(","):
        h, _, _ = run_loop(sets, dec, crf, gold, {"tau": best_tau, "merge": crit}, pairs, tokens_of, targets, max_iter=1, verbose=False, score=score)
        out["merge"][str(crit)] = h
        print(f"merge={crit}: {fmt(h[-1])}", flush=True)
        if h[-1]["word_acc"] > best:
            best_merge, best = crit, h[-1]["word_acc"]
    cfg = {"tau": best_tau, "merge": best_merge, "signal": signal}
    print(f"== full loop on dev with {cfg}", flush=True)
    h, final_sets, final_recons = run_loop(sets, dec, crf, gold, cfg, pairs, tokens_of, targets, max_iter=a.max_iter, score=score)
    out["loop"], out["config"], out["decoded_sets"] = h, cfg, dec.decoded
    (ITER / f"iterate_dev{sfx}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"decoded {dec.decoded} sets beyond the cache; config {cfg}", flush=True)


def test(a):
    signal = a.split_signal
    sfx = "" if signal == "crf" else f"_{signal}"
    if a.config is None:
        cfg = json.loads((ITER / f"iterate_dev{sfx}.json").read_text(encoding="utf-8"))["config"]
    else:
        cfg = json.loads(a.config)
    cfg.setdefault("signal", signal)
    gold, sets, tokens_of, targets, pairs = load_split(a, "test")
    dec, crf = make_decoder(a, sets, "test")
    score = scorer_for(a, cfg["signal"])
    print(f"== test loop with {cfg}", flush=True)
    h, final_sets, final_recons = run_loop(sets, dec, crf, gold, cfg, pairs, tokens_of, targets, max_iter=a.max_iter, score=score)
    tag = sfx + ("_limit" if a.limit else "")
    with open(ITER / f"sets_test_final{tag}.jsonl", "w", encoding="utf-8") as f:
        for s, r in zip(final_sets, final_recons):
            s.meta["pred"] = r["pred"]
            s.meta["cands"] = r["cands"][:5]
            f.write(s.to_json() + "\n")
    (ITER / f"iterate_test{tag}.json").write_text(json.dumps({"config": cfg, "loop": h, "decoded_sets": dec.decoded}, indent=1),
                                                  encoding="utf-8")
    print(f"decoded {dec.decoded} sets beyond the cache", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--iter", default="protorom_iter", help="dataset name of the assembled dev / test sets")
    ap.add_argument("--crf", default="results/protorom_raw/classic/crf.pkl")
    ap.add_argument("--lexicon", default="data/latin_lexicon.json")
    ap.add_argument("--p2d", default="results/protorom_raw/p2d_gru_s0", help="reflex-prediction run (--split_signal p2d)")
    ap.add_argument("--split_signal", default="crf", choices=["crf", "p2d"])
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--threshold", type=float, default=0.7, help="round-4 clustering threshold (tuned on dev)")
    ap.add_argument("--taus", default="-4,-6,-8,-10,-14", help="CRF log-probability thresholds of the split")
    ap.add_argument("--thetas", default="-0.75,-1,-1.5,-2,-3", help="p2d per-token log-probability thresholds of the split")
    ap.add_argument("--merges", default="exact,top3,ned0.2")
    ap.add_argument("--max_iter", type=int, default=3)
    ap.add_argument("--config", default=None, help='JSON, e.g. {"tau": -8, "merge": "exact"} (default: from the dev tuning)')
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sets of the split")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.assemble:
        assemble(a)
    if a.tune:
        tune(a)
    if a.test:
        test(a)


if __name__ == "__main__":
    main()
