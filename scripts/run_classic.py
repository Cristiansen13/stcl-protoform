"""Run the non-neural systems (baselines, kNN, CRF ensemble, logistic regression)
on a dataset and store metrics + predictions under results/<dataset>/classic/.

    python scripts/run_classic.py --dataset protorom_all5 --tune
    python scripts/run_classic.py --dataset protorom --window 2 --c1 0.1 --c2 0.1
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protorec.baselines import KNNReconstructor, copy_daughter, majority_vote
from protorec.classic import CRFReconstructor, LogRegReconstructor
from protorec.data import DATASETS, read_splits
from protorec.metrics import evaluate

CONSERVATIVE_ORDER = {
    "romance": ["IT", "RO", "ES", "PT", "FR"],
    "sinitic": ["Hakka", "Cantonese", "Hokkien", "Mandarin", "Gan", "Xiang", "Jin", "Wu"],
}


def dump_preds(path, sets, preds, cands=None):
    with open(path, "w", encoding="utf-8") as f:
        for i, (s, p) in enumerate(zip(sets, preds)):
            f.write(json.dumps({"id": s.id, "gold": s.target, "pred": p,
                                "cands": cands[i] if cands else [p], "daughters": s.daughters},
                               ensure_ascii=False) + "\n")


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_all5", choices=list(DATASETS))
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--c1", type=float, default=0.1)
    ap.add_argument("--c2", type=float, default=0.1)
    ap.add_argument("--max_iter", type=int, default=100)
    ap.add_argument("--tune", action="store_true", help="grid-search CRF window/c1/c2 on dev")
    ap.add_argument("--skip", default="", help="comma-separated systems to skip (knn,crf,logreg,copy,majority)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for per-language training")
    ap.add_argument("--min_label_freq", type=int, default=1, help="collapse CRF labels rarer than this")
    args = ap.parse_args()
    skip = set(args.skip.split(",")) if args.skip else set()

    info = DATASETS[args.dataset]
    langs, phonetic = info["langs"], info["phonetic"]
    splits = read_splits(args.dataset)
    train, dev, test = splits["train"], splits["dev"], splits["test"]
    golds = {sp: [s.target for s in splits[sp]] for sp in splits}
    out = Path("results") / args.dataset / "classic"
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}

    def record(name, preds_dev, preds_test, cands_test=None, extra=None):
        res[name] = {"dev": evaluate(preds_dev, golds["dev"], phonetic),
                     "test": evaluate(preds_test, golds["test"], phonetic, candidates=cands_test)}
        if extra:
            res[name].update(extra)
        dump_preds(out / f"predictions_{name}_test.jsonl", test, preds_test, cands_test)
        print(f"{name:14s} dev acc {res[name]['dev']['acc']:6.2f} ped {res[name]['dev']['ped']:.3f} | "
              f"test acc {res[name]['test']['acc']:6.2f} ped {res[name]['test']['ped']:.3f}", flush=True)

    order = CONSERVATIVE_ORDER.get(info["family"], list(langs))
    if "copy" not in skip:
        for lang in langs:
            o = [lang] + [l for l in order if l != lang]
            record(f"copy_{lang}", copy_daughter(dev, o), copy_daughter(test, o))
    if "majority" not in skip:
        record("majority", majority_vote(dev), majority_vote(test))
    if "knn" not in skip:
        t0 = time.time()
        knn = KNNReconstructor(train)
        cd = knn.predict(dev, n_best=10)
        ct = knn.predict(test, n_best=10)
        record("knn", [c[0] for c in cd], [c[0] for c in ct], ct, {"seconds": time.time() - t0})

    if "crf" not in skip:
        best_cfg = dict(window=args.window, c1=args.c1, c2=args.c2)
        if args.tune:
            grid = [(1, 0.1, 0.1), (2, 0.1, 0.1), (3, 0.1, 0.1), (2, 0.5, 0.05), (2, 0.05, 0.5)]
            tuning = []
            for w, c1, c2 in grid:
                crf = CRFReconstructor(langs, window=w, c1=c1, c2=c2, max_iter=args.max_iter).fit(train, dev, verbose=False)
                m = evaluate(crf.predict(dev)[0], golds["dev"], phonetic)
                tuning.append({"window": w, "c1": c1, "c2": c2, **m})
                print(f"  tune w={w} c1={c1} c2={c2}: dev acc {m['acc']:.2f} ped {m['ped']:.3f}", flush=True)
            tuning.sort(key=lambda d: (d["ped"], -d["acc"]))
            best_cfg = {k: tuning[0][k] for k in ("window", "c1", "c2")}
            res["crf_tuning"] = tuning
        t0 = time.time()
        crf = CRFReconstructor(langs, max_iter=args.max_iter, min_label_freq=args.min_label_freq,
                               workers=args.workers, **best_cfg).fit(train, dev)
        pd_, _ = crf.predict(dev)
        pt, ct = crf.predict(test)
        per_lang = {}
        for lang in crf.models:
            sub = [s for s in test if lang in s.daughters]
            per_lang[lang] = {"n": len(sub), **evaluate([crf.predict_lang(s, lang)[0] for s in sub],
                                                       [s.target for s in sub], phonetic)}
        record("crf", pd_, pt, ct, {"config": best_cfg, "weights": crf.weights, "per_language_test": per_lang,
                                    "seconds": time.time() - t0, "train_time": crf.train_time})
        print("  per-language CRF test acc:", {l: round(v["acc"], 1) for l, v in per_lang.items()})
        import pickle
        with open(out / "crf.pkl", "wb") as f:   # persisted for the end-to-end application
            pickle.dump(crf, f)

    if "logreg" not in skip:
        t0 = time.time()
        lr = LogRegReconstructor(langs, window=args.window, max_iter=100, workers=args.workers).fit(train, dev)
        pd_, _ = lr.predict(dev)
        pt, ct = lr.predict(test)
        record("logreg", pd_, pt, ct, {"seconds": time.time() - t0, "weights": lr.weights})

    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", out / "metrics.json")


if __name__ == "__main__":
    main()
