"""Cognate detection and cognate-set assembly on ProtoRom, and the end-to-end test: reconstruct from
automatically assembled sets instead of gold sets.

    python scripts/run_cognates.py --dataset protorom_raw                 # detectors, clustering, auto sets
    python scripts/run_cognates.py --dataset protorom_raw --decode        # + reconstruction of the auto sets
                                                                          #   with the final pipeline

Writes results/protorom/cognates.json, data/protorom_auto/test.jsonl (the assembled test sets, train/dev
copied from the source dataset) and, with --decode, results/protorom_auto/gru_tr_ens4/*.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protorec.cognates import CognateDetector, bcubed, group_of, pairwise_eval  # noqa: E402
from protorec.data import DATA, DATASETS, CognateSet, read_splits  # noqa: E402

RES = ROOT / "results"
MEMBERS = ["results/protorom_raw/gru_all_s0", "results/protorom_raw/gru_all_s1", "results/protorom_raw/gru_all_s2",
           "results/protorom_raw/transformer_all_s0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom_raw")
    ap.add_argument("--auto", default="protorom_auto", help="name of the dataset holding the assembled test sets")
    ap.add_argument("--crf", default="results/protorom_raw/classic/crf.pkl")
    ap.add_argument("--features", default="all,nocrf,surface")
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--gold_run", default="results/protorom_raw/gru_tr_ens4",
                    help="run whose predictions_test_tta_rerank_lex.jsonl is the gold-set pipeline")
    a = ap.parse_args()
    info = DATASETS[a.dataset]
    langs = info["langs"]
    splits = read_splits(a.dataset)
    with open(a.crf, "rb") as f:
        crf = pickle.load(f)
    out = {"dataset": a.dataset, "detectors": {}}
    best_clusters = None
    for fs in a.features.split(","):
        t0 = time.time()
        det = CognateDetector(langs, crf=crf, feature_set=fs).fit(splits["train"], n_anchor=a.anchors)
        res = {"train_seconds": time.time() - t0}
        for sp in ("dev", "test"):
            words = det.words_of(splits[sp])
            t1 = time.time()
            probs = det.pair_probs(words)
            if sp == "dev":  # thresholds: pairwise F1 and clustering B-cubed F, both on dev
                grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                pw = {t: pairwise_eval(words, probs, t) for t in grid}
                t_pair = max(grid, key=lambda t: pw[t]["f1"])
                tuned = det.tune(words, probs, grid)
                res["threshold_pairwise"], res["threshold_cluster"] = t_pair, tuned["threshold"]
                res["max_per_lang"] = tuned["max_per_lang"]
            clusters = det.cluster(words, probs, res["threshold_cluster"])
            res[sp] = {"n_words": len(words), "seconds": time.time() - t1,
                       "pairwise": pairwise_eval(words, probs, res["threshold_pairwise"]),
                       "clustering": bcubed(words, clusters)}
            print(f"[{fs}] {sp}: pairwise F1 {res[sp]['pairwise']['f1']:.1f} (P {res[sp]['pairwise']['precision']:.1f} "
                  f"R {res[sp]['pairwise']['recall']:.1f}, candidate recall {res[sp]['pairwise']['candidate_recall']:.1f}); "
                  f"clustering B3 F {res[sp]['clustering']['f']:.1f} (P {res[sp]['clustering']['p']:.1f} R {res[sp]['clustering']['r']:.1f}), "
                  f"{res[sp]['clustering']['n_clusters']} clusters for {res[sp]['clustering']['n_gold_sets']} groups, "
                  f"exact {res[sp]['clustering']['exact_sets']:.1f}% (threshold {res['threshold_cluster']}, "
                  f"max {res['max_per_lang']} per language)", flush=True)
            if sp == "test" and fs == "all":
                best_clusters = (words, clusters)
        out["detectors"][fs] = res
    # feature importances of the full detector by permutation on dev would be slow; keep the ablation instead

    # the assembled test sets as a dataset: train / dev of the source, test = clusters
    words, clusters = best_clusters
    auto_dir = DATA / a.auto
    auto_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "dev"):
        shutil.copy(DATA / a.dataset / f"{sp}.jsonl", auto_dir / f"{sp}.jsonl")
    targets = {group_of(s): s.target for s in splits["test"]}
    with open(auto_dir / "test.jsonl", "w", encoding="utf-8") as f:
        for k, c in enumerate(clusters):
            members = [words[i] for i in c]
            # the gold target of the majority etymon among the members is recorded for set-level inspection
            maj = max(set(w.set_id for w in members), key=lambda sid: sum(w.set_id == sid for w in members))
            daughters, extra = {}, []
            for w in sorted(members, key=lambda w: w.id):   # a doublet: only one form per language is fed
                if w.lang in daughters:
                    extra.append(w.id)
                else:
                    daughters[w.lang] = w.tokens
            s = CognateSet(id=f"auto{k}", target=targets[maj], daughters=daughters,
                           meta={"members": [w.id for w in members], "extra_same_language": extra, "majority_group": maj,
                                 "pure": len({w.set_id for w in members}) == 1})
            f.write(s.to_json() + "\n")
    out["auto_sets"] = {"n": len(clusters), "pure": sum(len({words[i].set_id for i in c}) == 1 for c in clusters)}
    print(f"wrote {len(clusters)} assembled test sets to {auto_dir}")

    if a.decode:
        run = RES / a.auto / "gru_tr_ens4"
        run.mkdir(parents=True, exist_ok=True)
        gold_run = ROOT / a.gold_run
        shutil.copy(gold_run / "predictions_dev_tta.jsonl", run / "predictions_dev_tta.jsonl")  # same dev: same tuning
        py = [sys.executable, "-X", "utf8"]
        if not (run / "predictions_test_tta.jsonl").exists():
            subprocess.run(py + ["scripts/ensemble_decode.py", "--runs", ",".join(MEMBERS), "--out", str(run),
                                 "--dataset", a.auto, "--orders", "5", "--splits", "test"], cwd=ROOT, check=True)
        subprocess.run(py + ["scripts/rerank_crf.py", "--dataset", a.auto, "--run", str(run), "--crf", a.crf,
                             "--suffix", "_tta", "--n_cands", "10", "--lexicon", "data/latin_lexicon.json",
                             "--mus", "0,0.5,1,2,4,6,8,12,16,32"], cwd=ROOT, check=True)
        # word-level evaluation: every distinct test word gets the proto-form reconstructed for the set it
        # was put in; with gold sets a word that occurs in several sets of its etymon is averaged over them
        auto_pred = {}
        for line in open(run / "predictions_test_tta_rerank_lex.jsonl", encoding="utf-8"):
            r = json.loads(line)
            auto_pred[r["id"]] = r["pred"]
        gold_pred = {}
        for line in open(gold_run / "predictions_test_tta_rerank_lex.jsonl", encoding="utf-8"):
            r = json.loads(line)
            gold_pred[r["id"]] = r["pred"]
        auto_sets = [CognateSet.from_json(l) for l in open(auto_dir / "test.jsonl", encoding="utf-8")]
        word_auto = {wid: auto_pred[s.id] for s in auto_sets for wid in s.meta["members"]}
        pure_of = {wid: s.meta["pure"] for s in auto_sets for wid in s.meta["members"]}
        per_word_gold, gold_target = defaultdict(list), {}
        for s in splits["test"]:
            g = group_of(s)
            for l, d in s.daughters.items():
                wid = f"{g}:{l}:{''.join(d)}"
                per_word_gold[wid].append(gold_pred[s.id] == s.target)
                gold_target[wid] = s.target
        n = ok_auto = 0
        ok_gold = 0.0
        by_pure = defaultdict(lambda: [0, 0])
        for wid, oks in per_word_gold.items():
            if wid not in word_auto:
                continue
            n += 1
            ok_gold += sum(oks) / len(oks)
            ok_auto += word_auto[wid] == gold_target[wid]
            by_pure[pure_of[wid]][0] += word_auto[wid] == gold_target[wid]
            by_pure[pure_of[wid]][1] += 1
        out["end_to_end"] = {"n_words": n, "word_acc_gold_sets": 100 * ok_gold / n, "word_acc_auto_sets": 100 * ok_auto / n,
                             "word_acc_auto_by_purity": {str(k): {"n": v[1], "acc": 100 * v[0] / v[1]} for k, v in by_pure.items()}}
        print("end-to-end:", json.dumps(out["end_to_end"], indent=1))
    (RES / "protorom").mkdir(exist_ok=True)
    (RES / "protorom" / "cognates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
