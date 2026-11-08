"""LLM experiments (local Ollama models).

    # in-context reconstruction on a fixed random test subset
    python scripts/run_llm.py --dataset protorom --task reconstruct --model qwen2.5:7b --mode retrieval --k 8 --n 200
    python scripts/run_llm.py --dataset protorom --task reconstruct --model qwen2.5:7b --mode zero --n 200
    # re-rank the n-best list of a trained model
    python scripts/run_llm.py --dataset protorom --task rerank --model qwen2.5:7b \
        --preds results/protorom/transformer_s0/predictions_test.jsonl --n 200
    # linguist-style error categorisation of a model's errors
    python scripts/run_llm.py --dataset protorom --task categorise --model qwen2.5:7b \
        --preds results/protorom/transformer_s0/predictions_test.jsonl --n 300

Results are appended to results/<dataset>/llm/<name>.jsonl and are resumable.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protorec.data import DATASETS, read_splits
from protorec.llm import LLMReconstructor, categorise, rerank, rule_category
from protorec.metrics import evaluate


def subset_ids(test, n, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(test)))
    rng.shuffle(idx)
    return [test[i].id for i in idx[:n]]


def load_done(path):
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done[d["id"]] = d
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="protorom", choices=list(DATASETS))
    ap.add_argument("--task", default="reconstruct", choices=["reconstruct", "rerank", "categorise"])
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--mode", default="retrieval", choices=["retrieval", "random", "zero"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preds", default=None, help="predictions_test.jsonl of a trained model (rerank/categorise)")
    ap.add_argument("--n_cands", type=int, default=5)
    ap.add_argument("--prompt", default="naive", choices=["naive", "diff"], help="categorise: prompt variant")
    args = ap.parse_args()

    info = DATASETS[args.dataset]
    family, phonetic = info["family"], info["phonetic"]
    splits = read_splits(args.dataset)
    train, test = splits["train"], splits["test"]
    by_id = {s.id: s for s in test}
    out_dir = Path("results") / args.dataset / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    mtag = args.model.replace(":", "-").replace("/", "-")

    if args.task == "reconstruct":
        name = f"reconstruct_{mtag}_{args.mode}k{args.k if args.mode != 'zero' else 0}"
        path = out_dir / f"{name}.jsonl"
        done = load_done(path)
        ids = subset_ids(test, args.n, args.seed)
        rec = LLMReconstructor(train, family, model=args.model, k=args.k, mode=args.mode, seed=args.seed)
        with open(path, "a", encoding="utf-8") as f:
            for i, sid in enumerate(ids):
                if sid in done:
                    continue
                r = rec.reconstruct(by_id[sid])
                d = {"id": r.id, "gold": r.gold, "pred": r.pred, "raw": r.raw, "seconds": r.seconds,
                     "prompt_chars": r.prompt_chars}
                done[sid] = d
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 10 == 0:
                    acc = sum(done[j]["pred"] == done[j]["gold"] for j in ids[: i + 1] if j in done) / (i + 1)
                    print(f"[{time.strftime('%H:%M:%S')}] {name}: {i + 1}/{len(ids)} acc so far {100 * acc:.1f}% "
                          f"({r.seconds:.0f}s/item)", flush=True)
        preds = [list(done[j]["pred"]) if family == "romance" else __tok(done[j]["pred"]) for j in ids]
        golds = [by_id[j].target for j in ids]
        m = evaluate(preds, golds, phonetic)
        m["seconds_per_item"] = sum(done[j]["seconds"] for j in ids) / len(ids)
        _save_metric(out_dir, name, m | {"model": args.model, "mode": args.mode, "k": args.k, "n": len(ids)})
        print(name, m)

    elif args.task == "rerank":
        name = f"rerank_{mtag}_{Path(args.preds).parent.name}"
        path = out_dir / f"{name}.jsonl"
        done = load_done(path)
        ids = subset_ids(test, args.n, args.seed)
        model_preds = {}
        with open(args.preds, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                model_preds[d["id"]] = d
        rec = LLMReconstructor(train, family, model=args.model, k=5, mode="retrieval", seed=args.seed)
        with open(path, "a", encoding="utf-8") as f:
            for i, sid in enumerate(ids):
                if sid in done:
                    continue
                s = by_id[sid]
                cands = ["".join(c) for c in model_preds[sid]["cands"][: args.n_cands]]
                t0 = time.time()
                choice, raw = rerank(s, cands, family, args.model, rec.examples_for(s))
                d = {"id": sid, "gold": "".join(s.target), "model_pred": cands[0], "cands": cands, "pred": choice,
                     "raw": raw, "seconds": time.time() - t0}
                done[sid] = d
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 10 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {name}: {i + 1}/{len(ids)}", flush=True)
        golds = [by_id[j].target for j in ids]
        tok = (lambda x: list(x)) if family == "romance" else __tok
        m_model = evaluate([tok(done[j]["model_pred"]) for j in ids], golds, phonetic)
        m_llm = evaluate([tok(done[j]["pred"]) for j in ids], golds, phonetic)
        oracle = 100 * sum(any(c == "".join(g) for c in done[j]["cands"]) for j, g in zip(ids, golds)) / len(ids)
        changed = sum(done[j]["pred"] != done[j]["model_pred"] for j in ids)
        res = {"model_top1": m_model, "llm_rerank": m_llm, "oracle_acc": oracle, "changed": changed, "n": len(ids),
               "model": args.model}
        _save_metric(out_dir, name, res)
        print(name, json.dumps(res, indent=1))

    else:  # categorise
        name = f"categorise_{mtag}_{Path(args.preds).parent.name}" + ("" if args.prompt == "naive" else f"_{args.prompt}")
        path = out_dir / f"{name}.jsonl"
        done = load_done(path)
        errors = []
        with open(args.preds, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["pred"] != d["gold"]:
                    errors.append(d)
        rng = random.Random(args.seed)
        rng.shuffle(errors)
        errors = errors[: args.n]
        with open(path, "a", encoding="utf-8") as f:
            for i, d in enumerate(errors):
                if d["id"] in done:
                    continue
                s = by_id[d["id"]]
                pred, gold = "".join(d["pred"]), "".join(d["gold"])
                t0 = time.time()
                c = categorise(s, pred, gold, family, args.model, prompt=args.prompt)
                row = {"id": d["id"], "gold": gold, "pred": pred, "llm": c, "rule": rule_category(pred, gold),
                       "seconds": time.time() - t0}
                done[d["id"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 10 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {name}: {i + 1}/{len(errors)}", flush=True)
        rows = [done[d["id"]] for d in errors if d["id"] in done]
        from collections import Counter
        res = {"n": len(rows), "llm_categories": Counter(r["llm"]["category"] for r in rows),
               "rule_categories": Counter(r["rule"] for r in rows),
               "acceptable_pct": 100 * sum(r["llm"]["acceptable"] for r in rows) / max(1, len(rows)),
               "agreement_pct": 100 * sum(r["llm"]["category"] == r["rule"] for r in rows) / max(1, len(rows)),
               "model": args.model, "prompt": args.prompt}
        # the rule-based categories are recomputed here so that improvements of the rules apply retroactively
        for r in rows:
            r["rule"] = rule_category(r["pred"], r["gold"])
        res["rule_categories"] = Counter(r["rule"] for r in rows)
        res["agreement_pct"] = 100 * sum(r["llm"]["category"] == r["rule"] for r in rows) / max(1, len(rows))
        _save_metric(out_dir, name, res)
        print(name, json.dumps(res, indent=1, ensure_ascii=False))


def __tok(s):
    from protorec.data import tokenize_ipa
    return tokenize_ipa(s)


def _save_metric(out_dir, name, m):
    p = out_dir / "metrics.json"
    allm = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    allm[name] = m
    p.write_text(json.dumps(allm, indent=1, ensure_ascii=False, default=dict), encoding="utf-8")


if __name__ == "__main__":
    main()
