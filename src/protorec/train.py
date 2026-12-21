"""Train and evaluate a neural reconstruction model.

Example:
    python -m protorec.train --dataset protorom --model transformer --out results/protorom/transformer_s0
    python -m protorec.train --dataset wikihan --model gru --phon --seed 1

Outputs in --out: config.json, log.csv (per-epoch), metrics.json (dev/test),
predictions_{dev,test}.jsonl (gold, prediction, n-best candidates),
ablation.json (leave-one-language-out, if --ablate), model.pt, vocab.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import DATASETS, CognateSet, Vocab, read_split, read_splits
from .metrics import evaluate
from .nn import MODELS, beam_search, collate, encode_set, greedy_decode, get_device, load_weights, panphon_matrix, set_device

import os as _os
if _os.environ.get("PROTOREC_THREADS"):
    torch.set_num_threads(int(_os.environ["PROTOREC_THREADS"]))


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


def augment_set(s: CognateSet, p_drop: float, rng: random.Random) -> CognateSet:
    """Stochastic cognate-set augmentation (cf. the Pi-model noise of Lu et al., 2024): the
    reflexes are presented in random order and, when at least two are available, each reflex
    is dropped with probability p_drop (at least one is always kept)."""
    langs = list(s.daughters)
    rng.shuffle(langs)
    if len(langs) > 1:
        kept = [l for l in langs if rng.random() >= p_drop]
        if not kept:
            kept = [langs[0]]
        langs = kept
    return CognateSet(id=s.id, target=s.target, daughters={l: s.daughters[l] for l in langs}, meta=s.meta)


def make_batches(sets: list[CognateSet], vocab: Vocab, langs: list[str], batch_size: int, shuffle: bool,
                 drop_langs=(), augment: float = 0.0, rng: random.Random | None = None):
    if augment > 0 and shuffle:
        rng = rng or random.Random(0)
        sets = [augment_set(s, augment, rng) for s in sets]
        # a shuffled reflex order is realised by encoding in the order of the (shuffled) dict
        enc = [encode_set(s, vocab, list(s.daughters), drop_langs) for s in sets]
    else:
        enc = [encode_set(s, vocab, langs, drop_langs) for s in sets]
    idx = list(range(len(enc)))
    if shuffle:
        # bucketed batching: shuffle, sort by length inside pools of 50 batches, then shuffle the
        # batches -> little padding, still random (reduces CPU time by ~30%)
        random.shuffle(idx)
        pool = batch_size * 50
        batches = []
        for i in range(0, len(idx), pool):
            chunk = sorted(idx[i:i + pool], key=lambda j: len(enc[j][0]))
            batches += [chunk[k:k + batch_size] for k in range(0, len(chunk), batch_size)]
        random.shuffle(batches)
    else:  # sort by length for efficient batching
        idx.sort(key=lambda i: len(enc[i][0]))
        batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    for chunk in batches:
        yield chunk, collate([enc[j] for j in chunk], vocab.pad)


def predict_greedy(model, sets, vocab, langs, batch_size=128, drop_langs=(), max_len=40):
    preds = [None] * len(sets)
    for chunk, batch in make_batches(sets, vocab, langs, batch_size, shuffle=False, drop_langs=drop_langs):
        ids, _ = greedy_decode(model, batch, max_len=max_len)
        for j, out in zip(chunk, ids):
            preds[j] = vocab.decode(out)
    return preds


def predict_beam(model, sets, vocab, langs, beam=5, max_len=40, alpha=0.0):
    preds, cands, scores = [], [], []
    for s in sets:
        batch = collate([encode_set(s, vocab, langs)], vocab.pad)
        hyps = beam_search(model, batch, beam=beam, max_len=max_len, alpha=alpha)
        decoded = [vocab.decode(h) for h, _ in hyps]
        preds.append(decoded[0] if decoded else [])
        cands.append(decoded)
        scores.append([sc for _, sc in hyps])
    return preds, cands, scores


def lr_at(step: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    return base * (warmup / (step + 1)) ** 0.5


def train(args):
    if getattr(args, "device", None):
        print("device:", set_device(args.device))
    set_seed(args.seed)
    info = DATASETS[args.dataset]
    langs = info["langs"]
    phonetic = info["phonetic"]
    splits = read_splits(args.dataset)
    if args.limit:
        splits["train"] = splits["train"][: args.limit]
    if args.extra_train:  # additional training-only data (e.g. the single-reflex rows of ProtoRom)
        for name in args.extra_train.split(","):
            extra = read_split(name, "train")
            print(f"adding {len(extra)} extra training sets from {name}")
            splits["train"] = splits["train"] + extra
    if args.task == "reflex":
        # reflex prediction (proto -> daughter, Lu et al. 2024): one example per reflex, the target
        # language tag prepended to the proto-form (source = <L> proto <sep>, target = reflex in L)
        for sp in splits:
            splits[sp] = [CognateSet(id=f"{s.id}:{l}", target=list(d), daughters={l: list(s.target)},
                                     meta={"lang": l}) for s in splits[sp] for l, d in s.daughters.items() if d]
        print("reflex-prediction examples:", {sp: len(v) for sp, v in splits.items()})
    vocab = Vocab.build(splits["train"], langs)
    phon = panphon_matrix(vocab) if args.phon else None
    if phon is not None:
        print(f"PanPhon features for {phon.hits}/{len(vocab)} tokens")
    Model = MODELS[args.model]
    model = Model(vocab, len(langs), d_emb=args.d_model, hidden=args.hidden, layers=args.layers,
                  d_model=args.d_model, nhead=args.heads, enc_layers=args.layers, dec_layers=args.layers,
                  ff=args.ff, dropout=args.dropout, phon=phon, copy=args.copy)
    model.to(get_device())
    n_params = sum(p.numel() for p in model.parameters())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:  # re-decode an existing model (e.g. with another beam size / length penalty)
        vocab = Vocab.load(out / "vocab.json")
        vocab.langs, vocab.lang2id = langs, {l: i for i, l in enumerate(langs)}
        model = Model(vocab, len(langs), d_emb=args.d_model, hidden=args.hidden, layers=args.layers,
                      d_model=args.d_model, nhead=args.heads, enc_layers=args.layers, dec_layers=args.layers,
                      ff=args.ff, dropout=args.dropout, phon=panphon_matrix(vocab) if args.phon else None,
                      copy=args.copy)
        load_weights(model, out / "model.pt")
        results = {"eval_only": True}
        for split in ("dev", "test"):
            sets = splits[split]
            preds, cands, scores = predict_beam(model, sets, vocab, langs, beam=args.beam, alpha=args.alpha)
            results[split] = evaluate(preds, [s.target for s in sets], phonetic=phonetic, candidates=cands)
            tag = f"beam{args.beam}_alpha{args.alpha:g}"
            with open(out / f"predictions_{split}_{tag}.jsonl", "w", encoding="utf-8") as f:
                for s, p, c, sc in zip(sets, preds, cands, scores):
                    f.write(json.dumps({"id": s.id, "gold": s.target, "pred": p, "cands": c, "scores": sc,
                                        "daughters": s.daughters}, ensure_ascii=False) + "\n")
            print(split, tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[split].items()})
        (out / f"metrics_beam{args.beam}_alpha{args.alpha:g}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        return results
    if args.init:  # continue training from a checkpoint (second training stage under the CPU budget)
        load_weights(model, args.init)
        print("initialised weights from", args.init)
    vocab.save(out / "vocab.json")
    cfg = vars(args) | {"n_params": n_params, "vocab_size": len(vocab), "langs": langs}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"{args.model} on {args.dataset}: {n_params:,} params, vocab {len(vocab)}, "
          f"train {len(splits['train'])}, dev {len(splits['dev'])}, test {len(splits['test'])}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay)
    steps_per_epoch = (len(splits["train"]) + args.batch - 1) // args.batch
    warmup = args.warmup_epochs * steps_per_epoch
    step = 0
    best = {"ped": float("inf"), "acc": -1.0, "epoch": -1}
    bad_epochs = 0
    log = open(out / "log.csv", "w", newline="", encoding="utf-8")
    logw = csv.writer(log)
    logw.writerow(["epoch", "train_loss", "dev_acc", "dev_ped", "dev_ned", "lr", "seconds"])
    t_start = time.time()
    aug_rng = random.Random(args.seed + 1000)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tot, n_tok = 0.0, 0
        for _, batch in make_batches(splits["train"], vocab, langs, args.batch, shuffle=True,
                                     augment=args.augment, rng=aug_rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, args.lr)
            lp = model(batch)                                    # [B,T-1,V]
            gold = batch["tgt"][:, 1:]
            # models return log-probs; cross_entropy re-applies log_softmax (idempotent) and
            # supports label smoothing
            loss = F.cross_entropy(lp.reshape(-1, lp.size(-1)), gold.reshape(-1), ignore_index=vocab.pad,
                                   label_smoothing=args.label_smoothing)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            n = (gold != vocab.pad).sum().item()
            tot += loss.item() * n
            n_tok += n
        preds = predict_greedy(model, splits["dev"], vocab, langs)
        m = evaluate(preds, [s.target for s in splits["dev"]])
        secs = time.time() - t0
        lr_now = opt.param_groups[0]["lr"]
        logw.writerow([epoch, f"{tot / max(1, n_tok):.4f}", f"{m['acc']:.2f}", f"{m['ped']:.4f}", f"{m['ned']:.4f}",
                       f"{lr_now:.2e}", f"{secs:.0f}"])
        log.flush()
        improved = (m["ped"] < best["ped"]) or (m["ped"] == best["ped"] and m["acc"] > best["acc"])
        print(f"ep {epoch:3d} loss {tot / max(1, n_tok):.4f} dev acc {m['acc']:.2f} ped {m['ped']:.4f} "
              f"lr {lr_now:.1e} {secs:.0f}s{' *' if improved else ''}", flush=True)
        if improved:
            best = {"ped": m["ped"], "acc": m["acc"], "epoch": epoch}
            torch.save(model.state_dict(), out / "model.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break
    log.close()
    train_seconds = time.time() - t_start

    # ------------------------------------------------------------- final eval
    load_weights(model, out / "model.pt")
    results = {"best_epoch": best["epoch"], "train_seconds": train_seconds, "n_params": n_params}
    for split in ("dev", "test"):
        sets = splits[split]
        golds = [s.target for s in sets]
        t0 = time.time()
        if args.beam > 1:
            preds, cands, scores = predict_beam(model, sets, vocab, langs, beam=args.beam, alpha=args.alpha)
        else:
            preds = predict_greedy(model, sets, vocab, langs)
            cands, scores = [[p] for p in preds], [[0.0] for _ in preds]
        results[split] = evaluate(preds, golds, phonetic=phonetic, candidates=cands)
        results[split]["decode_seconds"] = time.time() - t0
        with open(out / f"predictions_{split}.jsonl", "w", encoding="utf-8") as f:
            for s, p, c, sc in zip(sets, preds, cands, scores):
                f.write(json.dumps({"id": s.id, "gold": s.target, "pred": p, "cands": c, "scores": sc,
                                    "daughters": s.daughters}, ensure_ascii=False) + "\n")
        print(split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[split].items()})
    if args.ablate:
        abl = {}
        test = [s for s in splits["test"] if len(s.daughters) >= 2]
        golds = [s.target for s in test]
        abl["none"] = evaluate(predict_greedy(model, test, vocab, langs), golds, phonetic=phonetic)
        for lang in langs:
            sub = [s for s in test if lang in s.daughters]
            if not sub:
                continue
            g = [s.target for s in sub]
            with_l = evaluate(predict_greedy(model, sub, vocab, langs), g, phonetic=phonetic)
            without = evaluate(predict_greedy(model, sub, vocab, langs, drop_langs=(lang,)), g, phonetic=phonetic)
            abl[lang] = {"n": len(sub), "with": with_l, "without": without}
            print(f"ablate {lang}: n={len(sub)} acc {with_l['acc']:.2f} -> {without['acc']:.2f}")
        results["ablation"] = abl
        (out / "ablation.json").write_text(json.dumps(abl, indent=1), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="protorom", choices=list(DATASETS))
    p.add_argument("--model", default="transformer", choices=list(MODELS))
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None,
                   help="cpu (default, or PROTOREC_DEVICE), cuda, cuda:N or auto")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--phon", action="store_true", help="add PanPhon articulatory-feature embeddings")
    p.add_argument("--copy", action="store_true", help="GRU: pointer-generator copy mechanism over the source characters")
    p.add_argument("--ablate", action="store_true", help="leave-one-language-out evaluation on test")
    p.add_argument("--limit", type=int, default=0, help="limit training sets (smoke tests)")
    p.add_argument("--init", default=None, help="model.pt to initialise the weights from (continued training)")
    p.add_argument("--augment", type=float, default=0.0,
                   help="training-time augmentation: shuffle reflex order and drop each reflex with this probability")
    p.add_argument("--extra_train", default="", help="comma-separated extra training-only datasets")
    p.add_argument("--eval_only", action="store_true", help="only re-decode the model saved in --out")
    p.add_argument("--task", default="reconstruct", choices=["reconstruct", "reflex"],
                   help="reconstruct (daughters -> proto) or reflex prediction (proto -> one daughter)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.out is None:
        tag = f"{args.model}{'_phon' if args.phon else ''}_s{args.seed}"
        args.out = f"results/{args.dataset}/{tag}"
    return train(args)


if __name__ == "__main__":
    main()
