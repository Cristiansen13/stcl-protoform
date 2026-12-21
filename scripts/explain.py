"""Explainability figures for trained neural models:

* cross-attention heat-maps (which reflex characters the decoder attends to
  while emitting each proto-form character),
* hierarchical clustering of the learned language embeddings (does the model
  rediscover the phylogeny?),
* hierarchical clustering of the learned token embeddings (vowels vs
  consonants, as in Meloni et al., 2021).

    python scripts/explain.py --run results/protorom/transformer_s0 --examples 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "paper" / "figures"

from protorec.data import DATASETS, Vocab, read_splits  # noqa: E402
from protorec.nn import MODELS, collate, encode_set, greedy_decode, load_weights, panphon_matrix  # noqa: E402

plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "savefig.bbox": "tight",
                     # fallback fonts so that IPA and the CJK tone tokens of Middle Chinese render
                     "font.family": ["DejaVu Sans", "Microsoft YaHei", "SimSun"]})


def load_run(run: Path):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    vocab = Vocab.load(run / "vocab.json")
    langs = cfg["langs"]
    vocab.langs = langs
    vocab.lang2id = {l: i for i, l in enumerate(langs)}
    phon = panphon_matrix(vocab) if cfg.get("phon") else None
    Model = MODELS[cfg["model"]]
    model = Model(vocab, len(langs), d_emb=cfg["d_model"], hidden=cfg["hidden"], layers=cfg["layers"],
                  d_model=cfg["d_model"], nhead=cfg["heads"], enc_layers=cfg["layers"], dec_layers=cfg["layers"],
                  ff=cfg["ff"], dropout=cfg["dropout"], phon=phon, copy=cfg.get("copy", False))
    load_weights(model, run / "model.pt")
    model.eval()
    return cfg, vocab, langs, model


def attention_figure(run: Path, n_examples: int, out: Path, only_correct: bool = True):
    cfg, vocab, langs, model = load_run(run)
    test = read_splits(cfg["dataset"])["test"]
    shown = 0
    fig, axes = plt.subplots(1, n_examples, figsize=(3.4 * n_examples, 3.2))
    if n_examples == 1:
        axes = [axes]
    for s in test:
        if len(s.daughters) < 3:
            continue
        enc = encode_set(s, vocab, langs)
        batch = collate([enc], vocab.pad)
        ids, att = greedy_decode(model, batch)
        pred = vocab.decode(ids[0])
        if only_correct and pred != s.target:
            continue
        T = len(pred) + 1
        A = att[0, :T, :].numpy()                     # [T, S]
        src_toks = [vocab.itos[i] for i in enc[0]]
        src_toks = [t.replace("<sep>", "|") for t in src_toks]
        ax = axes[shown]
        ax.imshow(A, aspect="auto", cmap="Blues")
        ax.set_xticks(range(len(src_toks)))
        ax.set_xticklabels(src_toks, rotation=90, fontsize=6)
        ax.set_yticks(range(T))
        ax.set_yticklabels(pred + ["<eos>"], fontsize=7)
        ax.set_title("".join(s.target), fontsize=8)
        shown += 1
        if shown == n_examples:
            break
    fig.suptitle(f"{cfg['model']} cross-attention ({cfg['dataset']})", fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def language_dendrogram(run: Path, ax):
    from scipy.cluster.hierarchy import dendrogram, linkage
    cfg, vocab, langs, model = load_run(run)
    E = model.emb.lang.weight.detach().cpu().numpy()
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    Z = linkage(E, method="average", metric="cosine")
    dendrogram(Z, labels=langs, ax=ax, leaf_font_size=7, leaf_rotation=45 if len(langs) > 6 else 0)
    ax.set_title(f"{cfg['model']} language embeddings ({cfg['dataset']})", fontsize=8)
    ax.set_ylabel("cosine distance")


def token_dendrogram(run: Path, ax, max_tokens: int = 40):
    from scipy.cluster.hierarchy import dendrogram, linkage
    cfg, vocab, langs, model = load_run(run)
    from collections import Counter
    freq = Counter()
    for s in read_splits(cfg["dataset"])["train"]:
        freq.update(s.target)
        for d in s.daughters.values():
            freq.update(d)
    toks = [t for t, _ in freq.most_common() if t in vocab.stoi and not t.startswith("<")][:max_tokens]
    ids = [vocab.stoi[t] for t in toks]
    E = model.emb.tok.weight.detach().cpu().numpy()[ids]
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    Z = linkage(E, method="average", metric="cosine")
    import unicodedata
    vowels = set("aeiouyæɑɐɛɔəɪʊɨɯøœɤɵʌɒ")

    def is_vowel(t):
        base = unicodedata.normalize("NFD", t)[0].lower()
        return base in vowels

    dendrogram(Z, labels=toks, ax=ax, leaf_font_size=7, leaf_rotation=90)
    for lbl in ax.get_xmajorticklabels():
        if lbl.get_text() and is_vowel(lbl.get_text()):
            lbl.set_color("#C44E52")
    ax.set_title(f"{cfg['model']} token embeddings ({cfg['dataset']}); vowels in red", fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/protorom/transformer_s0")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    tag = a.tag or f"{run.parent.name}_{run.name}"
    FIG.mkdir(parents=True, exist_ok=True)
    attention_figure(run, a.examples, FIG / f"attention_{tag}.pdf")
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [1, 2.2]})
    language_dendrogram(run, axes[0])
    token_dendrogram(run, axes[1])
    fig.savefig(FIG / f"embeddings_{tag}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"attention_{tag}.pdf", FIG / f"embeddings_{tag}.pdf")


if __name__ == "__main__":
    main()
