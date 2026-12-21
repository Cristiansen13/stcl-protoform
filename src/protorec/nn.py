"""Neural sequence-to-sequence reconstruction models.

Both models consume the concatenation of all available reflexes, each
introduced by a language tag and closed by a separator, with an additive
language embedding on every position (Meloni et al., 2021; Kim et al., 2023):

    <IT> t e s t a <sep> <FR> t ê t e <sep> <ES> t e s t a <sep>   ->  <bos> t e s t a <eos>

* GRUSeq2Seq         – bidirectional GRU encoder, GRU decoder with Luong
                       (general) attention and input feeding
* TransformerSeq2Seq – pre-norm Transformer encoder–decoder; source positions
                       restart at every reflex (Kim et al., 2023); the custom
                       decoder layer exposes the cross-attention weights used
                       for explainability

Optional articulatory-feature embeddings (PanPhon) can be added to the
learned token embeddings (``phon`` matrix of shape [V, 24]).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import CognateSet, Vocab


# --------------------------------------------------------------------------- #
# Device: CPU by default (every result of rounds 0-12); PROTOREC_DEVICE=cuda|auto
# or set_device() (train/scripts --device) moves models and batches to a GPU.
# --------------------------------------------------------------------------- #
def resolve_device(name: str | None) -> torch.device:
    name = (name or "cpu").lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


import os as _os
DEVICE = resolve_device(_os.environ.get("PROTOREC_DEVICE"))


def set_device(name: str | None) -> torch.device:
    global DEVICE
    DEVICE = resolve_device(name)
    return DEVICE


def get_device() -> torch.device:
    return DEVICE


def load_weights(model, path):
    """Load a state dict saved on any device and move the model to DEVICE."""
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.to(DEVICE)


# --------------------------------------------------------------------------- #
# Encoding cognate sets as tensors
# --------------------------------------------------------------------------- #
def encode_set(s: CognateSet, vocab: Vocab, langs: list[str], drop_langs=()):
    src, lang_ids, pos = [], [], []
    for lang in langs:
        if lang not in s.daughters or lang in drop_langs or not s.daughters[lang]:
            continue
        toks = [f"<{lang}>"] + list(s.daughters[lang]) + [Vocab.SEP]
        ids = vocab.encode(toks)
        src += ids
        lang_ids += [vocab.lang2id[lang]] * len(ids)
        pos += list(range(len(ids)))
    if not src:  # no usable reflex: feed a lone separator
        src, lang_ids, pos = [vocab.sep], [0], [0]
    tgt = [vocab.bos] + vocab.encode(s.target) + [vocab.eos]
    return src, lang_ids, pos, tgt


def collate(items, pad_id: int):
    B = len(items)
    S = max(len(x[0]) for x in items)
    T = max(len(x[3]) for x in items)
    src = torch.full((B, S), pad_id, dtype=torch.long)
    lang = torch.zeros((B, S), dtype=torch.long)
    pos = torch.zeros((B, S), dtype=torch.long)
    tgt = torch.full((B, T), pad_id, dtype=torch.long)
    for i, (s, l, p, t) in enumerate(items):
        src[i, :len(s)] = torch.tensor(s)
        lang[i, :len(l)] = torch.tensor(l)
        pos[i, :len(p)] = torch.tensor(p)
        tgt[i, :len(t)] = torch.tensor(t)
    batch = {"src": src, "lang": lang, "pos": pos, "tgt": tgt, "src_mask": src != pad_id}
    if DEVICE.type != "cpu":
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
    return batch


def panphon_matrix(vocab: Vocab) -> torch.Tensor:
    """Articulatory feature vectors (PanPhon, 24 features in {-1,0,1}) for
    every vocabulary token; zeros for special tokens, tones and unknown segments."""
    import panphon
    ft = panphon.FeatureTable()
    nfeat = len(ft.names)
    M = torch.zeros(len(vocab), nfeat)
    hits = 0
    for i, t in enumerate(vocab.itos):
        if t.startswith("<"):
            continue
        try:
            vecs = ft.word_to_vector_list(t, numeric=True)
        except Exception:
            vecs = []
        if len(vecs) >= 1:
            M[i] = torch.tensor(vecs, dtype=torch.float).mean(0)
            hits += 1
    M.hits = hits  # type: ignore[attr-defined]
    return M


class Embeddings(nn.Module):
    def __init__(self, vocab: Vocab, d: int, n_langs: int, dropout: float, phon: torch.Tensor | None = None):
        super().__init__()
        self.tok = nn.Embedding(len(vocab), d, padding_idx=vocab.pad)
        self.lang = nn.Embedding(n_langs, d)
        self.use_phon = phon is not None
        if self.use_phon:
            self.register_buffer("phon", phon)
            self.phon_proj = nn.Linear(phon.size(1), d, bias=False)
        self.drop = nn.Dropout(dropout)
        self.d = d

    def forward(self, ids: torch.Tensor, lang_ids: torch.Tensor | None = None, scale: bool = False):
        e = self.tok(ids)
        if self.use_phon:
            e = e + self.phon_proj(self.phon[ids])
        if scale:
            e = e * math.sqrt(self.d)
        if lang_ids is not None:
            e = e + self.lang(lang_ids)
        return self.drop(e)


def sinusoid(max_len: int, d: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe


# --------------------------------------------------------------------------- #
# GRU encoder–decoder with attention
# --------------------------------------------------------------------------- #
class GRUSeq2Seq(nn.Module):
    name = "gru"

    def __init__(self, vocab: Vocab, n_langs: int, d_emb: int = 128, hidden: int = 256, layers: int = 1,
                 dropout: float = 0.2, phon: torch.Tensor | None = None, bidirectional: bool = True,
                 copy: bool = False, **_):
        super().__init__()
        self.vocab = vocab
        self.emb = Embeddings(vocab, d_emb, n_langs, dropout, phon)
        # pointer-generator copy mechanism (See et al., 2017): the output distribution is a mixture of the
        # vocabulary softmax and the attention distribution over the (copyable) source characters
        self.copy = copy
        if copy:
            self.p_gen = nn.Linear(2 * hidden + d_emb, 1)
            self.register_buffer("copyable", torch.tensor([not t.startswith("<") for t in vocab.itos]))
        self.hidden, self.layers, self.bi = hidden, layers, bidirectional
        self.encoder = nn.GRU(d_emb, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                              dropout=dropout if layers > 1 else 0.0)
        enc_out = hidden * (2 if bidirectional else 1)
        self.bridge = nn.Linear(enc_out, hidden)
        self.enc_proj = nn.Linear(enc_out, hidden, bias=False)
        self.decoder = nn.GRU(d_emb + hidden, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        self.attn_W = nn.Linear(hidden, hidden, bias=False)
        self.comb = nn.Linear(2 * hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, len(vocab))

    # ---- encoder
    def encode(self, batch):
        src, lang, mask = batch["src"], batch["lang"], batch["src_mask"]
        B = src.size(0)
        e = self.emb(src, lang)
        lengths = mask.sum(1).clamp(min=1)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.encoder(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        if self.bi:
            h = h.view(self.layers, 2, B, self.hidden)
            h = torch.cat([h[:, 0], h[:, 1]], -1)
        h = torch.tanh(self.bridge(h))                       # [layers, B, hidden]
        keys = self.enc_proj(out)                            # [B, S, hidden]
        mem = {"keys": keys, "mask": mask, "h": h}
        if self.copy:
            mem["src"] = src
            mem["copy_mask"] = mask & self.copyable[src]
        return mem

    def init_state(self, memory):
        B = memory["keys"].size(0)
        feed = memory["keys"].new_zeros(B, self.hidden)
        return {"h": memory["h"].contiguous(), "feed": feed}

    def step(self, memory, state, y_prev: torch.Tensor):
        """One decoding step. y_prev: [B] previous tokens. Returns log-probs [B,V], new state, attention [B,S]."""
        e = self.emb(y_prev.unsqueeze(1))                    # [B,1,d]
        x = torch.cat([e, state["feed"].unsqueeze(1)], -1)
        o, h = self.decoder(x, state["h"])                   # o [B,1,H]
        q = self.attn_W(o)                                   # [B,1,H]
        scores = torch.bmm(q, memory["keys"].transpose(1, 2)).squeeze(1)
        scores = scores.masked_fill(~memory["mask"], -1e9)
        a = F.softmax(scores, -1)                            # [B,S]
        ctx = torch.bmm(a.unsqueeze(1), memory["keys"]).squeeze(1)
        feed = torch.tanh(self.comb(torch.cat([o.squeeze(1), ctx], -1)))
        logits = self.out(self.drop(feed))
        if self.copy:
            p_vocab = F.softmax(logits, -1)
            a_copy = a * memory["copy_mask"]
            a_copy = a_copy / a_copy.sum(-1, keepdim=True).clamp(min=1e-9)
            p_copy = torch.zeros_like(p_vocab).scatter_add_(1, memory["src"], a_copy)
            p_gen = torch.sigmoid(self.p_gen(torch.cat([o.squeeze(1), ctx, e.squeeze(1)], -1)))   # [B,1]
            p = p_gen * p_vocab + (1.0 - p_gen) * p_copy
            return torch.log(p + 1e-9), {"h": h, "feed": feed}, a
        return F.log_softmax(logits, -1), {"h": h, "feed": feed}, a

    @staticmethod
    def reorder(state, idx):
        return {"h": state["h"][:, idx], "feed": state["feed"][idx]}

    @staticmethod
    def expand_memory(memory, k):
        out = {"keys": memory["keys"].repeat_interleave(k, 0), "mask": memory["mask"].repeat_interleave(k, 0),
               "h": memory["h"].repeat_interleave(k, 1)}
        for key in ("src", "copy_mask"):
            if key in memory:
                out[key] = memory[key].repeat_interleave(k, 0)
        return out

    def forward(self, batch):
        """Teacher-forced log-probs [B, T-1, V] for tgt[:, 1:]."""
        memory = self.encode(batch)
        state = self.init_state(memory)
        tgt = batch["tgt"]
        outs = []
        for t in range(tgt.size(1) - 1):
            lp, state, _ = self.step(memory, state, tgt[:, t])
            outs.append(lp)
        return torch.stack(outs, 1)


# --------------------------------------------------------------------------- #
# Transformer encoder–decoder
# --------------------------------------------------------------------------- #
class DecoderLayer(nn.Module):
    def __init__(self, d: int, nhead: int, ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, causal_mask, tgt_pad_mask, mem_pad_mask, need_weights=False):
        h = self.n1(x)
        h, _ = self.self_attn(h, h, h, attn_mask=causal_mask, key_padding_mask=tgt_pad_mask, need_weights=False)
        x = x + self.drop(h)
        h = self.n2(x)
        h, w = self.cross_attn(h, memory, memory, key_padding_mask=mem_pad_mask, need_weights=need_weights,
                               average_attn_weights=True)
        x = x + self.drop(h)
        x = x + self.drop(self.ff(self.n3(x)))
        return x, w


class TransformerSeq2Seq(nn.Module):
    name = "transformer"

    def __init__(self, vocab: Vocab, n_langs: int, d_model: int = 128, nhead: int = 8, enc_layers: int = 3,
                 dec_layers: int = 3, ff: int = 256, dropout: float = 0.2, phon: torch.Tensor | None = None,
                 max_len: int = 256, **_):
        super().__init__()
        self.vocab = vocab
        self.d = d_model
        self.emb = Embeddings(vocab, d_model, n_langs, dropout, phon)
        self.register_buffer("pe", sinusoid(max_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, nhead, ff, dropout) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, len(vocab))

    def encode(self, batch):
        src, lang, pos, mask = batch["src"], batch["lang"], batch["pos"], batch["src_mask"]
        x = self.emb(src, lang, scale=True) + self.pe[pos]
        mem = self.encoder(x, src_key_padding_mask=~mask)
        mem = self.enc_norm(mem)
        return {"mem": mem, "mask": mask}

    def decode(self, memory, tgt_in, need_weights=False):
        T = tgt_in.size(1)
        pos = torch.arange(T, device=tgt_in.device).unsqueeze(0).expand_as(tgt_in)
        x = self.emb(tgt_in, None, scale=True) + self.pe[pos]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        tgt_pad = tgt_in == self.vocab.pad
        attn = []
        for layer in self.dec_layers:
            x, w = layer(x, memory["mem"], causal, tgt_pad, ~memory["mask"], need_weights)
            if need_weights:
                attn.append(w)
        x = self.dec_norm(x)
        return self.out(x), attn

    def forward(self, batch):
        memory = self.encode(batch)
        logits, _ = self.decode(memory, batch["tgt"][:, :-1])
        return F.log_softmax(logits, -1)

    # ---- incremental interface (prefix re-decoding; sequences are short)
    def init_state(self, memory):
        B = memory["mem"].size(0)
        return {"prefix": torch.full((B, 0), self.vocab.pad, dtype=torch.long, device=memory["mem"].device)}

    def step(self, memory, state, y_prev):
        prefix = torch.cat([state["prefix"], y_prev.unsqueeze(1)], 1)
        logits, attn = self.decode(memory, prefix, need_weights=True)
        lp = F.log_softmax(logits[:, -1], -1)
        a = attn[-1][:, -1] if attn else None               # last layer, last position: [B,S]
        return lp, {"prefix": prefix}, a

    @staticmethod
    def reorder(state, idx):
        return {"prefix": state["prefix"][idx]}

    @staticmethod
    def expand_memory(memory, k):
        return {"mem": memory["mem"].repeat_interleave(k, 0), "mask": memory["mask"].repeat_interleave(k, 0)}


MODELS = {"gru": GRUSeq2Seq, "transformer": TransformerSeq2Seq}


class EnsembleModel:
    """Decoding-time ensemble of models that share a vocabulary (e.g. several seeds): at every step the
    member log-probabilities are averaged (``mode='logprob'``, a product of experts) or the probabilities
    are averaged (``mode='prob'``).  Exposes the incremental interface used by greedy_decode/beam_search."""

    def __init__(self, models, mode: str = "logprob"):
        assert models and all(m.vocab.itos == models[0].vocab.itos for m in models), "members must share the vocabulary"
        self.models, self.mode, self.vocab = list(models), mode, models[0].vocab

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def encode(self, batch):
        return [m.encode(batch) for m in self.models]

    def init_state(self, memory):
        return [m.init_state(mem) for m, mem in zip(self.models, memory)]

    def step(self, memory, state, y_prev):
        lps, states, att = [], [], None
        for m, mem, st in zip(self.models, memory, state):
            lp, st, a = m.step(mem, st, y_prev)
            lps.append(lp)
            states.append(st)
            att = a if att is None else att
        stack = torch.stack(lps)
        if self.mode == "prob":
            lp = torch.logsumexp(stack, 0) - math.log(len(lps))
        else:
            lp = stack.mean(0)
        return lp, states, att

    def reorder(self, state, idx):
        return [m.reorder(st, idx) for m, st in zip(self.models, state)]

    def expand_memory(self, memory, k):
        return [m.expand_memory(mem, k) for m, mem in zip(self.models, memory)]


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
@torch.no_grad()
def greedy_decode(model, batch, max_len: int = 40):
    """Batched greedy decoding. Returns list of token-id lists and attention [B,T,S]."""
    model.eval()
    memory = model.encode(batch)
    state = model.init_state(memory)
    B = batch["src"].size(0)
    dev = batch["src"].device
    y = torch.full((B,), model.vocab.bos, dtype=torch.long, device=dev)
    outs, attns = [], []
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for _ in range(max_len):
        lp, state, a = model.step(memory, state, y)
        y = lp.argmax(-1)
        outs.append(y)
        if a is not None:
            attns.append(a)
        done |= y == model.vocab.eos
        if done.all():
            break
    ids = torch.stack(outs, 1).tolist()
    att = torch.stack(attns, 1).cpu() if attns else None
    return ids, att


@torch.no_grad()
def beam_search(model, batch, beam: int = 5, max_len: int = 40, alpha: float = 0.0, n_best: int | None = None):
    """Beam search for a batch of size 1. Returns a list of (token-ids, score) sorted best-first.
    alpha: length-normalisation exponent (0 = raw log-probability sum)."""
    model.eval()
    assert batch["src"].size(0) == 1
    vocab = model.vocab
    memory = model.expand_memory(model.encode(batch), beam)
    state = model.init_state(memory)
    dev = batch["src"].device
    y = torch.full((beam,), vocab.bos, dtype=torch.long, device=dev)
    scores = torch.full((beam,), float("-inf"), device=dev)
    scores[0] = 0.0
    seqs = [[] for _ in range(beam)]
    finished: list[tuple[list[int], float]] = []
    V = len(vocab)
    for t in range(max_len):
        lp, state, _ = model.step(memory, state, y)          # [beam, V]
        total = scores.unsqueeze(1) + lp                     # [beam, V]
        flat = total.view(-1)
        top_s, top_i = flat.topk(min(2 * beam, flat.numel()))
        new_y, new_scores, new_seqs, src_idx = [], [], [], []
        for s, i in zip(top_s.tolist(), top_i.tolist()):
            b, tok = divmod(i, V)
            if s == float("-inf"):
                continue
            if tok == vocab.eos:
                L = len(seqs[b]) + 1
                finished.append((seqs[b], s / (L ** alpha)))
                continue
            new_y.append(tok)
            new_scores.append(s)
            new_seqs.append(seqs[b] + [tok])
            src_idx.append(b)
            if len(new_y) == beam:
                break
        if not new_y:
            break
        # pad the beam if fewer than `beam` live hypotheses remain
        while len(new_y) < beam:
            new_y.append(vocab.pad)
            new_scores.append(float("-inf"))
            new_seqs.append([])
            src_idx.append(0)
        idx = torch.tensor(src_idx, device=dev)
        state = model.reorder(state, idx)
        y = torch.tensor(new_y, device=dev)
        scores = torch.tensor(new_scores, device=dev)
        seqs = new_seqs
        if len(finished) >= beam and max(f[1] for f in finished) > scores.max().item():
            break
    if not finished:
        finished = [(seqs[i], scores[i].item()) for i in range(beam) if scores[i] > float("-inf")]
    finished.sort(key=lambda x: -x[1])
    # de-duplicate
    seen, out = set(), []
    for ids, sc in finished:
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        out.append((ids, sc))
    return out[: (n_best or beam)]
