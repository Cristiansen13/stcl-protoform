"""Sequence alignment utilities: Needleman–Wunsch pairwise alignment and a
centre-star multiple sequence alignment used by the classical baselines and
by the feature extraction of the CRF model.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

GAP = "\x00"   # sentinel that never occurs in the data ('-' is a real token in some lemmas)


def nw_align(a: Sequence[str], b: Sequence[str], sim: Callable[[str, str], float] | None = None,
             gap: float = -1.0) -> tuple[list[str], list[str], float]:
    """Global alignment of token sequences a and b.

    Returns the two gapped sequences (same length) and the alignment score.
    Default similarity: +1 for identical tokens, -1 otherwise.
    """
    if sim is None:
        def sim(x, y):
            return 1.0 if x == y else -1.0
    n, m = len(a), len(b)
    # score and traceback matrices
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    T = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up (gap in b), 2 left (gap in a)
    for i in range(1, n + 1):
        S[i][0] = i * gap
        T[i][0] = 1
    for j in range(1, m + 1):
        S[0][j] = j * gap
        T[0][j] = 2
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            d = S[i - 1][j - 1] + sim(ai, b[j - 1])
            u = S[i - 1][j] + gap
            l = S[i][j - 1] + gap
            if d >= u and d >= l:
                S[i][j], T[i][j] = d, 0
            elif u >= l:
                S[i][j], T[i][j] = u, 1
            else:
                S[i][j], T[i][j] = l, 2
    ra, rb = [], []
    i, j = n, m
    while i > 0 or j > 0:
        t = T[i][j]
        if t == 0:
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif t == 1:
            ra.append(a[i - 1]); rb.append(GAP); i -= 1
        else:
            ra.append(GAP); rb.append(b[j - 1]); j -= 1
    return ra[::-1], rb[::-1], S[n][m]


def center_star_msa(seqs: list[Sequence[str]], sim=None, gap: float = -1.0) -> list[list[str]]:
    """Centre-star progressive multiple alignment.

    The centre is the sequence with the highest summed pairwise alignment score
    (the most 'central' word of the cognate set).  Every other sequence is
    aligned to the centre and the pairwise alignments are merged by inserting
    gap columns where needed.
    """
    if len(seqs) == 1:
        return [list(seqs[0])]
    k = len(seqs)
    scores = [0.0] * k
    for i in range(k):
        for j in range(i + 1, k):
            s = nw_align(seqs[i], seqs[j], sim, gap)[2]
            scores[i] += s
            scores[j] += s
    c = max(range(k), key=lambda i: (scores[i], len(seqs[i])))
    center = list(seqs[c])
    # master alignment: list of columns, each column is list over rows
    msa = [[tok] for tok in center]   # rows: centre first, others appended later
    order = [c]
    for i in range(k):
        if i == c:
            continue
        ca, sa, _ = nw_align([col[0] for col in msa if col[0] != GAP] and center, list(seqs[i]), sim, gap)
        # map aligned centre (with gaps) onto current msa columns
        new_cols = []
        p = 0  # pointer into msa columns (which correspond to centre tokens / gap columns)
        # Build an index of msa columns that correspond to actual centre tokens
        centre_cols = [idx for idx, col in enumerate(msa) if col[0] != GAP]
        cc = 0  # pointer into centre_cols
        col_ptr = 0
        for x, y in zip(ca, sa):
            if x == GAP:
                # new gap column for the centre (and all previous rows)
                new_cols.append([GAP] * len(order) + [y])
            else:
                # advance to the msa column of this centre token, copying any
                # intermediate gap columns (gaps for the new row)
                target = centre_cols[cc]
                while col_ptr < target:
                    new_cols.append(msa[col_ptr] + [GAP])
                    col_ptr += 1
                new_cols.append(msa[col_ptr] + [y])
                col_ptr += 1
                cc += 1
        while col_ptr < len(msa):
            new_cols.append(msa[col_ptr] + [GAP])
            col_ptr += 1
        msa = new_cols
        order.append(i)
    # reorder rows back to the input order
    rows = [[col[r] for col in msa] for r in range(k)]
    out = [None] * k
    for r, i in enumerate(order):
        out[i] = rows[r]
    return out


def msa_majority(rows: list[list[str]], keep_gap_if_majority: bool = True) -> list[str]:
    """Column-wise majority vote over an MSA (the 'majority constituent' baseline)."""
    out = []
    ncol = len(rows[0])
    for j in range(ncol):
        col = [r[j] for r in rows]
        counts = {}
        for t in col:
            counts[t] = counts.get(t, 0) + 1
        best = max(counts.items(), key=lambda kv: (kv[1], kv[0] != GAP))[0]
        if best == GAP:
            if keep_gap_if_majority:
                continue
            non_gap = {t: c for t, c in counts.items() if t != GAP}
            if not non_gap:
                continue
            best = max(non_gap.items(), key=lambda kv: kv[1])[0]
        out.append(best)
    return out


def align_labels(daughter: Sequence[str], proto: Sequence[str], sim=None) -> list[str]:
    """Produce one label per daughter token describing the aligned protoform
    material (used for sequence labelling à la Ciobanu & Dinu 2018).

    Each daughter token is labelled with the protoform token aligned to it;
    a deletion gets the empty label ''; protoform tokens inserted before any
    daughter token are attached to the next daughter token's label, and
    insertions after the last token to the last token.
    """
    da, pa, _ = nw_align(list(daughter), list(proto), sim)
    labels: list[str] = []
    pending = ""
    for x, y in zip(da, pa):
        if x == GAP:
            pending += y          # proto token with no daughter counterpart
        else:
            labels.append(pending + ("" if y == GAP else y))
            pending = ""
    if pending:
        if labels:
            labels[-1] += pending
        else:
            labels.append(pending)
    return labels
