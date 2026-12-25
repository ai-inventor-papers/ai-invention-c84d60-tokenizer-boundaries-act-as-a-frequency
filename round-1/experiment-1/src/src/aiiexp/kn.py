"""Dense exact character Kneser-Ney language model, NLTK-matched semantics (order 3/4/5)."""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from loguru import logger

BASE = 32
V_SYMBOLS = 30


def _raw_counts_flat(stream: np.ndarray, k: int, base: int = BASE, chunk: int | None = None) -> np.ndarray:
    """Raw k-gram counts over consecutive stream positions, flattened base32 table (axes chronological)."""
    n = int(stream.size)
    size = base ** k
    if n < k:
        return np.zeros(size, dtype=np.int32)
    nw = n - k + 1
    if chunk is None:
        chunk = 2_000_000 if k <= 4 else 1_000_000
    raw = np.zeros(size, dtype=np.int32)
    for start in range(0, nw, chunk):
        end = min(start + chunk, nw)
        m = end - start
        seg_start = stream[start:end]
        keys = seg_start.astype(np.int64)
        for d in range(1, k):
            keys *= base
            keys += stream[start + d:end + d].astype(np.int64)
        bc = np.bincount(keys, minlength=size)
        # in-place add with unsafe cast; int32 counts suffice for streams < 2^31
        np.add(raw, bc, out=raw, casting="unsafe")
    return raw


@dataclass
class KNData:
    """Per-stream dense KN tables (NLTK-matched Kneser-Ney interpolated).

    Semantics (exactly NLTK 3.10.4 KneserNeyInterpolated with KneserNey estimator):
      p1(s) = C_-(s) / T_1, where C_-(s) = (raw2 > 0).sum(axis=0)[s] and T_1 = (raw2 > 0).sum().
      For context length t=1..N-2:
        cont_t(h, s) = (raw[t+2] > 0).sum(axis=0)[h, s]  # # distinct left extensions x of (h,s)
        total_t(h) = sum_s cont_t(h, s); n1_t(h) = (raw[t+1] > 0).sum(axis=-1)[h] (# distinct s after h)
        alpha = max(cont-D,0)/total (0 if total==0); gamma = D*n1/total (1 if total==0)
        p(s|h) = alpha + gamma * p(s|h[1:])
      For context length t=N-1:
        cont = raw[N][h, s]; total = raw[N][h,*].sum(); n1 = (raw[N]>0).sum(axis=-1)[h];
        alpha/gamma as above, recurse to h[1:].
    """
    order: int
    discount: float
    base: int
    p1: np.ndarray = field(repr=False)
    cont: list[np.ndarray] = field(repr=False)      # cont[t-1] flat table for context length t
    total: list[np.ndarray] = field(repr=False)
    n1: list[np.ndarray] = field(repr=False)
    raw_flats: dict[int, np.ndarray] = field(repr=False)
    stream_len: int = 0
    build_seconds: float = 0.0
    derive_seconds: float = 0.0
    total1: float = 0.0


def build_kn_data(stream: np.ndarray, order: int = 4, discount: float = 0.75,
                  base: int = BASE, keep_raw: bool = True) -> KNData:
    """Build all dense tables for one stream; one KN object at a time."""
    if order < 2:
        raise ValueError("order must be >= 2")
    s = np.asarray(stream)
    if s.dtype != np.int8 and s.dtype != np.int16 and s.dtype != np.uint8:
        s = s.astype(np.int16)
    n = int(s.size)
    t0 = time.time()
    raw_flat: dict[int, np.ndarray] = {}
    for k in range(2, order + 1):
        raw_flat[k] = _raw_counts_flat(s, k, base)
    build_seconds = time.time() - t0
    t1 = time.time()
    raw_tensors = {k: raw_flat[k].reshape((base,) * k) for k in raw_flat}

    # p1: continuation unigram from bigram presence over left symbol
    has2 = raw_tensors[2] > 0
    cont2 = has2.sum(axis=0)  # shape (base,)
    total1 = int(has2.sum())
    if total1 > 0:
        p1 = cont2.astype(np.float64) / float(total1)
    else:
        p1 = np.zeros(base, dtype=np.float64)

    cont_list: list[np.ndarray] = []
    total_list: list[np.ndarray] = []
    n1_list: list[np.ndarray] = []
    for t in range(1, order):
        if t == order - 1:
            cont_tensor = raw_tensors[order]  # raw counts for top order
            cont_flat = raw_flat[order]
        else:
            cont_tensor = (raw_tensors[t + 2] > 0).sum(axis=0)
            cont_flat = np.ascontiguousarray(cont_tensor.ravel())
        total_flat = np.ascontiguousarray(cont_tensor.sum(axis=-1).ravel())
        n1_tensor = (raw_tensors[t + 1] > 0).sum(axis=-1)
        n1_flat = np.ascontiguousarray(n1_tensor.ravel())
        cont_list.append(cont_flat)
        total_list.append(total_flat)
        n1_list.append(n1_flat)
    derive_seconds = time.time() - t1

    raw_flats = raw_flat if keep_raw else {order: raw_flat[order]}
    return KNData(
        order=order, discount=discount, base=base, p1=p1,
        cont=cont_list, total=total_list, n1=n1_list,
        raw_flats=raw_flats, stream_len=n, build_seconds=build_seconds,
        derive_seconds=derive_seconds, total1=float(total1),
    )


def _flatten_context(ctx: np.ndarray, base: int) -> np.ndarray:
    """ctx shape (m,t) chronological oldest->newest -> base^t flat index."""
    m, t = ctx.shape
    if t == 0:
        return np.zeros(m, dtype=np.int64)
    out = ctx[:, 0].astype(np.int64)
    for j in range(1, t):
        out = out * base + ctx[:, j].astype(np.int64)
    return out


def cond_prob_for_contexts(kn: KNData, symbols: np.ndarray, contexts: np.ndarray) -> np.ndarray:
    """Vectorized conditional probabilities p(s | context) for arbitrary query arrays.

    symbols: shape (m,) ints; contexts: shape (m,t) chronological, t in 0..N-1.
    Computes the suffix recursion p(s|ctx) = alpha_t + gamma_t * p(s|ctx[1:]) exactly.
    """
    s = np.asarray(symbols, dtype=np.int64)
    m = s.size
    t_big = contexts.shape[1] if contexts.ndim == 2 else 0
    if t_big > kn.order - 1:
        contexts = contexts[:, contexts.shape[1] - (kn.order - 1):]
        t_big = kn.order - 1
    prob = kn.p1[s].copy()
    base = kn.base
    D = kn.discount
    for lev in range(1, t_big + 1):
        c = contexts[:, t_big - lev:]  # last lev symbols = suffix context of length lev
        ctx = _flatten_context(c, base)
        lin = ctx * base + s
        cont = kn.cont[lev - 1][lin].astype(np.float64)
        tot = kn.total[lev - 1][ctx].astype(np.float64)
        n_1 = kn.n1[lev - 1][ctx].astype(np.float64)
        pos = tot > 0
        alpha = np.zeros(m, dtype=np.float64)
        if np.any(pos):
            alpha[pos] = np.maximum(cont[pos] - D, 0.0) / tot[pos]
        gamma = np.ones(m, dtype=np.float64)
        if np.any(pos):
            gamma[pos] = D * n_1[pos] / tot[pos]
        prob = alpha + gamma * prob
    return prob


def score_sequences(kn: KNData, seq_list: Iterable[np.ndarray | None],
                    word_lengths: np.ndarray, dtype_out=np.float64) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    """Score base/marked sequences for each word: S_letters, S_all, S_raw (NaN if seq None).

    Contexts are restricted to the current word sequence; history is suffix of up to N-1 symbols.
    S_letters = mean log2 P over positions whose symbol is a word character (letters/apostrophe,
    ids 0..26; NOT caret/dollar/pipe) divided by L=word_lengths[i].
    S_all = mean log2 P over every sequence position; S_raw = raw sum of log2 P over sequence positions.
    """
    order = kn.order
    max_t = order - 1
    base = kn.base
    D = kn.discount
    seqs = list(seq_list)
    n = len(seqs)
    valid_idx: list[int] = []
    parts: list[np.ndarray] = []
    for i, seq in enumerate(seqs):
        if seq is None:
            continue
        arr = np.asarray(seq, dtype=np.int16)
        if arr.size == 0:
            continue
        valid_idx.append(i)
        parts.append(arr)
    out_l = np.full(n, np.nan, dtype=dtype_out)
    out_a = np.full(n, np.nan, dtype=dtype_out)
    out_r = np.full(n, np.nan, dtype=dtype_out)
    zero_prob_positions = 0
    if not parts:
        return (out_l, out_a, out_r), {"positions": 0, "zero_prob_positions": 0, "n_invalid": n}

    lens = np.array([p.size for p in parts], dtype=np.int64)
    total = int(lens.sum())
    flat = np.concatenate(parts).astype(np.int16)
    starts = np.concatenate(([0], np.cumsum(lens)[:-1])).astype(np.int64)
    wid = np.repeat(np.arange(len(parts)), lens)
    pos_all = np.arange(total, dtype=np.int64)
    j = pos_all - starts[wid]

    prob = kn.p1[flat.astype(np.int64)].copy()
    ctxidx = np.zeros(total, dtype=np.int64)
    for t in range(1, max_t + 1):
        mask = j >= t
        if not np.any(mask):
            continue
        idxs = np.flatnonzero(mask)
        prev_sym = flat[pos_all[idxs] - t].astype(np.int64)
        ctxidx[idxs] += prev_sym * (base ** (t - 1))
        ctx = ctxidx[idxs]
        sarr = flat[pos_all[idxs]].astype(np.int64)
        lin = ctx * base + sarr
        cont = kn.cont[t - 1][lin].astype(np.float64)
        tot = kn.total[t - 1][ctx].astype(np.float64)
        n_1 = kn.n1[t - 1][ctx].astype(np.float64)
        pos = tot > 0
        alpha = np.zeros(idxs.size, dtype=np.float64)
        if np.any(pos):
            alpha[pos] = np.maximum(cont[pos] - D, 0.0) / tot[pos]
        gamma = np.ones(idxs.size, dtype=np.float64)
        if np.any(pos):
            gamma[pos] = D * n_1[pos] / tot[pos]
        prob[idxs] = alpha + gamma * prob[idxs]

    zero_prob_positions = int(np.sum(prob <= 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log2(prob)
    if zero_prob_positions:
        logp = np.where(prob > 0.0, logp, np.nan)

    # aggregate per word
    total_sum = np.add.reduceat(logp, starts)
    letter_mask = flat <= 26  # word characters: letters 0..25 and apostrophe 26
    letter_vals = np.where(letter_mask, logp, 0.0)
    letters_sum = np.add.reduceat(letter_vals, starts)
    ll_counts = np.add.reduceat(letter_mask.astype(np.int64), starts)
    # verify denominators against word_lengths for valid rows
    wl_valid = np.asarray(word_lengths, dtype=np.int64)[valid_idx]
    mismatch = int(np.sum(ll_counts != wl_valid))
    if mismatch:
        raise AssertionError(f"letters position count mismatch for {mismatch} words")
    s_letters = letters_sum.astype(np.float64) / wl_valid
    s_all = total_sum.astype(np.float64) / lens.astype(np.float64)
    s_raw = total_sum.astype(np.float64)
    out_l[valid_idx] = s_letters.astype(dtype_out)
    out_a[valid_idx] = s_all.astype(dtype_out)
    out_r[valid_idx] = s_raw.astype(dtype_out)
    return (out_l, out_a, out_r), {
        "positions": total, "zero_prob_positions": zero_prob_positions,
        "n_invalid": n - len(valid_idx), "n_valid": len(valid_idx),
        "letter_length_mismatch": mismatch,
    }


def raw_prob_query_slow(stream: np.ndarray, order: int, discount: float, base: int = BASE) -> dict:
    """Independent slow Counter-based tables with NLTK-matched KN formulas (for T1 validation)."""
    from collections import Counter, defaultdict

    s = [int(x) for x in stream]
    raw: dict[int, Counter] = {}
    for k in range(2, order + 1):
        c = Counter()
        for i in range(0, len(s) - k + 1):
            c[tuple(s[i:i + k])] += 1
        raw[k] = c

    # p1
    cont2 = Counter()
    has2 = Counter()
    for key in raw[2]:
        has2[key] += 1
        cont2[key[-1]] += 1
    total1 = sum(has2.values())
    p1 = {w: cont2.get(w, 0) / total1 if total1 else 0.0 for w in range(base)}

    # context tables:
    # for t in 1..order-2: continuation counts over distinct left extensions
    cont_tables: dict[int, dict[tuple, dict[int, int]]] = {}
    tot_tables: dict[int, dict[tuple, int]] = {}
    n1_tables: dict[int, dict[tuple, int]] = {}
    for t in range(1, order):
        if t == order - 1:
            # raw counts grouped by context
            ct = defaultdict(lambda: Counter())
            for key, cnt in raw[order].items():
                ct[key[:-1]][key[-1]] += cnt
        else:
            ct = defaultdict(lambda: Counter())
            for key in raw[t + 2].keys():  # presence = distinct type
                ct[key[1:-1]][key[-1]] += 1  # left extension counted once per distinct x
        cont_tables[t] = ct
        tot_tables[t] = {h: sum(c.values()) for h, c in ct.items()}
        # distinct next words for raw (t+1)-gram presence
        n1map = defaultdict(int)
        for key in raw[t + 1].keys():
            n1map[key[:-1]] += 1
        n1_tables[t] = dict(n1map)

    cache: dict[tuple[tuple[int, ...], int], float] = {}

    def prob(h: tuple[int, ...], w: int) -> float:
        key = (h, w)
        if key in cache:
            return cache[key]
        t = len(h)
        if t > order - 1:
            h = h[-(order - 1):]
            t = len(h)
        if t == 0:
            val = p1.get(w, 0.0)
        else:
            total = tot_tables[t].get(h, 0)
            if total == 0:
                val = prob(h[1:], w)
            else:
                cont_word = cont_tables[t][h].get(w, 0)
                alpha = max(cont_word - discount, 0.0) / total
                gamma = discount * n1_tables[t].get(h, 0) / total
                val = alpha + gamma * prob(h[1:], w)
        cache[key] = val
        return val

    return {
        "raw": raw,
        "cont_tables": cont_tables,
        "tot_tables": tot_tables,
        "n1_tables": n1_tables,
        "p1": p1,
        "prob": prob,
        "total1": total1,
    }


def toy_validation(order: int, toy_ids: np.ndarray, discount: float = 0.75) -> dict:
    """T1 checks for dense KN vs slow Counter reference, normalization, and NLTK (order 3/4/5)."""
    out: dict[str, object] = {"order": order, "discount": discount, "toy_stream_len": int(toy_ids.size)}
    kn = build_kn_data(toy_ids, order=order, discount=discount)
    # dense raw vs slow raw count tables
    slow = raw_prob_query_slow(toy_ids, order=order, discount=discount)
    raw_mismatch = 0
    max_raw_mismatch = 0
    for k in range(2, order + 1):
        flat = kn.raw_flats[k]
        for key, cnt in slow["raw"][k].items():
            idx = 0
            for d in key:
                idx = idx * BASE + d
            dval = int(flat[idx])
            if dval != cnt:
                raw_mismatch += 1
                max_raw_mismatch = max(max_raw_mismatch, abs(dval - cnt))
    out["raw_count_mismatches_dense_vs_slow"] = raw_mismatch
    out["max_raw_count_mismatch"] = max_raw_mismatch

    # compare all position/context queries: dense cond_prob_for_contexts vs slow prob()
    n = int(toy_ids.size)
    max_diff_slow = 0.0
    n_q_slow = 0
    max_diff_nltk = 0.0
    n_q_nltk = 0
    # dense queries grouped by context length
    for t in range(0, order):
        # positions i>=t; context = toy[i-t:i]; target toy[i]
        positions = list(range(t, n))
        if not positions:
            continue
        s_arr = np.array([int(toy_ids[i]) for i in positions], dtype=np.int64)
        ctx_arr = np.array([[int(toy_ids[j]) for j in range(i - t, i)] for i in positions], dtype=np.int64) if t > 0 else np.zeros((len(positions), 0), dtype=np.int64)
        dense_p = cond_prob_for_contexts(kn, s_arr, ctx_arr)
        for row, i in enumerate(positions):
            h = tuple(int(x) for x in toy_ids[i - t:i]) if t else ()
            w = int(toy_ids[i])
            slow_p = slow["prob"](h, w)
            d = abs(float(dense_p[row]) - slow_p)
            if d > max_diff_slow:
                max_diff_slow = d
            n_q_slow += 1
    out["slow_max_abs_diff"] = max_diff_slow
    out["slow_n_queries"] = n_q_slow

    # normalization check over observed contexts: all contexts that occur in toy windows of length t,
    # for history lengths 0..order-1
    max_norm_dev = 0.0
    n_ctx = 0
    # history 0
    psum = float(np.sum(kn.p1[:V_SYMBOLS]))
    max_norm_dev = max(max_norm_dev, abs(psum - 1.0))
    n_ctx += 1
    for t in range(1, order):
        contexts_set = []
        if t <= n:
            seen = set()
            for i in range(0, n - t + 1):
                h = tuple(int(x) for x in toy_ids[i:i + t])
                if h not in seen:
                    seen.add(h)
                    contexts_set.append(h)
        for h in contexts_set:
            syms = np.arange(V_SYMBOLS, dtype=np.int64)
            ctx_rep = np.tile(np.array(list(h), dtype=np.int64), (len(syms), 1))
            probs = cond_prob_for_contexts(kn, syms, ctx_rep)
            dev = abs(float(np.sum(probs)) - 1.0)
            if dev > max_norm_dev:
                max_norm_dev = dev
            n_ctx += 1
    out["normalization_max_abs_dev"] = max_norm_dev
    out["normalization_n_contexts"] = n_ctx

    # NLTK validation
    # NLTK validation is done separately by nltk_validation(); toy ids must be < V_SYMBOLS.
    return out


def nltk_symbol_strings(toy_ids: np.ndarray, id_to_char: dict[int, str]) -> list[str]:
    return [id_to_char[int(x)] for x in toy_ids]


def nltk_validation(order: int, toy_ids: np.ndarray, id_to_char: dict[int, str], discount: float = 0.75) -> dict:
    """T1(c): compare dense cond_prob vs NLTK KneserNeyInterpolated on toy stream for all positions/contexts."""
    from nltk.lm import KneserNeyInterpolated
    from nltk.util import everygrams

    kn = build_kn_data(toy_ids, order=order, discount=discount)
    toks = nltk_symbol_strings(toy_ids, id_to_char)
    lm = KneserNeyInterpolated(order=order, discount=discount)
    lm.fit([list(everygrams(toks, max_len=order))], vocabulary_text=toks)

    n = len(toks)
    max_diff = 0.0
    n_q = 0
    worst = None
    for t in range(0, min(order, n)):
        positions = list(range(t, n))
        if not positions:
            continue
        s_arr = np.array([int(toy_ids[i]) for i in positions], dtype=np.int64)
        ctx_arr = np.array([[int(toy_ids[j]) for j in range(i - t, i)] for i in positions], dtype=np.int64) if t > 0 else np.zeros((len(positions), 0), dtype=np.int64)
        dense_p = cond_prob_for_contexts(kn, s_arr, ctx_arr)
        for row, i in enumerate(positions):
            wch = toks[i]
            hch = tuple(toks[i - t:i]) if t else None
            nltk_p = float(lm.score(wch, hch))
            d = abs(float(dense_p[row]) - nltk_p)
            if d > max_diff:
                max_diff = d
                worst = {"position": i, "t": t, "target": wch, "context": hch,
                         "dense": float(dense_p[row]), "nltk": nltk_p}
            n_q += 1
    out = {
        "order": order, "discount": discount, "nltk_version": __import__("nltk").__version__,
        "nltk_max_abs_diff": max_diff, "nltk_n_queries": n_q,
        "nltk_tolerance": 1e-6, "nltk_pass": bool(max_diff <= 1e-6),
        "worst": worst,
        "vocab_size_nltk": len(lm.vocab),
        "toy_stream_len": n,
    }
    return out
