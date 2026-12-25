"""P7: sequence builders, donor assignments (cf exact-marginal derangement, cf_content, null, shared),
layout application and marginal checks."""
from __future__ import annotations

import math
import time
from typing import Any, Iterable

import numpy as np
from loguru import logger
from scipy.stats import chi2 as chi2_dist, kstwobign

from .config import CARET, DOLLAR, PIPE, LAYOUT_SEEDS

# ---------- sequences ----------
def base_seq(symbols: np.ndarray) -> np.ndarray:
    s = np.asarray(symbols, dtype=np.int16)
    out = np.empty(s.size + 2, dtype=np.int16)
    out[0] = CARET
    out[1:1 + s.size] = s
    out[-1] = DOLLAR
    return out


def marked_seq(symbols: np.ndarray, layout: tuple[int, ...] | None) -> np.ndarray | None:
    if layout is None:
        return None
    s = np.asarray(symbols, dtype=np.int16)
    L = int(s.size)
    lay = tuple(int(p) for p in layout)
    if not lay or min(lay) <= 0 or sum(lay) != L:
        raise AssertionError(f"invalid layout {lay} for word length {L}")
    out = np.empty(L + 2 + (len(lay) - 1), dtype=np.int16)
    out[0] = CARET
    pos = 1
    off = 0
    for j, p in enumerate(lay):
        out[pos:pos + p] = s[off:off + p]
        pos += p
        off += p
        if j < len(lay) - 1:
            out[pos] = PIPE
            pos += 1
    out[pos] = DOLLAR
    assert pos == out.size - 1
    return out


def append_marked(out: list[int], s: np.ndarray, layout: tuple[int, ...]) -> None:
    """Append [^ + pieces separated by | + $] to a Python list (for per-occurrence streams)."""
    L = int(s.size)
    lay = tuple(int(p) for p in layout)
    if not lay or min(lay) <= 0 or sum(lay) != L:
        raise AssertionError(f"invalid layout {lay} for word length {L}")
    out.append(CARET)
    off = 0
    for j, p in enumerate(lay):
        out.extend(s[off:off + p].tolist())
        off += p
        if j < len(lay) - 1:
            out.append(PIPE)
    out.append(DOLLAR)


def concat_seq_arrays(seqs: list[np.ndarray]) -> np.ndarray:
    total = sum(int(a.size) for a in seqs)
    flat = np.empty(total, dtype=np.int16)
    pos = 0
    for a in seqs:
        flat[pos:pos + a.size] = a
        pos += int(a.size)
    return flat


def build_base_stream(vocab_symbols: list[np.ndarray], occ_idx: np.ndarray) -> np.ndarray:
    cache = [base_seq(s) for s in vocab_symbols]
    seqs = [cache[int(t)] for t in occ_idx.tolist()]
    return concat_seq_arrays(seqs)


def build_true_marked_stream(occ_idx: np.ndarray, vocab_symbols: list[np.ndarray],
                             train_layouts: list[tuple[int, ...] | None]) -> tuple[np.ndarray, dict]:
    cache = [marked_seq(s, lay) for s, lay in zip(vocab_symbols, train_layouts)]
    seqs = []
    skipped = 0
    for t in occ_idx.tolist():
        a = cache[int(t)]
        if a is None:
            skipped += 1
        else:
            seqs.append(a)
    flat = concat_seq_arrays(seqs)
    return flat, {"skipped_occurrences": skipped, "stream_len": int(flat.size),
                 "n_sequences": len(seqs)}


def build_occ_marked_stream(occ_idx: np.ndarray, vocab_symbols: list[np.ndarray],
                            occ_layouts: list[tuple[int, ...] | None]) -> tuple[np.ndarray, dict]:
    """Per-occurrence layouts (any donor/null/shared assignment); Python list-extend builder."""
    out: list[int] = []
    n = len(occ_layouts)
    skipped = 0
    t0 = time.time()
    for i in range(n):
        lay = occ_layouts[i]
        if lay is None:
            skipped += 1
            continue
        append_marked(out, vocab_symbols[int(occ_idx[i])], lay)
    flat = np.array(out, dtype=np.int16)
    return flat, {"skipped_occurrences": skipped, "stream_len": int(flat.size),
                  "n_sequences": n - skipped, "build_seconds": round(time.time() - t0, 3)}


def test_seq_list(symbols_test: list[np.ndarray], layouts_test: list[tuple[int, ...] | None]) -> list[np.ndarray | None]:
    return [marked_seq(s, lay) for s, lay in zip(symbols_test, layouts_test)]


def base_test_seq_list(symbols_test: list[np.ndarray]) -> list[np.ndarray]:
    return [base_seq(s) for s in symbols_test]


# ---------- layout application ----------
def layouts_from_donor_test(donor_test: np.ndarray, role_test_layouts: list[tuple[int, ...] | None],
                            recipient_mask: np.ndarray) -> list[tuple[int, ...] | None]:
    """Test layouts for recipients: donor layout if donor>=0 else own layout; non-recipient None."""
    out: list[tuple[int, ...] | None] = [None] * len(role_test_layouts)
    for i in np.flatnonzero(recipient_mask):
        d = int(donor_test[i])
        if d >= 0:
            lay = role_test_layouts[d]
            if lay is None:
                raise AssertionError(f"donor type {d} lacks role layout")
            out[i] = lay
        else:
            out[i] = role_test_layouts[i]
    return out


def layouts_from_donor_train_occ(occ_idx: np.ndarray, donor_occ_type: np.ndarray,
                                 role_train_layouts: list[tuple[int, ...] | None],
                                 eligible_types: np.ndarray) -> list[tuple[int, ...] | None]:
    """Train occurrence layouts: if eligible and donor>=0 -> donor role layout; else own layout."""
    n = len(occ_idx)
    out: list[tuple[int, ...] | None] = [None] * n
    occ_list = occ_idx.tolist()
    donor_list = donor_occ_type.tolist()
    elig = eligible_types
    for i in range(n):
        t = occ_list[i]
        d = donor_list[i]
        if d >= 0 and elig[t]:
            out[i] = role_train_layouts[d]
        else:
            out[i] = role_train_layouts[t]
    return out


# ---------- marginal statistics ----------
def hist_by_length(layouts: Iterable[tuple[int, ...] | None], lengths: Iterable[int]) -> dict[int, dict[int, int]]:
    hist: dict[int, dict[int, int]] = {}
    for lay, L in zip(layouts, lengths):
        if lay is None:
            continue
        L = int(L)
        k = len(lay)
        d = hist.setdefault(L, {})
        d[k] = d.get(k, 0) + 1
    return hist


def marginal_stats(recipient_layouts: list[tuple[int, ...] | None], donor_layouts: list[tuple[int, ...] | None],
                   lengths: np.ndarray) -> dict:
    """Compare piece-count histograms by length stratum (recipient vs donor/actual)."""
    Ls = [int(x) for x in lengths]
    hr = hist_by_length(recipient_layouts, Ls)
    hd = hist_by_length(donor_layouts, Ls)
    all_L = sorted(set(hr) | set(hd))
    chi2 = 0.0
    max_abs_diff = 0
    max_frac_diff = 0.0
    ks_max = 0.0
    ks_p_min = 1.0
    chi2_dof = 0
    total_a = total_b = 0
    global_a: dict[int, int] = {}
    global_b: dict[int, int] = {}
    for L in all_L:
        a = hr.get(L, {})
        b = hd.get(L, {})
        ks = sorted(set(a) | set(b))
        na = sum(a.values())
        nb = sum(b.values())
        total_a += na
        total_b += nb
        ca = 0
        cb = 0
        cdf_diff_max = 0.0
        # cumulative empirical CDF difference over k ordering
        for k in ks:
            va = a.get(k, 0)
            vb = b.get(k, 0)
            global_a[k] = global_a.get(k, 0) + va
            global_b[k] = global_b.get(k, 0) + vb
            if va + vb > 0:
                chi2 += (va - vb) ** 2 / (va + vb)
                chi2_dof += 1
            absdiff = abs(va - vb)
            if absdiff > max_abs_diff:
                max_abs_diff = absdiff
            fa = va / na if na > 0 else 0.0
            fb = vb / nb if nb > 0 else 0.0
            fd = abs(fa - fb)
            if fd > max_frac_diff:
                max_frac_diff = fd
            ca += fa
            cb += fb
            cd = abs(ca - cb)
            if cd > cdf_diff_max:
                cdf_diff_max = cd
        if cdf_diff_max > ks_max:
            ks_max = cdf_diff_max
        if na > 0 and nb > 0:
            neff_L = float(na * nb) / float(na + nb)
            pL = float(kstwobign.sf(cdf_diff_max * math.sqrt(neff_L)))
            ks_p_min = min(ks_p_min, pL)
    # global KS ignoring length
    ks_all = sorted(set(global_a) | set(global_b))
    cdfa = cdfb = 0.0
    ks_global = 0.0
    for k in ks_all:
        fa = global_a.get(k, 0) / total_a if total_a > 0 else 0.0
        fb = global_b.get(k, 0) / total_b if total_b > 0 else 0.0
        cdfa += fa
        cdfb += fb
        ks_global = max(ks_global, abs(cdfb - cdfa))
    chi2_dof = max(0, chi2_dof - len(all_L))
    chi2_p = float(chi2_dist.sf(chi2, chi2_dof)) if chi2_dof > 0 else (1.0 if chi2 == 0.0 else 0.0)
    neff_global = float(total_a * total_b) / float(total_a + total_b) if total_a + total_b > 0 else 0.0
    ks_p_global = float(kstwobign.sf(ks_global * math.sqrt(neff_global))) if neff_global > 0.0 else 1.0
    return {
        "chi2": float(chi2),
        "chi2_dof": int(chi2_dof),
        "chi2_p": chi2_p,
        "max_abs_count_diff": int(max_abs_diff),
        "max_abs_fraction_diff": float(max_frac_diff),
        "ks_cdf_max_over_length": float(ks_max),
        "ks_p_min_over_length": float(ks_p_min),
        "ks_global": float(ks_global),
        "ks_p_global": ks_p_global,
        "n_recipient_rows": int(total_a),
        "n_donor_rows": int(total_b),
        "n_length_strata": len(all_L),
    }


# ---------- donor assignment: cf main ----------
def _strata_by_length(lengths_types: np.ndarray, recipients: np.ndarray) -> dict[int, list[int]]:
    strata: dict[int, list[int]] = {}
    for t in recipients.tolist():
        L = int(lengths_types[t])
        strata.setdefault(L, []).append(int(t))
    return strata


def assign_cf_test(common_indices: np.ndarray, lengths_types: np.ndarray, seed: int = LAYOUT_SEEDS["cf"]):
    """Exact-marginal derangement on test types: cyclic random shift within each length stratum."""
    rng = np.random.default_rng(seed)
    n_types = int(lengths_types.size)
    donor = np.full(n_types, -1, dtype=np.int32)
    strata = _strata_by_length(lengths_types, common_indices)
    stratum_info = []
    for L in sorted(strata):
        rec = strata[L]
        n = len(rec)
        info = {"length": int(L), "n_types": n, "shift": None}
        if n >= 2:
            s = int(rng.integers(1, n))  # 1..n-1
            for i, t in enumerate(rec):
                donor[t] = rec[(i + s) % n]
            info["shift"] = s
        else:
            info["shift"] = None
        stratum_info.append(info)
    return {"donor_test": donor, "str_requested": seed, "seed": seed,
            "strata": stratum_info, "n_recipients": int(common_indices.size),
            "n_assigned": int(np.sum(donor >= 0)), "ineligible_singleton_types": int(common_indices.size - np.sum(donor >= 0))}


# ---------- donor assignment: cf content ----------
def _key_content(L: int, word: str) -> tuple[int, int]:
    k = 2 if L >= 3 else 1
    return (L, k)


def _suffix_key(L: int, word: str) -> tuple[int, str]:
    return (L, word[-1:])


def assign_cf_content_test(common_indices: np.ndarray, words: list[str], lengths_types: np.ndarray,
                           seed: int = LAYOUT_SEEDS["cf_content"]) -> dict:
    """cf_content iid donor per recipient: primary stratum key=(L, last 2 if L>=3 else last 1);
    fallback key=(L, last1); donor uniform over eligible donor types excluding self."""
    rng = np.random.default_rng(seed)
    n_types = int(lengths_types.size)
    donor = np.full(n_types, -1, dtype=np.int32)
    rec_words = [words[int(i)] for i in common_indices.tolist()]
    pools_primary: dict[tuple[int, int], list[int]] = {}
    pools_fallback: dict[tuple[int, str], list[int]] = {}
    for i in common_indices.tolist():
        w = words[int(i)]
        L = int(lengths_types[i])
        pools_primary.setdefault(_key_content(L, w), []).append(int(i))
        pools_fallback.setdefault(_suffix_key(L, w), []).append(int(i))
    fallback_types = 0
    empty_donor = 0
    rng_calls = 0
    for key in sorted(pools_primary):
        pool = pools_primary[key]
        for w_idx in pool:
            w = words[w_idx]
            eligible = [t for t in pool if t != w_idx]
            if eligible:
                donor[w_idx] = int(rng.choice(np.array(eligible, dtype=np.int64)))
                rng_calls += 1
            else:
                L = int(lengths_types[w_idx])
                fpool = pools_fallback.get(_suffix_key(L, w), [])
                feligible = [t for t in fpool if t != w_idx]
                fallback_types += 1
                if feligible:
                    donor[w_idx] = int(rng.choice(np.array(feligible, dtype=np.int64)))
                    rng_calls += 1
                else:
                    donor[w_idx] = -1
                    empty_donor += 1
    assigned = int(np.sum(donor >= 0))
    info = {
        "donor_test": donor, "seed": seed, "str_requested": seed,
        "n_recipients": int(common_indices.size), "n_assigned": assigned,
        "n_fallback_types": int(fallback_types), "n_empty_donor_types": int(empty_donor),
        "n_untransplanted_types": int(common_indices.size - assigned),
        "untransplanted_fraction": float((common_indices.size - assigned) / max(common_indices.size, 1)),
        "n_strata_primary": len(pools_primary), "rng_choice_calls": int(rng_calls),
    }
    return info


def _positions_by_type(occ_idx: np.ndarray, n_vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """Stable argsort of occurrence type indices; returns (order, start offsets) for each type."""
    order = np.argsort(occ_idx, kind="stable")
    counts = (np.bincount(occ_idx, minlength=n_vocab).astype(np.int64))
    starts = np.empty(n_vocab, dtype=np.int64)
    starts[0] = 0
    if n_vocab > 1:
        starts[1:] = np.cumsum(counts[:-1])
    return order, starts


def _positions_for_type(order: np.ndarray, starts: np.ndarray, counts: np.ndarray, t: int) -> np.ndarray:
    s = int(starts[t])
    return order[s:s + int(counts[t])]


def _sample_weighted(rng, pool: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    if pool.size == 1:
        return np.full(size, int(pool[0]), dtype=np.int32)
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0:
        raise AssertionError("zero donor weight")
    p = w / total
    cum = np.cumsum(p)
    cum[-1] = 1.0
    u = rng.random(size)
    idx = np.searchsorted(cum, u, side="right")
    idx = np.minimum(idx, pool.size - 1)
    return pool[idx].astype(np.int32)


def assign_cf_train(occ_idx: np.ndarray, n_vocab: int, vocab_words: list[str],
                    lengths_vocab: np.ndarray, eligible_types: np.ndarray,
                    seed: int = LAYOUT_SEEDS["cf"]) -> dict:
    """Exact-marginal derangement at occurrence level within each length stratum (cyclic block shift),
    with iid occurrence-weighted fallback where Hall condition fails (nmax > N - nmax) or only one type."""
    rng = np.random.default_rng(seed)
    n_occ = int(occ_idx.size)
    donor_type = np.full(n_occ, -1, dtype=np.int32)
    counts = (np.bincount(occ_idx, minlength=n_vocab).astype(np.int64))
    order, starts = _positions_by_type(occ_idx, n_vocab)
    # strata: eligible types grouped by length
    strata: dict[int, list[int]] = {}
    for t in np.flatnonzero(eligible_types).tolist():
        L = int(lengths_vocab[t])
        strata.setdefault(L, []).append(int(t))
    fallback_strata = []
    feasible_strata = 0
    n_fallback_types = 0
    n_untransplanted_occ = 0
    n_untransplanted_types = 0
    for L in sorted(strata):
        types = strata[L]
        n_w = {t: int(counts[t]) for t in types}
        N = int(sum(n_w.values()))
        nmax = int(max(n_w.values())) if types else 0
        if len(types) >= 2 and N >= 2 * nmax:
            # contiguous blocks in ascending type-index order
            block_types: list[int] = []
            block_positions: list[int] = []
            for t in types:
                pos = _positions_for_type(order, starts, counts, t)
                nw = int(counts[t])
                block_types.extend([t] * nw)
                block_positions.extend(pos.tolist())
            bt = np.array(block_types, dtype=np.int32)
            shifts = rng.integers(nmax, N - nmax + 1)
            s = int(shifts)
            donor_seq = np.roll(bt, -s)  # donor type at block j is bt[(j+s)%N]
            bpos = np.array(block_positions, dtype=np.int64)
            donor_type[bpos] = donor_seq
            feasible_strata += 1
        else:
            # fallback iid occurrence-weighted sampling per donor type (excluding self)
            fallback_types_detail = []
            for t in types:
                pos = _positions_for_type(order, starts, counts, t)
                nw = int(counts[t])
                pool_types = [u for u in types if u != t]
                if not pool_types:
                    donor_type[pos] = -1
                    n_untransplanted_occ += nw
                    n_untransplanted_types += 1
                    fallback_types_detail.append({"type": vocab_words[t], "count": nw,
                                                  "donor_pool_empty": True})
                    continue
                pool_arr = np.array(pool_types, dtype=np.int32)
                weights = np.array([int(counts[u]) for u in pool_types], dtype=np.float64)
                if weights.sum() <= 0:
                    raise AssertionError("fallback donor weights zero")
                sampled = _sample_weighted(rng, pool_arr, weights, nw)
                donor_type[pos] = sampled
                n_fallback_types += 1
            fallback_strata.append({
                "length": int(L), "n_types": len(types), "n_eligible_occurrences": N,
                "max_type_occurrence_count": nmax, "consumer_count": N - nmax,
                "hall_feasible": False, "types": fallback_types_detail[:16],
                "n_types_listed_in_detail": len(fallback_types_detail),
            })
    assigned_occ = int(np.sum(donor_type >= 0))
    info = {
        "donor_train_occ_type": donor_type, "seed": seed, "str_requested": seed,
        "n_eligible_occurrences": int(np.sum(counts[np.flatnonzero(eligible_types)])),
        "n_assigned_occurrences": assigned_occ,
        "n_untransplanted_occurrences": int(np.sum((donor_type < 0) & eligible_types[occ_idx])),
        "untransplanted_occurrence_fraction": float(np.sum((donor_type < 0) & eligible_types[occ_idx]) /
                                                    max(int(np.sum(eligible_types[occ_idx])), 1)),
        "n_untransplanted_types": int(n_untransplanted_types),
        "feasible_strata_count": feasible_strata,
        "fallback_strata_count": len(fallback_strata),
        "n_fallback_types": int(n_fallback_types),
        "fallback_strata": fallback_strata,
        "strata_total": len(strata),
    }
    return info


def assign_cf_content_train(occ_idx: np.ndarray, n_vocab: int, vocab_words: list[str],
                            lengths_vocab: np.ndarray, eligible_types: np.ndarray,
                            seed: int = LAYOUT_SEEDS["cf_content"]) -> dict:
    """cf_content train: per occurrence iid donor type weighted by donor occurrence count,
    primary stratum=(L, last2 if L>=3 else last1), fallback=(L,last1), excluding recipient type."""
    rng = np.random.default_rng(seed)
    n_occ = int(occ_idx.size)
    donor_type = np.full(n_occ, -1, dtype=np.int32)
    counts = (np.bincount(occ_idx, minlength=n_vocab).astype(np.int64))
    order, starts = _positions_by_type(occ_idx, n_vocab)
    pools_primary: dict[tuple[int, int], list[int]] = {}
    pools_fallback: dict[tuple[int, str], list[int]] = {}
    for t in np.flatnonzero(eligible_types).tolist():
        w = vocab_words[t]
        L = int(lengths_vocab[t])
        pools_primary.setdefault(_key_content(L, w), []).append(int(t))
        pools_fallback.setdefault(_suffix_key(L, w), []).append(int(t))
    fallback_types = 0
    empty_donor_types = 0
    n_sample_calls = 0
    for key in sorted(pools_primary):
        pool = pools_primary[key]
        for w_idx in pool:
            w = vocab_words[w_idx]
            nw = int(counts[w_idx])
            if nw <= 0:
                continue
            eligible = [t for t in pool if t != w_idx]
            chosen_pool = eligible
            used_fallback = False
            if not eligible:
                used_fallback = True
                L = int(lengths_vocab[w_idx])
                fpool = pools_fallback.get(_suffix_key(L, w), [])
                chosen_pool = [t for t in fpool if t != w_idx]
                fallback_types += 1
            if not chosen_pool:
                pos = _positions_for_type(order, starts, counts, w_idx)
                donor_type[pos] = -1
                empty_donor_types += 1
                continue
            pool_arr = np.array(chosen_pool, dtype=np.int32)
            weights = np.array([int(counts[u]) for u in chosen_pool], dtype=np.float64)
            sampled = _sample_weighted(rng, pool_arr, weights, nw)
            pos = _positions_for_type(order, starts, counts, w_idx)
            donor_type[pos] = sampled
            n_sample_calls += 1
    occ_elig = eligible_types[occ_idx]
    untran = int(np.sum(donor_type < 0))
    untran_elig = int(np.sum((donor_type < 0) & occ_elig))
    info = {
        "donor_train_occ_type": donor_type, "seed": seed, "str_requested": seed,
        "n_eligible_occurrences": int(np.sum(occ_elig)),
        "n_assigned_occurrences": int(np.sum(donor_type >= 0)),
        "n_untransplanted_occurrences": untran_elig,
        "untransplanted_occurrence_fraction": float(untran_elig / max(int(np.sum(occ_elig)), 1)),
        "n_fallback_types": int(fallback_types),
        "n_empty_donor_types": int(empty_donor_types),
        "n_sample_calls": int(n_sample_calls),
        "strata_primary_count": len(pools_primary),
    }
    # cleaner untransplanted type count
    untran_types = 0
    for t in np.flatnonzero(eligible_types).tolist():
        pos = _positions_for_type(order, starts, counts, t)
        if pos.size and not np.any(donor_type[pos] >= 0):
            untran_types += 1
    info["n_untransplanted_types"] = int(untran_types)
    return info


# ---------- null / shared sampling ----------
def k_distribution(layouts: Iterable[tuple[int, ...] | None], lengths: Iterable[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Empirical p(k | L) from rows: per L -> (ks array, probabilities array) sorted by k."""
    counts: dict[int, dict[int, int]] = {}
    for lay, L in zip(layouts, lengths):
        if lay is None:
            continue
        L = int(L)
        k = len(lay)
        d = counts.setdefault(L, {})
        d[k] = d.get(k, 0) + 1
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for L in sorted(counts):
        ks = np.array(sorted(counts[L]), dtype=np.int64)
        cnt = np.array([counts[L][k] for k in ks], dtype=np.float64)
        out[int(L)] = (ks, cnt / cnt.sum())
    return out


def sample_layouts(target_lengths: np.ndarray, dist: dict[int, tuple[np.ndarray, np.ndarray]],
                   rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Sample piece-count k_i | L_i independently from dist, then k_i-1 distinct cuts uniform in 1..L-1."""
    n = int(target_lengths.size)
    out: list[tuple[int, ...]] = [(0,)] * n
    lens = [int(x) for x in target_lengths]
    # group indices by L ascending to make RNG call order deterministic
    idxs_by_L: dict[int, list[int]] = {}
    for i, L in enumerate(lens):
        idxs_by_L.setdefault(L, []).append(i)
    for L in sorted(idxs_by_L):
        idxs = idxs_by_L[L]
        if L not in dist:
            raise AssertionError(f"no empirical k|L distribution for length {L}")
        ks, p = dist[L]
        cum = np.cumsum(p)
        cum[-1] = 1.0
        u = rng.random(len(idxs))
        pick = np.searchsorted(cum, u, side="right")
        pick = np.minimum(pick, ks.size - 1)
        kvals = ks[pick]
        for j, i in enumerate(idxs):
            kk = int(kvals[j])
            if kk <= 1:
                out[i] = (L,)
                continue
            if kk > L:
                raise AssertionError(f"sampled k={kk} > L={L}")
            ucut = rng.random(L - 1)
            pos = np.argsort(ucut, kind="stable")[:kk - 1]
            cuts = np.sort(pos) + 1  # cut positions 1..L-1 (character indices)
            pieces = []
            prev = 0
            for c in cuts.tolist():
                pieces.append(int(c - prev))
                prev = int(c)
            pieces.append(int(L - prev))
            out[i] = tuple(pieces)
    return out


def sample_null_role(occ_idx: np.ndarray, lengths_vocab: np.ndarray, vocab_symbols: list[np.ndarray],
                     role_train_layouts: list[tuple[int, ...] | None],
                     test_layouts_role: list[tuple[int, ...] | None], test_lengths: np.ndarray,
                     common_indices: np.ndarray, seed: int = LAYOUT_SEEDS["null"]) -> dict:
    """Null layouts: sample train occurrences and test common types from empirical p(k|L) of role layouts."""
    rng = np.random.default_rng(int(seed))  # fresh per role (same request seed)
    n_occ = int(occ_idx.size)
    n_types = int(test_lengths.size)
    occ_types_list = occ_idx.tolist()
    # train targets: occurrences whose role layout is present
    train_target_pos: list[int] = []
    train_target_len: list[int] = []
    train_orig_layouts: list[tuple[int, ...]] = []
    for i in range(n_occ):
        t = occ_types_list[i]
        lay = role_train_layouts[t]
        if lay is not None:
            L = int(lengths_vocab[t])
            train_target_pos.append(i)
            train_target_len.append(L)
            train_orig_layouts.append(lay)
    train_lens_arr = np.array(train_target_len, dtype=np.int64)
    dist_train = k_distribution(train_orig_layouts, train_lens_arr)
    sampled_train = sample_layouts(train_lens_arr, dist_train, rng)
    null_train_occ: list[tuple[int, ...] | None] = [None] * n_occ
    for i, lay in zip(train_target_pos, sampled_train):
        null_train_occ[i] = lay
    # test targets: common types with role layout present
    test_target_pos = [int(t) for t in common_indices.tolist() if test_layouts_role[int(t)] is not None]
    test_target_lens = np.array([int(test_lengths[int(t)]) for t in test_target_pos], dtype=np.int64)
    test_orig_layouts = [test_layouts_role[int(t)] for t in test_target_pos]
    dist_test = k_distribution(test_orig_layouts, test_target_lens)
    sampled_test = sample_layouts(test_target_lens, dist_test, rng)
    null_test_layouts: list[tuple[int, ...] | None] = [None] * n_types
    for t, lay in zip(test_target_pos, sampled_test):
        null_test_layouts[t] = lay
    # marginal diagnostics
    train_stats = marginal_stats(train_orig_layouts, sampled_train, train_lens_arr)
    test_stats = marginal_stats(test_orig_layouts, sampled_test, test_target_lens)
    return {
        "null_train_occ_layouts": null_train_occ,
        "null_test_layouts": null_test_layouts,
        "seed": int(seed), "str_requested": int(seed),
        "train_targets": len(train_target_pos), "test_targets": len(test_target_pos),
        "train_empirical_dist": {str(L): {"ks": ks.tolist(), "p": p.tolist()} for L, (ks, p) in dist_train.items()},
        "test_empirical_dist": {str(L): {"ks": ks.tolist(), "p": p.tolist()} for L, (ks, p) in dist_test.items()},
        "train_marginal_stats": train_stats,
        "test_marginal_stats": test_stats,
    }


def sample_shared_cell(occ_idx: np.ndarray, lengths_vocab: np.ndarray,
                       bpe_train_layouts: list[tuple[int, ...] | None],
                       bpe_test_layouts: list[tuple[int, ...] | None], test_lengths: np.ndarray,
                       common_indices: np.ndarray, seed: int = LAYOUT_SEEDS["shared"]) -> dict:
    """Shared sanity: one layout realization sampled from BPE role p(k|L) train/test used by both roles."""
    rng = np.random.default_rng(int(seed))
    n_occ = int(occ_idx.size)
    n_types = int(test_lengths.size)
    occ_list = occ_idx.tolist()
    train_target_pos: list[int] = []
    train_target_len: list[int] = []
    train_orig_layouts: list[tuple[int, ...]] = []
    for i in range(n_occ):
        t = occ_list[i]
        lay = bpe_train_layouts[t]
        if lay is not None:
            train_target_pos.append(i)
            train_target_len.append(int(lengths_vocab[t]))
            train_orig_layouts.append(lay)
    train_lens_arr = np.array(train_target_len, dtype=np.int64)
    dist_train = k_distribution(train_orig_layouts, train_lens_arr)
    sampled_train = sample_layouts(train_lens_arr, dist_train, rng)
    shared_train_occ: list[tuple[int, ...] | None] = [None] * n_occ
    for i, lay in zip(train_target_pos, sampled_train):
        shared_train_occ[i] = lay
    test_target_pos = [int(t) for t in common_indices.tolist() if bpe_test_layouts[int(t)] is not None]
    test_target_lens = np.array([int(test_lengths[int(t)]) for t in test_target_pos], dtype=np.int64)
    test_orig_layouts = [bpe_test_layouts[int(t)] for t in test_target_pos]
    dist_test = k_distribution(test_orig_layouts, test_target_lens)
    sampled_test = sample_layouts(test_target_lens, dist_test, rng)
    shared_test_layouts: list[tuple[int, ...] | None] = [None] * n_types
    for t, lay in zip(test_target_pos, sampled_test):
        shared_test_layouts[t] = lay
    return {
        "shared_train_occ_layouts": shared_train_occ,
        "shared_test_layouts": shared_test_layouts,
        "seed": int(seed), "str_requested": int(seed),
        "train_targets": len(train_target_pos), "test_targets": len(test_target_pos),
        "train_empirical_dist": {str(L): {"ks": ks.tolist(), "p": p.tolist()} for L, (ks, p) in dist_train.items()},
        "test_empirical_dist": {str(L): {"ks": ks.tolist(), "p": p.tolist()} for L, (ks, p) in dist_test.items()},
        "train_marginal_stats": marginal_stats(train_orig_layouts, sampled_train, train_lens_arr),
        "test_marginal_stats": marginal_stats(test_orig_layouts, sampled_test, test_target_lens),
        "note": "single realization (same train and test layouts) fed to both roles; ensures D_shared == 0 exactly",
    }


def piece_counts_from_layouts(layouts: Iterable[tuple[int, ...] | None]) -> np.ndarray:
    return np.array([len(l) if l is not None else -1 for l in layouts], dtype=np.int64)
