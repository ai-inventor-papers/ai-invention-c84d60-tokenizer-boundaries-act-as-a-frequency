"""P5/P6: boundary features, baselines/boundary regressions, ranking, MI, partial diagnostics."""
from __future__ import annotations

import math
import time
from typing import Any, Iterable

import numpy as np
from loguru import logger
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mutual_info_score
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except Exception:  # pragma: no cover
    HistGradientBoostingRegressor = None

from .config import MORPH_SUFFIXES, N_BOUND_FEATURES, N_BOUND_NO_LEN


# ---------- ranking and correlations ----------
def rank_avg(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks (1-based) via one quicksort; fast replacement for scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="quicksort")
    sx = x[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sx[1:] != sx[:-1]
    starts = np.flatnonzero(diff)
    ends = np.concatenate([starts[1:], np.array([n], dtype=np.int64)])
    avg = (starts.astype(np.float64) + ends.astype(np.float64) + 1.0) * 0.5
    sorted_ranks = np.repeat(avg, ends - starts)
    out = np.empty(n, dtype=np.float64)
    out[order] = sorted_ranks
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size != y.size or x.size == 0:
        return float("nan")
    rx = rank_avg(x)
    ry = rank_avg(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(ry, ry)))
    if den == 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / den)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size or x.size == 0:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    den = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if den == 0.0:
        return float("nan")
    return float(np.dot(xc, yc) / den)


def r2_score(pred: np.ndarray, y: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return float("nan")
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def partial_spearman(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    """Spearman of OLS residuals of x and y on [1, Z] (continuous covariates)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n == 0:
        return float("nan")
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(n, 1)
    A = np.empty((n, Z.shape[1] + 1), dtype=np.float64)
    A[:, 0] = 1.0
    A[:, 1:] = Z
    bx = np.linalg.lstsq(A, x, rcond=None)[0]
    by = np.linalg.lstsq(A, y, rcond=None)[0]
    rx_res = x - A @ bx
    ry_res = y - A @ by
    return spearman(rx_res, ry_res)


# ---------- featurization ----------
def featurize(lengths: np.ndarray, layouts: Iterable[tuple[int, ...] | None]) -> np.ndarray:
    """17 boundary columns for each row: [L,k,p1..p8(padded),n_len1,n_len2,n_len3,n_len4plus,
    first_piece_len,last_piece_len,L/k]. Layout None gives NaN row (must be filtered)."""
    n = len(layouts)
    lengths = np.asarray(lengths, dtype=np.float64)
    out = np.zeros((n, N_BOUND_FEATURES), dtype=np.float64)
    for i, lay in enumerate(layouts):
        if lay is None:
            out[i, :] = np.nan
            continue
        L = lengths[i]
        k = len(lay)
        out[i, 0] = L
        out[i, 1] = k
        for j, p in enumerate(lay[:8]):
            out[i, 2 + j] = p
        # piece-length bins, counts over all pieces
        n1 = n2 = n3 = n4p = 0
        for p in lay:
            if p == 1:
                n1 += 1
            elif p == 2:
                n2 += 1
            elif p == 3:
                n3 += 1
            else:
                n4p += 1
        out[i, 10] = n1
        out[i, 11] = n2
        out[i, 12] = n3
        out[i, 13] = n4p
        out[i, 14] = lay[0]
        out[i, 15] = lay[-1]
        out[i, 16] = L / k if k > 0 else 0.0
    return out


def morph_layout(word: str) -> tuple[int, ...]:
    """Fixed longest suffix match from MORPH_SUFFIXES with non-empty stem; (L,) if none."""
    L = len(word)
    best = None
    best_len = -1
    for suf in MORPH_SUFFIXES:
        if len(word) > len(suf) and word.endswith(suf):
            if len(suf) > best_len:
                best_len = len(suf)
                best = suf
    if best is None:
        return (L,)
    return (L - len(best), len(best))


def morph_layouts(words: list[str]) -> list[tuple[int, ...]]:
    return [morph_layout(w) for w in words]


def layout_code(layouts: Iterable[tuple[int, ...] | None]) -> tuple[np.ndarray, dict]:
    """Map distinct layout tuples to contiguous integer codes (sorted by tuple) for MI."""
    mapping: dict[tuple[int, ...], int] = {}
    codes = []
    for lay in layouts:
        if lay is None:
            continue
        if lay not in mapping:
            mapping[lay] = len(mapping)
        codes.append(mapping[lay])
    return np.asarray(codes, dtype=np.int64), mapping


def freq_quartile(y: np.ndarray) -> np.ndarray:
    """Quartile labels 0..3 by stable rank of y (lowest quartile 0)."""
    n = y.size
    order = np.argsort(y, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n, dtype=np.int64)
    return np.clip((ranks * 4) // max(n, 1), 0, 3)


# ---------- OOF models ----------
def _folds_array(fold_ids: np.ndarray) -> np.ndarray:
    return np.asarray(fold_ids, dtype=np.int64)


def oof_ridge(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, alpha: float = 1.0,
              scale: bool = True) -> np.ndarray:
    """5-fold OOF Ridge (StandardScaler + Ridge(alpha=1.0)) by fold_id."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    folds = _folds_array(fold_ids)
    pred = np.zeros(n, dtype=np.float64)
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        if not np.any(va):
            continue
        if not np.any(tr):
            pred[va] = y.mean()
            continue
        Xtr = X[tr]
        Xva = X[va]
        if scale:
            scaler = StandardScaler()
            scaler.fit(Xtr)
            Xtr = scaler.transform(Xtr)
            Xva = scaler.transform(Xva)
        model = Ridge(alpha=alpha)
        model.fit(Xtr, y[tr])
        pred[va] = model.predict(Xva)
    return pred


def oof_char_models(words: list[str], Xls: np.ndarray | None, y: np.ndarray, fold_ids: np.ndarray,
                    tfidf: bool = True) -> dict[str, np.ndarray | float]:
    """OOF char TF-IDF (analyzer=char, ngram_range=(2,4), lowercase=False, sublinear_tf=True,
    docs '^'+word+'$'), OOF char LS ridge on [L,S_base_letters], and combined TF-IDF+LS."""
    n = y.size
    folds = _folds_array(fold_ids)
    pred_tf = np.zeros(n, dtype=np.float64) if tfidf else None
    pred_ls = np.zeros(n, dtype=np.float64) if Xls is not None else None
    pred_comb = np.zeros(n, dtype=np.float64) if (tfidf and Xls is not None) else None
    docs = ["^" + w + "$" for w in words]
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        if not np.any(va):
            continue
        tr_idx = np.flatnonzero(tr)
        va_idx = np.flatnonzero(va)
        Xtr_tf = Xva_tf = None
        if tfidf:
            if tr_idx.size == 0:
                pred_tf[va_idx] = float(y[va_idx].mean())
                if Xls is not None:
                    pred_comb[va_idx] = float(y[va_idx].mean())
            else:
                vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False,
                                      sublinear_tf=True)
                Xtr_tf = vec.fit_transform([docs[i] for i in tr_idx])
                Xva_tf = vec.transform([docs[i] for i in va_idx])
                ridge_tf = Ridge(alpha=1.0)
                ridge_tf.fit(Xtr_tf, y[tr_idx])
                pred_tf[va_idx] = ridge_tf.predict(Xva_tf)
        if Xls is not None:
            Xtr_ls = Xls[tr_idx]
            Xva_ls = Xls[va_idx]
            if tr_idx.size == 0:
                pred_ls[va_idx] = float(y[va_idx].mean())
            else:
                scaler = StandardScaler()
                scaler.fit(Xtr_ls)
                Xtr_sc = scaler.transform(Xtr_ls)
                Xva_sc = scaler.transform(Xva_ls)
                ridge_ls = Ridge(alpha=1.0)
                ridge_ls.fit(Xtr_sc, y[tr_idx])
                pred_ls[va_idx] = ridge_ls.predict(Xva_sc)
                if tfidf and pred_comb is not None:
                    # combined: TF-IDF sparse + scaled dense [L, S_base_letters]
                    Xtr_comb = sparse.hstack([sparse.csr_matrix(Xtr_tf), sparse.csr_matrix(Xtr_sc)], format="csr")
                    Xva_comb = sparse.hstack([sparse.csr_matrix(Xva_tf), sparse.csr_matrix(Xva_sc)], format="csr")
                    ridge_comb = Ridge(alpha=1.0)
                    ridge_comb.fit(Xtr_comb, y[tr_idx])
                    pred_comb[va_idx] = ridge_comb.predict(Xva_comb)
    out: dict[str, Any] = {}
    if pred_ls is not None:
        out["char_ls_pred"] = pred_ls
    if tfidf:
        out["char_tfidf_pred"] = pred_tf
    if tfidf and Xls is not None:
        out["char_combined_pred"] = pred_comb
    return out


def oof_histgb(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    if HistGradientBoostingRegressor is None:
        return np.full(y.size, np.nan, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    folds = _folds_array(fold_ids)
    pred = np.zeros(y.size, dtype=np.float64)
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        if not np.any(va):
            continue
        if not np.any(tr):
            pred[va] = float(y[va].mean())
            continue
        model = HistGradientBoostingRegressor(random_state=0)
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
    return pred


def model_diag(pred: np.ndarray, y: np.ndarray) -> dict:
    return {
        "spearman": spearman(pred, y),
        "pearson": pearson(pred, y),
        "r2": r2_score(pred, y),
    }


def recompute_oof_rhos(preds: dict[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    return {k.replace("_pred", "") + "_rho": spearman(v, y) for k, v in preds.items()}


def fit_boundary_models(words: list[str], lengths: np.ndarray, layouts: list[tuple[int, ...] | None],
                        base_letters: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                        morph_lays: list[tuple[int, ...]], include_histgb: bool = True,
                        include_char: bool = True, tfidf: bool = True,
                        exclude_len: bool = False) -> dict:
    """Fit OOF models for a mask-subset. Returns predictions and rho summaries."""
    n = len(words)
    lengths_f = np.asarray(lengths, dtype=np.float64)
    X_len = lengths_f.reshape(n, 1)
    k_arr = np.array([len(l) if l is not None else np.nan for l in layouts], dtype=np.float64)
    if np.any(np.isnan(k_arr)):
        raise ValueError("layouts must be present for subset rows")
    X_density = np.column_stack([lengths_f, k_arr])
    X_bound = featurize(lengths_f, layouts)
    X_bound_no_len = X_bound[:, 1:1 + N_BOUND_NO_LEN]  # 16 cols (drops L)
    out: dict[str, Any] = {"n": n}
    preds: dict[str, np.ndarray] = {}
    pred_len = oof_ridge(X_len, y, fold_ids, alpha=1.0, scale=True)
    preds["len"] = pred_len
    if exclude_len:
        preds["density"] = None
        preds["bound_no_len"] = None
        preds["morph"] = None
    else:
        preds["density"] = oof_ridge(X_density, y, fold_ids, alpha=1.0, scale=True)
        preds["bound_no_len"] = oof_ridge(X_bound_no_len, y, fold_ids, alpha=1.0, scale=True)
        X_morph = featurize(lengths_f, morph_lays)
        preds["morph"] = oof_ridge(X_morph, y, fold_ids, alpha=1.0, scale=True)
    preds["bound"] = oof_ridge(X_bound, y, fold_ids, alpha=1.0, scale=True)
    if include_char:
        base_letters = np.asarray(base_letters, dtype=np.float64)
        Xls = np.column_stack([lengths_f, base_letters])
        cm = oof_char_models(words, Xls, y, fold_ids, tfidf=tfidf)
        for k, v in cm.items():
            preds[k] = v
    if include_histgb:
        preds["histgb_bound"] = oof_histgb(X_bound, y, fold_ids)
        preds["histgb_len"] = oof_histgb(X_len, y, fold_ids)
    rhos: dict[str, Any] = {}
    for k, v in preds.items():
        if v is None or not np.all(np.isfinite(v)):
            rhos[k + "_rho"] = float("nan")
        else:
            rhos[k + "_rho"] = spearman(v, y)
            rhos[k + "_diag"] = model_diag(v, y)
    out["preds"] = preds
    out["rhos"] = rhos
    rho_len = rhos["len_rho"]
    rho_bound = rhos["bound_rho"]
    extra: dict[str, Any] = {"B_extra_T": rho_bound - rho_len}
    if not exclude_len:
        extra["B_extra_content_T"] = rho_bound - rhos["char_combined_rho"] if "char_combined_rho" in rhos else float("nan")
        extra["B_extra_content_tfidf_T"] = rho_bound - rhos["char_tfidf_rho"] if "char_tfidf_rho" in rhos else float("nan")
        extra["B_extra_content_ls_T"] = rho_bound - rhos["char_ls_rho"] if "char_ls_rho" in rhos else float("nan")
        extra["B_extra_layout_T"] = rho_bound - rhos["density_rho"]
        extra["B_extra_morph_T"] = rho_bound - rhos["morph_rho"]
        extra["B_extra_no_len_T"] = rhos["bound_no_len_rho"] - rho_len
        if include_histgb and np.isfinite(rhos.get("histgb_bound_rho", float("nan"))):
            extra["hg_extra_T"] = rhos["histgb_bound_rho"] - rhos["histgb_len_rho"]
    out["extra"] = extra
    out["base_rhos"] = {
        "rho_len": rho_len,
        "rho_density": rhos.get("density_rho"),
        "rho_bound": rho_bound,
        "rho_bound_no_len": rhos.get("bound_no_len_rho"),
        "rho_char_ls": rhos.get("char_ls_rho"),
        "rho_char_tfidf": rhos.get("char_tfidf_rho"),
        "rho_char_combined": rhos.get("char_combined_rho"),
        "rho_morph": rhos.get("morph_rho"),
        "rho_histgb_bound": rhos.get("histgb_bound_rho"),
        "rho_histgb_len": rhos.get("histgb_len_rho"),
    }
    return out


def boundary_diagnostics(words: list[str], layouts: list[tuple[int, ...] | None], y: np.ndarray,
                        length: np.ndarray, base_letters: np.ndarray) -> dict:
    """MI with frequency quartile in bits, piece_count>8 count, partial Spearman diagnostics."""
    k = np.array([len(l) for l in layouts], dtype=np.float64)
    q = freq_quartile(np.asarray(y, dtype=np.float64))
    codes, mapping = layout_code(layouts)
    mi_pc = float(mutual_info_score(k.astype(np.int64), q)) / math.log(2.0)
    mi_layout = float(mutual_info_score(codes, q)) / math.log(2.0)
    n_k_gt8 = int(np.sum(k > 8))
    pc_rho_y = spearman(k, y)
    p_len = partial_spearman(k, y, np.asarray(length, dtype=np.float64).reshape(-1, 1))
    p_content = partial_spearman(k, y, np.column_stack([np.asarray(length, dtype=np.float64),
                                                        np.asarray(base_letters, dtype=np.float64)]))
    return {
        "MI_piececount_quartile_bits": mi_pc,
        "MI_layout_quartile_bits": mi_layout,
        "n_distinct_layouts": len(mapping),
        "n_piececount_gt8": n_k_gt8,
        "piececount_gt8_fraction": n_k_gt8 / max(len(layouts), 1),
        "spearman_piececount_y": pc_rho_y,
        "partial_spearman_piececount_y_given_length": p_len,
        "partial_spearman_piececount_y_given_length_S_base_letters": p_content,
    }


def q_metrics_for_role(base_l, base_a, base_r, marked_l, marked_a, marked_r, y: np.ndarray,
                       lengths: np.ndarray, piececounts: np.ndarray) -> dict:
    """P5 Q metrics for one role on a row-aligned set (common mask rows).
    Returns rho, Delta (marked-base) and D (unigram-bpe at caller level supplied separately)."""
    out: dict[str, Any] = {}
    sigs = {"letters": (base_l, marked_l), "all": (base_a, marked_a), "raw": (base_r, marked_r)}
    for sig, (b, m) in sigs.items():
        rb = spearman(b, y)
        rm = spearman(m, y)
        delta = rm - rb
        out[f"rho_base_{sig}"] = rb
        out[f"rho_marked_{sig}"] = rm
        out[f"Delta_T_{sig}"] = delta
    # partial Delta for Z=(length), Z=(length,piece_count)
    Zlen = np.asarray(lengths, dtype=np.float64).reshape(-1, 1)
    Zpc = np.column_stack([lengths, piececounts])
    for sig, (b, m) in sigs.items():
        pb_len = partial_spearman(m, y, Zlen) - partial_spearman(b, y, Zlen)
        pb_pc = partial_spearman(m, y, Zpc) - partial_spearman(b, y, Zpc)
        out[f"partial_Delta_T_{sig}_Zlen"] = pb_len
        out[f"partial_Delta_T_{sig}_Zlength_piececount"] = pb_pc
    return out


def q_partial(base_l, base_a, base_r, marked_l, marked_a, marked_r, y: np.ndarray,
              lengths: np.ndarray, piececounts: np.ndarray) -> dict:
    """Partial Spearman values themselves (not deltas) for a role, needed for bootstrap."""
    Zlen = np.asarray(lengths, dtype=np.float64).reshape(-1, 1)
    Zpc = np.column_stack([lengths, piececounts])
    out: dict[str, float] = {}
    for sig, (b, m) in {"letters": (base_l, marked_l), "all": (base_a, marked_a),
                        "raw": (base_r, marked_r)}.items():
        out[f"p_base_{sig}_Zlen"] = partial_spearman(b, y, Zlen)
        out[f"p_marked_{sig}_Zlen"] = partial_spearman(m, y, Zlen)
        out[f"p_base_{sig}_Zpc"] = partial_spearman(b, y, Zpc)
        out[f"p_marked_{sig}_Zpc"] = partial_spearman(m, y, Zpc)
    return out
