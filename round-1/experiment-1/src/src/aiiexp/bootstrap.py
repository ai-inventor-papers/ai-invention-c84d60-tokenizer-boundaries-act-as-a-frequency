"""P8 paired bootstrap for Spearman/partial Spearman quantities, plus cross-set reduction combos."""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from loguru import logger

from .config import BOOTSTRAP_B, BOOTSTRAP_SEED
from .features import rank_avg, spearman

SIG_WORD = {"l": "letters", "a": "all", "r": "raw"}


def _clean(v: Any) -> Any:
    """Convert non-finite floats/NaN to None and numpy arrays/scalars for strict JSON."""
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not math.isfinite(f):
            return None
        return f
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def residualize_matrix(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """OLS residuals of each column of X on [1, Z] (no explicit intercept column); preserves zero mean."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    Xc = X - X.mean(axis=0)
    Zc = Z - Z.mean(axis=0)
    if Z.shape[1] == 1:
        var = float(np.dot(Zc[:, 0], Zc[:, 0]))
        if var <= 0.0:
            return Xc
        beta = (Zc.T @ Xc) / var  # shape (1, m)
        return Xc - Zc @ beta
    cov = Zc.T @ Zc  # k x k
    if not np.all(np.isfinite(cov)) or np.linalg.matrix_rank(cov) < Z.shape[1]:
        return Xc
    try:
        inv = np.linalg.inv(cov)
    except Exception:
        inv = np.linalg.pinv(cov)
    beta = inv @ (Zc.T @ Xc)
    return Xc - Zc @ beta


def _centered_ranks(x: np.ndarray) -> np.ndarray | None:
    if not np.all(np.isfinite(x)):
        return None
    r = rank_avg(x)
    return r - r.mean()


def _rho_ranks(rx_c: np.ndarray, ry_c: np.ndarray) -> float:
    den = math.sqrt(float(np.dot(rx_c, rx_c)) * float(np.dot(ry_c, ry_c)))
    if den == 0.0:
        return float("nan")
    return float(np.dot(rx_c, ry_c) / den)


def derive_quantities(rho: dict[str, Any], part: dict[str, Any],
                      extra_defs: list[tuple[str, str, str]],
                      diff_defs: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Combine rho__/p__ entries into named quantities. Works for scalars and arrays."""
    q = dict(rho)
    q.update(part)
    # marked/base deltas
    marked_keys = [k for k in rho if k.startswith("rho__marked_")]
    parsed: list[tuple[str, str, str, str]] = []  # (vecname, arm, role, sig)
    for k in marked_keys:
        vec = k[len("rho__"):]
        bits = vec.split("_")
        if len(bits) < 4:
            continue
        arm, role, sig = "_".join(bits[1:-2]), bits[-2], bits[-1]
        parsed.append((vec, arm, role, sig))
    for vec, arm, role, sig in parsed:
        bk = f"rho__base_{sig}"
        if bk not in rho:
            continue
        q[f"Delta__{arm}_{role}_{SIG_WORD.get(sig, sig)}"] = rho[k := f"rho__{vec}"] - rho[bk]
    # D = Delta_unigram - Delta_bpe
    arms = sorted(set(arm for _, arm, _, _ in parsed))
    for arm in arms:
        for sig in ("l", "a", "r"):
            kb = f"Delta__{arm}_b_{SIG_WORD[sig]}"
            ku = f"Delta__{arm}_u_{SIG_WORD[sig]}"
            if kb in q and ku in q:
                q[f"D__{arm}_{SIG_WORD[sig]}"] = q[ku] - q[kb]
    # partial deltas
    for vec, arm, role, sig in parsed:
        sw = SIG_WORD.get(sig, sig)
        # Zlen: p_base shared across roles
        p_m_zlen = part.get(f"p__{vec}__Zlen")
        p_b_zlen = part.get(f"p__base_{sig}__Zlen")
        if p_m_zlen is not None and p_b_zlen is not None:
            q[f"partial_Delta__{arm}_{role}_{sw}_Zlen"] = p_m_zlen - p_b_zlen
        # role-specific Zpc
        zk = f"Zpc_{role}"
        p_m_zpc = part.get(f"p__{vec}__{zk}")
        p_b_zpc = part.get(f"p__base_{sig}__{zk}")
        if p_m_zpc is not None and p_b_zpc is not None:
            q[f"partial_Delta__{arm}_{role}_{sw}_Zpc"] = p_m_zpc - p_b_zpc
    for arm in arms:
        for sig in ("l", "a", "r"):
            sw = SIG_WORD[sig]
            kb = f"partial_Delta__{arm}_b_{sw}_Zlen"
            ku = f"partial_Delta__{arm}_u_{sw}_Zlen"
            if kb in q and ku in q:
                q[f"partial_D__{arm}_{sw}_Zlen"] = q[ku] - q[kb]
            kb = f"partial_Delta__{arm}_b_{sw}_Zpc"
            ku = f"partial_Delta__{arm}_u_{sw}_Zpc"
            if kb in q and ku in q:
                q[f"partial_D__{arm}_{sw}_Zpc"] = q[ku] - q[kb]
    # extra OOF/model defs: rho__a - rho__b
    for qname, va, vb in extra_defs:
        ka, kb = f"rho__{va}", f"rho__{vb}"
        if ka in rho and kb in rho:
            q[qname] = rho[ka] - rho[kb]
    # diff defs: q_a - q_b
    for qname, qa, qb in diff_defs:
        if qa in q and qb in q:
            q[qname] = q[qa] - q[qb]
    return q


def _eval_point(y: np.ndarray, arrays: dict[str, np.ndarray], val_names: list[str],
                z_specs: list[dict]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    rho_point: dict[str, float] = {}
    for name in val_names:
        rho_point[f"rho__{name}"] = spearman(np.asarray(arrays[name], dtype=np.float64),
                                           np.asarray(y, dtype=np.float64))
    part_point: dict[str, float] = {}
    for spec in z_specs:
        key = spec["key"]
        z = np.asarray(spec["z"], dtype=np.float64)
        cols = spec["cols"]
        X = np.stack([np.asarray(arrays[c], dtype=np.float64) for c in cols], axis=1)
        R = residualize_matrix(X, z)
        ry = _centered_ranks(R[:, 0])
        for j in range(1, len(cols)):
            rx = _centered_ranks(R[:, j])
            part_point[f"p__{cols[j]}__{key}"] = _rho_ranks(rx, ry) if rx is not None and ry is not None else float("nan")
    return rho_point, part_point, {}


def bootstrap_set(y: np.ndarray, arrays: dict[str, np.ndarray], val_names: list[str],
                  z_specs: list[dict], extra_defs: list[tuple[str, str, str]],
                  diff_defs: list[tuple[str, str, str]], B: int = BOOTSTRAP_B,
                  seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap on one analysis set (same draw index for every vector).

    z_specs entries: {"key": "...", "z": np.ndarray, "cols": [array names incl 'y' first]}.
    Returns point/sample quantities and CI summary.
    """
    t0 = time.time()
    y = np.asarray(y, dtype=np.float64)
    n = int(y.size)
    if n == 0:
        raise ValueError("empty bootstrap set")
    # point estimates via direct full-set computation (not bootstrap mean)
    rho_point, part_point, _ = _eval_point(y, arrays, val_names, z_specs)
    q_point = derive_quantities(rho_point, part_point, extra_defs, diff_defs)

    B = int(B)
    rng = np.random.default_rng(int(seed))
    vec_valid: dict[str, bool] = {}
    for name in val_names:
        v = np.asarray(arrays[name], dtype=np.float64)
        vec_valid[name] = bool(np.all(np.isfinite(v)) and v.size == n)

    # pre-check partial cols finite
    zinfo: list[dict] = []
    for spec in z_specs:
        cols = spec["cols"]
        all_fin = all(np.all(np.isfinite(np.asarray(arrays[c], dtype=np.float64))) for c in cols)
        zfin = bool(np.all(np.isfinite(np.asarray(spec["z"], dtype=np.float64))))
        zinfo.append({"key": spec["key"], "cols": cols, "z": np.asarray(spec["z"], dtype=np.float64),
                      "finite": all_fin and zfin})

    rho_samples: dict[str, np.ndarray] = {name: np.full(B, np.nan, dtype=np.float64) for name in val_names}
    part_samples: dict[str, np.ndarray] = {}
    for spec in zinfo:
        for c in spec["cols"][1:]:
            part_samples[f"{c}__{spec['key']}"] = np.full(B, np.nan, dtype=np.float64)

    # arrays for cols (stack values cached)
    z_cols_arrays = [[np.asarray(arrays[c], dtype=np.float64) for c in spec["cols"]] for spec in zinfo]

    for b in range(B):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        ry = _centered_ranks(yb)
        if ry is None:
            continue
        # full-vector rhos
        for name in val_names:
            if not vec_valid[name]:
                continue
            rx = _centered_ranks(np.asarray(arrays[name], dtype=np.float64)[idx])
            if rx is not None:
                rho_samples[name][b] = _rho_ranks(rx, ry)
        # partial residuals
        for spec, cs_arrays in zip(zinfo, z_cols_arrays):
            if not spec["finite"]:
                continue
            zb = spec["z"][idx]
            # stacked values for this draw
            X = np.stack([a[idx] for a in cs_arrays], axis=1)
            R = residualize_matrix(X, zb)
            ry_res = _centered_ranks(R[:, 0])
            if ry_res is None:
                continue
            key = spec["key"]
            cols = spec["cols"]
            for j in range(1, len(cols)):
                rx_res = _centered_ranks(R[:, j])
                if rx_res is not None:
                    part_samples[f"{cols[j]}__{key}"][b] = _rho_ranks(rx_res, ry_res)

    # derive quantity sample arrays
    rho_dict = {f"rho__{name}": rho_samples[name] for name in val_names}
    part_dict = {f"p__{ck}": arr for ck, arr in part_samples.items()}
    q_samples = derive_quantities(rho_dict, part_dict, extra_defs, diff_defs)

    # sanity: point should equal derived point from rho_point/part_point (already is by construction)
    summary: dict[str, Any] = {}
    for qname, arr in q_samples.items():
        pt = q_point.get(qname)
        finite_arr = arr[np.isfinite(arr)]
        if finite_arr.size == 0:
            ci_low = ci_high = sd = half = None
            n_finite = 0
        else:
            ci_low = float(np.percentile(finite_arr, 2.5))
            ci_high = float(np.percentile(finite_arr, 97.5))
            sd = float(np.std(finite_arr, ddof=1)) if finite_arr.size > 1 else None
            half = (ci_high - ci_low) / 2.0
            n_finite = int(finite_arr.size)
        excludes = None
        if ci_low is not None:
            excludes = bool(ci_low > 0.0 or ci_high < 0.0)
        summary[qname] = {
            "point": _clean(pt),
            "ci_low": _clean(ci_low),
            "ci_high": _clean(ci_high),
            "sd": _clean(sd),
            "half_width": _clean(half),
            "ci_excludes_zero": excludes,
            "n_finite_boot": n_finite,
            "B": B,
            "n": n,
            "seed": int(seed),
        }
    meta = {
        "B_requested": int(B),
        "B_used": int(B),
        "seed": int(seed),
        "n": n,
        "point_method": "direct full-set recomputation (not bootstrap mean)",
        "ci_method": "percentile 2.5/97.5 of paired iid-with-replacement bootstrap draws",
        "sd_method": "np.std(ddof=1) over finite bootstrap samples",
        "n_quantities": len(q_samples),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    return {
        "point": q_point,
        "samples": q_samples,
        "summary": summary,
        "meta": meta,
    }


def combine_difference(a_point: float | None, b_point: float | None,
                       a_samples: np.ndarray | None, b_samples: np.ndarray | None,
                       name: str, seta: str = "", setb: str = "") -> dict:
    """Point/CI for a_point - b_point using sample arrays aligned by bootstrap draw index."""
    if a_samples is None or b_samples is None:
        diff_arr = None
    else:
        L = min(a_samples.size, b_samples.size)
        diff_arr = a_samples[:L] - b_samples[:L]
    pt = None
    if a_point is not None and b_point is not None:
        pt = float(a_point) - float(b_point)
    ci_low = ci_high = sd = half = None
    n_finite = 0
    excludes = None
    if diff_arr is not None:
        fin = diff_arr[np.isfinite(diff_arr)]
        if fin.size > 0:
            ci_low = float(np.percentile(fin, 2.5))
            ci_high = float(np.percentile(fin, 97.5))
            sd = float(np.std(fin, ddof=1)) if fin.size > 1 else None
            half = (ci_high - ci_low) / 2.0
            n_finite = int(fin.size)
            excludes = bool(ci_low > 0.0 or ci_high < 0.0)
    return {
        "quantity": name,
        "point": _clean(pt),
        "ci_low": _clean(ci_low),
        "ci_high": _clean(ci_high),
        "sd": _clean(sd),
        "half_width": _clean(half),
        "ci_excludes_zero": excludes,
        "n_finite_boot": n_finite,
        "set_a": seta,
        "set_b": setb,
        "sample_array": diff_arr if diff_arr is not None else None,
    }


def sanitize_for_json(obj: Any) -> Any:
    return _clean(obj)
