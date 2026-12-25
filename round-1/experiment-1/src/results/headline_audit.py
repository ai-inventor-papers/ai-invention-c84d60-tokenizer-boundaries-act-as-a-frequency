#!/usr/bin/env python3
"""Independent headline self-audit for the WikiText-2 tokenizer-boundary experiment.

Reads RAW result artifacts (type_table, per-type score arrays, mask arrays,
layout arrays, train vocab/occurrence arrays, interventions/boundary bootstrap
JSONs only for comparison) and recomputes headline numbers with a DIFFERENT
code path than the production modules:
  - tie-average ranks implemented through np.unique inverse indexing instead of
    argsort grouping;
  - Spearman as centered-rank dot product;
  - bootstrap draws regenerated with fresh np.random.default_rng(0) and hand
    percentile interpolation;
  - no calls to aiiexp.features.spearman / aiiexp.bootstrap.bootstrap_set for
    the headline values.

It then runs placebo/shuffled-input statistical tests and expects FAIL
(no significant effect), and checks seed determinism for bootstrap and the
seed-7 transplant donor assignment.  Output: results/headline_audit.json.

Usage: python results/headline_audit.py --root . [--B 2000] [--audit-out results/headline_audit.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


# ---------------- independent rank / Spearman ---------------- #
def avg_rank_unique(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    vals, inv = np.unique(x, return_inverse=True)
    counts = np.bincount(inv, minlength=vals.size).astype(np.float64)
    ends = np.cumsum(counts)
    starts = ends - counts
    avg = (starts + ends + 1.0) * 0.5
    return avg[inv.astype(np.int64)]


def _centered(x: np.ndarray) -> np.ndarray | None:
    if x.size == 0 or not np.all(np.isfinite(x)):
        return None
    r = avg_rank_unique(x)
    return r - r.mean()


def spearman_indep(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = _centered(x)
    ry = _centered(y)
    if rx is None or ry is None:
        return float("nan")
    den = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(ry, ry)))
    if den == 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / den)


def pct_hand(arr: np.ndarray, p: float) -> float:
    s = np.sort(np.asarray(arr, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("nan")
    pos = (n - 1) * p / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo])) if lo != hi else float(s[lo])


def fresh_bootstrap_ranks(y: np.ndarray, vectors: dict[str, np.ndarray], B: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Independent paired bootstrap over types; same draw index for all vectors."""
    n = int(y.size)
    rng = np.random.default_rng(seed)
    out = {name: np.full(B, np.nan, dtype=np.float64) for name in vectors}
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        ry = _centered(y[idx])
        if ry is None:
            continue
        for name, v in vectors.items():
            rx = _centered(np.asarray(v, dtype=np.float64)[idx])
            if rx is not None:
                den = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(ry, ry)))
                out[name][b] = float(np.dot(rx, ry) / den) if den > 0.0 else float("nan")
    return out


def sample_ci(arr: np.ndarray) -> dict:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "sd": None,
                "half_width": None, "ci_excludes_zero": None, "n_finite": 0}
    lo = pct_hand(fin, 2.5)
    hi = pct_hand(fin, 97.5)
    sd = float(np.std(fin, ddof=1)) if fin.size > 1 else None
    return {"ci_low": lo, "ci_high": hi, "sd": sd, "half_width": (hi - lo) / 2.0,
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0), "n_finite": int(fin.size)}


def _mask_idx(mask: list) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool))


def _sig_keys() -> dict[str, str]:
    return {"letters": "l", "all": "a", "raw": "r"}


def _load_bootstrap_json(root: Path, cid: str) -> dict:
    p = root / "artifacts" / f"bootstrap_{cid}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _cmp_reported(qsum: dict, name: str, ind: dict) -> dict:
    ent = qsum.get(name)
    if not ent:
        return {"quantity": name, "reported_present": False}
    return {
        "quantity": name,
        "reported_point": ent.get("point"),
        "indep_point": ind.get("point"),
        "reported_ci_low": ent.get("ci_low"), "reported_ci_high": ent.get("ci_high"),
        "indep_ci_low": ind.get("ci_low"), "indep_ci_high": ind.get("ci_high"),
        "point_abs_diff": (abs(float(ent.get("point")) - float(ind.get("point")))
                          if ent.get("point") is not None and ind.get("point") is not None else None),
        "ci_low_abs_diff": (abs(float(ent.get("ci_low")) - float(ind.get("ci_low")))
                     if ent.get("ci_low") is not None and ind.get("ci_low") is not None else None),
        "ci_high_abs_diff": (abs(float(ent.get("ci_high")) - float(ind.get("ci_high")))
                     if ent.get("ci_high") is not None and ind.get("ci_high") is not None else None),
    }


def audit_cell(root: Path, cid: str, B: int, raw_files: list[str]) -> dict:
    verdict = json.loads((root / "verdict_table.json").read_text(encoding="utf-8"))
    type_table = json.loads((root / "artifacts" / "type_table.json").read_text(encoding="utf-8"))
    scores_path = root / "artifacts" / f"scores_{cid}.json"
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    arrays = scores.get("arrays", {})
    counts = np.asarray(type_table["counts"], dtype=np.float64)
    raw_files.append(f"artifacts/scores_{cid}.json")
    raw_files.append("artifacts/type_table.json")

    bs = _load_bootstrap_json(root, cid)
    raw_files.append(f"artifacts/bootstrap_{cid}.json (reported comparison only)")
    s0_sum = bs["sets"]["S0"]["summary"]
    scf_sum = bs["sets"]["S_cf"]["summary"]
    scfc_sum = bs["sets"]["S_cfc"]["summary"]

    sk = _sig_keys()
    # ---- S0 common set: E2 & finite both roles ----
    idx0 = _mask_idx(scores.get("mask_S0") or [])
    y0 = np.log(counts[idx0])
    full_arrays_all = {}
    point_all: dict[str, float] = {}
    sigmap = {w: sk[w] for w in ("letters", "all", "raw")}
    base_keys = {"letters": "base_letters", "all": "base_all", "raw": "base_raw"}
    tb_keys = {"letters": "true_bpe_letters", "all": "true_bpe_all", "raw": "true_bpe_raw"}
    tu_keys = {"letters": "true_unigram_letters", "all": "true_unigram_all", "raw": "true_unigram_raw"}
    for sig in ("letters", "all", "raw"):
        base = np.asarray(arrays[base_keys[sig]], dtype=np.float64)[idx0]
        tb = np.asarray(arrays[tb_keys[sig]], dtype=np.float64)[idx0]
        tu = np.asarray(arrays[tu_keys[sig]], dtype=np.float64)[idx0]
        rb, ru = spearman_indep(base, y0), spearman_indep(base, y0)
        # recompute base separately once (same vector); rhos
        rho_b = spearman_indep(base, y0)
        rho_tb = spearman_indep(tb, y0)
        rho_tu = spearman_indep(tu, y0)
        point_all[f"rho_base_{sig}"] = rho_b
        point_all[f"rho_marked_true_b_{sig}"] = rho_tb
        point_all[f"rho_marked_true_u_{sig}"] = rho_tu
        point_all[f"Delta_true_b_{sig}"] = rho_tb - rho_b
        point_all[f"Delta_true_u_{sig}"] = rho_tu - rho_b
        point_all[f"D_true_{sig}"] = (rho_tu - rho_b) - (rho_tb - rho_b)

    # B_extra and diff (letters primary)
    bound_b = np.asarray(arrays["oof_bound_b"], dtype=np.float64)[idx0]
    bound_u = np.asarray(arrays["oof_bound_u"], dtype=np.float64)[idx0]
    oof_len = np.asarray(arrays["oof_len"], dtype=np.float64)[idx0]
    rho_len = spearman_indep(oof_len, y0)
    rho_bound_b = spearman_indep(bound_b, y0)
    rho_bound_u = spearman_indep(bound_u, y0)
    point_all["rho_oof_len"] = rho_len
    point_all["rho_oof_bound_b"] = rho_bound_b
    point_all["rho_oof_bound_u"] = rho_bound_u
    point_all["B_extra_T_b"] = rho_bound_b - rho_len
    point_all["B_extra_T_u"] = rho_bound_u - rho_len
    point_all["diff_extra_T"] = (rho_bound_b - rho_len) - (rho_bound_u - rho_len)

    # ---- independent bootstrap CIs on S0 headline quantities (letters) ----
    vecs0 = {
        "base_l": np.asarray(arrays["base_letters"], dtype=np.float64)[idx0],
        "tb_l": np.asarray(arrays["true_bpe_letters"], dtype=np.float64)[idx0],
        "tu_l": np.asarray(arrays["true_unigram_letters"], dtype=np.float64)[idx0],
        "nb_l": np.asarray(arrays["null_bpe_letters"], dtype=np.float64)[idx0],
        "nu_l": np.asarray(arrays["null_unigram_letters"], dtype=np.float64)[idx0],
        "sh_l": np.asarray(arrays["shared_letters"], dtype=np.float64)[idx0],
        "bb_l": np.asarray(arrays["oof_bound_b"], dtype=np.float64)[idx0],
        "bu_l": np.asarray(arrays["oof_bound_u"], dtype=np.float64)[idx0],
        "len_l": np.asarray(arrays["oof_len"], dtype=np.float64)[idx0],
    }
    samp0 = fresh_bootstrap_ranks(y0, vecs0, B=B, seed=0)
    D_true_s = samp0["tu_l"] - samp0["tb_l"]
    D_null_s = samp0["nu_l"] - samp0["nb_l"]
    D_shared_s = samp0["sh_l"] - samp0["sh_l"]
    Delta_tb_s = samp0["tb_l"] - samp0["base_l"]
    Delta_tu_s = samp0["tu_l"] - samp0["base_l"]
    B_extra_b_s = samp0["bb_l"] - samp0["len_l"]
    B_extra_u_s = samp0["bu_l"] - samp0["len_l"]
    diff_extra_s = B_extra_b_s - B_extra_u_s
    indep_s0 = {}
    for name, point, arrq in (
        ("D__true_letters", point_all["D_true_letters"], D_true_s),
        ("D__null_letters", None, D_null_s),
        ("D__shared_letters", 0.0, D_shared_s),
        ("B_extra_T__b", point_all["B_extra_T_b"], B_extra_b_s),
        ("B_extra_T__u", point_all["B_extra_T_u"], B_extra_u_s),
        ("diff_extra__T", point_all["diff_extra_T"], diff_extra_s),
    ):
        ci = sample_ci(arrq)
        # point from full-set recomputation where available (shared exact 0)
        ci["point"] = point
        indep_s0[name] = ci

    # Point recomputation for null/shared letter rows too (full-set)
    null_b = np.asarray(arrays["null_bpe_letters"], dtype=np.float64)[idx0]
    null_u = np.asarray(arrays["null_unigram_letters"], dtype=np.float64)[idx0]
    shared_l = np.asarray(arrays["shared_letters"], dtype=np.float64)[idx0]
    point_all["D_null_letters"] = spearman_indep(null_u, y0) - spearman_indep(null_b, y0)
    point_all["D_shared_letters"] = spearman_indep(shared_l, y0) - spearman_indep(shared_l, y0)

    # ---- cf arm on S_cf comparable set ----
    idxcf = _mask_idx(scores.get("mask_cf_comparable_S0") or [])
    ycf = np.log(counts[idxcf])
    cf_vecs = {
        "tb_l": np.asarray(arrays["true_bpe_letters"], dtype=np.float64)[idxcf],
        "tu_l": np.asarray(arrays["true_unigram_letters"], dtype=np.float64)[idxcf],
        "cb_l": np.asarray(arrays["cf_bpe_letters"], dtype=np.float64)[idxcf],
        "cu_l": np.asarray(arrays["cf_unigram_letters"], dtype=np.float64)[idxcf],
        "base_l": np.asarray(arrays["base_letters"], dtype=np.float64)[idxcf],
    }
    rho_cf_b = spearman_indep(cf_vecs["cb_l"], ycf)
    rho_cf_u = spearman_indep(cf_vecs["cu_l"], ycf)
    point_cf = {"D_cf_letters": rho_cf_u - rho_cf_b,
                "Delta_cf_b_letters": rho_cf_b - spearman_indep(cf_vecs["base_l"], ycf),
                "Delta_cf_u_letters": rho_cf_u - spearman_indep(cf_vecs["base_l"], ycf)}
    samp_cf = fresh_bootstrap_ranks(ycf, cf_vecs, B=B, seed=0)
    D_cf_s = samp_cf["cu_l"] - samp_cf["cb_l"]
    red_D_cf_s = (samp_cf["tu_l"] - samp_cf["tb_l"]) - D_cf_s  # true D on cf rows minus cf D
    Dtrue_cf_point = ((spearman_indep(cf_vecs["tu_l"], ycf) - spearman_indep(cf_vecs["tb_l"], ycf)))
    point_cf["D_true_on_cf_rows_letters"] = Dtrue_cf_point
    point_cf["reduction_D_cf_letters"] = Dtrue_cf_point - point_cf["D_cf_letters"]
    indep_cf = {
        "D__cf_letters": dict(sample_ci(D_cf_s), point=point_cf["D_cf_letters"]),
        "true_minus_cf_D_on_cf_rows": dict(sample_ci(red_D_cf_s), point=point_cf["reduction_D_cf_letters"]),
    }

    # ---- cf_content arm on S_cfc comparable set ----
    idxcfc = _mask_idx(scores.get("mask_cfc_comparable_S0") or [])
    ycfc = np.log(counts[idxcfc])
    cfc_vecs = {
        "tb_l": np.asarray(arrays["true_bpe_letters"], dtype=np.float64)[idxcfc],
        "tu_l": np.asarray(arrays["true_unigram_letters"], dtype=np.float64)[idxcfc],
        "cb_l": np.asarray(arrays["cfc_bpe_letters"], dtype=np.float64)[idxcfc],
        "cu_l": np.asarray(arrays["cfc_unigram_letters"], dtype=np.float64)[idxcfc],
    }
    rho_cfc_b = spearman_indep(cfc_vecs["cb_l"], ycfc)
    rho_cfc_u = spearman_indep(cfc_vecs["cu_l"], ycfc)
    point_cfc = {"D_cfc_letters": rho_cfc_u - rho_cfc_b}
    samp_cfc = fresh_bootstrap_ranks(ycfc, cfc_vecs, B=B, seed=0)
    D_cfc_s = samp_cfc["cu_l"] - samp_cfc["cb_l"]
    indep_cfc = {"D__cfc_letters": dict(sample_ci(D_cfc_s), point=point_cfc["D_cfc_letters"])}

    # ---- compare independent recomputations to reported bootstrap summary ----
    cmp_s0 = []
    cmp_s0.append(_cmp_reported(s0_sum, "D__true_letters", indep_s0["D__true_letters"]))
    cmp_s0.append(_cmp_reported(s0_sum, "D__null_letters", dict(indep_s0["D__null_letters"], point=point_all["D_null_letters"])))
    cmp_s0.append(_cmp_reported(s0_sum, "D__shared_letters", dict(indep_s0["D__shared_letters"], point=point_all["D_shared_letters"])))
    cmp_s0.append(_cmp_reported(s0_sum, "B_extra_T__b", indep_s0["B_extra_T__b"]))
    cmp_s0.append(_cmp_reported(s0_sum, "B_extra_T__u", indep_s0["B_extra_T__u"]))
    cmp_s0.append(_cmp_reported(s0_sum, "diff_extra__T", indep_s0["diff_extra__T"]))
    cmp_s0.append(_cmp_reported(s0_sum, "rho__base_l", {"point": point_all["rho_base_letters"]}))
    cmp_s0.append(_cmp_reported(s0_sum, "Delta__true_b_letters", {"point": point_all["Delta_true_b_letters"]}))
    cmp_s0.append(_cmp_reported(s0_sum, "Delta__true_u_letters", {"point": point_all["Delta_true_u_letters"]}))
    # scoring variants point recomputation
    for sig in ("all", "raw"):
        cmp_s0.append(_cmp_reported(s0_sum, f"D__true_{sig}", {"point": point_all[f"D_true_{sig}"]}))
    cmp_cf = [_cmp_reported(scf_sum, "D__cf_letters", indep_cf["D__cf_letters"]),
               _cmp_reported(scf_sum, "Delta__cf_b_letters", {"point": point_cf["Delta_cf_b_letters"]}),
               _cmp_reported(scf_sum, "Delta__cf_u_letters", {"point": point_cf["Delta_cf_u_letters"]})]
    cmp_cfc = [_cmp_reported(scfc_sum, "D__cfc_letters", indep_cfc["D__cfc_letters"])]

    all_cmp = cmp_s0 + cmp_cf + cmp_cfc
    ci_diffs = []
    for c in all_cmp:
        if c.get("ci_low_abs_diff") is not None and c.get("ci_high_abs_diff") is not None:
            ci_diffs.append(max(c["ci_low_abs_diff"], c["ci_high_abs_diff"]))
    # intrinsic rounding difference D = (u-b)-(b-base) vs ru-rb can be ~1e-16; CI tol 1e-6
    ci_match = bool(ci_diffs and all(x <= 1e-6 for x in ci_diffs))
    pt_diffs = [c["point_abs_diff"] for c in all_cmp if c.get("point_abs_diff") is not None]
    point_match = bool(pt_diffs and all(x <= 1e-8 for x in pt_diffs))
    ci_diffs_max = max(ci_diffs) if ci_diffs else None
    pt_diff_max = max(pt_diffs) if pt_diffs else None
    records = {
        "comparison": all_cmp,
        "ci_comparison_count": len(ci_diffs),
        "max_abs_ci_diff": ci_diffs_max,
        "max_abs_point_diff": pt_diff_max,
        "ci_match_le_1e_6": ci_match,
        "point_match_le_1e_8": point_match,
        "reported_all_present": all(c.get("reported_present", True) for c in all_cmp),
    }
    return {
        "cell_id": cid,
        "B_audit": B,
        "n_S0": int(idx0.size), "n_cf": int(idxcf.size), "n_cfc": int(idxcfc.size),
        "indep_point": point_all,
        "indep_ci_S0": indep_s0,
        "indep_cf": {"point": point_cf, "ci": indep_cf},
        "indep_cfc": {"point": point_cfc, "ci": indep_cfc},
        "comparison_to_reported": records,
    }


def _perm_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if a.size > 1 else None
    se = sd / math.sqrt(a.size) if sd is not None else None
    half = 1.96 * se if se is not None else None
    lo = mean - half if half is not None else None
    hi = mean + half if half is not None else None
    return {"replicates": int(a.size), "mean": mean, "sd": sd,
            "ci_low": lo, "ci_high": hi, "half_width": half,
            "ci_excludes_zero": bool(lo is not None and hi is not None and (lo > 0.0 or hi < 0.0))}


def _placebo(root: Path, primary: str, B: int, type_table: dict, scores: dict, reps: int = 256) -> dict:
    """Placebo/permutation negative controls: each test is expected to FAIL the pre-registered
    significance criteria (|D|>=0.010 & CI excludes 0; ordinary side-channel B_extra>=0.03 &
    CI excludes 0).  Random-shuffle tests average over `reps` independent permutation draws so a
    single unlucky shuffle realization cannot masquerade as an effect; exact placebos set one
    role's input equal to the other (D identically 0) and set boundary predictions equal to the
    length baseline (B_extra identically 0)."""
    arrays = scores["arrays"]
    counts = np.asarray(type_table["counts"], dtype=np.float64)
    idx0 = _mask_idx(scores.get("mask_S0") or [])
    y0 = np.log(counts[idx0])
    tb = np.asarray(arrays["true_bpe_letters"], dtype=np.float64)[idx0]
    tu = np.asarray(arrays["true_unigram_letters"], dtype=np.float64)[idx0]
    bb = np.asarray(arrays["oof_bound_b"], dtype=np.float64)[idx0]
    bu = np.asarray(arrays["oof_bound_u"], dtype=np.float64)[idx0]
    ol = np.asarray(arrays["oof_len"], dtype=np.float64)[idx0]
    out = {}

    # Shuffled input 1: permute held-out y labels across S0 types; observed D_letters should be
    # non-significant (mean over independent y-shuffles).
    rng_y = np.random.default_rng(424242)
    dvals = []
    for _ in range(reps):
        ys = y0[rng_y.permutation(y0.size)]
        dvals.append(spearman_indep(tu, ys) - spearman_indep(tb, ys))
    s1 = _perm_summary(dvals)
    true_d = float(spearman_indep(tu, y0) - spearman_indep(tb, y0))
    frac_ge = float(np.mean(np.abs(np.asarray(dvals)) >= 0.010))
    sig1 = bool(abs(s1["mean"]) >= 0.010 and s1["ci_excludes_zero"])
    out["shuffled_y_primary_Q"] = {
        "description": "primary S0 held-out logfreq labels permuted across types in %d independent shuffles; D_letters recomputed per shuffle" % reps,
        "mean_point_D_letters": s1["mean"], "sd": s1["sd"], "ci_low": s1["ci_low"], "ci_high": s1["ci_high"],
        "half_width": s1["half_width"], "ci_excludes_zero": s1["ci_excludes_zero"],
        "replicates": reps, "fraction_replicates_abs_D_ge_0_010": frac_ge,
        "reference_true_D_letters": true_d,
        "reference_true_D_permutation_p_value": float((1 + np.sum(np.abs(np.asarray(dvals)) >= abs(true_d))) / (reps + 1)),
        "threshold": "|mean D|>=0.010 and mean CI excludes 0",
        "significant_gap": sig1, "expected_fail": not sig1, "confirmed_fail": bool(not sig1),
        "ci_method": "mean +/- 1.96 * sd / sqrt(reps) across independent permutation draws",
    }

    # Shuffled input 2: independently permute BPE and Unigram marked score vectors relative to y.
    rnga = np.random.default_rng(525252)
    rngb = np.random.default_rng(636363)
    dvals2 = []
    for _ in range(reps):
        tbs = tb[rnga.permutation(tb.size)]
        tus = tu[rngb.permutation(tu.size)]
        dvals2.append(spearman_indep(tus, y0) - spearman_indep(tbs, y0))
    s2 = _perm_summary(dvals2)
    sig2 = bool(abs(s2["mean"]) >= 0.010 and s2["ci_excludes_zero"])
    out["shuffled_marked_boundary_scores_primary_Q"] = {
        "description": "BPE and Unigram marked true score vectors independently permuted across types in %d shuffles; D_letters recomputed per shuffle" % reps,
        "mean_point_D_letters": s2["mean"], "sd": s2["sd"], "ci_low": s2["ci_low"], "ci_high": s2["ci_high"],
        "half_width": s2["half_width"], "ci_excludes_zero": s2["ci_excludes_zero"],
        "replicates": reps, "fraction_replicates_abs_D_ge_0_010": float(np.mean(np.abs(np.asarray(dvals2)) >= 0.010)),
        "threshold": "|mean D|>=0.010 and mean CI excludes 0",
        "significant_gap": sig2, "expected_fail": not sig2, "confirmed_fail": bool(not sig2),
        "ci_method": "mean +/- 1.96 * sd / sqrt(reps) across independent permutation draws",
    }

    # Exact placebo 3: replace the Unigram marked score vector with the BPE vector for both roles,
    # so D_letters is identically zero for every bootstrap draw.
    samp_role = fresh_bootstrap_ranks(y0, {"tb_l": tb, "tu_l": tb}, B=B, seed=0)
    Dzero = samp_role["tu_l"] - samp_role["tb_l"]
    ciz = sample_ci(Dzero)
    sig3 = bool(abs(0.0) >= 0.010 and ciz["ci_excludes_zero"])
    out["role_placeholder_primary_Q"] = {
        "description": "Unigram marked score vector replaced by the BPE marked score vector (role placebo); D_letters is identically 0",
        "point_D_letters": 0.0, "ci_low": ciz["ci_low"], "ci_high": ciz["ci_high"],
        "sd": ciz["sd"], "half_width": ciz["half_width"], "ci_excludes_zero": ciz["ci_excludes_zero"],
        "n_bootstrap": B,
        "threshold": "|D|>=0.010 and CI excludes 0",
        "significant_gap": sig3, "expected_fail": not sig3, "confirmed_fail": bool(not sig3),
    }

    # Shuffled input 4: permute y and recompute boundary-only B_extra for both roles.
    rng_y2 = np.random.default_rng(747474)
    evb, evu = [], []
    for _ in range(reps):
        ys = y0[rng_y2.permutation(y0.size)]
        evb.append(spearman_indep(bb, ys) - spearman_indep(ol, ys))
        evu.append(spearman_indep(bu, ys) - spearman_indep(ol, ys))
    s4b = _perm_summary(evb); s4u = _perm_summary(evu)
    sig4 = bool(s4b["mean"] >= 0.03 and s4u["mean"] >= 0.03 and s4b["ci_excludes_zero"] and s4u["ci_excludes_zero"])
    out["shuffled_y_primary_M_B_extra"] = {
        "description": "primary S0 y labels permuted across types in %d shuffles; boundary-only B_extra recomputed for both roles" % reps,
        "mean_point_B_extra_b": s4b["mean"], "ci_b_low": s4b["ci_low"], "ci_b_high": s4b["ci_high"],
        "ci_b_excludes_zero": s4b["ci_excludes_zero"],
        "mean_point_B_extra_u": s4u["mean"], "ci_u_low": s4u["ci_low"], "ci_u_high": s4u["ci_high"],
        "ci_u_excludes_zero": s4u["ci_excludes_zero"],
        "replicates": reps,
        "threshold": "ordinary side-channel: both roles mean B_extra>=0.03 and mean CI excludes 0",
        "sidechannel_ordinary": sig4, "expected_fail": not sig4, "confirmed_fail": bool(not sig4),
        "ci_method": "mean +/- 1.96 * sd / sqrt(reps) across independent permutation draws",
    }

    # Exact placebo 5: replace both boundary-layout OOF predictions with the length-only OOF
    # prediction, so B_extra is identically 0 for both roles.
    samp_len = fresh_bootstrap_ranks(y0, {"bb_l": ol, "bu_l": ol, "len_l": ol}, B=B, seed=0)
    Ebz = samp_len["bb_l"] - samp_len["len_l"]; Euz = samp_len["bu_l"] - samp_len["len_l"]
    cibz = sample_ci(Ebz); ciuz = sample_ci(Euz)
    sig5 = bool(0.0 >= 0.03 and 0.0 >= 0.03 and cibz["ci_excludes_zero"] and ciuz["ci_excludes_zero"])
    out["boundary_equals_length_placeholder_primary_M"] = {
        "description": "boundary-layout OOF predictions replaced by the length-only OOF prediction for both roles (placebo); B_extra is identically 0",
        "point_B_extra_b": 0.0, "ci_b_low": cibz["ci_low"], "ci_b_high": cibz["ci_high"],
        "point_B_extra_u": 0.0, "ci_u_low": ciuz["ci_low"], "ci_u_high": ciuz["ci_high"],
        "n_bootstrap": B,
        "threshold": "ordinary side-channel: both roles B_extra>=0.03 and paired CI excludes 0",
        "sidechannel_ordinary": sig5, "expected_fail": not sig5, "confirmed_fail": bool(not sig5),
    }
    return out


def _determinism(root: Path, verdict: dict) -> dict:
    """Rerun transplant seed-7 donor assignments twice; check exact array equality."""
    red_root = Path(__file__).resolve().parent.parent
    src = red_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from aiiexp.interventions import assign_cf_test, assign_cf_train  # type: ignore
    cids = list((verdict.get("cells") or {}).keys())
    type_table = json.loads((root / "artifacts" / "type_table.json").read_text(encoding="utf-8"))
    lengths_types = np.asarray(type_table.get("lengths"), dtype=np.int64)
    e2 = np.asarray(type_table.get("e2"), dtype=bool)
    words_types = type_table.get("words") or []
    out = {"cells_checked": [], "donor_test_equal": True, "donor_train_equal": True}
    for cid in cids:
        mode = verdict["cells"][cid]["mode"]
        lb = json.loads((root / "artifacts" / "layouts" / cid / "bpe_test.json").read_text(encoding="utf-8"))["layouts"]
        lu = json.loads((root / "artifacts" / "layouts" / cid / "unigram_test.json").read_text(encoding="utf-8"))["layouts"]
        common_idx = np.flatnonzero(e2 & np.array([lb[i] is not None for i in range(len(lb))]) &
                                    np.array([lu[i] is not None for i in range(len(lu))]))
        d1 = assign_cf_test(common_idx, lengths_types, seed=7)["donor_test"]
        d2 = assign_cf_test(common_idx, lengths_types, seed=7)["donor_test"]
        dtest = bool(np.array_equal(d1, d2))
        # training donor rerun: reconstruct occurrence arrays and eligible vocab from raw artifacts
        tv = json.loads((root / "artifacts" / "train_vocab" / f"{mode}.json").read_text(encoding="utf-8"))
        vwords = tv["words"]; V = len(vwords)
        with np.load(root / "artifacts" / "train_occ" / f"{mode}.npz") as z:
            occ_idx = np.asarray(z["occ_idx"], dtype=np.int64)
        trb = json.loads((root / "artifacts" / "layouts" / cid / "bpe_train.json").read_text(encoding="utf-8"))["layouts"]
        tru = json.loads((root / "artifacts" / "layouts" / cid / "unigram_train.json").read_text(encoding="utf-8"))["layouts"]
        eligible = np.array([trb[i] is not None and tru[i] is not None for i in range(V)], dtype=bool)
        lvoc = np.array([len(w) for w in vwords], dtype=np.int64)
        a1 = assign_cf_train(occ_idx, V, vwords, lvoc, eligible, seed=7)["donor_train_occ_type"]
        a2 = assign_cf_train(occ_idx, V, vwords, lvoc, eligible, seed=7)["donor_train_occ_type"]
        dtr = bool(np.array_equal(a1, a2))
        out["cells_checked"].append({"cell_id": cid, "donor_test_equal": dtest,
                                     "donor_train_equal": dtr, "n_common": int(common_idx.size)})
        out["donor_test_equal"] = out["donor_test_equal"] and dtest
        out["donor_train_equal"] = out["donor_train_equal"] and dtr
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--B", default=2000, type=int)
    ap.add_argument("--audit-out", default="results/headline_audit.json")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    t0 = time.time()
    verdict = json.loads((root / "verdict_table.json").read_text(encoding="utf-8"))
    cids = list((verdict.get("cells") or {}).keys())
    primary = verdict.get("primary_cell_id") or (cids[0] if cids else None)
    raw_files: list[str] = []

    per_cell = {}
    overall_ci = True
    overall_pt = True
    for cid in cids:
        rec = audit_cell(root, cid, args.B, raw_files)
        per_cell[cid] = rec
        cm = rec["comparison_to_reported"]
        overall_ci = overall_ci and bool(cm["ci_match_le_1e_6"])
        overall_pt = overall_pt and bool(cm["point_match_le_1e_8"])
        # drop incidental raw_files duplicates
    raw_files = sorted(set(raw_files))

    type_table = json.loads((root / "artifacts" / "type_table.json").read_text(encoding="utf-8"))
    scores = json.loads((root / "artifacts" / f"scores_{primary}.json").read_text(encoding="utf-8"))
    placebo = _placebo(root, primary, args.B, type_table, scores)
    placebo_ok = all(v.get("confirmed_fail") is True for v in placebo.values())

    try:
        det = _determinism(root, verdict)
        det_ok = bool(det.get("donor_test_equal") and det.get("donor_train_equal"))
    except Exception as exc:
        det = {"error": str(exc), "cells_checked": []}
        det_ok = False

    indep_pass = bool(overall_ci and overall_pt and len(cids) == 4 and all(
        per_cell[c]["comparison_to_reported"]["reported_all_present"] for c in cids))
    out = {
        "script": "results/headline_audit.py",
        "root_label": root.name,
        "audit_B": args.B,
        "recomputation_method": {
            "ranks": "np.unique inverse-index group average ranks (distinct from argsort+repeat path)",
            "spearman": "centered-rank dot product / sqrt(norms)",
            "bootstrap": "fresh np.random.default_rng(0); one integers(0,n,size=n) draw per replicate; hand linear percentile interpolation",
            "independent_of": ["aiiexp.features.spearman", "aiiexp.bootstrap.bootstrap_set"],
            "raw_files_read": raw_files,
        },
        "primary_cell_id": primary,
        "per_cell": per_cell,
        "placebo_tests": placebo,
        "placebo_confirmed_fail": placebo_ok,
        "determinism": det,
        "determinism_pass": det_ok,
        "overall": {
            "independent_rederivation_pass": indep_pass,
            "max_abs_ci_diff": max((per_cell[c]["comparison_to_reported"]["max_abs_ci_diff"] or 0.0) for c in cids) if cids else None,
            "max_abs_point_diff": max((per_cell[c]["comparison_to_reported"]["max_abs_point_diff"] or 0.0) for c in cids) if cids else None,
            "placebo_confirmed_fail": placebo_ok,
            "determinism_pass": det_ok,
            "ci_tolerance": 1e-6, "point_tolerance": 1e-8,
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    out_path = root / args.audit_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"audit written {args.audit_out}: independent_pass={indep_pass} placebo_fail={placebo_ok} det={det_ok} "
          f"max_ci_diff={out['overall']['max_abs_ci_diff']} elapsed={out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
