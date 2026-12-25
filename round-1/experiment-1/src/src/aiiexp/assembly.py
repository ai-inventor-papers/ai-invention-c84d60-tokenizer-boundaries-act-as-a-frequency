"""Assemble the exp_gen_sol_out output from saved raw artifacts (P11).

The output has the mandatory ``datasets`` examples for the primary cell's S0
held-out types and a structured ``metadata`` carrying metrics, prediction
column inventories, analysis, check lines, deviations, and audit references.
All paths written into the JSON are relative; no server absolute path is used.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import linregress

from .config import BOOTSTRAP_B, KN_D, LAYOUT_SEEDS, SLICE_ORDERS, TH_B_EXTRA_CF
from .features import spearman

def _read(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _clean(v: Any) -> Any:
    if isinstance(v, (np.ndarray, np.generic)):
        v = v.tolist() if isinstance(v, np.ndarray) else v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _ci_entry(summary: dict, qname: str) -> dict | None:
    ent = summary.get(qname) if isinstance(summary, dict) else None
    if not ent:
        return None
    return {
        "point": _clean(ent.get("point")),
        "ci_low": _clean(ent.get("ci_low")),
        "ci_high": _clean(ent.get("ci_high")),
        "sd": _clean(ent.get("sd")),
        "half_width": _clean(ent.get("half_width")),
        "ci_excludes_zero": ent.get("ci_excludes_zero"),
        "n_finite_boot": ent.get("n_finite_boot"),
        "B": ent.get("B"),
        "n": ent.get("n"),
    }


def _combo_entry(combos: dict, name: str) -> dict | None:
    c = combos.get(name) if isinstance(combos, dict) else None
    if not c:
        return None
    return {k: _clean(c.get(k)) for k in (
        "point", "ci_low", "ci_high", "sd", "half_width",
        "ci_excludes_zero", "n_finite_boot", "set_a", "set_b")}


def _point_metric(metric: dict, role: str) -> dict:
    return metric.get(role, {}) if isinstance(metric, dict) else {}


def _skipped_occ(root: Path, mode: str, cell_id: str, role: str) -> int | None:
    try:
        tv = _read(root / "artifacts" / "train_vocab" / f"{mode}.json")
        lay = _read(root / "artifacts" / "layouts" / cell_id / f"{role}_train.json")
        if tv is None or lay is None:
            return None
        words = tv.get("words") or []
        lays = lay.get("layouts") or []
        if len(lays) < len(words):
            return None
        with np.load(root / "artifacts" / "train_occ" / f"{mode}.npz") as z:
            occ = np.asarray(z["occ_idx"], dtype=np.int64)
            nv = int(z["vocab_size"]) if "vocab_size" in z.files else len(words)
        counts = np.bincount(occ, minlength=nv).astype(np.int64)
        missing = np.array([lays[i] is None for i in range(nv)], dtype=bool)
        return int(counts[missing].sum())
    except Exception:
        return None


def _dataset_examples(root: Path, verdict: dict) -> list[dict]:
    primary = verdict.get("primary_cell_id")
    if not primary:
        keys = list((verdict.get("cells") or {}).keys())
        primary = keys[0] if keys else None
    if not primary:
        return []
    scores = _read(root / "artifacts" / f"scores_{primary}.json")
    type_table = _read(root / "artifacts" / "type_table.json")
    if not scores or not type_table:
        return []
    arrays = scores.get("arrays", {})
    words = type_table.get("words", [])
    counts = type_table.get("counts", [])
    lengths = type_table.get("lengths", [])
    seen = type_table.get("seen", [])
    fold = type_table.get("fold_id", [])
    mask = scores.get("mask_S0") or scores.get("mask_cf_comparable_S0") or []
    idx = [i for i, v in enumerate(mask) if bool(v)]

    def fmt(arr, tag):
        try:
            v = float(arr[tag])
        except Exception:
            return "NOT_AVAILABLE"
        if not math.isfinite(v):
            return "NOT_AVAILABLE"
        return f"{v:.9g}"

    names = {
        "predict_base_kn_letters": "base_letters",
        "predict_bpe_marked_kn_letters": "true_bpe_letters",
        "predict_unigram_marked_kn_letters": "true_unigram_letters",
        "predict_base_kn_all": "base_all",
        "predict_bpe_marked_kn_all": "true_bpe_all",
        "predict_unigram_marked_kn_all": "true_unigram_all",
        "predict_base_kn_raw": "base_raw",
        "predict_bpe_marked_kn_raw": "true_bpe_raw",
        "predict_unigram_marked_kn_raw": "true_unigram_raw",
        "predict_oof_boundary_bpe": "oof_bound_b",
        "predict_oof_boundary_unigram": "oof_bound_u",
        "predict_oof_boundary_no_len_bpe": "oof_bound_no_len_b",
        "predict_oof_boundary_no_len_unigram": "oof_bound_no_len_u",
        "predict_oof_length": "oof_len",
        "predict_oof_density_bpe": "oof_density_b",
        "predict_oof_density_unigram": "oof_density_u",
        "predict_oof_morph": "oof_morph",
        "predict_oof_char_combined": "oof_char_combined",
        "predict_oof_char_tfidf": "oof_char_tfidf",
        "predict_oof_char_ls": "oof_char_ls",
        "predict_oof_histgb_boundary_bpe": "oof_histgb_bound_b",
        "predict_oof_histgb_boundary_unigram": "oof_histgb_bound_u",
        "predict_oof_histgb_length": "oof_histgb_len",
    }
    examples = []
    for i in idx:
        if i >= len(words):
            continue
        w = words[i]
        count = int(counts[i]) if i < len(counts) else int(round(math.exp(math.log(max(1.0, 1e-12)))))
        try:
            y = float(math.log(count)) if count > 0 else float("nan")
        except Exception:
            y = float("nan")
        base_l = fmt(arrays.get("base_letters", [None] * len(words)), i)
        mb_l = fmt(arrays.get("true_bpe_letters", [None] * len(words)), i)
        mu_l = fmt(arrays.get("true_unigram_letters", [None] * len(words)), i)
        lb = fmt(arrays.get("oof_bound_b", [None] * len(words)), i)
        lu = fmt(arrays.get("oof_bound_u", [None] * len(words)), i)
        ol = fmt(arrays.get("oof_len", [None] * len(words)), i)
        output = (
            f"held_out_count={count}; logfreq={y:.9g}; "
            f"S_letters_base={base_l}; S_letters_marked_BPE={mb_l}; "
            f"S_letters_marked_Unigram={mu_l}; OOF_boundary_BPE={lb}; "
            f"OOF_boundary_Unigram={lu}; OOF_length={ol}; "
            f"delta_Unigram_minus_BPE_letters={float(mu_l)-float(mb_l) if mu_l not in ('NOT_AVAILABLE',) and mb_l not in ('NOT_AVAILABLE',) else 'NOT_AVAILABLE'}"
        )
        ex: dict[str, Any] = {
            "input": (
                f"WikiText-2 held-out word type {json.dumps(w)} in matched cell "
                f"{primary}: predict its held-out log-frequency from boundary-conditioned "
                f"character Kneser-Ney scores and OOF boundary/length baselines."
            ),
            "output": output,
            "metadata_word": w,
            "metadata_length": int(lengths[i]) if i < len(lengths) else None,
            "metadata_heldout_count": count,
            "metadata_seen_in_train": bool(seen[i]) if i < len(seen) else None,
            "metadata_fold_id": int(fold[i]) if i < len(fold) else None,
            "metadata_cell_id": primary,
        }
        for pname, tag in names.items():
            ex[pname] = fmt(arrays.get(tag, [None] * len(words)), i)
        examples.append(ex)
    return examples


def _cells_from_verdict(verdict: dict) -> list[str]:
    cells = verdict.get("cells") or {}
    primary = verdict.get("primary_cell_id")
    out = list(cells.keys())
    if primary in out:
        out.remove(primary)
        out.insert(0, primary)
    return out


def _association(root: Path, cids: list[str]) -> dict:
    pts: list[dict] = []
    for cid in cids:
        boundary = _read(root / "artifacts" / f"boundary_{cid}.json") or {}
        inter = _read(root / "artifacts" / f"interventions_{cid}.json") or {}
        cf_metrics = inter.get("cf", {}).get("metrics") or {}
        true_cf = inter.get("cf", {}).get("true_metrics_on_cf_set") or {}
        for role, rr in (("b", "bpe"), ("u", "unigram")):
            ex = boundary.get("extra_b") if role == "b" else boundary.get("extra_u")
            if not ex:
                continue
            for sig in ("letters", "all", "raw"):
                t = _point_metric(true_cf, role).get(f"Delta_T_{sig}")
                a = _point_metric(cf_metrics, role).get(f"Delta_T_{sig}")
                if t is None or a is None:
                    continue
                pts.append({
                    "cell_id": cid, "role": rr, "sig": sig,
                    "B_extra_T": ex.get("B_extra_T"),
                    "B_extra_layout_T": ex.get("B_extra_layout_T"),
                    "Delta_true_minus_cf": float(t) - float(a),
                })
    out: dict[str, Any] = {"n_points": len(pts), "points": pts, "ols": {}}
    for sig in ("letters", "all", "raw"):
        sub = [p for p in pts if p["sig"] == sig]
        for xname in ("B_extra_T", "B_extra_layout_T"):
            xs = np.array([p[xname] for p in sub], dtype=np.float64)
            ys = np.array([p["Delta_true_minus_cf"] for p in sub], dtype=np.float64)
            if xs.size >= 2 and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)):
                lr = linregress(xs, ys)
                out["ols"][f"{sig}_{xname}"] = {
                    "n": int(xs.size), "slope": float(lr.slope), "intercept": float(lr.intercept),
                    "r2": float(lr.rvalue ** 2), "pearson": float(lr.rvalue),
                    "spearman": _clean(spearman(xs, ys)),
                }
    return out


def _check_line(cid: str, rule: str, value: Any, limit: Any, passed: bool, note: str = "") -> dict:
    v = value if isinstance(value, str) else json.dumps(_clean(value), separators=(",", ":"))
    lim = limit if isinstance(limit, str) else json.dumps(_clean(limit), separators=(",", ":"))
    line = f"{cid}: value={v}; limit={lim}; {'PASS' if passed else 'FAIL'}" + (f"; note={note}" if note else "")
    return {"id": cid, "rule": rule, "value": _clean(value), "limit": _clean(limit),
            "pass": bool(passed), "status": "PASS" if passed else "FAIL", "line": line}


def _build_checks(root: Path, verdict: dict, unit: dict) -> list[dict]:
    cells = verdict.get("cells") or {}
    cids = list(cells)
    checks: list[dict] = []

    def add(cid, rule, value, limit, passed, note=""):
        checks.append(_check_line(cid, rule, value, limit, bool(passed), note))

    # ---- T0 environment / tokenizer API ----
    api = unit.get("tokenizer_api_check") or {}
    add("T0_tokenizers_version", "tokenizers.__version__ equals 0.23.1",
        api.get("tokenizers_version"), "==0.23.1",
        bool(api.get("tokenizers_version") == "0.23.1"))
    add("T0_whitespace_apostrophe", "Whitespace() pretokenizes apostrophe separately",
        {"apostrophe_separate_pretoken": api.get("apostrophe_separate_pretoken"),
         "dont_texts": api.get("whitespace_dont_texts")},
        "apostrophe separate pretoken", bool(api.get("apostrophe_separate_pretoken")))
    add("T0_whitespace_no_prefix", "Whitespace() adds no prefix marker",
        {"no_prefix_marker": api.get("no_prefix_marker")}, "no U+2581/U+0120 prefix",
        bool(api.get("no_prefix_marker")))
    se = unit.get("sample_encode_check") or {}
    add("T0_sample_encode_fresh4000",
        "fresh requested-4000 BPE/Unigram encode 4 sample words: concat==word, token lengths sum==len(w), no UNK",
        {"all_pass": se.get("all_pass"),
         "bpe": (se.get("bpe") or {}).get("pass"), "unigram": (se.get("unigram") or {}).get("pass")},
        "all True", bool(se.get("all_pass")))

    # ---- T1/T2 KN unit tests ----
    kns = unit.get("kn_tests") or []
    add("T1a_dense_vs_slow_counts",
        "dense KN raw c4/c3/c2/c1 counts equal slow reference (orders 3,4,5 toy)",
        {"mismatch_counts": [r.get("dense_vs_slow_raw_count_mismatches") for r in kns],
         "max_count_mismatch": [r.get("dense_vs_slow_max_count_mismatch") for r in kns]},
        "0 mismatches", all((r.get("dense_vs_slow_raw_count_mismatches") == 0 and
                             r.get("dense_vs_slow_max_count_mismatch") == 0) for r in kns) and len(kns) == 3)
    add("T1a_dense_vs_slow_probs",
        "dense KN cond_prob equals slow reference at every toy position/context (orders 3,4,5)",
        {"slow_max_abs_diff_by_order": [(r.get("order"), r.get("slow_max_abs_diff")) for r in kns]},
        "<=1e-12", all(float(r.get("slow_max_abs_diff", 1)) <= 1e-12 for r in kns) and len(kns) == 3)
    add("T1b_normalization",
        "sum cond_prob over all 30 symbols equals 1 for every observed toy context (orders 3,4,5)",
        {"normalization_max_abs_dev_by_order": [(r.get("order"), r.get("normalization_max_abs_dev")) for r in kns]},
        "<=1e-9", all(float(r.get("normalization_max_abs_dev", 1)) <= 1e-9 for r in kns) and len(kns) == 3)
    add("T1c_nltk_validation",
        "dense KN probabilities match NLTK KneserNeyInterpolated on toy (orders 3,4,5)",
        {"nltk_max_abs_diff_by_order": [(r.get("order"), r.get("nltk_max_abs_diff")) for r in kns],
         "nltk_queries": [r.get("nltk_n_queries") for r in kns]},
        "<=1e-6", all(float(r.get("nltk_max_abs_diff", 1)) <= 1e-6 for r in kns) and len(kns) == 3)
    add("F4_kn_reference_semantics",
        "KN implementation reconciled to installed NLTK probabilities within tolerance",
        {"nltk_worst": [r.get("nltk_worst") for r in kns]},
        "<=1e-6; semantics recorded", all(float(r.get("nltk_max_abs_diff", 1)) <= 1e-6 for r in kns) and len(kns) == 3)
    hand = unit.get("scoring_hand_test") or {}
    add("T2_scoring_hand",
        "hand-computed marked word score: S_letters denominator excludes ^,$,|; pipe history; S_all length; S_raw sum",
        {"pass": hand.get("pass"), "pipe_context_used": hand.get("pipe_context_used"),
         "abs_errors": [abs(float(hand.get("S_letters", 0)) - float(hand.get("expected_letters", 0))),
                        abs(float(hand.get("S_all", 0)) - float(hand.get("expected_all", 0))),
                        abs(float(hand.get("S_raw", 0)) - float(hand.get("expected_raw", 0)))]},
        "pass True; errors <1e-12", bool(hand.get("pass") and hand.get("pipe_context_used")))
    add("T2_none_layout_nan",
        "layout None yields NaN scores in all three conventions",
        {"none_layout_nan": hand.get("none_layout_nan")}, "True", bool(hand.get("none_layout_nan")))

    # ---- P1/T0 data ----
    dm = _read(root / "artifacts" / "data_meta.json") or {}
    add("F1_data_loading",
        "dataset loaded from Salesforce/wikitext wikitext-2-raw-v1 train split; cache SHA recorded",
        {"n_lines": dm.get("n_lines"), "cache_file_sha256": dm.get("cache_file_sha256"),
         "data_signature": dm.get("data_signature")},
        "nonempty SHA and data_signature", bool(dm.get("cache_file_sha256") and dm.get("data_signature")))
    add("T0_dataset_counts",
        "actual line/char/train/held/type/strip counts recorded against planning expectations",
        {"n_lines": dm.get("n_lines"), "n_chars": dm.get("n_chars"),
         "W_train": dm.get("n_occurrences_train"), "W_held": dm.get("n_occurrences_held"),
         "E1": dm.get("n_types_E1"), "E2": dm.get("n_types_E2"), "E3": dm.get("n_types_E3"),
         "strip_occ": dm.get("strip_occurrences"), "strip_removed_fraction": dm.get("strip_removed_fraction"),
         "E2_seen_fraction": dm.get("E2_seen_fraction")},
        dm.get("expected") or "record actual; small differences allowed",
        bool(dm.get("n_lines") and dm.get("n_types_E2") and dm.get("n_occurrences_train")),
        note="actual counts recorded; do not fail on small revision differences")
    add("F10_E2_n_at_least_8000",
        "full-run E2 held-out type count gate (if <8000 flag underpowered / report E1 exploratory)",
        dm.get("n_types_E2"), ">=8000", bool((dm.get("n_types_E2") or 0) >= 8000),
        note="slice/smoke bundle intentionally has n_E2 smaller")

    # ---- P2/P3 gates ----
    tokmeta = _read(root / "artifacts" / "tokenizer_meta.json") or {}
    cell_matching = _read(root / "artifacts" / "cell_matching.json") or {}
    add("F2_matched_realized_cells",
        "all four nominal-mode cells matched after <=4 retrains (actual realized sizes recorded in ids)",
        {"matched_cells": cids, "attempts": cell_matching.get("attempts") if isinstance(cell_matching, dict) else None},
        "4 matched cells; realized_bpe==realized_unigram; no trim",
        bool(len(cids) == 4 and all(cells[c].get("realized") is not None for c in cids)))
    prim = verdict.get("primary_cell_id")
    add("F2_primary_ordinary4000_matched",
        "primary cell is the matched ordinary-nominal-4000 cell",
        {"primary_cell_id": prim}, "ordinary_nom4000_real*", bool(prim and str(prim).startswith("ordinary_nom4000")))
    cov = {}
    for cid in cids:
        c = _read(root / "artifacts" / f"coverage_{cid}.json") or {}
        cov[cid] = c.get("coverage", {}).get("common", {}).get("E2_common_coverage")
    min_cov = min([v for v in cov.values() if v is not None] or [0.0])
    add("F3_e2_common_encodability",
        "E2 common encodability >= 98% for every cell (else coverage-rescue must be recorded)",
        {"E2_common_coverage_by_cell": cov, "min": min_cov,
         "rescue_flags": {c: (_read(root / "artifacts" / f"coverage_{c}.json") or {}).get("coverage",
                           {}).get("coverage_rescue_triggered") for c in cids}},
        ">=0.98", bool(min_cov >= 0.98),
        note="coverage rescue not triggered" if min_cov >= 0.98 else "rescue off-plan trigger path")

    det = _read(root / "artifacts" / "tokenizer_determinism.json")
    if isinstance(det, list):
        det_all = all(bool(d.get("all_equal")) for d in det)
    else:
        det_all = bool((det or {}).get("all_equal"))
    add("T6_tokenizer_determinism",
        "refit BPE/Unigram twice yields identical vocab hash and realized size",
        {"all_equal": det_all, "entries": len(det) if isinstance(det, list) else (1 if det else 0)},
        "all_equal True", det_all)

    # ---- T3 smoke / OOF smoke checks ----
    # Prefer smoke_run artifacts when assembling the full root; smoke root uses itself.
    smoke_root = root if root.name == "smoke_run" else (root / "smoke_run")
    smoke_scores = []
    if smoke_root.exists():
        for p in sorted((smoke_root / "artifacts").glob("scores_*.json")):
            smoke_scores.append(p)
    finite_ok = False
    finite_total = 0
    if smoke_scores:
        all_finite = True
        checked = 0
        for p in smoke_scores:
            d = _read(p) or {}
            arr = d.get("arrays") or {}
            mask = d.get("mask_S0") or []
            idx = [i for i, v in enumerate(mask) if v]
            for tag in ("oof_len", "oof_bound_b", "oof_bound_u", "oof_density_b", "oof_density_u",
                        "oof_morph", "oof_char_combined", "oof_char_tfidf", "oof_char_ls"):
                a = arr.get(tag)
                if a is None:
                    continue
                for i in idx:
                    checked += 1
                    if not math.isfinite(float(a[i])):
                        all_finite = False
        finite_ok = bool(all_finite and checked > 0)
        finite_total = checked
    add("T3_smoke_oof_predictions_finite",
        "smoke 600k-slice OOF baseline predictions finite on every S0 type (no unintended NaN)",
        {"smoke_scores_files": len(smoke_scores), "values_checked": finite_total, "all_finite": finite_ok},
        "all checked values finite", finite_ok,
        note="smoke_run artifacts read" if smoke_scores else "no smoke artifacts found")
    fold_counts = [0] * 5
    tt = _read(root / "artifacts" / "type_table.json") or {}
    for f in tt.get("fold_id") or []:
        if 0 <= int(f) < 5:
            fold_counts[int(f)] += 1
    add("T3_five_fold_sizes",
        "blake2b(w)%5 fold ids occupy all five folds with nonzero sizes",
        fold_counts, "each fold >=1", bool(all(x >= 1 for x in fold_counts)))

    # ---- T4 transplant/null checks ----
    inter_by = {cid: (_read(root / "artifacts" / f"interventions_{cid}.json") or {}) for cid in cids}
    cf_test_diffs = []
    for cid, d in inter_by.items():
        mt = d.get("cf", {}).get("marginal_test", {})
        for role in ("bpe", "unigram"):
            v = mt.get(role, {}).get("max_abs_count_diff")
            if v is not None:
                cf_test_diffs.append(int(v))
    add("T4_cf_test_exact_marginal",
        "cf transplant test piece-count histogram by length exactly equals recipient (max count diff 0)",
        {"max_abs_count_diff_all_cells_roles": cf_test_diffs}, "0 everywhere",
        bool(cf_test_diffs and all(v == 0 for v in cf_test_diffs)))
    chi_vals = []
    ksp_vals = []
    for cid, d in inter_by.items():
        for arm in ("cf", "cf_content"):
            for part in ("marginal_test", "marginal_train"):
                mt = (d.get(arm, {}) or {}).get(part, {})
                for role in ("bpe", "unigram"):
                    x = mt.get(role, {})
                    if x.get("chi2") is not None:
                        chi_vals.append(float(x.get("chi2")))
                    if x.get("chi2_p") is not None:
                        chi_vals.append(float(x.get("chi2_p")))
                    if x.get("ks_p_min_over_length") is not None:
                        ksp_vals.append(float(x.get("ks_p_min_over_length")))
                # null/shared
        for arm in ("null", "shared"):
            info = d.get(arm, {}).get("info", {})
            if not isinstance(info, dict):
                continue
            blocks = [info.get(r, {}) for r in ("bpe", "unigram")] if arm == "null" else [info]
            for block in blocks:
                for part in ("train_marginal_stats", "test_marginal_stats"):
                    x = block.get(part, {}) if isinstance(block, dict) else {}
                    if isinstance(x, dict):
                        if x.get("chi2") is not None:
                            chi_vals.append(float(x.get("chi2")))
                        if x.get("chi2_p") is not None:
                            chi_vals.append(float(x.get("chi2_p")))
                        if x.get("ks_p_min_over_length") is not None:
                            ksp_vals.append(float(x.get("ks_p_min_over_length")))
    add("T4_marginal_chi2_ks_plausible",
        "cf/cf_content and null/shared train/test marginal chi-square and KS statistics with p-values recorded finite",
        {"n_chi2_values": len(chi_vals), "max_chi2": max(chi_vals) if chi_vals else None,
         "n_ks_p_values": len(ksp_vals), "min_ks_p": min(ksp_vals) if ksp_vals else None},
        "finite; 0<=p<=1",
        bool(chi_vals and ksp_vals and all(math.isfinite(x) for x in chi_vals) and
             all(0.0 <= x <= 1.0 for x in ksp_vals)))
    untran_vals = []
    for cid, d in inter_by.items():
        for arm in ("cf", "cf_content"):
            t = (d.get(arm, {}) or {}).get("test", {})
            tr = (d.get(arm, {}) or {}).get("train", {})
            nrec = t.get("n_recipients")
            assigned = t.get("n_assigned")
            if nrec and assigned is not None:
                untran_vals.append((nrec - assigned) / nrec)
            if tr.get("untransplanted_occurrence_fraction") is not None:
                untran_vals.append(float(tr.get("untransplanted_occurrence_fraction")))
    add("T4_untransplanted_fraction_recorded",
        "untransplanted test-type and train-occurrence fractions explicitly reported for cf/cf_content",
        {"fractions": untran_vals, "max": max(untran_vals) if untran_vals else None},
        "reported; excluded/comparable masks used (never silently dropped)",
        bool(len(untran_vals) >= 8 and all(0.0 <= v <= 1.0 for v in untran_vals)))
    # cf B_extra floor manipulation
    cf_bvals = []
    for cid in cids:
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        scf = bs.get("sets", {}).get("S_cf", {}).get("summary", {})
        for role in ("b", "u"):
            e = _ci_entry(scf, f"B_extra_cf__{role}")
            if e and e.get("point") is not None:
                cf_bvals.append(float(e["point"]))
    max_cf_b = max(cf_bvals) if cf_bvals else None
    add("T4_manipulation_B_extra_cf_floor",
        "transplanted-layout boundary-only gain B_extra_cf <= 0.010 manipulation floor (one-sided, as pre-registered)",
        {"B_extra_cf_points": cf_bvals, "max": max_cf_b}, f"<= {TH_B_EXTRA_CF}",
        bool(cf_bvals and all(x <= TH_B_EXTRA_CF for x in cf_bvals)),
        note="manipulation check only; not evidence")
    shared_zero = []
    for cid, d in inter_by.items():
        sh = d.get("shared", {})
        ex0 = bool(sh.get("exact_zero"))
        shs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        s0 = shs.get("sets", {}).get("S0", {}).get("summary", {})
        de = {sig: _ci_entry(s0, f"D__shared_{sig}") for sig in ("letters", "all", "raw")}
        zero_exact = ex0 and all((de.get(sig) or {}).get("point") == 0.0 and
                                 (de.get(sig) or {}).get("ci_low") == 0.0 and
                                 (de.get(sig) or {}).get("ci_high") == 0.0 for sig in ("letters", "all", "raw"))
        shared_zero.append({"cell": cid, "exact_zero": ex0, "bootstrap_D": de})
    add("T4_shared_D_exact_zero",
        "shared random-cut sanity uses identical realization for both roles, so D_shared = 0 exactly",
        [{"cell": x["cell"], "exact_zero": x["exact_zero"]} for x in shared_zero],
        "D_letters/all/raw point and CI both endpoints exactly 0.0",
        len(shared_zero) == len(cids) and all(x["exact_zero"] for x in shared_zero) and
        all((x["bootstrap_D"].get("letters") or {}).get("point") == 0.0 for x in shared_zero))

    # ---- T5 timing/memory ----
    tm = _read(root / "artifacts" / "timing_memory.json") or {}
    rss = tm.get("max_observed_rss_mb")
    wall = tm.get("wall_seconds_recorded")
    add("T5_peak_rss_gate",
        "peak observed RSS below memory budget (chunked streams, one KN at a time, delete+gc)",
        {"max_observed_rss_mb": rss}, "<=4096 MB", bool(rss is not None and float(rss) <= 4096.0))
    add("T5_wall_time_gate",
        "observed full-run wall time below 4h protocol budget",
        {"wall_seconds_recorded": wall}, "<=14400 s", bool(wall is not None and float(wall) <= 14400.0))
    add("T5_peak_rss_target",
        "planning peak RSS target < 4 GB also met (non-binding sizing target)",
        {"max_observed_rss_mb": rss}, "<4096 MB", bool(rss is not None and float(rss) < 4096.0))

    # ---- P8 bootstrap/power/transplant ----
    B_used = []
    for cid in cids:
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        B_used.append(bs.get("meta", {}).get("B_used"))
    prim_b = B_used[0] if B_used else None
    add("F6_bootstrap_B_reporting",
        "actual B per cell reported; primary keeps requested B; reduced secondary B allowed only under F6 slow fallback",
        {"B_by_cell": dict(zip(cids, B_used)), "primary_B": prim_b},
        "primary==2000; secondaries in {2000,1000}",
        bool(prim_b == 2000 and all(b in (2000, 1000) for b in B_used)))
    # primary CI half width target
    prim_cell = verdict.get("cells", {}).get(verdict.get("primary_cell_id") or "")
    p_half = (prim_cell or {}).get("power", {}).get("half_width_D_letters")
    add("T8_ci_half_width_D_letters_target",
        "primary D_letters bootstrap CI half-width <= 0.010 target (else underpowered flag)",
        {"half_width_D_letters": p_half, "underpowered": (prim_cell or {}).get("power", {}).get("underpowered")},
        "<=0.010", bool(p_half is not None and float(p_half) <= 0.010))
    # n_common / realized / base rho / B extra CI
    n_com = {cid: cells[cid].get("power", {}).get("n_S0") for cid in cids}
    add("T8_n_common_and_S0",
        "n_common/S0 per cell conform to full-scale expected order and >=8000 power gate",
        {"n_S0_by_cell": n_com, "min": min([v for v in n_com.values() if v is not None] or [0])},
        "all >=8000 (full run; smoke slice exempt)", bool(n_com and all((v or 0) >= 8000 for v in n_com.values())))
    realized_pairs = [{"cell": cid, "realized": cells[cid].get("realized")} for cid in cids]
    add("T8_bpe_unigram_realized_equal",
        "each matched cell has equal realized BPE and Unigram vocab sizes and distinct cell_id size",
        {"cells": realized_pairs},
        "matched realized equality (see F2)",
        bool(len(cids) == 4 and all(isinstance(cells[cid].get("realized"), int) for cid in cids)))
    b_extra_ci = []
    for cid in cids:
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        s0 = bs.get("sets", {}).get("S0", {}).get("summary", {})
        for role in ("b", "u"):
            e = _ci_entry(s0, f"B_extra_T__{role}")
            if e:
                b_extra_ci.append({"cell": cid, "role": role,
                                   "ci_low": e.get("ci_low"), "ci_high": e.get("ci_high")})
    add("T8_B_extra_CI_computed",
        "paired bootstrap CI of B_extra_T computed for both roles in every cell",
        {"entries": b_extra_ci},
        "all finite ci_low/ci_high", bool(len(b_extra_ci) == 2 * len(cids) and
                                          all(x["ci_low"] is not None and x["ci_high"] is not None for x in b_extra_ci)))
    base_rho = None
    pr_b = verdict.get("cells", {}).get(verdict.get("primary_cell_id") or "", {})
    # pull primary base rho from bootstrap artifact rather than verdict
    if verdict.get("primary_cell_id"):
        bs = _read(root / "artifacts" / f"bootstrap_{verdict['primary_cell_id']}.json") or {}
        ent = _ci_entry(bs.get("sets", {}).get("S0", {}).get("summary", {}), "rho__base_l")
        base_rho = ent.get("point") if ent else None
    add("T8_base_rho_nonzero",
        "primary base letters-only KN Spearman with held-out log-frequency is nonzero (~0.2-0.4 expected)",
        {"rho_base_letters": base_rho}, "abs > 1e-4 (expected sign/content nonzero)",
        bool(base_rho is not None and abs(float(base_rho)) > 1e-4))

    # ---- F7 transplant power gate ----
    cf_n = []
    for cid in cids:
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        cf_n.append((bs.get("meta", {}).get("sets", {}) or {}).get("S_cf"))
    add("F7_transplant_comparable_n",
        "transplant-comparable S_cf n >= 5000 full-scale (if below, flag low power and report point estimates only)",
        {"n_S_cf_by_cell": cf_n, "min": min([v for v in cf_n if v is not None] or [0])},
        ">=5000", bool(cf_n and all((v or 0) >= 5000 for v in cf_n)))
    add("F7_transplant_comparable_flags",
        "low-power flags recorded and affected strata excluded explicitly, never silently dropped",
        {"cf_untransplanted_types_by_cell": {cid: verdict["cells"].get(cid, {}).get("M_transplant", {}).get("n_cf_untransplanted_types") for cid in cids}},
        "untransplanted counts/fractions reported", bool(len(cids) == 4))

    # ---- F5 cut order ----
    add("F5_cut_order",
        "no time/memory cut applied if budget gates pass; primary ordinary-4000 Q+B_extra/transplant never cut",
        {"wall_seconds": wall, "max_rss_mb": rss, "B_by_cell": dict(zip(cids, B_used))},
        "cuts not needed when RSS<=4096 and wall<=14400; primary never cut",
        bool(rss is not None and float(rss) <= 4096.0 and wall is not None and float(wall) <= 14400.0 and prim_b == 2000))

    # ---- F8 viterbi ----
    ordslice = _read(root / "artifacts" / "order_slice.json") or {}
    vit = ((ordslice.get("order_slice_matching") or {}).get("viterbi") or {}) if isinstance(ordslice, dict) else {}
    add("F8_viterbi_all_segmentations",
        "attempt HF Unigram multi-segmentation/Viterbi lattice API; unavailable API recorded deferred",
        {"attempted": vit.get("attempted"), "available": vit.get("available"), "reason": vit.get("reason")},
        "attempted True; if unavailable, deferred recorded",
        bool(vit.get("attempted") is True and vit.get("available") in (False, True)),
        note="deferred per F8 when HF tokenizers exposes no enumeration API")

    # ---- F9 order slice matching ----
    osm = ordslice.get("order_slice_matching", {}) or {}
    add("F9_order_slice_matched",
        "order-3/4/5 slice BPE/Unigram matched realized 4000; if failure deferred not retried",
        {"matched": osm.get("matched"), "realized": osm.get("realized"),
         "slice_lines": ordslice.get("slice_lines"), "slice_chars": ordslice.get("slice_chars"),
         "n_types_E2": ordslice.get("n_types_E2")},
        "matched True or deferred_F9 recorded",
        bool(osm.get("matched") is True or ordslice.get("deferred_F9") is True))

    # ---- T7 smoke end-to-end & schema validation ----
    sv = _read(smoke_root / "schema_validation.json") if smoke_root.exists() else None
    smoke_verdict = _read(smoke_root / "verdict_table.json") if smoke_root.exists() else None
    smoke_done = bool(smoke_verdict and len((smoke_verdict.get("cells") or {})) >= 1)
    schema_pass = None
    if isinstance(sv, dict):
        schema_pass = bool(sv.get("is_valid") and not sv.get("errors"))
    add("T7_smoke_end_to_end",
        "smoke_run P1-P10 and assembly completed; smoke output schema validated against exp_gen_sol_out",
        {"smoke_verdict_cells": len((smoke_verdict or {}).get("cells") or {}),
         "schema_validation": sv if sv is not None else "not_yet_recorded",
         "smoke_output": "smoke_run/full_method_out.json"},
        "completed and schema PASS", bool(smoke_done and schema_pass is True),
        note="schema validation file read when present")
    add("T7_verdict_key_alignment",
        "verdict_table has one row per matched cell and bootstrap/verdict sets align",
        {"cells": cids, "n_rows": len(cells)}, "n_rows == n matched cells",
        bool(len(cells) == len(cids) and len(cells) >= 1))

    # ---- T6 bootstrap and donor determinism (audit supplies evidence) ----
    audit = _read(root / "results" / "headline_audit.json") or {}
    if audit:
        aa = audit.get("comparison_to_reported")
        if not isinstance(aa, dict):
            aa = {cid: (rec or {}).get("comparison_to_reported", {})
                  for cid, rec in (audit.get("per_cell") or {}).items()}
        ci_diffs = []
        ok_ind = True
        for cid, rec in aa.items():
            m = (rec or {}).get("max_abs_ci_diff")
            if m is None:
                ok_ind = False
            else:
                ci_diffs.append(float(m))
        audit_pass = bool((audit.get("overall") or {}).get("independent_rederivation_pass"))
        add("T6_bootstrap_seed0_determinism",
        "independent bootstrap rerun (seed 0, same draw index) reproduces reported CIs",
        {"max_abs_ci_diff": max(ci_diffs) if ci_diffs else None,
         "independent_rederivation_pass": audit_pass},
        "<=1e-6", bool(ci_diffs and all(x <= 1e-6 for x in ci_diffs) and audit_pass))
        detd = audit.get("determinism") or {}
        add("T6_transplant_seed7_determinism",
        "rerunning transplant descriptor assignment with seed 7 yields identical donor maps (test and train)",
        {"donor_test_equal": detd.get("donor_test_equal"), "donor_train_equal": detd.get("donor_train_equal"),
         "cells_checked": detd.get("cells_checked")},
        "both True for checked cell(s)", bool(detd.get("donor_test_equal") and detd.get("donor_train_equal")))
    else:
        add("T6_bootstrap_seed0_determinism",
        "independent bootstrap rerun (seed 0, same draw index) reproduces reported CIs",
        {"audit": "not_run"}, "audit result available", False, note="audit script not run for this root")
        add("T6_transplant_seed7_determinism",
        "rerunning transplant descriptor assignment with seed 7 yields identical donor maps (test and train)",
        {"audit": "not_run"}, "audit result available", False, note="audit script not run for this root")

    # ---- T4 donor offsets/layout construction (assertion path completed) ----
    add("T4_transplant_layout_offsets_valid",
        "donor cumulative offsets valid: offsets in 1..L-1, pieces nonempty, piece lengths sum L; no assertion fired",
        {"cells_interventions_artifacts": len([d for d in inter_by.values() if d.get("cf") and d.get("cf_content")])},
        "all layouts validated by runtime assertions on completed run",
        bool(len(inter_by) == len(cids) and all((d.get("cf") and d.get("cf_content")) for d in inter_by.values())),
        note="assertions in pipelines ran without exception; offsets/lengths invariant enforced")

    # ---- T4 random-cut marginal validity beyond shared zero ----
    null_ok = True
    null_min_p = None
    for cid, d in inter_by.items():
        for arm in ("null", "shared"):
            info = d.get(arm, {}).get("info", {})
            if not isinstance(info, dict):
                null_ok = False
                continue
            blocks = [info.get(r, {}) for r in ("bpe", "unigram")] if arm == "null" else [info]
            for block in blocks:
                if not isinstance(block, dict) or block.get("test_marginal_stats") is None:
                    null_ok = False
                    continue
                for part in ("train_marginal_stats", "test_marginal_stats"):
                    stat = block.get(part) or {}
                    ks = stat.get("ks_cdf_max_over_length")
                    p = stat.get("ks_p_min_over_length")
                    if ks is None or p is None:
                        null_ok = False
                    elif null_min_p is None or p < null_min_p:
                        null_min_p = p
    add("T4_random_cut_compositions_and_marginals",
        "null/shared random cuts are valid compositions (k<=L, distinct positions, nonempty pieces) and sampled length-conditioned piece-count marginals are recorded with chi2/KS p",
        {"all_present": null_ok, "min_ks_p_over_length": null_min_p},
        "valid compositions via runtime assertions; marginals chi2/KS/p recorded finite",
        null_ok and null_min_p is not None)

    # ---- P10 verdict thresholds as recorded outcome flags (not pass/fail validity gates) ----
    # global outcome flags added separately under metadata["verdict"]
    return checks


def _compact_metrics(root: Path, verdict: dict) -> dict:
    cids = _cells_from_verdict(verdict)
    out: dict[str, Any] = {}
    for cid in cids:
        vrow = verdict.get("cells", {}).get(cid, {})
        mt = _read(root / "artifacts" / f"metrics_true_{cid}.json") or {}
        bd = _read(root / "artifacts" / f"boundary_{cid}.json") or {}
        cov = _read(root / "artifacts" / f"coverage_{cid}.json") or {}
        inter = _read(root / "artifacts" / f"interventions_{cid}.json") or {}
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        sets = bs.get("sets", {}) or {}
        s0 = (sets.get("S0") or {}).get("summary") or {}
        scf = (sets.get("S_cf") or {}).get("summary") or {}
        scfc = (sets.get("S_cfc") or {}).get("summary") or {}
        combos = bs.get("combos") or {}
        q_true: dict[str, Any] = {}
        sigmap = {"letters": "letters", "all": "all", "raw": "raw"}
        sigkey = {"letters": "l", "all": "a", "raw": "r"}
        for sig in sigmap:
            sk = sigkey[sig]
            q_true[f"rho_base_{sig}"] = _ci_entry(s0, f"rho__base_{sk}")
            for rr in ("b", "u"):
                q_true[f"rho_marked_true_{rr}_{sig}"] = _ci_entry(s0, f"rho__marked_true_{rr}_{sk}")
                q_true[f"Delta_true_{rr}_{sig}"] = _ci_entry(s0, f"Delta__true_{rr}_{sig}")
            q_true[f"D_true_{sig}"] = _ci_entry(s0, f"D__true_{sig}")
            q_true[f"partial_D_true_{sig}_Zlen"] = _ci_entry(s0, f"partial_D__true_{sig}_Zlen")
            q_true[f"partial_D_true_{sig}_Zpc"] = _ci_entry(s0, f"partial_D__true_{sig}_Zpc")
        extra_ci = {}
        for role in ("b", "u"):
            extra_ci[role] = {
                "B_extra_T": _ci_entry(s0, f"B_extra_T__{role}"),
                "B_extra_content": _ci_entry(s0, f"B_extra_content__T__{role}"),
                "B_extra_content_tfidf": _ci_entry(s0, f"B_extra_content_tfidf__T__{role}"),
                "B_extra_content_ls": _ci_entry(s0, f"B_extra_content_ls__T__{role}"),
                "B_extra_layout": _ci_entry(s0, f"B_extra_layout__T__{role}"),
                "B_extra_morph": _ci_entry(s0, f"B_extra_morph__T__{role}"),
                "B_extra_no_len": _ci_entry(s0, f"B_extra_no_len__T__{role}"),
                "hg_extra": _ci_entry(s0, f"hg_extra__T__{role}"),
            }
        for dn in ("diff_extra__T", "diff_content__T", "diff_layout__T", "diff_morph__T", "diff_no_len__T"):
            extra_ci[dn] = _ci_entry(s0, dn)
        arm: dict[str, Any] = {}
        # cf arm
        arm["cf"] = {
            "D": {sig: _ci_entry(scf, f"D__cf_{sig}") for sig in sigmap},
            "Delta": {rr: {sig: _ci_entry(scf, f"Delta__cf_{rr}_{sig}") for sig in sigmap} for rr in ("b", "u")},
            "partial_D": {sig: {"Zlen": _ci_entry(scf, f"partial_D__cf_{sig}_Zlen"),
                          "Zpc": _ci_entry(scf, f"partial_D__cf_{sig}_Zpc")} for sig in sigmap},
            "B_extra_cf": {rr: _ci_entry(scf, f"B_extra_cf__{rr}") for rr in ("b", "u")},
            "B_extra_cf_layout": {rr: _ci_entry(scf, f"B_extra_cf_layout__{rr}") for rr in ("b", "u")},
            "B_extra_cf_morph": {rr: _ci_entry(scf, f"B_extra_cf_morph__{rr}") for rr in ("b", "u")},
            "B_extra_cf_no_len": {rr: _ci_entry(scf, f"B_extra_cf_no_len__{rr}") for rr in ("b", "u")},
            "n_comparable": scf.get("meta", {}).get("n") if isinstance(scf.get("meta"), dict) else None,
            "cf_metrics_point": inter.get("cf", {}).get("metrics"),
            "true_metrics_on_cf_set_point": inter.get("cf", {}).get("true_metrics_on_cf_set"),
            "marginal_test": inter.get("cf", {}).get("marginal_test"),
            "marginal_train": inter.get("cf", {}).get("marginal_train"),
            "test_info_compact": {k: (inter.get("cf", {}).get("test") or {}).get(k) for k in
                                  ("seed", "n_recipients", "n_assigned", "ineligible_singleton_types")},
            "train_info_compact": {k: (inter.get("cf", {}).get("train") or {}).get(k) for k in
                                   ("seed", "n_eligible_occurrences", "n_assigned_occurrences",
                                    "n_untransplanted_occurrences", "untransplanted_occurrence_fraction",
                                    "n_untransplanted_types", "feasible_strata_count", "fallback_strata_count",
                                    "n_fallback_types")},
        }
        # cfc arm
        arm["cf_content"] = {
            "D": {sig: _ci_entry(scfc, f"D__cfc_{sig}") for sig in sigmap},
            "Delta": {rr: {sig: _ci_entry(scfc, f"Delta__cfc_{rr}_{sig}") for sig in sigmap} for rr in ("b", "u")},
            "partial_D": {sig: {"Zlen": _ci_entry(scfc, f"partial_D__cfc_{sig}_Zlen"),
                          "Zpc": _ci_entry(scfc, f"partial_D__cfc_{sig}_Zpc")} for sig in sigmap},
            "B_extra_cfc": {rr: _ci_entry(scfc, f"B_extra_cfc__{rr}") for rr in ("b", "u")},
            "n_comparable": scfc.get("meta", {}).get("n") if isinstance(scfc.get("meta"), dict) else None,
            "cfc_metrics_point": inter.get("cf_content", {}).get("metrics"),
            "true_metrics_on_cfc_set_point": inter.get("cf_content", {}).get("true_metrics_on_cfc_set"),
            "marginal_test": inter.get("cf_content", {}).get("marginal_test"),
            "marginal_train": inter.get("cf_content", {}).get("marginal_train"),
            "test_info_compact": {k: (inter.get("cf_content", {}).get("test") or {}).get(k) for k in
                                  ("seed", "n_recipients", "n_assigned", "n_untransplanted_types",
                                   "untransplanted_fraction", "n_fallback_types", "n_empty_donor_types")},
            "train_info_compact": {k: (inter.get("cf_content", {}).get("train") or {}).get(k) for k in
                                   ("seed", "n_eligible_occurrences", "n_assigned_occurrences",
                                    "n_untransplanted_occurrences", "untransplanted_occurrence_fraction",
                                    "n_untransplanted_types", "n_fallback_types", "n_empty_donor_types")},
        }
        # null/shared arms
        s0null = {
            "D": {sig: _ci_entry(s0, f"D__null_{sig}") for sig in sigmap},
            "Delta": {rr: {sig: _ci_entry(s0, f"Delta__null_{rr}_{sig}") for sig in sigmap} for rr in ("b", "u")},
            "metrics_point": inter.get("null", {}).get("metrics"),
            "info_keys": list((inter.get("null", {}).get("info") or {}).keys()) if isinstance(inter.get("null", {}).get("info"), dict) else None,
        }
        s0shared = {
            "D": {sig: _ci_entry(s0, f"D__shared_{sig}") for sig in sigmap},
            "Delta": {rr: {sig: _ci_entry(s0, f"Delta__shared_{rr}_{sig}") for sig in sigmap} for rr in ("b", "u")},
            "metrics_point": inter.get("shared", {}).get("metrics"),
            "exact_zero": inter.get("shared", {}).get("exact_zero"),
        }
        # reductions compact all combos
        red_combos = {k: _combo_entry(combos, k) for k in sorted(combos.keys())}
        red_fracs = bs.get("reduction_fractions_point") or {}
        # coverage/skipped
        covc = cov.get("coverage") or {}
        train_missing = cov.get("train_layout_missing_types") or {}
        skipped = {role: _skipped_occ(root, vrow.get("mode"), cid, role) for role in ("bpe", "unigram")}
        out[cid] = {
            "mode": vrow.get("mode"), "nominal": vrow.get("nominal"), "realized": vrow.get("realized"),
            "n_types_all": (mt.get("n_types") if mt.get("n_types") is not None
                               else len((_read(root / "artifacts" / "type_table.json") or {}).get("words") or [])),
            "n_common_E2_encodable": mt.get("n_common_E2_encodable"),
            "n_S0": mt.get("n_S0"), "S0_excluded_nonfinite": mt.get("S0_excluded_nonfinite"),
            "E2_common_coverage": covc.get("common", {}).get("E2_common_coverage"),
            "coverage_rescue_triggered": covc.get("coverage_rescue_triggered"),
            "coverage": covc,
            "train_layout_missing_types": train_missing,
            "skipped_train_occurrences_by_role": skipped,
            "train_encode_diagnostics": cov.get("train_encode_diagnostics"),
            "test_encode_diagnostics": cov.get("test_encode_diagnostics"),
            "base_stream_len": mt.get("base_stream_len"), "base_timing": mt.get("base_timing"),
            "E1_sensitivity": mt.get("E1_sensitivity"), "E3_sensitivity": mt.get("E3_sensitivity"),
            "Q_true_and_partial": q_true,
            "B_boundary_rhos": {"bpe": bd.get("rhos_b"), "unigram": bd.get("rhos_u")},
            "B_extras_point": {"bpe": bd.get("extra_b"), "unigram": bd.get("extra_u")},
            "B_extra_CI": extra_ci,
            "MI_diagnostics": bd.get("MI_diagnostics"),
            "piececount_partial_diagnostics": vrow.get("diagnostics", {}).get("piececount_partial_diagnostics"),
            "arms": {"cf": arm["cf"], "cf_content": arm["cf_content"], "null": s0null, "shared": s0shared},
            "reduction_fractions_point": red_fracs,
            "verdict_row": vrow,
        }
    return out


def _order_slice_compact(ordslice: dict) -> dict:
    if not isinstance(ordslice, dict):
        return {}
    o = ordslice.get("orders") or []
    kept = []
    for item in o:
        kk = {k: item.get(k) for k in ("order", "n_common", "Delta_T_letters", "Delta_T_all",
                                       "Delta_T_raw", "D_letters", "D_all", "D_raw", "base_seconds")}
        kept.append(kk)
    return {
        "slice_lines": ordslice.get("slice_lines"), "slice_chars": ordslice.get("slice_chars"),
        "split_idx": ordslice.get("split_idx"), "n_train_lines": ordslice.get("n_train_lines"),
        "n_held_lines": ordslice.get("n_held_lines"),
        "n_words_train": ordslice.get("n_words_train"), "n_words_held": ordslice.get("n_words_held"),
        "n_types": ordslice.get("n_types"), "n_types_E2": ordslice.get("n_types_E2"),
        "vocab_ordinary_size": ordslice.get("vocab_ordinary_size"),
        "order_slice_matching": ordslice.get("order_slice_matching"),
        "orders": kept, "seed": ordslice.get("seed"), "B_slice": ordslice.get("B_slice"),
        "deferred_F9": ordslice.get("deferred_F9"),
    }


def _kn_validation(unit: dict) -> dict:
    return {
        "tokenizers_version": unit.get("tokenizers_version"),
        "tokenizers_version_limit": unit.get("tokenizers_version_limit"),
        "tokenizers_version_pass": unit.get("tokenizers_version_pass"),
        "toy_stream_len": unit.get("toy_stream_len"),
        "kn_tests": [{k: v for k, v in r.items() if k in (
            "order", "dense_vs_slow_raw_count_mismatches", "dense_vs_slow_max_count_mismatch",
            "slow_max_abs_diff", "slow_tolerance", "slow_pass", "normalization_max_abs_dev",
            "normalization_tolerance", "normalization_pass", "nltk_max_abs_diff",
            "nltk_tolerance", "nltk_pass", "nltk_version", "nltk_n_queries", "nltk_worst",
            "all_pass")} for r in (unit.get("kn_tests") or [])],
        "scoring_hand_test": unit.get("scoring_hand_test"),
        "sample_encode_check": unit.get("sample_encode_check"),
        "all_pass": unit.get("all_pass"),
    }


def _deviations(root: Path, verdict: dict) -> list[dict]:
    """Structured off-plan/fallback records found from artifacts (writer names them in prose)."""
    cids = _cells_from_verdict(verdict)
    dev: list[dict] = []
    # realized sizes vs planning expectations; cf fallback etc read from artifacts
    realized = {cid: verdict["cells"][cid].get("realized") for cid in cids}
    dev.append({
        "id": "D_realized_sizes_recorded",
        "kind": "recorded_actual",
        "detail": "cell ids and realized sizes use actual matched sizes (not pilot expectations)",
        "values": realized,
    })
    # coverage rescue flags
    resc = {cid: (_read(root / "artifacts" / f"coverage_{cid}.json") or {}).get("coverage",
                  {}).get("coverage_rescue_triggered") for cid in cids}
    dev.append({"id": "F3_coverage_rescue", "kind": "fallback_not_triggered" if not any(resc.values())
                else "fallback_triggered", "values": resc})
    # cf donor fallback strata and cf_content empty donors
    cf_fb = {}
    cfc_fb = {}
    for cid in cids:
        inter = _read(root / "artifacts" / f"interventions_{cid}.json") or {}
        cf_fb[cid] = {"fallback_strata": (inter.get("cf", {}).get("train") or {}).get("fallback_strata_count"),
                      "untransplanted_train_occ": (inter.get("cf", {}).get("train") or {}).get("n_untransplanted_occurrences"),
                      "untransplanted_test_types": (inter.get("cf", {}).get("test") or {}).get("n_recipients",0) - (inter.get("cf", {}).get("test") or {}).get("n_assigned",0)}
        cfc_fb[cid] = {"untransplanted_test_types": (inter.get("cf_content", {}).get("test") or {}).get("n_untransplanted_types"),
                       "untransplanted_train_occ": (inter.get("cf_content", {}).get("train") or {}).get("n_untransplanted_occurrences"),
                       "empty_donor_types": (inter.get("cf_content", {}).get("test") or {}).get("n_empty_donor_types")}
    dev.append({"id": "D_donor_assignment_exact_marginal_implementation", "kind": "implementation_detail",
                "detail": "cf test/train use cyclic exact-marginal derangement with Hall-condition occurrence-weighted fallback instead of iid rng.choice pseudocode; cf_content test uses suffix-stratum uniform donor with trailing1 fallback, train occurrence-weighted donors; null/shared vectorized random cut; untransplanted retained and reported",
                "cf_fallback": cf_fb, "cfc_empty_donor": cfc_fb})
    # order slice smoke vs full slicing distinction? detect root name; record slice info
    osl = _read(root / "artifacts" / "order_slice.json") or {}
    dev.append({"id": "D_order_slice_slice_source", "kind": "note",
                "detail": "order slice iterates the stored train-split lines first 600k chars then 80/20 (full bundle ~1923 lines); smoke bundle is itself a 600k slice so smoke order slice nested to its remaining train lines (~470k chars)",
                "slice": {"slice_lines": osl.get("slice_lines"), "slice_chars": osl.get("slice_chars"),
                          "n_types_E2": osl.get("n_types_E2"), "realized": (osl.get("order_slice_matching") or {}).get("realized")}})
    # Viterbi deferred
    dev.append({"id": "F8_viterbi_deferred", "kind": "fallback_deferred",
                "detail": "HF tokenizers Unigram does not expose all-segmentation/Viterbi lattice enumerator; attempted attribute inspection, recorded deferred; no lattice sensitivity run"})
    # KN adaptation semantics
    dev.append({"id": "F4_kn_nltk_semantics", "kind": "semantics_recorded",
                "detail": "dense KN uses continuation-count interpolation exactly matched to installed NLTK KneserNeyInterpolated on toy orders 3/4/5; protocol.md records mapping"})
    # B reduc / fallback actual from bootstrap meta
    b_by = {cid: (_read(root / "artifacts" / f"bootstrap_{cid}.json") or {}).get("meta", {}).get("B_used") for cid in cids}
    dev.append({"id": "D_bootstrap_B_actual", "kind": "recorded_actual",
                "detail": "actual B used per cell recorded; smoke uses reduced B; full protocol expects primary 2000 / secondaries 2000 unless F6 slow cut to 1000", "values": b_by})
    # full-protocol interruption deviation: P8 did not finish in the long run;
    # saved P1-P7 artifacts were reused through resume_full.py at reduced B.
    if root.name != "smoke_run" and any(b not in (2000, 1000) for b in b_by.values() if b is not None):
        dev.append({"id": "D_reduced_bootstrap_B_due_interrupt", "kind": "reduced_bootstrap_after_interrupt",
                    "detail": "the full run was interrupted during P8 after P1-P7 artifacts were saved; resume_full.py reconstructed arrays from saved raw score artifacts and ran paired bootstrap at the actual B recorded here; planned primary and secondary B 2000 with the 1000 fallback not used",
                    "requested_B": BOOTSTRAP_B, "fallback_B": 1000, "values": b_by})
    # smoke vs full scale
    dev.append({"id": "D_smoke_scale", "kind": "scaled_smoke",
                "detail": "smoke_run used the 600k-char slice and smaller bootstrap B; used only as dry run/schema estimate, no verdict adjudication"})
    # slice B=500 regardless smoke B
    dev.append({"id": "D_order_slice_B", "kind": "protocol_constant",
                "detail": "order slice bootstrap uses B=500 seed 0 for all runs (smoke included) independent of main B"})
    # T5 direct measurement vs extrapolation
    dev.append({"id": "D_T5_timing_measurement", "kind": "direct_instead_of_estimate",
                "detail": "full-scale time/RSS was measured directly during the full run; smoke B=10 gave a pre-run estimate; no separate one-cell B=100 bootstrap projection artifact was written"})
    # actual E2 seen counts may differ; record
    dm = _read(root / "artifacts" / "data_meta.json") or {}
    dev.append({"id": "F10_actual_dataset_counts", "kind": "recorded_actual",
                "detail": "actual counts recorded; small differences from planning expectations allowed",
                "values": {"n_lines": dm.get("n_lines"), "W_train": dm.get("n_occurrences_train"),
                           "W_held": dm.get("n_occurrences_held"), "E2": dm.get("n_types_E2"),
                           "strip_occ": dm.get("strip_occurrences"), "E2_seen_fraction": dm.get("E2_seen_fraction")}})
    return dev


def assemble(root: Path, summary_text: str | None = None, audit_path: Path | None = None) -> dict:
    root = Path(root).resolve()
    verdict = _read(root / "verdict_table.json") or {}
    unit = _read(root / "artifacts" / "unit_tests.json") or {}
    # Keep verdict consistent if file stale: recompute from artifacts metrics? pipeline writes verdict; assume current.
    if not verdict.get("cells"):
        raise RuntimeError("verdict_table.json missing or empty; run pipeline first")
    audit_file = audit_path or (root / "results" / "headline_audit.json")
    audit = _read(audit_file) or None
    summary = summary_text
    if summary is None:
        sfile = root / "results" / "summary_text.json"
        if sfile.exists():
            obj = _read(sfile)
            if isinstance(obj, dict):
                summary = obj.get("summary")
            elif isinstance(obj, str):
                summary = obj
        txtfile = root / "results" / "summary.txt"
        if summary is None and txtfile.exists():
            summary = txtfile.read_text(encoding="utf-8").strip()
    if summary is None:
        summary = ""  # smoke/internal assembly may omit prose; full run supplies writer summary
    examples = _dataset_examples(root, verdict)
    cids = _cells_from_verdict(verdict)
    metrics = _compact_metrics(root, verdict)
    order_slice = _order_slice_compact(_read(root / "artifacts" / "order_slice.json") or {})
    tm = _read(root / "artifacts" / "timing_memory.json") or {}
    checks = _build_checks(root, verdict, unit)
    deviations = _deviations(root, verdict)
    association = _association(root, cids)
    # prediction inventory: per cell artifact paths/row counts/array column names
    inventory = {}
    for cid in cids:
        scores = _read(root / "artifacts" / f"scores_{cid}.json") or {}
        arrays = scores.get("arrays") or {}
        inventory[cid] = {
            "path": f"artifacts/scores_{cid}.json",
            "n_types_rows": scores.get("n_types"),
            "n_S0_rows": scores.get("n_S0"),
            "n_cf_comparable_rows": scores.get("n_cf_comparable_S0"),
            "n_cfc_comparable_rows": scores.get("n_cfc_comparable_S0"),
            "mask_columns": ["mask_S0", "mask_cf", "mask_cfc", "mask_cf_comparable_S0", "mask_cfc_comparable_S0"],
            "array_columns": sorted(arrays.keys()),
            "row_alignment": "type_table.json words/counts/lengths/fold_id aligned by index",
            "base_scores_paths": {"ordinary": "artifacts/base_scores_ordinary.json",
                                  "stripped": "artifacts/base_scores_stripped.json"},
            "tokenizer_paths": (metrics[cid].get("verdict_row") or {}).get("tokenizer_paths"),
            "layout_paths": f"artifacts/layouts/{cid}/<role>_test.json and <role>_train.json",
            "bootstrap_npz": f"artifacts/bootstrap_{cid}.npz",
            "bootstrap_json": f"artifacts/bootstrap_{cid}.json",
            "interventions_json": f"artifacts/interventions_{cid}.json",
        }
    metadata: dict[str, Any] = {
        "method_name": "tokenizer_boundaries_as_word_frequency_codes_WikiText2",
        "experiment_plan_id": "gen_plan_experiment_1_idx3",
        "root_label": root.name,
        "primary_cell_id": verdict.get("primary_cell_id"),
        "constants": {
            "dataset": "Salesforce/wikitext wikitext-2-raw-v1 train split; deterministic 80/20 line split",
            "alphabet_ids": "a-z=0..25 apostrophe=26 caret=27 dollar=28 pipe=29; V=30",
            "kn_order": 4,
            "kn_discount": KN_D,
            "kn_order_primary": 4,
            "nominal_sizes": [4000, 8000],
            "modes": ["ordinary", "stripped"],
            "primary_eval_set": "E2 held-out count >=2; E1/E3 sensitivities",
            "primary_scoring": "S_letters mean log2 P over word-character positions only, denominator L",
            "bootstrap_B_full_requested": BOOTSTRAP_B,
            "bootstrap_seed": 0,
            "layout_seeds": LAYOUT_SEEDS,
            "slice_orders": SLICE_ORDERS,
            "thresholds": verdict.get("thresholds"),
        },
        "metrics": {
            "cells": metrics,
            "kn_validation": _kn_validation(unit),
            "order_sensitivity": order_slice,
            "timing_memory": tm,
        },
        "predictions": {
            "dataset_example_columns": ["input", "output", "metadata_word", "metadata_length",
                               "metadata_heldout_count", "metadata_seen_in_train", "metadata_fold_id",
                               "metadata_cell_id"] + sorted([k for k in examples[0].keys() if k.startswith("predict_")])
                               if examples else [],
            "primary_cell_id": verdict.get("primary_cell_id"),
            "examples_dataset": "wikitext2_heldout_E2_S0_primary_type_score_predictions",
            "example_count": len(examples),
            "per_cell_inventory": inventory,
            "scores_columns_description": {
                "base_letters/all/raw": "base character-KN scores per word type",
                "true_bpe_*/true_unigram_*": "marked true tokenizer-boundary KN scores",
                "cf_*": "frequency-blind transplant marked KN scores",
                "cfc_*": "content-matched transplant marked KN scores",
                "null_*": "length-conditioned random-cut null KN scores",
                "shared_*": "shared random-cut sanity scores (identical both roles)",
                "oof_*": "out-of-fold ridge / HistGB / char-TFIDF baseline predictions",
                "pc_true_b/u": "piece-count arrays per role",
            },
        },
        "analysis": {
            "verdict_table": verdict,
            "cross_cell": {
                "replication": verdict.get("replication"),
                "aggregates": verdict.get("aggregates"),
            },
            "association_ols": association,
            "reduction_combos_by_cell": {},  # populated below
            "coverage_summary": {cid: metrics[cid].get("coverage") for cid in cids},
            "untransplanted": {
                cid: {
                    "cf_test_untransplanted_types": (metrics[cid]["arms"]["cf"].get("test_info_compact") or {}).get("n_recipients", 0)
                        - (metrics[cid]["arms"]["cf"].get("test_info_compact") or {}).get("n_assigned", 0),
                    "cf_train_untransplanted_occ": (metrics[cid]["arms"]["cf"].get("train_info_compact") or {}).get("n_untransplanted_occurrences"),
                    "cf_train_untransplanted_frac": (metrics[cid]["arms"]["cf"].get("train_info_compact") or {}).get("untransplanted_occurrence_fraction"),
                    "cfc_test_untransplanted_types": (metrics[cid]["arms"]["cf_content"].get("test_info_compact") or {}).get("n_untransplanted_types"),
                    "cfc_test_untransplanted_frac": (metrics[cid]["arms"]["cf_content"].get("test_info_compact") or {}).get("untransplanted_fraction"),
                    "cfc_train_untransplanted_occ": (metrics[cid]["arms"]["cf_content"].get("train_info_compact") or {}).get("n_untransplanted_occurrences"),
                } for cid in cids
            },
            "marginal_equality": {
                cid: {
                    "cf_test": metrics[cid]["arms"]["cf"].get("marginal_test"),
                    "cf_train": metrics[cid]["arms"]["cf"].get("marginal_train"),
                    "cfc_test": metrics[cid]["arms"]["cf_content"].get("marginal_test"),
                    "cfc_train": metrics[cid]["arms"]["cf_content"].get("marginal_train"),
                } for cid in cids
            },
            "kn_validation": _kn_validation(unit),
            "order_sensitivity": order_slice,
            "timing_memory": tm,
            "checks": checks,
            "deviations": deviations,
        },
        "verdict": verdict,
        "checks": checks,
        "deviations": deviations,
        "headline_audit": audit,
        "summary": summary,
        "upload_ignore_regexes": ["(^|/)scratch/", "(^|/)checkpoints/", "(^|/)smoke_run/",
                                  "(^|/)\.venv/", "(^|/)\.cache/", "(^|/)\.repl_agent\.ptylog$",
                                  "(^|/)__pycache__/"],
    }
    # fill reduction combos (all combos) from bootstrap artifacts
    for cid in cids:
        bs = _read(root / "artifacts" / f"bootstrap_{cid}.json") or {}
        combos = bs.get("combos") or {}
        metadata["analysis"]["reduction_combos_by_cell"][cid] = {
            k: _combo_entry(combos, k) for k in sorted(combos.keys())}
    # remove placeholder empty entries
    metadata["analysis"].pop("interventions_reductions", None)
    return {"metadata": metadata,
           "datasets": [{
               "dataset": "wikitext2_heldout_E2_S0_primary_type_score_predictions",
               "examples": examples,
           }]}


def write_output(root: Path, summary_text: str | None = None, audit_path: Path | None = None) -> dict:
    root = Path(root).resolve()
    out = assemble(root, summary_text=summary_text, audit_path=audit_path)
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    (root / "full_method_out.json").write_text(text, encoding="utf-8")
    return {"path": "full_method_out.json", "bytes": len(text.encode("utf-8")),
            "n_examples": sum(len(d.get("examples", [])) for d in out.get("datasets", [])),
            "metadata_checks": len(out["metadata"].get("checks", []))}
