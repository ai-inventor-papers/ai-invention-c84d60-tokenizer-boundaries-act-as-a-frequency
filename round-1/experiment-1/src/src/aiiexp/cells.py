"""Per-cell scoring, baselines/boundary models, interventions, and bootstrap set assembly."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from typing import Any

import numpy as np
from loguru import logger
from scipy.stats import spearmanr  # only used for independent sanity checks? keep unused out of main path

from .bootstrap import bootstrap_set, combine_difference, sanitize_for_json
from .config import (BOOTSTRAP_B, BOOTSTRAP_SEED, KN_D, KN_ORDER, LAYOUT_SEEDS,
                     TH_B_EXTRA_CF)
from .features import (boundary_diagnostics, fit_boundary_models, morph_layouts,
                       oof_char_models, pearson, q_metrics_for_role, r2_score, spearman,
                       rank_avg)
from .interventions import (assign_cf_content_test, assign_cf_content_train, assign_cf_test,
                            assign_cf_train, build_base_stream, build_occ_marked_stream,
                            build_true_marked_stream, layouts_from_donor_test,
                            layouts_from_donor_train_occ, marked_seq, marginal_stats,
                            piece_counts_from_layouts, sample_null_role, sample_shared_cell,
                            test_seq_list, base_seq)
from .kn import build_kn_data, score_sequences


# ---------- generic helpers ----------
def subset(arr: np.ndarray | list, idx: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    return a[idx]


def _scores_to_lists(arr: np.ndarray) -> list:
    out = []
    for v in arr.tolist():
        f = float(v)
        out.append(f if math.isfinite(f) else None)
    return out


def _sanitize(obj: Any) -> Any:
    return sanitize_for_json(obj)


def kn_score_stream(train_stream: np.ndarray, test_seqs: list[np.ndarray | None],
                    lengths_test: np.ndarray, order: int = KN_ORDER, discount: float = KN_D,
                    label: str = "") -> dict:
    t0 = time.time()
    kn = build_kn_data(train_stream, order=order, discount=discount, keep_raw=False)
    (sl, sa, sr), diag = score_sequences(kn, test_seqs, np.asarray(lengths_test, dtype=np.int64))
    elapsed = time.time() - t0
    info = {
        "label": label, "order": int(order), "discount": float(discount),
        "train_stream_len": int(train_stream.size),
        "kn_build_seconds": round(kn.build_seconds, 3), "kn_derive_seconds": round(kn.derive_seconds, 3),
        "score_seconds": round(elapsed - kn.build_seconds - kn.derive_seconds, 3),
        "total_seconds": round(elapsed, 3),
        "positions": diag.get("positions"), "zero_prob_positions": diag.get("zero_prob_positions"),
        "n_valid": diag.get("n_valid"), "n_invalid": diag.get("n_invalid"),
    }
    del kn
    gc.collect()
    return {"S_letters": sl, "S_all": sa, "S_raw": sr, "timing": info}


def _finite_all(idx: np.ndarray, arrays: list[list | np.ndarray]) -> np.ndarray:
    mask = np.ones(idx.size, dtype=bool)
    for arr in arrays:
        v = np.asarray(arr, dtype=np.float64)[idx]
        mask &= np.isfinite(v)
    return mask


def q_metrics_rows(base_l, base_a, base_r, mark_b_l, mark_b_a, mark_b_r,
                   mark_u_l, mark_u_a, mark_u_r, y, lengths, pc_b, pc_u) -> dict:
    qb = q_metrics_for_role(base_l, base_a, base_r, mark_b_l, mark_b_a, mark_b_r, y, lengths, pc_b)
    qu = q_metrics_for_role(base_l, base_a, base_r, mark_u_l, mark_u_a, mark_u_r, y, lengths, pc_u)
    D = {sig: qu[f"Delta_T_{sig}"] - qb[f"Delta_T_{sig}"] for sig in ("letters", "all", "raw")}
    pD = {}
    for sig in ("letters", "all", "raw"):
        pD[f"Zlen"] = qu[f"partial_Delta_T_{sig}_Zlen"] - qb[f"partial_Delta_T_{sig}_Zlen"]
        pD[f"Zlength_piececount"] = qu[f"partial_Delta_T_{sig}_Zlength_piececount"] - qb[f"partial_Delta_T_{sig}_Zlength_piececount"]
    return {"role_b": qb, "role_u": qu, "D": D, "partial_D": pD}


def q_metrics_for_arm(base_l, base_a, base_r, arm_b, arm_u, y, lengths, pc_b, pc_u) -> dict:
    """arm_b/arm_u dicts with sig arrays l/a/r aligned; base arrays aligned."""
    qb = q_metrics_for_role(base_l, base_a, base_r, arm_b["l"], arm_b["a"], arm_b["r"], y, lengths, pc_b)
    qu = q_metrics_for_role(base_l, base_a, base_r, arm_u["l"], arm_u["a"], arm_u["r"], y, lengths, pc_u)
    D = {sig: qu[f"Delta_T_{sig}"] - qb[f"Delta_T_{sig}"] for sig in ("letters", "all", "raw")}
    pD_zlen = {sig: qu[f"partial_Delta_T_{sig}_Zlen"] - qb[f"partial_Delta_T_{sig}_Zlen"] for sig in ("letters", "all", "raw")}
    pD_zpc = {sig: qu[f"partial_Delta_T_{sig}_Zlength_piececount"] - qb[f"partial_Delta_T_{sig}_Zlength_piececount"]
               for sig in ("letters", "all", "raw")}
    return {"role_b": qb, "role_u": qu, "D": D, "partial_D": {"Zlen": pD_zlen, "Zlength_piececount": pD_zpc}}


def sensitivity_dict(base_l, base_a, base_r, arm_b, arm_u, y, lengths, pc_b, pc_u, mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n": 0, "D_letters": None, "D_all": None, "D_raw": None,
                "Delta_b_letters": None, "Delta_u_letters": None}
    qb = q_metrics_for_role(base_l[idx], base_a[idx], base_r[idx],
                            arm_b["l"][idx], arm_b["a"][idx], arm_b["r"][idx],
                            y[idx], lengths[idx], pc_b[idx])
    qu = q_metrics_for_role(base_l[idx], base_a[idx], base_r[idx],
                            arm_u["l"][idx], arm_u["a"][idx], arm_u["r"][idx],
                            y[idx], lengths[idx], pc_u[idx])
    return {
        "n": int(idx.size),
        "D_letters": qu["Delta_T_letters"] - qb["Delta_T_letters"],
        "D_all": qu["Delta_T_all"] - qb["Delta_T_all"],
        "D_raw": qu["Delta_T_raw"] - qb["Delta_T_raw"],
        "Delta_b_letters": qb["Delta_T_letters"],
        "Delta_u_letters": qu["Delta_T_letters"],
        "rho_base_letters": qb["rho_base_letters"],
        "rho_marked_b_bpe_letters": qb["rho_marked_letters"],
        "rho_marked_u_unigram_letters": qu["rho_marked_letters"],
    }


# ---------- true scores + boundary ----------
def true_marked_scores(cell: dict, role: str) -> dict:
    t0 = time.time()
    train_layouts = cell["train_layouts"][role]
    train_stream, st = build_true_marked_stream(cell["occ_idx"], cell["vocab_symbols"], train_layouts)
    seqs = test_seq_list(cell["symbols_test"], cell["test_layouts"][role])
    res = kn_score_stream(train_stream, seqs, cell["lengths_types"], label=f"true_marked_{cell['cell_id']}_{role}")
    res["stream_stats"] = st
    res["build_seconds_total"] = round(time.time() - t0, 3)
    return res


def build_true_boundary_models(cell: dict, s0_idx: np.ndarray, base_arrays: dict) -> dict:
    """Fit OOF models once per role (char models once per cell); return unified preds/rhos/diagnostics."""
    words_sub = [cell["words_types"][int(i)] for i in s0_idx.tolist()]
    lengths_sub = cell["lengths_types"][s0_idx]
    y_sub = cell["logfreq"][s0_idx]
    folds_sub = cell["fold_id"][s0_idx]
    morph_sub = morph_layouts(words_sub)
    base_letters_sub = base_arrays["S_letters"][s0_idx]
    layouts_b_sub = [cell["test_layouts"]["bpe"][int(t)] for t in s0_idx.tolist()]
    layouts_u_sub = [cell["test_layouts"]["unigram"][int(t)] for t in s0_idx.tolist()]
    rb = fit_boundary_models(words_sub, lengths_sub, layouts_b_sub, base_letters_sub, y_sub,
                             folds_sub, morph_sub, include_histgb=True, include_char=False,
                             exclude_len=False)
    ru = fit_boundary_models(words_sub, lengths_sub, layouts_u_sub, base_letters_sub, y_sub,
                             folds_sub, morph_sub, include_histgb=True, include_char=False,
                             exclude_len=False)
    Xls = np.column_stack([np.asarray(lengths_sub, dtype=np.float64),
                          np.asarray(base_letters_sub, dtype=np.float64)])
    charp = oof_char_models(words_sub, Xls, y_sub, folds_sub, tfidf=True)
    char_rhos = {k.replace("_pred", "") + "_rho": spearman(v, y_sub) for k, v in charp.items()}
    preds = {
        "oof_len": rb["preds"]["len"],
        "oof_density_b": rb["preds"]["density"],
        "oof_density_u": ru["preds"]["density"],
        "oof_bound_b": rb["preds"]["bound"],
        "oof_bound_u": ru["preds"]["bound"],
        "oof_bound_no_len_b": rb["preds"]["bound_no_len"],
        "oof_bound_no_len_u": ru["preds"]["bound_no_len"],
        "oof_morph": rb["preds"]["morph"],
        "oof_histgb_bound_b": rb["preds"]["histgb_bound"],
        "oof_histgb_bound_u": ru["preds"]["histgb_bound"],
        "oof_histgb_len": rb["preds"]["histgb_len"],
        "oof_char_ls": charp["char_ls_pred"],
        "oof_char_tfidf": charp["char_tfidf_pred"],
        "oof_char_combined": charp["char_combined_pred"],
    }
    rhos = {}
    for k, v in preds.items():
        rhos[k.replace("oof_", "rho_")] = spearman(v, y_sub)
    # extra B values per role
    def extra_for_role(r: str) -> dict:
        bound = rhos[f"rho_bound_{r}"]
        lenr = rhos["rho_len"]
        return {
            "B_extra_T": bound - lenr,
            "B_extra_content_T": bound - rhos["rho_char_combined"],
            "B_extra_content_tfidf_T": bound - rhos["rho_char_tfidf"],
            "B_extra_content_ls_T": bound - rhos["rho_char_ls"],
            "B_extra_layout_T": bound - rhos[f"rho_density_{r}"],
            "B_extra_morph_T": bound - rhos["rho_morph"],
            "B_extra_no_len_T": rhos[f"rho_bound_no_len_{r}"] - lenr,
            "hg_extra_T": rhos[f"rho_histgb_bound_{r}"] - rhos["rho_histgb_len"],
        }
    extra_b = extra_for_role("b")
    extra_u = extra_for_role("u")
    diag_b = boundary_diagnostics(words_sub, layouts_b_sub, y_sub, lengths_sub, base_letters_sub)
    diag_u = boundary_diagnostics(words_sub, layouts_u_sub, y_sub, lengths_sub, base_letters_sub)
    return {
        "preds": preds,
        "rhos": rhos,
        "extra_b": extra_b,
        "extra_u": extra_u,
        "diagnostics_b": diag_b,
        "diagnostics_u": diag_u,
        "n": int(s0_idx.size),
        "char_rhos": char_rhos,
    }


def full_pred_arrays(preds_sub: dict, n_types: int, idx: np.ndarray) -> dict:
    out = {}
    for name, v in preds_sub.items():
        a = np.full(n_types, np.nan, dtype=np.float64)
        a[idx] = np.asarray(v, dtype=np.float64)
        out[name] = a
    return out


def fit_boundary_for_mask(cell: dict, idx: np.ndarray, layouts_role_list: list[tuple[int, ...] | None],
                          base_arrays: dict, oof_prefix: str = "cf") -> dict:
    """Basic OOF block-extra models (no char/histgb) on a subset idx aligned to layouts_role_list idx."""
    words_sub = [cell["words_types"][int(i)] for i in idx.tolist()]
    lengths_sub = cell["lengths_types"][idx]
    y_sub = cell["logfreq"][idx]
    folds_sub = cell["fold_id"][idx]
    morph_sub = morph_layouts(words_sub)
    lays_sub = [layouts_role_list[int(i)] for i in idx.tolist()]
    base_l_sub = base_arrays["S_letters"][idx]
    res = fit_boundary_models(words_sub, lengths_sub, lays_sub, base_l_sub, y_sub, folds_sub,
                              morph_sub, include_histgb=False, include_char=False, exclude_len=False)
    rhos = res["rhos"]; preds = res["preds"]
    bound = rhos["bound_rho"]
    lenr = rhos["len_rho"]
    out = {
        "n": int(idx.size),
        "rhos": {k: v for k, v in rhos.items()},
        "preds": {
            f"oof_{oof_prefix}_len": preds["len"],
            f"oof_{oof_prefix}_density": preds["density"],
            f"oof_{oof_prefix}_bound": preds["bound"],
            f"oof_{oof_prefix}_bound_no_len": preds["bound_no_len"],
            f"oof_{oof_prefix}_morph": preds["morph"],
        },
        "B_extra": bound - lenr,
        "B_extra_layout": bound - rhos.get("density_rho", float("nan")),
        "B_extra_morph": bound - rhos.get("morph_rho", float("nan")),
        "B_extra_no_len": rhos.get("bound_no_len_rho", float("nan")) - lenr,
    }
    return out


# ---------- interventions + control arms ----------
def _strip_info(info: dict, drop_keys: tuple[str, ...]) -> dict:
    out = {}
    for k, v in info.items():
        if k in drop_keys:
            continue
        if isinstance(v, np.ndarray):
            continue
        out[k] = v
    return out


def _occ_layouts_role(cell: dict, occ_idx: np.ndarray, donor_occ_type: np.ndarray,
                      role: str, eligible_types: np.ndarray) -> list[tuple[int, ...] | None]:
    return layouts_from_donor_train_occ(occ_idx, donor_occ_type, cell["train_layouts"][role],
                                        eligible_types)


def _marginal_train_for_occ(cell: dict, occ_idx: np.ndarray, eligible_pos: np.ndarray,
                            orig_role_layouts: list[tuple[int, ...] | None],
                            cf_layouts: list[tuple[int, ...] | None],
                            lengths_vocab: np.ndarray) -> dict:
    if eligible_pos.size == 0:
        return {"chi2": 0.0, "max_abs_count_diff": 0, "ks_global": 0.0, "n_recipient_rows": 0,
                "n_donor_rows": 0, "n_length_strata": 0}
    rec = [orig_role_layouts[int(occ_idx[i])] for i in eligible_pos.tolist()]
    don = [cf_layouts[int(i)] for i in eligible_pos.tolist()]
    lens = np.array([int(lengths_vocab[int(occ_idx[i])]) for i in eligible_pos.tolist()], dtype=np.int64)
    return marginal_stats(rec, don, lens)


def _test_marginal_common(cell: dict, donor: np.ndarray, role: str, common_idx: np.ndarray) -> dict:
    rec_t = [int(t) for t in common_idx.tolist() if donor[int(t)] >= 0]
    if not rec_t:
        return {"chi2": 0.0, "max_abs_count_diff": 0, "ks_global": 0.0, "n_recipient_rows": 0,
                "n_donor_rows": 0, "n_length_strata": 0}
    lays = cell["test_layouts"][role]
    rec = [lays[t] for t in rec_t]
    don = [lays[int(donor[t])] for t in rec_t]
    lens = np.array([int(cell["lengths_types"][t]) for t in rec_t], dtype=np.int64)
    return marginal_stats(rec, don, lens)


def run_arms(cell: dict, root, base_arrays: dict, true_scores: dict, S0_mask: np.ndarray,
             common_mask: np.ndarray, S0_idx: np.ndarray) -> dict:
    """Assign cf/cf_content/null/shared, score arms, compute metrics and B_extra_cf, save interventions json."""
    mode = cell["mode"]
    occ_idx = cell["occ_idx"]
    V = len(cell["vocab_words"])
    lengths_vocab = cell["lengths_vocab"]
    vocab_words = cell["vocab_words"]
    vocab_symbols = cell["vocab_symbols"]
    symbols_test = cell["symbols_test"]
    lengths_types = cell["lengths_types"]
    test_layouts_b = cell["test_layouts"]["bpe"]
    test_layouts_u = cell["test_layouts"]["unigram"]
    train_layouts_b = cell["train_layouts"]["bpe"]; train_layouts_u = cell["train_layouts"]["unigram"]
    eligible_types = np.array([train_layouts_b[t] is not None and train_layouts_u[t] is not None
                              for t in range(V)], dtype=bool)
    common_idx = np.array(np.flatnonzero(common_mask), dtype=np.int64)
    test_layouts = {"bpe": test_layouts_b, "unigram": test_layouts_u}
    pc_true_b = np.array([len(l) if l is not None else -1 for l in test_layouts_b], dtype=np.int64)
    pc_true_u = np.array([len(l) if l is not None else -1 for l in test_layouts_u], dtype=np.int64)
    y_all = cell["logfreq"]; lengths_all = lengths_types; folds_all = cell["fold_id"]
    base_l_all = base_arrays["S_letters"]; base_a_all = base_arrays["S_all"]; base_r_all = base_arrays["S_raw"]

    # ----- cf main -----
    cf_test_info = assign_cf_test(common_idx, lengths_types, seed=LAYOUT_SEEDS["cf"])
    cf_train_info = assign_cf_train(occ_idx, V, vocab_words, lengths_vocab, eligible_types,
                                    seed=LAYOUT_SEEDS["cf"])
    donor_t = cf_test_info["donor_test"]
    donor_occ = cf_train_info["donor_train_occ_type"]
    cf_mask = common_mask & (donor_t >= 0)
    cf_idx = np.array(np.flatnonzero(cf_mask & S0_mask), dtype=np.int64)  # comparable aligned with S0
    cf_layouts_test = {"bpe": layouts_from_donor_test(donor_t, test_layouts_b, common_mask),
                       "unigram": layouts_from_donor_test(donor_t, test_layouts_u, common_mask)}
    cf_layouts_train_role = {role: _occ_layouts_role(cell, occ_idx, donor_occ, role, eligible_types)
                             for role in ("bpe", "unigram")}
    cf_scores = {}; cf_timings = {}
    for role in ("bpe", "unigram"):
        train_stream, st = build_occ_marked_stream(occ_idx, vocab_symbols, cf_layouts_train_role[role])
        seqs = test_seq_list(symbols_test, cf_layouts_test[role])
        res = kn_score_stream(train_stream, seqs, lengths_types,
                              label=f"cf_{cell['cell_id']}_{role}")
        res["stream_stats"] = st
        cf_scores[role] = res
        cf_timings[role] = res["timing"]
    # marginal checks
    cf_marg_test = {role: _test_marginal_common(cell, donor_t, role, common_idx) for role in ("bpe", "unigram")}
    elig_pos = np.flatnonzero(eligible_types[occ_idx])
    cf_marg_train = {}
    for role in ("bpe", "unigram"):
        cf_marg_train[role] = _marginal_train_for_occ(
            cell, occ_idx, elig_pos, train_layouts_b if role == "bpe" else train_layouts_u,
            cf_layouts_train_role[role], lengths_vocab)

    # ----- cf_content -----
    cfc_test_info = assign_cf_content_test(common_idx, cell["words_types"], lengths_types,
                                          seed=LAYOUT_SEEDS["cf_content"])
    cfc_train_info = assign_cf_content_train(occ_idx, V, vocab_words, lengths_vocab, eligible_types,
                                            seed=LAYOUT_SEEDS["cf_content"])
    donor_ct = cfc_test_info["donor_test"]
    donor_cc = cfc_train_info["donor_train_occ_type"]
    cfc_mask = common_mask & (donor_ct >= 0)
    cfc_idx = np.array(np.flatnonzero(cfc_mask & S0_mask), dtype=np.int64)
    cfc_layouts_test = {"bpe": layouts_from_donor_test(donor_ct, test_layouts_b, common_mask),
                        "unigram": layouts_from_donor_test(donor_ct, test_layouts_u, common_mask)}
    cfc_layouts_train_role = {role: _occ_layouts_role(cell, occ_idx, donor_cc, role, eligible_types)
                              for role in ("bpe", "unigram")}
    cfc_scores = {}; cfc_timings = {}
    for role in ("bpe", "unigram"):
        train_stream, st = build_occ_marked_stream(occ_idx, vocab_symbols, cfc_layouts_train_role[role])
        seqs = test_seq_list(symbols_test, cfc_layouts_test[role])
        res = kn_score_stream(train_stream, seqs, lengths_types,
                              label=f"cfc_{cell['cell_id']}_{role}")
        res["stream_stats"] = st
        cfc_scores[role] = res
        cfc_timings[role] = res["timing"]
    cfc_marg_test = {role: _test_marginal_common(cell, donor_ct, role, common_idx) for role in ("bpe", "unigram")}
    cfc_marg_train = {}
    for role in ("bpe", "unigram"):
        cfc_marg_train[role] = _marginal_train_for_occ(
            cell, occ_idx, elig_pos, train_layouts_b if role == "bpe" else train_layouts_u,
            cfc_layouts_train_role[role], lengths_vocab)

    # ----- null -----
    null_info = {}
    null_scores = {}; null_timings = {}
    for role in ("bpe", "unigram"):
        role_train = train_layouts_b if role == "bpe" else train_layouts_u
        role_test = test_layouts_b if role == "bpe" else test_layouts_u
        ni = sample_null_role(occ_idx, lengths_vocab, vocab_symbols, role_train, role_test,
                              lengths_types, common_idx, seed=LAYOUT_SEEDS["null"])
        train_stream, st = build_occ_marked_stream(occ_idx, vocab_symbols, ni["null_train_occ_layouts"])
        seqs = test_seq_list(symbols_test, ni["null_test_layouts"])
        res = kn_score_stream(train_stream, seqs, lengths_types,
                              label=f"null_{cell['cell_id']}_{role}")
        res["stream_stats"] = st
        null_scores[role] = res; null_timings[role] = res["timing"]
        null_info[role] = {
            "seed": ni["seed"], "train_targets": ni["train_targets"], "test_targets": ni["test_targets"],
            "train_marginal_stats": ni["train_marginal_stats"],
            "test_marginal_stats": ni["test_marginal_stats"],
            "train_empirical_dist": ni["train_empirical_dist"],
            "test_empirical_dist": ni["test_empirical_dist"],
        }
    # ----- shared -----
    sh_info = sample_shared_cell(occ_idx, lengths_vocab, train_layouts_b, test_layouts_b,
                                 lengths_types, common_idx, seed=LAYOUT_SEEDS["shared"])
    sh_stream, sh_st = build_occ_marked_stream(occ_idx, vocab_symbols, sh_info["shared_train_occ_layouts"])
    sh_seqs = test_seq_list(symbols_test, sh_info["shared_test_layouts"])
    sh_res = kn_score_stream(sh_stream, sh_seqs, lengths_types, label=f"shared_{cell['cell_id']}")
    sh_res["stream_stats"] = sh_st
    shared_scores = sh_res  # one realization, same for both roles
    shared_timings = sh_res["timing"]
    shared_info = {
        "seed": sh_info["seed"], "train_targets": sh_info["train_targets"], "test_targets": sh_info["test_targets"],
        "train_marginal_stats": sh_info["train_marginal_stats"],
        "test_marginal_stats": sh_info["test_marginal_stats"],
        "train_empirical_dist": sh_info["train_empirical_dist"],
        "test_empirical_dist": sh_info["test_empirical_dist"],
    }

    # ----- metrics per arm -----
    def arm_metrics_mask(idx, arm_b_dict, arm_u_dict, base_dict, pc_b_s, pc_u_s):
        return q_metrics_for_arm(base_dict["l"][idx], base_dict["a"][idx], base_dict["r"][idx],
                                 {k: arm_b_dict[k][idx] for k in ("l", "a", "r")},
                                 {k: arm_u_dict[k][idx] for k in ("l", "a", "r")},
                                 y_all[idx], lengths_all[idx], pc_b_s[idx], pc_u_s[idx])

    # cf metrics
    cf_metrics = arm_metrics_mask(cf_idx,
        {"l": cf_scores["bpe"]["S_letters"], "a": cf_scores["bpe"]["S_all"], "r": cf_scores["bpe"]["S_raw"]},
        {"l": cf_scores["unigram"]["S_letters"], "a": cf_scores["unigram"]["S_all"], "r": cf_scores["unigram"]["S_raw"]},
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    # true restricted to cf rows (for arm-set reductions)
    true_cf_metrics = arm_metrics_mask(cf_idx,
        {"l": cell["true_scores"]["bpe"]["S_letters"], "a": cell["true_scores"]["bpe"]["S_all"], "r": cell["true_scores"]["bpe"]["S_raw"]},
        {"l": cell["true_scores"]["unigram"]["S_letters"], "a": cell["true_scores"]["unigram"]["S_all"], "r": cell["true_scores"]["unigram"]["S_raw"]},
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    # cfc metrics
    cfc_metrics = arm_metrics_mask(cfc_idx,
        {"l": cfc_scores["bpe"]["S_letters"], "a": cfc_scores["bpe"]["S_all"], "r": cfc_scores["bpe"]["S_raw"]},
        {"l": cfc_scores["unigram"]["S_letters"], "a": cfc_scores["unigram"]["S_all"], "r": cfc_scores["unigram"]["S_raw"]},
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    true_cfc_metrics = arm_metrics_mask(cfc_idx,
        {"l": cell["true_scores"]["bpe"]["S_letters"], "a": cell["true_scores"]["bpe"]["S_all"], "r": cell["true_scores"]["bpe"]["S_raw"]},
        {"l": cell["true_scores"]["unigram"]["S_letters"], "a": cell["true_scores"]["unigram"]["S_all"], "r": cell["true_scores"]["unigram"]["S_raw"]},
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    # null metrics on S0
    null_metrics = arm_metrics_mask(S0_idx,
        {"l": null_scores["bpe"]["S_letters"], "a": null_scores["bpe"]["S_all"], "r": null_scores["bpe"]["S_raw"]},
        {"l": null_scores["unigram"]["S_letters"], "a": null_scores["unigram"]["S_all"], "r": null_scores["unigram"]["S_raw"]},
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    shared_b_dict = {"l": shared_scores["S_letters"], "a": shared_scores["S_all"], "r": shared_scores["S_raw"]}
    shared_metrics = arm_metrics_mask(S0_idx, shared_b_dict, shared_b_dict,
        {"l": base_l_all, "a": base_a_all, "r": base_r_all}, pc_true_b, pc_true_u)
    shared_D_assert = shared_metrics["D"]
    shared_exact_zero = bool(shared_D_assert["letters"] == 0.0 and shared_D_assert["all"] == 0.0 and
                             shared_D_assert["raw"] == 0.0)

    # ----- cf/cfc boundary models -----
    cf_boundary = {}
    for role in ("bpe", "unigram"):
        cf_lay_role = cf_layouts_test[role]
        res = fit_boundary_for_mask(cell, cf_idx, cf_lay_role, base_arrays, oof_prefix="cf")
        cf_boundary[role] = res
        res["oof_preds_full"] = {k: _full_arr(v, cell["n_types"], cf_idx) for k, v in res["preds"].items()}
    cfc_boundary = {}
    for role in ("bpe", "unigram"):
        res = fit_boundary_for_mask(cell, cfc_idx, cfc_layouts_test[role], base_arrays, oof_prefix="cfc")
        cfc_boundary[role] = res
        res["oof_preds_full"] = {k: _full_arr(v, cell["n_types"], cfc_idx) for k, v in res["preds"].items()}
    cf_oof_full: dict[str, np.ndarray] = {}
    cfc_oof_full: dict[str, np.ndarray] = {}
    for role in ("bpe", "unigram"):
        ro = cf_boundary[role]["oof_preds_full"]
        cf_oof_full[f"oof_cf_density_{role[0]}"] = ro["oof_cf_density"]
        cf_oof_full[f"oof_cf_bound_{role[0]}"] = ro["oof_cf_bound"]
        cf_oof_full[f"oof_cf_bound_no_len_{role[0]}"] = ro["oof_cf_bound_no_len"]
        ru = cfc_boundary[role]["oof_preds_full"]
        cfc_oof_full[f"oof_cfc_density_{role[0]}"] = ru["oof_cfc_density"]
        cfc_oof_full[f"oof_cfc_bound_{role[0]}"] = ru["oof_cfc_bound"]
        cfc_oof_full[f"oof_cfc_bound_no_len_{role[0]}"] = ru["oof_cfc_bound_no_len"]
    cf_oof_full["oof_cf_len"] = cf_boundary["bpe"]["oof_preds_full"]["oof_cf_len"]
    cf_oof_full["oof_cf_morph"] = cf_boundary["bpe"]["oof_preds_full"]["oof_cf_morph"]
    cfc_oof_full["oof_cfc_len"] = cfc_boundary["bpe"]["oof_preds_full"]["oof_cfc_len"]
    cfc_oof_full["oof_cfc_morph"] = cfc_boundary["bpe"]["oof_preds_full"]["oof_cfc_morph"]

    # record parts (full arrays + timings) for bootstrap/scores
    result = {
        "S0_idx": np.asarray(np.flatnonzero(S0_mask), dtype=np.int64),
        "S0_mask": S0_mask,
        "true_scores": cell["true_scores"],
        "cf_info": _strip_info(cf_test_info, ("donor_test",)),
        "cf_train_info": _strip_info(cf_train_info, ("donor_train_occ_type",)),
        "cf_mask": cf_mask, "cf_idx": cf_idx, "donor_test": donor_t, "donor_train_occ_type": donor_occ,
        "cf_layouts_test": cf_layouts_test, "cf_layouts_train": cf_layouts_train_role,
        "cf_scores": cf_scores, "cf_scores_full": {role: {k: v for k, v in cf_scores[role].items()
                                                          if k in ("S_letters", "S_all", "S_raw")}
                                                    for role in ("bpe", "unigram")},
        "cf_timings": cf_timings,
        "cf_marg_test": cf_marg_test, "cf_marg_train": cf_marg_train,
        "cf_metrics": cf_metrics, "true_on_cf_metrics": true_cf_metrics,
        "cf_boundary": cf_boundary,
        "cf_oof_full": cf_oof_full,
        "cfc_info": _strip_info(cfc_test_info, ("donor_test",)),
        "cfc_train_info": _strip_info(cfc_train_info, ("donor_train_occ_type",)),
        "cfc_mask": cfc_mask, "cfc_idx": cfc_idx, "donor_test_cfc": donor_ct, "donor_train_occ_type_cfc": donor_cc,
        "cfc_layouts_test": cfc_layouts_test, "cfc_layouts_train": cfc_layouts_train_role,
        "cfc_scores": cfc_scores, "cfc_scores_full": {role: {k: v for k, v in cfc_scores[role].items()
                                                            if k in ("S_letters", "S_all", "S_raw")}
                                                 for role in ("bpe", "unigram")},
        "cfc_timings": cfc_timings,
        "cfc_marg_test": cfc_marg_test, "cfc_marg_train": cfc_marg_train,
        "cfc_metrics": cfc_metrics, "true_on_cfc_metrics": true_cfc_metrics,
        "cfc_boundary": cfc_boundary,
        "cfc_oof_full": cfc_oof_full,
        "null_info": null_info, "null_scores": null_scores, "null_timings": null_timings,
        "null_scores_full": {role: {k: v for k, v in null_scores[role].items()
                                     if k in ("S_letters", "S_all", "S_raw")} for role in ("bpe", "unigram")},
        "null_metrics": null_metrics,
        "shared_info": shared_info, "shared_scores": shared_scores, "shared_timings": shared_timings,
        "shared_scores_full": {k: v for k, v in shared_scores.items() if k in ("S_letters", "S_all", "S_raw")},
        "shared_metrics": shared_metrics, "shared_exact_zero": shared_exact_zero,
        "pc_true_b": pc_true_b, "pc_true_u": pc_true_u,
        "eligible_types": eligible_types, "elig_pos_count": int(elig_pos.size),
    }
    # store reduced cf/cfc info for intervention json (don't include full score arrays)
    reject = {"S0_idx", "S0_mask", "true_scores", "cf_layouts_test", "cf_layouts_train", "cfc_layouts_test", "cfc_layouts_train",
              "cf_scores", "cfc_scores", "null_scores", "shared_scores", "cf_scores_full",
              "cfc_scores_full", "null_scores_full", "shared_scores_full", "cf_mask", "cfc_mask",
              "cf_idx", "cfc_idx", "donor_test", "donor_train_occ_type", "donor_test_cfc",
              "donor_train_occ_type_cfc", "eligible_types", "pc_true_b", "pc_true_u",
              "cf_boundary", "cfc_boundary", "cf_oof_full", "cfc_oof_full", "cf_metrics", "cfc_metrics", "null_metrics",
              "shared_metrics", "true_on_cf_metrics", "true_on_cfc_metrics"}
    inter_json = {k: v for k, v in result.items()
                  if k not in reject and k not in ("cf_info", "cf_train_info", "cfc_info", "cfc_train_info",
                                                   "null_info", "shared_info", "cf_marg_test", "cf_marg_train",
                                                   "cfc_marg_test", "cfc_marg_train")}
    inter_json.update({
        "cf": {"test": result["cf_info"], "train": result["cf_train_info"],
               "marginal_test": result["cf_marg_test"], "marginal_train": result["cf_marg_train"],
               "metrics": result["cf_metrics"], "true_metrics_on_cf_set": result["true_on_cf_metrics"],
               "boundary": {role: {k: v for k, v in result["cf_boundary"][role].items()
                                   if k not in ("oof_preds_full",)} for role in ("bpe", "unigram")},
               "timings": result["cf_timings"]},
        "cf_content": {"test": result["cfc_info"], "train": result["cfc_train_info"],
                       "marginal_test": result["cfc_marg_test"], "marginal_train": result["cfc_marg_train"],
                       "metrics": result["cfc_metrics"], "true_metrics_on_cfc_set": result["true_on_cfc_metrics"],
                       "boundary": {role: {k: v for k, v in result["cfc_boundary"][role].items()
                                   if k not in ("oof_preds_full",)} for role in ("bpe", "unigram")},
                       "timings": result["cfc_timings"]},
        "null": {"info": result["null_info"], "metrics": result["null_metrics"], "timings": result["null_timings"]},
        "shared": {"info": result["shared_info"], "metrics": result["shared_metrics"],
                   "exact_zero": result["shared_exact_zero"], "timings": result["shared_timings"]},
        "n_cf_comparable": int(cf_idx.size), "n_cfc_comparable": int(cfc_idx.size),
        "cf_mask_common_count": int(cf_mask.sum()), "cfc_mask_common_count": int(cfc_mask.sum()),
        "E2_common_count": int(common_mask.sum()),
    })
    root = __import__("pathlib").Path(root)
    art = root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    (art / f"interventions_{cell['cell_id']}.json").write_text(
        json.dumps(_sanitize(inter_json), indent=2, allow_nan=False))
    result["interventions_artifact"] = f"artifacts/interventions_{cell['cell_id']}.json"
    return result


def _full_arr(v: np.ndarray, n_types: int, idx: np.ndarray) -> np.ndarray:
    a = np.full(n_types, np.nan, dtype=np.float64)
    a[idx] = np.asarray(v, dtype=np.float64)
    return a


# ---------- bootstrap ----------
def _extra_defs(prefix: str, roles: tuple[str, ...] = ("b", "u"), oof: str = "oof"):
    """Construct model extra defs for prefix ('' for true, 'cf_' for cf arm, 'cfc_' for cfc arm)."""
    defs: list[tuple[str, str, str]] = []
    for r in roles:
        qn = lambda base: f"{base}__{r}"
        bound = f"{oof}_bound_{r}" if oof == "oof" else f"{oof}_bound_{r}"
        defs.append((f"B_extra_T__{r}" if prefix == "" else f"B_extra_T_{prefix}__{r}", bound, f"{oof}_len"))
        defs.append((f"B_extra_content__T__{r}" if prefix == "" else f"B_extra_content_{prefix}__{r}",
                    bound, f"{oof}_char_combined"))
        defs.append((f"B_extra_content_tfidf__T__{r}" if prefix == "" else f"B_extra_content_tfidf_{prefix}__{r}",
                    bound, f"{oof}_char_tfidf"))
        defs.append((f"B_extra_content_ls__T__{r}" if prefix == "" else f"B_extra_content_ls_{prefix}__{r}",
                    bound, f"{oof}_char_ls"))
        defs.append((f"B_extra_layout__T__{r}" if prefix == "" else f"B_extra_layout_{prefix}__{r}",
                    bound, f"{oof}_density_{r}"))
        defs.append((f"B_extra_morph__T__{r}" if prefix == "" else f"B_extra_morph_{prefix}__{r}",
                    bound, f"{oof}_morph"))
        defs.append((f"B_extra_no_len__T__{r}" if prefix == "" else f"B_extra_no_len_{prefix}__{r}",
                    f"{oof}_bound_no_len_{r}", f"{oof}_len"))
    if prefix == "":
        for r in roles:
            defs.append((f"hg_extra__T__{r}", f"{oof}_histgb_bound_{r}", f"{oof}_histgb_len"))
    # cf/cfc layout/no_len/morph names used by verdict diagnostics
    return defs


def _diff_defs(prefix: str = ""):
    if prefix == "":
        defs = [
            ("diff_extra__T", "B_extra_T__b", "B_extra_T__u"),
            ("diff_content__T", "B_extra_content__T__b", "B_extra_content__T__u"),
            ("diff_layout__T", "B_extra_layout__T__b", "B_extra_layout__T__u"),
            ("diff_morph__T", "B_extra_morph__T__b", "B_extra_morph__T__u"),
            ("diff_no_len__T", "B_extra_no_len__T__b", "B_extra_no_len__T__u"),
            ("diff_hg__T", "hg_extra__T__b", "hg_extra__T__u"),
        ]
    else:
        defs = [
            (f"diff_extra_{prefix}", f"B_extra_T_{prefix}__b", f"B_extra_T_{prefix}__u"),
            (f"diff_layout_{prefix}", f"B_extra_layout_{prefix}__b", f"B_extra_layout_{prefix}__u"),
            (f"diff_morph_{prefix}", f"B_extra_morph_{prefix}__b", f"B_extra_morph_{prefix}__u"),
            (f"diff_no_len_{prefix}", f"B_extra_no_len_{prefix}__b", f"B_extra_no_len_{prefix}__u"),
        ]
    return defs


# cf/cfc oof defs naming (we define extras names matching verdicts diagnostics)
def _cf_extra_defs(prefix: str):
    """prefix cf or cfc; extras names B_extra_cf__b etc"""
    defs = []
    for r in ("b", "u"):
        bound = f"oof_{prefix}_bound_{r}"; lenq = f"oof_{prefix}_len"
        defs.append((f"B_extra_{prefix}__{r}", bound, lenq))
        defs.append((f"B_extra_{prefix}_layout__{r}", bound, f"oof_{prefix}_density_{r}"))
        defs.append((f"B_extra_{prefix}_morph__{r}", bound, f"oof_{prefix}_morph"))
        defs.append((f"B_extra_{prefix}_no_len__{r}", f"oof_{prefix}_bound_no_len_{r}", lenq))
    return defs


def _cf_diff_defs(prefix: str):
    return [
        (f"diff_extra_{prefix}", f"B_extra_{prefix}__b", f"B_extra_{prefix}__u"),
        (f"diff_layout_{prefix}", f"B_extra_{prefix}_layout__b", f"B_extra_{prefix}_layout__u"),
        (f"diff_morph_{prefix}", f"B_extra_{prefix}_morph__b", f"B_extra_{prefix}_morph__u"),
        (f"diff_no_len_{prefix}", f"B_extra_{prefix}_no_len__b", f"B_extra_{prefix}_no_len__u"),
    ]


def _build_arrays_set(cell: dict, arms_cell: dict, idx: np.ndarray, oof_prefix: str = "true") -> dict:
    """Build arrays dict aligned to idx for a set (S0 uses arms_cell result full score arrays)."""
    base = arms_cell["base_arrays"] if "base_arrays" in arms_cell else cell["base_arrays"]
    # base arrays passed via cell["base_arrays"]
    base = cell["base_arrays"]
    arr: dict[str, np.ndarray] = {"y": cell["logfreq"][idx], "lengths": cell["lengths_types"][idx],
                                  "pc_b": cell["pc_true_b_full"][idx], "pc_u": cell["pc_true_u_full"][idx]}
    for sig, name in (("l", "base_l"), ("a", "base_a"), ("r", "base_r")):
        # base arrays keys S_letters etc mapping
        key = {"l": "S_letters", "a": "S_all", "r": "S_raw"}[sig]
        arr[name] = cell["base_arrays"][key][idx]
    # marked arms
    arm_names = arms_cell.get("arm_names", ["true"])
    for arm in arm_names:
        for role in ("b", "u"):
            if arm == "shared":
                src = arms_cell["shared_score_dict"]
                for sig, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw")):
                    arr[f"marked_shared_{role}_{sig}"] = src[key][idx]
            elif arm == "null":
                src = arms_cell["null_scores"]["bpe" if role == "b" else "unigram"]
                for sig, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw")):
                    arr[f"marked_null_{role}_{sig}"] = src[key][idx]
            elif arm == "true":
                src = arms_cell["true_scores"]["bpe" if role == "b" else "unigram"]
                for sig, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw")):
                    arr[f"marked_true_{role}_{sig}"] = src[key][idx]
            elif arm in ("cf", "cfc"):
                src = arms_cell[f"{arm}_scores"]["bpe" if role == "b" else "unigram"]
                for sig, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw")):
                    arr[f"marked_{arm}_{role}_{sig}"] = src[key][idx]
    # oof arrays
    oof_map = arms_cell.get("oof_full", {})
    if oof_prefix == "true":
        names = ["oof_len", "oof_density_b", "oof_density_u", "oof_bound_b", "oof_bound_u",
                 "oof_bound_no_len_b", "oof_bound_no_len_u", "oof_char_ls", "oof_char_tfidf",
                 "oof_char_combined", "oof_morph", "oof_histgb_bound_b", "oof_histgb_bound_u",
                 "oof_histgb_len"]
    else:  # cf/cfc
        names = [f"oof_{oof_prefix}_len", f"oof_{oof_prefix}_density_b", f"oof_{oof_prefix}_density_u",
                 f"oof_{oof_prefix}_bound_b", f"oof_{oof_prefix}_bound_u",
                 f"oof_{oof_prefix}_bound_no_len_b", f"oof_{oof_prefix}_bound_no_len_u",
                 f"oof_{oof_prefix}_morph"]
    for name in names:
        arr[name] = oof_map[name][idx]
    return arr


def _z_specs(arr: dict, arm_names: list[str], role_marked_filter: bool = True):
    marked_all = [k for k in arr if k.startswith("marked_")]
    zlen_cols = ["y", "base_l", "base_a", "base_r"] + sorted(marked_all)
    zpc_b_cols = ["y", "base_l", "base_a", "base_r"] + sorted(k for k in marked_all if "_b_" in k)
    zpc_u_cols = ["y", "base_l", "base_a", "base_r"] + sorted(k for k in marked_all if "_u_" in k)
    return [
        {"key": "Zlen", "z": arr["lengths"], "cols": zlen_cols},
        {"key": "Zpc_b", "z": arr["pc_b"], "cols": zpc_b_cols},
        {"key": "Zpc_u", "z": arr["pc_u"], "cols": zpc_u_cols},
    ]


def _val_names(arr: dict) -> list[str]:
    return sorted(k for k in arr if k not in ("y", "lengths", "pc_b", "pc_u"))


def _make_combo(name: str, qa: str, seta: str, qb_key: str, setb: str, sets: dict) -> dict:
    sa = sets[seta]["summary"].get(qa)
    sb = sets[setb]["summary"].get(qb_key)
    arr_a = sets[seta]["samples"].get(qa)
    arr_b = sets[setb]["samples"].get(qb_key)
    pt_a = sa.get("point") if sa else None
    pt_b = sb.get("point") if sb else None
    res = combine_difference(pt_a, pt_b, arr_a, arr_b, name, seta, setb)
    stats = {k: v for k, v in res.items() if k != "sample_array"}
    stats["quantity"] = name
    return {"stats": stats, "sample": res["sample_array"]}


def run_bootstrap(cell: dict, arms_cell: dict, B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED,
                  root=None, save: bool = True) -> dict:
    """Build S0/S_cf/S_cfc arrays, run paired bootstrap sets and reduction combos; save npz/json."""
    t0 = time.time()
    S0_idx = arms_cell["S0_idx"]; cf_idx = arms_cell["cf_idx"]; cfc_idx = arms_cell["cfc_idx"]
    rootp = __import__("pathlib").Path(root) if (save and root is not None) else None
    sig_payload = {
        "cell_id": cell.get("cell_id"), "mode": cell.get("mode"),
        "nominal": cell.get("nominal"), "realized": cell.get("realized"),
        "data_signature": cell.get("data_signature"),
        "vocabulary_hashes": cell.get("vocabulary_hashes"),
        "B_requested": int(B), "seed": int(seed),
        "sets": {"S0": int(S0_idx.size), "S_cf": int(cf_idx.size), "S_cfc": int(cfc_idx.size)},
    }
    cache_signature = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Resume rule: reuse a saved bootstrap piece only if every setting fingerprint matches.
    if rootp is not None:
        jpath = rootp / "artifacts" / f"bootstrap_{cell['cell_id']}.json"
        npath = rootp / "artifacts" / f"bootstrap_{cell['cell_id']}.npz"
        if jpath.is_file() and npath.is_file():
            try:
                cached = json.loads(jpath.read_text())
            except Exception:
                cached = None
            cm = (cached or {}).get("meta", {})
            if (cached and cm.get("cache_signature") == cache_signature
                    and cm.get("B_used") == int(B) and cm.get("seed") == int(seed)
                    and cm.get("sets") == sig_payload["sets"]):
                cached["npz_path"] = f"artifacts/bootstrap_{cell['cell_id']}.npz"
                cached["json_path"] = f"artifacts/bootstrap_{cell['cell_id']}.json"
                cached["elapsed_seconds_total"] = cached.get("elapsed_seconds_total") or 0.0
                logger.info(f"bootstrap resume: reusing saved piece cell={cell['cell_id']} B={B} signature={cache_signature[:16]}")
                return cached
    # combine full arm data
    cell_tmp = dict(cell)
    cell_tmp.update({
        "cf_scores": arms_cell["cf_scores"],
        "cfc_scores": arms_cell["cfc_scores"],
        "null_scores": arms_cell["null_scores"],
        "shared_score_dict": arms_cell["shared_scores"],
        "true_scores": arms_cell["true_scores"],
        "oof_full": {**cell["oof_true_full"], **arms_cell["cf_oof_full"], **arms_cell["cfc_oof_full"]},
    })
    sets = {}
    # S0
    arr0 = _build_arrays_set(cell_tmp, {"arm_names": ["true", "null", "shared"],
                                        "true_scores": cell_tmp["true_scores"],
                                        "null_scores": cell_tmp["null_scores"],
                                        "shared_score_dict": cell_tmp["shared_score_dict"],
                                        "oof_full": cell_tmp["oof_full"]},
                             S0_idx, oof_prefix="true")
    z0 = _z_specs(arr0, ["true", "null", "shared"])
    ex0 = _extra_defs("", ("b", "u"), "oof")
    # _extra_defs("",...) gives right names
    d0 = _diff_defs("")
    res0 = bootstrap_set(arr0["y"], arr0, _val_names(arr0), z0, ex0, d0, B=B, seed=seed)
    sets["S0"] = res0
    # cf set
    arr_cf = _build_arrays_set(cell_tmp, {"arm_names": ["true", "cf"],
                                          "true_scores": cell_tmp["true_scores"],
                                          "cf_scores": cell_tmp["cf_scores"],
                                          "shared_score_dict": cell_tmp["shared_score_dict"],
                                          "null_scores": cell_tmp["null_scores"],
                                          "oof_full": cell_tmp["oof_full"]},
                               cf_idx, oof_prefix="cf")
    zcf = _z_specs(arr_cf, ["true", "cf"])
    res_cf = bootstrap_set(arr_cf["y"], arr_cf, _val_names(arr_cf), zcf,
                           _cf_extra_defs("cf"), _cf_diff_defs("cf"), B=B, seed=seed)
    sets["S_cf"] = res_cf
    # cfc set
    arr_cfc = _build_arrays_set(cell_tmp, {"arm_names": ["true", "cfc"],
                                           "true_scores": cell_tmp["true_scores"],
                                           "cfc_scores": cell_tmp["cfc_scores"],
                                           "oof_full": cell_tmp["oof_full"]},
                                cfc_idx, oof_prefix="cfc")
    zcfc = _z_specs(arr_cfc, ["true", "cfc"])
    res_cfc = bootstrap_set(arr_cfc["y"], arr_cfc, _val_names(arr_cfc), zcfc,
                            _cf_extra_defs("cfc"), _cf_diff_defs("cfc"), B=B, seed=seed)
    sets["S_cfc"] = res_cfc

    # combos
    combos: dict[str, Any] = {}
    combo_samples: dict[str, np.ndarray] = {}
    # S0 paired reductions null/shared (both arm-set and global names; same draw)
    for arm in ("null", "shared"):
        for r in ("b", "u"):
            for sig in ("letters", "all", "raw"):
                qa = f"Delta__true_{r}_{sig}"; qb_key = f"Delta__{arm}_{r}_{sig}"
                for nm in (f"global_reduction_Delta__{arm}_{r}_{sig}",
                          f"arm_reduction_Delta__{arm}_{r}_{sig}"):
                    c = _make_combo(nm, qa, "S0", qb_key, "S0", sets)
                    combos[nm] = c["stats"]
                    if c["sample"] is not None:
                        combo_samples[nm] = c["sample"]
        for sig in ("letters", "all", "raw"):
            qa = f"D__true_{sig}"; qb_key = f"D__{arm}_{sig}"
            for nm in (f"global_reduction_D__{arm}_{sig}", f"arm_reduction_D__{arm}_{sig}"):
                c = _make_combo(nm, qa, "S0", qb_key, "S0", sets)
                combos[nm] = c["stats"]
                if c["sample"] is not None:
                    combo_samples[nm] = c["sample"]
    # cf: arm-set and global reductions
    for arm, setname in (("cf", "S_cf"), ("cfc", "S_cfc")):
        for r in ("b", "u"):
            for sig in ("letters", "all", "raw"):
                # arm-set: both from setname
                nm = f"arm_reduction_Delta__{arm}_{r}_{sig}"
                c = _make_combo(nm, f"Delta__true_{r}_{sig}", setname,
                                f"Delta__{arm}_{r}_{sig}", setname, sets)
                combos[nm] = c["stats"]
                if c["sample"] is not None:
                    combo_samples[nm] = c["sample"]
                # global: true from S0 vs arm from setname
                nm = f"global_reduction_Delta__{arm}_{r}_{sig}"
                c = _make_combo(nm, f"Delta__true_{r}_{sig}", "S0",
                                f"Delta__{arm}_{r}_{sig}", setname, sets)
                combos[nm] = c["stats"]
                if c["sample"] is not None:
                    combo_samples[nm] = c["sample"]
        for sig in ("letters", "all", "raw"):
            nm = f"arm_reduction_D__{arm}_{sig}"
            c = _make_combo(nm, f"D__true_{sig}", setname, f"D__{arm}_{sig}", setname, sets)
            combos[nm] = c["stats"]
            if c["sample"] is not None:
                combo_samples[nm] = c["sample"]
            nm = f"global_reduction_D__{arm}_{sig}"
            c = _make_combo(nm, f"D__true_{sig}", "S0", f"D__{arm}_{sig}", setname, sets)
            combos[nm] = c["stats"]
            if c["sample"] is not None:
                combo_samples[nm] = c["sample"]
        # B_extra reductions global
        for r in ("b", "u"):
            nm = f"global_reduction_B_extra__{arm}_{r}"
            c = _make_combo(nm, f"B_extra_T__{r}", "S0", f"B_extra_{arm}__{r}", setname, sets)
            combos[nm] = c["stats"]
            if c["sample"] is not None:
                combo_samples[nm] = c["sample"]

    # reduction fractions point
    qpt = {s: sets[s]["point"] for s in sets}
    fracs: dict[str, Any] = {}
    for arm, setname in (("null", "S0"), ("shared", "S0"), ("cf", "S_cf"), ("cfc", "S_cfc")):
        for r in ("b", "u"):
            for sig in ("letters", "all", "raw"):
                truev = qpt["S0"].get(f"Delta__true_{r}_{sig}")
                red_name = f"global_reduction_Delta__{arm}_{r}_{sig}"
                num = combos.get(red_name, {}).get("point")
                den = abs(truev) if truev is not None else None
                val = (num / den) if (num is not None and den not in (None, 0.0)) else None
                fracs[f"Delta_{sig}_role_{r}_{arm}_global_fraction"] = val
                true_arm = qpt[setname].get(f"Delta__true_{r}_{sig}") if setname != "S0" else truev
                arm_red = combos.get(f"arm_reduction_Delta__{arm}_{r}_{sig}", {}).get("point")
                den2 = abs(true_arm) if true_arm is not None else None
                val2 = (arm_red / den2) if (arm_red is not None and den2 not in (None, 0.0)) else None
                fracs[f"Delta_{sig}_role_{r}_{arm}_arm_fraction"] = val2
        for sig in ("letters", "all", "raw"):
            trueD = qpt["S0"].get(f"D__true_{sig}")
            num = combos.get(f"global_reduction_D__{arm}_{sig}", {}).get("point")
            den = abs(trueD) if trueD is not None else None
            fracs[f"D_{sig}_{arm}_global_fraction"] = (num / den) if (num is not None and den not in (None, 0.0)) else None
            true_armD = qpt[setname].get(f"D__true_{sig}") if setname != "S0" else trueD
            num2 = combos.get(f"arm_reduction_D__{arm}_{sig}", {}).get("point")
            den2 = abs(true_armD) if true_armD is not None else None
            fracs[f"D_{sig}_{arm}_arm_fraction"] = (num2 / den2) if (num2 is not None and den2 not in (None, 0.0)) else None

    # underpowered and summary
    dsum = sets["S0"]["summary"].get("D__true_letters", {})
    half = dsum.get("half_width")
    summary = {
        "cell_id": cell["cell_id"],
        "meta": {
            "B_requested": int(B), "B_used": int(B), "seed": int(seed),
            "cache_signature": cache_signature,
            "sets": {"S0": int(S0_idx.size), "S_cf": int(cf_idx.size), "S_cfc": int(cfc_idx.size)},
            "set_definitions": {
                "S0": "E2 & encodable both roles & finite scores; true/null/shared arms",
                "S_cf": "S0 & cf test donor assigned; true vs cf arm",
                "S_cfc": "S0 & cf_content test donor assigned; true vs cf_content arm",
            },
            "n_bootstrap_quantities_S0": len(sets["S0"]["summary"]),
            "n_bootstrap_quantities_cf": len(sets["S_cf"]["summary"]),
            "n_bootstrap_quantities_cfc": len(sets["S_cfc"]["summary"]),
            "elapsed_seconds_before_save": round(time.time() - t0, 3),
        },
        "sets": {s: {"meta": sets[s]["meta"], "summary": sets[s]["summary"]} for s in sets},
        "combos": combos,
        "reduction_fractions_point": _sanitize(fracs),
        "flags": {
            "underpowered_half_width_D_letters_gt_0_010": bool(half is not None and half > 0.010),
            "half_width_D_letters": half,
        },
    }
    # save npz + json
    root = __import__("pathlib").Path(root) if root is not None else None
    if save and root is not None:
        npz: dict[str, np.ndarray] = {}
        for sname, res in sets.items():
            for qn, arr in res["samples"].items():
                npz[f"{sname}__{qn}"] = np.asarray(arr, dtype=np.float64)
        for qn, arr in combo_samples.items():
            npz[f"combo__{qn}"] = np.asarray(arr, dtype=np.float64)
        art = root / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(art / f"bootstrap_{cell['cell_id']}.npz", **npz)
        (art / f"bootstrap_{cell['cell_id']}.json").write_text(
            json.dumps(_sanitize(summary), indent=2, allow_nan=False))
        summary["npz_path"] = f"artifacts/bootstrap_{cell['cell_id']}.npz"
        summary["json_path"] = f"artifacts/bootstrap_{cell['cell_id']}.json"
    summary["elapsed_seconds_total"] = round(time.time() - t0, 3)
    return summary


# retain only summary without raw sample arrays in returned sets
def strip_bootstrap_arrays(bs: dict) -> dict:
    out = {"cell_id": bs["cell_id"], "meta": bs["meta"],
           "sets": bs["sets"], "combos": bs["combos"],
           "reduction_fractions_point": bs.get("reduction_fractions_point", {}),
           "flags": bs.get("flags", {}),
           "npz_path": bs.get("npz_path"), "json_path": bs.get("json_path"),
           "elapsed_seconds_total": bs.get("elapsed_seconds_total")}
    return out


