"""P10 verdict flags from point estimates and bootstrap CIs (no prose adjudication)."""
from __future__ import annotations

import math
from typing import Any

from .config import TH_Q_D, TH_B_EXTRA, TH_D_CF, TH_B_EXTRA_CF, UNDERPOWERED_HALF_WIDTH


def _get(summary: dict, qname: str, default=None) -> dict:
    return summary.get(qname, default) if summary else default


def _point(entry: dict | None):
    return None if entry is None else entry.get("point")


def _ci(entry: dict | None):
    if entry is None:
        return None, None
    return entry.get("ci_low"), entry.get("ci_high")


def _excl(entry: dict | None):
    if entry is None:
        return None
    return entry.get("ci_excludes_zero")


def _half(entry: dict | None):
    return None if entry is None else entry.get("half_width")


def _sign(v):
    if v is None:
        return 0
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def _le(a, b):
    return bool(a is not None and a <= b)


def _ge(a, b):
    return bool(a is not None and a >= b)


def _lt(a, b):
    return bool(a is not None and a < b)


def _flag(entry: dict | None, qname: str) -> dict:
    if entry is None:
        return {"quantity": qname, "point": None, "ci_low": None, "ci_high": None,
                "half_width": None, "ci_excludes_zero": None}
    return {"quantity": qname, "point": entry.get("point"), "ci_low": entry.get("ci_low"),
            "ci_high": entry.get("ci_high"), "half_width": entry.get("half_width"),
            "ci_excludes_zero": entry.get("ci_excludes_zero")}


def build_verdict_table(cells: list[dict]) -> dict:
    """cells records contain cell_id, mode, nominal, realized, bootstrap summary dicts,
    point metrics sensitivities, diagnostics, sizing etc."""
    thresholds = {
        "TH_Q_D": TH_Q_D,
        "TH_B_EXTRA": TH_B_EXTRA,
        "TH_D_CF": TH_D_CF,
        "TH_B_EXTRA_CF": TH_B_EXTRA_CF,
        "UNDERPOWERED_HALF_WIDTH": UNDERPOWERED_HALF_WIDTH,
    }
    rows: dict[str, Any] = {}
    defs: list[dict] = []
    primary_id = None
    for c in cells:
        if c["mode"] == "ordinary" and int(c["nominal"]) == 4000:
            primary_id = c["cell_id"]
            defs.append({"cell_id": primary_id, "primary": True})
            break
    if primary_id is None:
        # fallback: first ordinary cell matched
        for c in cells:
            if c["mode"] == "ordinary":
                primary_id = c["cell_id"]
                break
    for c in cells:
        s0 = c["bootstrap_summary"].get("sets", {}).get("S0", {}).get("summary", {})
        scf = c["bootstrap_summary"].get("sets", {}).get("S_cf", {}).get("summary", {})
        scfc = c["bootstrap_summary"].get("sets", {}).get("S_cfc", {}).get("summary", {})
        combos = c["bootstrap_summary"].get("combos", {})
        D_q = {"letters": _get(s0, "D__true_letters"), "all": _get(s0, "D__true_all"),
               "raw": _get(s0, "D__true_raw")}
        D_letters = D_q["letters"]
        dpt = _point(D_letters)
        ci_low, ci_high = _ci(D_letters)
        abs_D = abs(dpt) if dpt is not None else None
        excl = _excl(D_letters)
        half = _half(D_letters)
        significant_gap = bool(dpt is not None and abs_D >= TH_Q_D and excl)
        sig_below = bool(dpt is not None and abs_D < TH_Q_D and excl)
        sign_l = _sign(dpt)
        sign_a = _sign(_point(D_q["all"]))
        sign_r = _sign(_point(D_q["raw"]))
        scoring_sensitivity = bool(sign_l != sign_a or sign_l != sign_r)
        underpowered = bool(half is not None and half > UNDERPOWERED_HALF_WIDTH)
        if half is None:
            outcome_class = "undetermined_power"
        elif underpowered:
            outcome_class = "undecided_power"
        elif significant_gap:
            outcome_class = "yes_gap_at_least_threshold"
        elif abs_D is not None and abs_D < TH_Q_D:
            outcome_class = "no_gap_below_threshold"
        else:
            outcome_class = "undecided_ci_contains_zero"
        q_flags = {
            "D_letters": _flag(D_letters, "D__true_letters"),
            "D_all": _flag(D_q["all"], "D__true_all"),
            "D_raw": _flag(D_q["raw"], "D__true_raw"),
            "D_letters_abs": abs_D,
            "D_letters_sign": sign_l,
            "ci_excludes_zero": excl,
            "significant_gap": significant_gap,
            "significant_below_threshold": sig_below,
            "scoring_sign_sensitivity": scoring_sensitivity,
            "underpowered_half_width_gt_0_010": underpowered,
            "outcome_class": outcome_class,
            "primary_outcome_flag": outcome_class,
        }
        D_ick, D_iak, D_irk = (_get(s0, "D__true_letters"), _get(s0, "D__true_all"), _get(s0, "D__true_raw"))
        # boundary
        be_b = _get(s0, "B_extra_T__b"); be_u = _get(s0, "B_extra_T__u")
        be_b_pt, be_u_pt = _point(be_b), _point(be_u)
        be_b_ex, be_u_ex = _excl(be_b), _excl(be_u)
        ordinary = c["mode"] == "ordinary"
        side_ord = bool(ordinary and be_b_pt is not None and be_u_pt is not None and
                        be_b_pt >= TH_B_EXTRA and be_u_pt >= TH_B_EXTRA and be_b_ex and be_u_ex)
        ci_pair_stripped = bool(c["mode"] == "stripped" and be_b_ex and be_u_ex)
        strong_strip = bool(c["mode"] == "stripped" and be_b_pt is not None and be_u_pt is not None and
                           be_b_pt >= TH_B_EXTRA and be_u_pt >= TH_B_EXTRA and be_b_ex and be_u_ex)
        content_extra = {r: _get(s0, f"B_extra_content__T__{r}") for r in ("b", "u")}
        layout_extra = {r: _get(s0, f"B_extra_layout__T__{r}") for r in ("b", "u")}
        content_only = {r: bool(_point(content_extra[r]) is not None and _point(content_extra[r]) <= 0.0) for r in ("b", "u")}
        density_only = {r: bool(_point(layout_extra[r]) is not None and _point(layout_extra[r]) <= 0.0) for r in ("b", "u")}
        boundary = {
            "B_extra_T_b": _flag(be_b, "B_extra_T__b"),
            "B_extra_T_u": _flag(be_u, "B_extra_T__u"),
            "sidechannel_ordinary_cell": side_ord,
            "ci_pair_excludes_zero": bool(be_b_ex and be_u_ex),
            "sidechannel_stripped_ci_pair_excludes_zero": ci_pair_stripped,
            "strong_sidechannel_stripped_cell": strong_strip,
            "content_only_role": content_only,
            "density_only_role": density_only,
            "B_extra_content_T_b": _flag(content_extra["b"], "B_extra_content__T__b"),
            "B_extra_content_T_u": _flag(content_extra["u"], "B_extra_content__T__u"),
            "B_extra_layout_T_b": _flag(layout_extra["b"], "B_extra_layout__T__b"),
            "B_extra_layout_T_u": _flag(layout_extra["u"], "B_extra_layout__T__u"),
            "rho_extra_diagnostics": {
                "rho_char_ls_b": s0.get("rho__oof_char_ls"),
                "rho_char_tfidf_b": s0.get("rho__oof_char_tfidf"),
                "rho_char_combined_b": s0.get("rho__oof_char_combined"),
                "rho_morph_b": s0.get("rho__oof_morph"),
                "rho_density_T_b": s0.get("rho__oof_density_b"),
                "rho_density_T_u": s0.get("rho__oof_density_u"),
                "histgb_extra_T_b": s0.get("hg_extra__T__b"),
                "histgb_extra_T_u": s0.get("hg_extra__T__u"),
            },
            "MI_diagnostics": c.get("MI_diagnostics"),
        }
        # transplant
        Dcf = _get(scf, "D__cf_letters")
        dcf_pt = _point(Dcf)
        abs_dcf = abs(dcf_pt) if dcf_pt is not None else None
        cflo, cfhi = _ci(Dcf)
        cfc_excl = _excl(Dcf)
        cfc_ci_zero = bool(cflo is not None and cfhi is not None and cflo <= 0.0 <= cfhi)
        dcf_small = bool(abs_dcf is not None and abs_dcf <= TH_D_CF)
        dcf_halved = bool(abs_dcf is not None and abs_D is not None and abs_dcf <= 0.5 * abs_D)
        be_cf = {r: _get(scf, f"B_extra_cf__{r}") for r in ("b", "u")}
        be_cf_pts = {r: _point(be_cf[r]) for r in ("b", "u")}
        floor_ok = bool(all(be_cf_pts[r] is not None and be_cf_pts[r] <= TH_B_EXTRA_CF for r in ("b", "u")))
        transplant = {
            "D_cf_letters": _flag(Dcf, "D__cf_letters"),
            "D_cf_letters_abs": abs_dcf,
            "D_cf_ci_contains_zero": cfc_ci_zero,
            "D_cf_ci_excludes_zero": cfc_excl,
            "D_cf_small_le_0_005": dcf_small,
            "D_cf_halved_relative_to_D_true": dcf_halved,
            "transplant_criteria_ok": bool(dcf_small and cfc_ci_zero and dcf_halved),
            "B_extra_cf_b": _flag(be_cf["b"], "B_extra_cf__b"),
            "B_extra_cf_u": _flag(be_cf["u"], "B_extra_cf__u"),
            "B_extra_cf_floor_both_le_0_010": floor_ok,
            "B_extra_cf_floor_points": be_cf_pts,
            "n_cf_comparable": c.get("n_cf_comparable"),
            "n_cf_untransplanted_types": c.get("cf_untransplanted_types"),
        }
        # controls
        Dcfc = _get(scfc, "D__cfc_letters"); nullD = _get(s0, "D__null_letters")
        sharedD = _get(s0, "D__shared_letters")
        ctl = {
            "D_cf_content_letters": _flag(Dcfc, "D__cfc_letters"),
            "D_cf_content_ci_contains_zero": bool(_ci(Dcfc)[0] is not None and _ci(Dcfc)[0] <= 0.0 <= _ci(Dcfc)[1]),
            "D_cf_content_ci_excludes_zero": _excl(Dcfc),
            "D_null_letters": _flag(nullD, "D__null_letters"),
            "D_null_ci_contains_zero": bool(_ci(nullD)[0] is not None and _ci(nullD)[0] <= 0.0 <= _ci(nullD)[1]),
            "D_null_ci_excludes_zero": _excl(nullD),
            "D_shared_letters": _flag(sharedD, "D__shared_letters"),
            "D_shared_exact_zero": bool(_point(sharedD) == 0.0 and _ci(sharedD)[0] == 0.0 and _ci(sharedD)[1] == 0.0),
            "n_cfc_comparable": c.get("n_cfc_comparable"),
        }
        # reductions (point+CI combos)
        red = {}
        for arm in ("cf", "cfc", "null", "shared"):
            for r in ("b", "u"):
                for sig in ("letters", "all", "raw"):
                    q = f"global_reduction_Delta__{arm}_{r}_{sig}"
                    q_arm = f"arm_reduction_Delta__{arm}_{r}_{sig}"
                    red[f"Delta_{sig}_role_{r}_global_{arm}"] = combos.get(q)
                    red[f"Delta_{sig}_role_{r}_arm_{arm}"] = combos.get(q_arm)
            for sig in ("letters", "all", "raw"):
                red[f"D_{sig}_global_{arm}"] = combos.get(f"global_reduction_D__{arm}_{sig}")
                red[f"D_{sig}_arm_{arm}"] = combos.get(f"arm_reduction_D__{arm}_{sig}")
        red_frac_pt = c.get("reduction_fractions", {})
        # ordering
        diff_extra = _get(s0, "diff_extra__T")
        dept = _point(diff_extra)
        de_excl = _excl(diff_extra)
        order_consistent = bool(sign_l != 0 and dept is not None and sign_l == -_sign(dept) and de_excl)
        ordering = {
            "diff_extra_T": _flag(diff_extra, "diff_extra__T"),
            "diff_extra_ci_excludes_zero": de_excl,
            "order_consistent_with_D_letters": order_consistent,
            "ordering_unresolved": not order_consistent,
            "diff_extra_content_T": _flag(_get(s0, "diff_content__T"), "diff_content__T"),
            "diff_extra_layout_T": _flag(_get(s0, "diff_layout__T"), "diff_layout__T"),
            "diff_extra_morph_T": _flag(_get(s0, "diff_morph__T"), "diff_morph__T"),
            "diff_extra_no_len_T": _flag(_get(s0, "diff_no_len__T"), "diff_no_len__T"),
        }
        power = {
            "underpowered": underpowered,
            "half_width_D_letters": half,
            "n_S0": c.get("n_common"),
            "n_S_cf": c.get("n_cf_comparable"),
            "n_S_cfc": c.get("n_cfc_comparable"),
            "E2_common_coverage": c.get("E2_common_coverage"),
            "D_letters_E1_sensitivity": c.get("E1_sensitivity", {}).get("D_letters"),
            "D_letters_E3_sensitivity": c.get("E3_sensitivity", {}).get("D_letters"),
            "D_all_E1_sensitivity": c.get("E1_sensitivity", {}).get("D_all"),
            "D_raw_E1_sensitivity": c.get("E1_sensitivity", {}).get("D_raw"),
            "D_all_E3_sensitivity": c.get("E3_sensitivity", {}).get("D_all"),
            "D_raw_E3_sensitivity": c.get("E3_sensitivity", {}).get("D_raw"),
        }
        diagnostics = {
            "partial_D_true": {sig: _flag(_get(s0, f"partial_D__true_{sig}_Zlen"), f"partial_D__true_{sig}_Zlen") for sig in ("letters", "all", "raw")},
            "partial_D_true_Zpc": {sig: _flag(_get(s0, f"partial_D__true_{sig}_Zpc"), f"partial_D__true_{sig}_Zpc") for sig in ("letters", "all", "raw")},
            "partial_Delta_true_Zlen": {r: {sig: _flag(_get(s0, f"partial_Delta__true_{r}_{sig}_Zlen"), f"partial_Delta__true_{r}_{sig}_Zlen") for sig in ("letters",)} for r in ("b", "u")},
            "D_cf_content_all": _flag(_get(scfc, "D__cfc_all"), "D__cfc_all"),
            "D_cf_content_raw": _flag(_get(scfc, "D__cfc_raw"), "D__cfc_raw"),
            "D_null_all": _flag(_get(s0, "D__null_all"), "D__null_all"),
            "D_null_raw": _flag(_get(s0, "D__null_raw"), "D__null_raw"),
            "HistGB_extra_T": {r: _flag(_get(s0, f"hg_extra__T__{r}"), f"hg_extra__T__{r}") for r in ("b", "u")},
            "piececount_partial_diagnostics": c.get("piececount_partial_diagnostics"),
        }
        rows[c["cell_id"]] = {
            "mode": c["mode"], "nominal": int(c["nominal"]), "realized": int(c["realized"]),
            "is_primary_cell": c["cell_id"] == primary_id,
            "Q_primary": q_flags,
            "Q_scoring_sensitivities": {
                "Delta_true": {r: {sig: _flag(s0.get(f"Delta__true_{r}_{sig}"), f"Delta__true_{r}_{sig}") for sig in ("letters", "all", "raw")} for r in ("b", "u")},
            },
            "M_boundary": boundary,
            "M_transplant": transplant,
            "controls": ctl,
            "reductions": red,
            "reduction_fractions_point": red_frac_pt,
            "M_ordering": ordering,
            "power": power,
            "diagnostics": diagnostics,
        }
    # replication summary relative to primary
    primary_row = rows.get(primary_id) if primary_id else None
    primary_sign = primary_row["Q_primary"]["D_letters_sign"] if primary_row else 0
    others = [cid for cid in rows if cid != primary_id]
    n_same_sign_sig = 0
    per_other = {}
    for cid in others:
        row = rows[cid]["Q_primary"]
        sig = row["significant_gap"] and row["D_letters_sign"] == primary_sign and primary_sign != 0
        per_other[cid] = bool(sig)
        if sig:
            n_same_sign_sig += 1
    if n_same_sign_sig >= 3:
        rep_verdict = "yes_replicated_all_three_same_sign"
    elif n_same_sign_sig >= 1:
        rep_verdict = "partial_replication_some_same_sign"
    else:
        rep_verdict = "no_replication"
    aggs = {
        "ordinary_cells_all_sidechannel_ordinary": bool(all(rows[c["cell_id"]]["M_boundary"]["sidechannel_ordinary_cell"]
                                                          for c in cells if c["mode"] == "ordinary")),
        "stripped_cells_all_ci_pair_excludes_zero": bool(all(rows[c["cell_id"]]["M_boundary"]["ci_pair_excludes_zero"]
                                                           for c in cells if c["mode"] == "stripped")),
        "stripped_cells_any_strong_sidechannel": bool(any(rows[c["cell_id"]]["M_boundary"]["strong_sidechannel_stripped_cell"]
                                                        for c in cells if c["mode"] == "stripped")),
        "cells_transplant_criteria_ok_count": int(sum(1 for cid in rows if rows[cid]["M_transplant"]["transplant_criteria_ok"])),
        "cells_B_extra_cf_floor_both_ok_count": int(sum(1 for cid in rows if rows[cid]["M_transplant"]["B_extra_cf_floor_both_le_0_010"])),
        "cells_ordering_consistent_count": int(sum(1 for cid in rows if rows[cid]["M_ordering"]["order_consistent_with_D_letters"])),
        "cells_underpowered_count": int(sum(1 for cid in rows if rows[cid]["power"]["underpowered"])),
        "cells_D_cf_content_ci_excludes_zero_count": int(sum(1 for cid in rows if rows[cid]["controls"]["D_cf_content_ci_excludes_zero"])),
        "cells_D_null_ci_excludes_zero_count": int(sum(1 for cid in rows if rows[cid]["controls"]["D_null_ci_excludes_zero"])),
        "cells_shared_exact_zero_count": int(sum(1 for cid in rows if rows[cid]["controls"]["D_shared_exact_zero"])),
    }
    out = {
        "thresholds": thresholds,
        "primary_cell_id": primary_id,
        "replication": {
            "group": "other_three_cells",
            "primary_sign": primary_sign,
            "n_significant_same_sign": n_same_sign_sig,
            "per_cell": per_other,
            "verdict_flag": rep_verdict,
        },
        "aggregates": aggs,
        "cells": rows,
    }
    return out
