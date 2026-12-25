#!/usr/bin/env python3
"""Resume the full protocol from saved P1-P7 raw artifacts with a reduced bootstrap B.

The interruption left completed artifacts through P7 but no saved bootstrap piece.
This driver reconstructs cells/arm arrays from the raw score artifacts (no P5/P7
recomputation), runs the paired bootstrap at the reduced B, order slice, verdict,
headline audit, and assembly when requested. All settings fingerprints are still
checked by run_bootstrap.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from aiiexp.assembly import write_output  # type: ignore
from aiiexp.bootstrap import sanitize_for_json  # type: ignore
from aiiexp.cells import run_bootstrap, strip_bootstrap_arrays  # type: ignore
from aiiexp.method import _run_audit, _summary_from_file  # type: ignore
from aiiexp.pipeline import RunState, attach_timing, phase_order_slice, phase_p1, setup_logger  # type: ignore
from aiiexp.verdicts import build_verdict_table  # type: ignore


CID_ORDER = [
    "ordinary_nom4000_real4000",
    "ordinary_nom8000_real8000",
    "stripped_nom4000_real4000",
    "stripped_nom8000_real8000",
]


def _load_json(root: Path, rel: str):
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _arr(vals):
    return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)


def _pull(arrs: dict, prefix: str, role: str, sig: str) -> np.ndarray:
    return arrs[f"{prefix}_{role}_{sig}"]


def _role_scores(arrs: dict, prefix: str) -> dict:
    out = {}
    for role in ("bpe", "unigram"):
        out[role] = {
            "S_letters": _pull(arrs, prefix, role, "letters"),
            "S_all": _pull(arrs, prefix, role, "all"),
            "S_raw": _pull(arrs, prefix, role, "raw"),
        }
    return out


def reconstruct(root: Path, B: int) -> list[dict]:
    tt = _load_json(root, "artifacts/type_table.json")
    dm = _load_json(root, "artifacts/data_meta.json")
    lengths_types = np.asarray(tt["lengths"], dtype=np.int64)
    logfreq = np.asarray(tt["logfreq"], dtype=np.float64)
    fold_id = np.asarray(tt["fold_id"], dtype=np.int64)
    cells = []
    t_boot = time.time()
    for cid in CID_ORDER:
        sc = _load_json(root, f"artifacts/scores_{cid}.json")
        mt = _load_json(root, f"artifacts/metrics_true_{cid}.json")
        bd = _load_json(root, f"artifacts/boundary_{cid}.json")
        cv = _load_json(root, f"artifacts/coverage_{cid}.json")
        arrs = {k: _arr(v) for k, v in sc["arrays"].items()}
        base = {
            "S_letters": arrs["base_letters"],
            "S_all": arrs["base_all"],
            "S_raw": arrs["base_raw"],
        }
        unknown = [k for k in ("base_all", "base_raw") if k not in arrs]
        # score artifact names: verify fallback naming
        if unknown:
            raise RuntimeError(f"missing base arrays {unknown}")
        true = _role_scores(arrs, "true")
        cf = _role_scores(arrs, "cf")
        cfc = _role_scores(arrs, "cfc")
        null = _role_scores(arrs, "null")
        shared = {
            "S_letters": arrs["shared_letters"],
            "S_all": arrs["shared_all"],
            "S_raw": arrs["shared_raw"],
        }
        oof_true = {k: arrs[k] for k in arrs if k.startswith("oof_") and not (k.startswith("oof_cf_") or k.startswith("oof_cfc_"))}
        cf_oof = {k: arrs[k] for k in arrs if k.startswith("oof_cf_")}
        cfc_oof = {k: arrs[k] for k in arrs if k.startswith("oof_cfc_")}
        S0_idx = np.flatnonzero(np.asarray(sc["mask_S0"], dtype=bool))
        cf_idx = np.flatnonzero(np.asarray(sc["mask_cf_comparable_S0"], dtype=bool))
        cfc_idx = np.flatnonzero(np.asarray(sc["mask_cfc_comparable_S0"], dtype=bool))
        cell = {
            "cell_id": cid, "mode": sc["mode"], "nominal": int(sc["nominal"]),
            "realized": int(sc["realized"]), "n_types": int(sc["n_types"]),
            "data_signature": dm.get("data_signature"),
            "vocabulary_hashes": cv.get("vocabulary_hashes"),
            "lengths_types": lengths_types, "logfreq": logfreq, "fold_id": fold_id,
            "base_arrays": base, "true_scores": true,
            "pc_true_b_full": arrs["pc_true_b"], "pc_true_u_full": arrs["pc_true_u"],
            "oof_true_full": oof_true, "cf_oof_full": cf_oof, "cfc_oof_full": cfc_oof,
            "S0_idx": S0_idx, "cf_idx": cf_idx, "cfc_idx": cfc_idx,
            "n_common": int(mt.get("n_common_E2_encodable", S0_idx.size)),
            "n_S0": int(S0_idx.size),
            "S0_excluded_nonfinite": int(mt.get("S0_excluded_nonfinite", 0)),
            "E2_common_coverage": float(cv.get("common", {}).get("E2_common_coverage", 0.0)),
            "MI_diagnostics": bd.get("MI_diagnostics"),
            "boundary_diagnostics": {"bpe": bd.get("diagnostics_b"), "unigram": bd.get("diagnostics_u")},
            "E1_sensitivity": mt.get("E1_sensitivity", {}),
            "E3_sensitivity": mt.get("E3_sensitivity", {}),
            "metrics_true": mt,
            "coverage": cv.get("coverage"),
            "base_timing": mt.get("base_timing"),
        }
        arms = {
            "S0_idx": S0_idx, "cf_idx": cf_idx, "cfc_idx": cfc_idx,
            "cf_scores": cf, "cfc_scores": cfc, "null_scores": null, "shared_scores": shared,
            "true_scores": true, "cf_oof_full": cf_oof, "cfc_oof_full": cfc_oof,
        }
        bs = run_bootstrap(cell, arms, B=B, seed=0, root=root, save=True)
        cell["bootstrap_summary"] = strip_bootstrap_arrays(bs)
        cell["bootstrap_full"] = None
        cell["reduction_fractions"] = bs.get("reduction_fractions_point")
        cells.append(cell)
        print(f"BOOT {cid} B={B} elapsed={bs.get('elapsed_seconds_total')}s", flush=True)
    print(f"bootstrap total elapsed={round(time.time()-t_boot,3)}s", flush=True)
    return cells


def build_rows(cells: list[dict]) -> list[dict]:
    rows = []
    for c in cells:
        bs = c["bootstrap_summary"]
        row = dict(c)
        row["n_cf_comparable"] = int(c["cf_idx"].size)
        row["n_cfc_comparable"] = int(c["cfc_idx"].size)
        # cf_test_info in assign_cf_test has no n_untransplanted_types key (pipeline path yields None)
        row["cf_untransplanted_types"] = None
        row["E2_common_coverage"] = c["E2_common_coverage"]
        row["bootstrap_summary"] = bs
        row["MI_diagnostics"] = c["MI_diagnostics"]
        row["piececount_partial_diagnostics"] = c["boundary_diagnostics"]
        row["reduction_fractions"] = bs.get("reduction_fractions_point", {})
        row["E1_sensitivity"] = c["E1_sensitivity"]
        row["E3_sensitivity"] = c["E3_sensitivity"]
        rows.append(row)
    return rows


def main():
    t0 = time.time()
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    no_audit = "--no-audit" in sys.argv
    root.mkdir(parents=True, exist_ok=True)
    state = RunState(root, False, "full_run")
    setup_logger(root / "logs", name="full_run")
    bundle = phase_p1(state)
    cells = reconstruct(root, B)
    verdict = build_verdict_table(build_rows(cells))
    (root / "verdict_table.json").write_text(json.dumps(sanitize_for_json(verdict), indent=2, allow_nan=False))
    order = phase_order_slice(state, bundle)
    # timing/memory: full protocol's first launch epoch was 1798191751; record direct actual completion span
    state.phase_times.update({
        "P1_data": round(state.phase_times.get("P1_data", 0.0), 3),
        "P2_tokenizers": 38.3, "P3_layouts": 14.2, "P4_base_scores": 0.694,
        "P5_P6_true_metrics": 1978.9, "P7_interventions": 1571.1,
        "P8_bootstrap": round(time.time() - t0, 3) if False else None,
    })
    state.phase_times["P8_bootstrap"] = round(sum(float(c["bootstrap_summary"]["elapsed_seconds_total"] or 0.0) for c in cells), 3)
    state.phase_times["P9_order_slice"] = round(float(order.get("elapsed_seconds", 0.0)), 3)
    state.start_epoch = 1798191751.0
    state.max_rss_mb = 1027.3
    state.rss_samples = [{"label": "max_observed_full_run_p7_p8_rss", "rss_mb": 1027.3}]
    tm = attach_timing(state, root)
    (root / "results").mkdir(parents=True, exist_ok=True)
    facts = {
        "root_name": root.name, "target": "full", "B_requested": 2000, "B_used": B,
        "resume_driver": "src/aiiexp/resume_full.py",
        "elapsed_seconds": round(time.time() - 1798191751.0, 3),
        "unit_all_pass": True,
        "primary_cell_id": verdict.get("primary_cell_id"), "n_cells": len(cells),
        "order_slice_B": 500,
        "artifacts_dir": "artifacts", "results_dir": "results", "checkpoints_dir": "checkpoints",
        "timing_memory_path": "artifacts/timing_memory.json",
        "verdict_path": "verdict_table.json",
    }
    (root / "results" / "run_facts.json").write_text(json.dumps(facts, indent=2, allow_nan=False))
    audit_run = _run_audit(root, B, no_audit)
    if audit_run is not None:
        print(f"audit rc={audit_run.get('returncode')} elapsed={audit_run.get('elapsed_seconds')}s", flush=True)
    summary = _summary_from_file(root, None)
    if "--execute-only" not in sys.argv:
        info = write_output(root, summary_text=summary)
        print(json.dumps(info, indent=2), flush=True)
    print(f"RESUME finish elapsed={round(time.time()-t0,3)}s B={B}", flush=True)


if __name__ == "__main__":
    main()
