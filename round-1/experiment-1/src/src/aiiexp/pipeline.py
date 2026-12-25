"""P1-P10 orchestration: data, tokenizers, layouts, KN scoring, baselines/interventions, bootstrap, verdicts."""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from loguru import logger

from .config import (BOOTSTRAP_B_SLICE, BOOTSTRAP_B, BOOTSTRAP_SEED,
                     KN_D, KN_ORDER, LAYOUT_SEEDS, MODES, NOMINAL_SIZES, SLICE_CHARS, SLICE_ORDERS,
                     TH_Q_D, TH_D_CF, TH_B_EXTRA, TH_B_EXTRA_CF, UNDERPOWERED_HALF_WIDTH,
                     EXPECTED, cell_id, ensure_dirs)
from .data import (build_slice_bundle, load_and_prepare, save_bundle_artifacts, slice_data,
                   slice_lines)
from .features import (spearman, rank_avg, q_metrics_for_role, morph_layouts,
                       fit_boundary_models, oof_char_models)
from .kn import build_kn_data, score_sequences
from .tokenizers_mod import (TokenizerStore, api_check, coverage_report, determinism_check,
                             encode_train_vocab, encode_words, f2_primary_search, match_cell)
from .cells import (run_arms, run_bootstrap, true_marked_scores, build_true_boundary_models,
                    full_pred_arrays, q_metrics_rows, q_metrics_for_arm, sensitivity_dict, kn_score_stream,
                    _sanitize, strip_bootstrap_arrays)
from .interventions import build_base_stream, base_test_seq_list, test_seq_list, marked_seq
from .bootstrap import bootstrap_set
from .verdicts import build_verdict_table
from .logging_util import setup_logger


# ---------- utilities ----------
class RunState:
    def __init__(self, root: Path, smoke: bool, label: str):
        self.root = Path(root)
        self.smoke = smoke
        self.label = label
        self.phase_times: dict[str, float] = {}
        self.rss_samples: list[dict[str, Any]] = []
        self.max_rss_mb = 0.0
        self.start_epoch = time.time()
        self.checkpoints: list[dict[str, Any]] = []

    def rss_mb(self) -> float:
        try:
            rss = psutil.Process(os.getpid()).memory_info().rss
            return rss / (1024 * 1024)
        except Exception:
            return 0.0

    def sample_mem(self, label: str):
        mb = self.rss_mb()
        self.max_rss_mb = max(self.max_rss_mb, mb)
        self.rss_samples.append({"label": label, "rss_mb": round(mb, 1), "epoch": round(time.time(), 2)})

    def checkpoint(self, name: str, payload: dict):
        self.root_checkpoints = self.root / "checkpoints"
        self.root_checkpoints.mkdir(parents=True, exist_ok=True)
        p = self.root_checkpoints / f"{name}.json"
        p.write_text(json.dumps(_sanitize(payload), separators=(",", ":"), allow_nan=False))
        self.checkpoints.append({"name": name, "path": str(p.relative_to(self.root))})


def _rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _clean(obj: Any) -> Any:
    return _sanitize(obj)


def _write_json(path: Path, obj: Any, indent: int | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(_sanitize(obj), indent=indent, separators=None if indent else (",", ":"), allow_nan=False)
    path.write_text(txt)


def _tokenizers_tokenizer_from_file(root: Path, rel_path: str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(root / rel_path))


def _fresh_tokenizer_fit(kind: str, requested: int, words: list[str],
                         initial_alphabet: list[str] | None = None):
    """Fresh tokenizer fit not persisted (used only for order-slice sensitivity)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    if kind == "bpe":
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        args = dict(vocab_size=int(requested), special_tokens=["[UNK]"], show_progress=False)
        if initial_alphabet:
            args["initial_alphabet"] = list(initial_alphabet)
        trainer = trainers.BpeTrainer(**args)
    elif kind == "unigram":
        tok = Tokenizer(models.Unigram())
        args = dict(vocab_size=int(requested), unk_token="[UNK]", special_tokens=["[UNK]"],
                    show_progress=False)
        if initial_alphabet:
            args["initial_alphabet"] = list(initial_alphabet)
        trainer = trainers.UnigramTrainer(**args)
    else:
        raise ValueError(kind)
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(words, trainer=trainer, length=len(words))
    return tok


def _fresh_match_order_slice(words: list[str], nominal: int, max_retrains: int = 4) -> dict:
    rng_unused = None
    rb = _fresh_tokenizer_fit("bpe", nominal, words)
    ru = _fresh_tokenizer_fit("unigram", nominal, words)
    hist = [{"step": 0, "requested_bpe": nominal, "realized_bpe": rb.get_vocab_size(),
             "requested_unigram": nominal, "realized_unigram": ru.get_vocab_size()}]
    steps = 0
    while rb.get_vocab_size() != ru.get_vocab_size() and steps < max_retrains:
        m = min(rb.get_vocab_size(), ru.get_vocab_size())
        if rb.get_vocab_size() > ru.get_vocab_size():
            rb = _fresh_tokenizer_fit("bpe", m, words)
        else:
            ru = _fresh_tokenizer_fit("unigram", m, words)
        steps += 1
        hist.append({"step": steps, "requested_bpe": rb.get_vocab_size() if False else m,
                     "realized_bpe": rb.get_vocab_size(), "realized_unigram": ru.get_vocab_size(),
                     "requested_bpe_current": rb.get_vocab_size(), "requested_unigram_current": ru.get_vocab_size()})
    matched = rb.get_vocab_size() == ru.get_vocab_size()
    return {"matched": matched, "realized": rb.get_vocab_size() if matched else None,
            "realized_bpe": rb.get_vocab_size(), "realized_unigram": ru.get_vocab_size(),
            "tok_bpe": rb, "tok_unigram": ru, "history": hist}


# ---------- P1 ----------
def phase_p1(state: RunState) -> DataBundle:
    t0 = time.time()
    root = state.root
    full_load_seconds = 0.0
    tload = time.time()
    if state.smoke:
        full = load_and_prepare(root)  # writes temp full artifacts; overwritten below by slice bundle
        full_load_seconds = time.time() - tload
        bundle = build_slice_bundle(full, SLICE_CHARS)
        meta = save_bundle_artifacts(root, bundle, "smoke_slice", {
            "load_seconds": round(full_load_seconds, 3),
            "slice_target_chars": SLICE_CHARS,
            "parent_data_signature": full.data_signature,
        })
    else:
        bundle = load_and_prepare(root)
        full_load_seconds = time.time() - tload
        meta = save_bundle_artifacts(root, bundle, "full", {"load_seconds": round(full_load_seconds, 3)})
    dt = time.time() - t0
    state.phase_times["P1_data"] = round(dt, 3)
    state.sample_mem("P1_data")
    payload = {
        "mode_label": state.label,
        "n_lines": bundle.n_lines, "n_train_lines": bundle.split_idx,
        "n_chars": bundle.n_chars, "n_types": len(bundle.types),
        "n_occ_train": len(bundle.words_train), "n_occ_held": len(bundle.words_held),
        "n_types_E1_E2_E3": [int(bundle.e1_mask.sum()), int(bundle.e2_mask.sum()), int(bundle.e3_mask.sum())],
        "strip_occurrences": len(bundle.strip_words),
        "vocab_ordinary": len(bundle.vocab_ordinary), "vocab_stripped": len(bundle.vocab_stripped),
        "data_signature": bundle.data_signature, "cache_file_sha256": bundle.dataset_sha256,
        "load_seconds": round(full_load_seconds, 3),
    }
    if state.smoke:
        payload["slice_bundle"] = True
    state.checkpoint("phase_01_data", payload)
    logger.info(f"P1 complete: {payload} ({dt:.1f}s)")
    return bundle


# ---------- P2 ----------
def phase_tokenizers(state: RunState, bundle: DataBundle) -> tuple[TokenizerStore, list[dict]]:
    t0 = time.time()
    root = state.root
    store = TokenizerStore(root)
    api = api_check()
    store.meta["api_check"] = api
    store.meta["tokenizers_version"] = api.get("tokenizers_version")
    logger.info(f"P2 API check: version={api.get('tokenizers_version')} apostrophe={api.get('apostrophe_separate_pretoken')} prefix_marker_ok={api.get('no_prefix_marker')}")
    # deterministic tokenizer hashes are independent of cellular matching; fit both nominal sizes
    nominal_info: list[dict] = []
    for mode in MODES:
        words = bundle.words_train if mode == "ordinary" else bundle.strip_words
        for nominal in NOMINAL_SIZES:
            first = f2_primary_search(store, mode, nominal, words, initial_alphabet=None, tries=5)
            route = "primary_f2_search"
            if not first["matched"]:
                alpha = sorted(set("abcdefghijklmnopqrstuvwxyz'"))
                second = f2_primary_search(store, mode, nominal, words, initial_alphabet=alpha, tries=5)
                if second["matched"]:
                    first = second; route = "F3_initial_alphabet_rescue"
                else:
                    route = "unmatched_F2_and_F3"
            info = first.get("info", {})
            rec = {
                "mode": mode, "nominal": int(nominal), "route": route,
                "matched": bool(first["matched"]),
                "realized": info.get("realized") if first["matched"] else None,
                "realized_bpe": info.get("realized_bpe"),
                "realized_unigram": info.get("realized_unigram"),
                "requested_final_bpe": info.get("bpe_requested_final"),
                "requested_final_unigram": info.get("unigram_requested_final"),
                "rescue": bool(info.get("rescue")),
                "vocabulary_hashes": info.get("vocabulary_hashes"),
                "tokenizer_paths": info.get("tokenizer_paths"),
                "train_seconds": info.get("train_seconds"),
                "history": info.get("history", []),
                "f2_attempts": first.get("attempts", []),
                "words_mode_count": len(words),
            }
            nominal_info.append(rec)
            logger.info(f"P2 cell attempt {mode}/nom{nominal}: route={route} matched={rec['matched']} realized={rec['realized']} bpe={rec['realized_bpe']} unigram={rec['realized_unigram']}")
    # determinism: force refit BPE/Unigram at both nominal sizes and compare hashes
    det = []
    for mode in MODES:
        words = bundle.words_train if mode == "ordinary" else bundle.strip_words
        for nominal in NOMINAL_SIZES:
            d = determinism_check(store, mode, words, nominal)
            d["mode"] = mode
            det.append(d)
            logger.info(f"P2 determinism {mode}/nom{nominal} all_equal={d['all_equal']}")
    store.meta["determinism"] = det
    store.meta["cells_attempts"] = nominal_info
    store.save_meta()
    art = root / "artifacts"
    _write_json(art / "cell_matching.json", nominal_info, indent=2)
    _write_json(art / "tokenizer_determinism.json", det, indent=2)
    dt = time.time() - t0
    state.phase_times["P2_tokenizers"] = round(dt, 3)
    state.sample_mem("P2_tokenizers")
    matched_cells = [r for r in nominal_info if r["matched"]]
    state.checkpoint("phase_02_tokenizers", {
        "matched_cells": [(r["mode"], r["nominal"], r["realized"]) for r in matched_cells],
        "routes": [(r["mode"], r["nominal"], r["route"]) for r in nominal_info],
        "determinism_all_equal": bool(all(d.get("all_equal") for d in det)),
        "api_check": api,
        "elapsed_seconds": round(dt, 3),
    })
    logger.info(f"P2 complete: matched={len(matched_cells)}/{len(nominal_info)} elapsed={dt:.1f}s")
    return store, matched_cells


# ---------- P3 ----------
def phase_layouts(state: RunState, bundle: DataBundle, store: TokenizerStore,
                  matched_cells: list[dict]) -> list[dict]:
    t0 = time.time()
    root = state.root
    cells: list[dict] = []
    seen_ids: dict[str, int] = {}
    for rec in matched_cells:
        mode = rec["mode"]; nominal = int(rec["nominal"]); realized = int(rec["realized"])
        cid = cell_id(mode, nominal, realized)
        if cid in seen_ids:
            logger.warning(f"P3 duplicate cell id {cid}; recording with suffix")
            cid = cid + f"_dup{seen_ids[cid]}"
            seen_ids[cell_id(mode, nominal, realized)] += 1
        else:
            seen_ids[cid] = 0
        paths = rec["tokenizer_paths"]
        tok_b = _tokenizers_tokenizer_from_file(root, paths["bpe"])
        tok_u = _tokenizers_tokenizer_from_file(root, paths["unigram"])
        vocab_words = bundle.vocab_ordinary if mode == "ordinary" else bundle.vocab_stripped
        occ_idx = bundle.occ_idx_ordinary if mode == "ordinary" else bundle.occ_idx_stripped
        vocab_symbols = bundle.symbols_train_ordinary if mode == "ordinary" else bundle.symbols_train_stripped
        lay_train_b, diag_tr_b = encode_train_vocab(tok_b, vocab_words)
        lay_train_u, diag_tr_u = encode_train_vocab(tok_u, vocab_words)
        lay_test_b, enc_ok_b, diag_t_b = encode_words(tok_b, bundle.types)
        lay_test_u, enc_ok_u, diag_t_u = encode_words(tok_u, bundle.types)
        cov = coverage_report(mode, {"bpe": lay_test_b, "unigram": lay_test_u},
                              {"bpe": enc_ok_b, "unigram": enc_ok_u},
                              {"e1": bundle.e1_mask, "e2": bundle.e2_mask, "e3": bundle.e3_mask})
        common_mask = bundle.e2_mask & enc_ok_b & enc_ok_u
        n_types = len(bundle.types)
        # layout artifacts
        ldir = root / "artifacts" / "layouts" / cid
        ldir.mkdir(parents=True, exist_ok=True)
        def lay_json(lays):
            return {"n": len(lays), "layouts": [None if l is None else list(l) for l in lays]}
        _write_json(ldir / "bpe_train.json", lay_json(lay_train_b), indent=None)
        _write_json(ldir / "unigram_train.json", lay_json(lay_train_u), indent=None)
        _write_json(ldir / "bpe_test.json", lay_json(lay_test_b), indent=None)
        _write_json(ldir / "unigram_test.json", lay_json(lay_test_u), indent=None)
        cov_art = {
            "cell_id": cid, "mode": mode, "nominal": nominal, "realized": realized,
            "coverage": cov,
            "train_encode_diagnostics": {"bpe": diag_tr_b, "unigram": diag_tr_u},
            "test_encode_diagnostics": {"bpe": diag_t_b, "unigram": diag_t_u},
            "train_layout_missing_types": {"bpe": int(sum(1 for l in lay_train_b if l is None)),
                                            "unigram": int(sum(1 for l in lay_train_u if l is None))},
            "n_common_e2": int(common_mask.sum()),
            "n_types": n_types,
            "tokenizer_paths": paths,
            "vocabulary_hashes": rec["vocabulary_hashes"],
            "tokenizer_requested": {"bpe": rec.get("requested_final_bpe"),
                                     "unigram": rec.get("requested_final_unigram")},
        }
        _write_json(root / "artifacts" / f"coverage_{cid}.json", cov_art, indent=2)
        cell = {
            "cell_id": cid, "mode": mode, "nominal": nominal, "realized": realized,
            "route": rec.get("route"), "rescue": rec.get("rescue"),
            "data_signature": bundle.data_signature,
            "vocabulary_hashes": rec.get("vocabulary_hashes"),
            "vocab_words": vocab_words,
            "lengths_vocab": np.array([len(w) for w in vocab_words], dtype=np.int16),
            "occ_idx": occ_idx,
            "vocab_symbols": vocab_symbols,
            "words_types": bundle.types,
            "lengths_types": bundle.lengths,
            "logfreq": bundle.logfreq,
            "fold_id": bundle.fold_id,
            "symbols_test": bundle.symbols_test,
            "n_types": n_types,
            "train_layouts": {"bpe": lay_train_b, "unigram": lay_train_u},
            "test_layouts": {"bpe": lay_test_b, "unigram": lay_test_u},
            "enc_ok": {"bpe": enc_ok_b, "unigram": enc_ok_u},
            "coverage": cov,
            "common_mask": common_mask,
            "E2_common_coverage": float(common_mask.sum() / max(int(bundle.e2_mask.sum()), 1)),
            "tokenizer_paths": paths,
            "train_encode_diagnostics": {"bpe": diag_tr_b, "unigram": diag_tr_u},
            "test_encode_diagnostics": {"bpe": diag_t_b, "unigram": diag_t_u},
        }
        cells.append(cell)
    dt = time.time() - t0
    state.phase_times["P3_layouts"] = round(dt, 3)
    state.sample_mem("P3_layouts")
    cp = []
    for c in cells:
        cp.append({"cell_id": c["cell_id"], "mode": c["mode"], "nominal": c["nominal"],
                   "realized": c["realized"], "E2_common_coverage": c["E2_common_coverage"],
                   "n_common_e2": int(c["common_mask"].sum()),
                   "coverage_rescue_triggered": bool(c["coverage"].get("coverage_rescue_triggered"))})
    state.checkpoint("phase_03_layouts", {"cells": cp, "elapsed_seconds": round(dt, 3)})
    logger.info(f"P3 complete: cells={[(c['cell_id'], c['E2_common_coverage']) for c in cells]} elapsed={dt:.1f}s")
    return cells


# ---------- P4 base scores ----------
def phase_base_scores(state: RunState, bundle: DataBundle) -> dict[str, dict]:
    t0 = time.time()
    root = state.root
    out = {}
    for mode in MODES:
        occ_idx = bundle.occ_idx_ordinary if mode == "ordinary" else bundle.occ_idx_stripped
        vocab_symbols = bundle.symbols_train_ordinary if mode == "ordinary" else bundle.symbols_train_stripped
        occ_types_list = occ_idx.tolist()
        stream = build_base_stream(vocab_symbols, occ_idx)
        seqs = base_test_seq_list(bundle.symbols_test)
        res = kn_score_stream(stream, seqs, bundle.lengths, label=f"base_{mode}")
        arrs = {k: res[k] for k in ("S_letters", "S_all", "S_raw")}
        out[mode] = {"arrays": arrs, "timing": res["timing"], "stream_len": int(stream.size)}
        art = {
            "mode": mode, "n_types": len(bundle.types),
            "stream_len": int(stream.size),
            "timing": res["timing"],
            "S_base_letters": [None if not math.isfinite(float(v)) else float(v) for v in arrs["S_letters"]],
            "S_base_all": [None if not math.isfinite(float(v)) else float(v) for v in arrs["S_all"]],
            "S_base_raw": [None if not math.isfinite(float(v)) else float(v) for v in arrs["S_raw"]],
            "n_nonfinite": {k: int(np.sum(~np.isfinite(v))) for k, v in arrs.items()},
        }
        _write_json(root / "artifacts" / f"base_scores_{mode}.json", art, indent=None)
        logger.info(f"P4 base scores {mode}: stream={stream.size} zero_prob={res['timing'].get('zero_prob_positions')} elapsed={res['timing'].get('total_seconds')}s")
    dt = time.time() - t0
    state.phase_times["P4_base_scores"] = round(dt, 3)
    state.sample_mem("P4_base_scores")
    state.checkpoint("phase_04_base_scores", {
        "modes": {m: {"stream_len": out[m]["stream_len"], "timing": out[m]["timing"]} for m in out},
        "elapsed_seconds": round(dt, 3),
    })
    return out


def st() -> str:
    return ""


# ---------- P5/P6 true metrics + boundary ----------
def phase_true_metrics(state: RunState, bundle: DataBundle, cells: list[dict], base_by_mode: dict) -> None:
    t0 = time.time()
    root = state.root
    for cell in cells:
        base = base_by_mode[cell["mode"]]
        cell["base_arrays"] = base["arrays"]
        cell["base_timing"] = base["timing"]
        true_scores = {}
        for role in ("bpe", "unigram"):
            res = true_marked_scores(cell, role)
            true_scores[role] = {k: res[k] for k in ("S_letters", "S_all", "S_raw")}
            logger.info(f"P5 true scores {cell['cell_id']}/{role}: stream={res['stream_stats']['stream_len']} "
                        f"build={res['timing']['kn_build_seconds']}s score={res['timing']['score_seconds']}s "
                        f"zero_prob={res['timing'].get('zero_prob_positions')}")
        cell["true_scores"] = true_scores
        # S0: common E2 & finite base + both true marked scores
        common_mask = cell["common_mask"]
        arrs = [base["arrays"]["S_letters"], base["arrays"]["S_all"], base["arrays"]["S_raw"]]
        for role in ("bpe", "unigram"):
            arrs += [true_scores[role]["S_letters"], true_scores[role]["S_all"], true_scores[role]["S_raw"]]
        common_idx = np.flatnonzero(common_mask)
        fin = np.ones(common_idx.size, dtype=bool)
        for a in arrs:
            fin &= np.isfinite(np.asarray(a, dtype=np.float64)[common_idx])
        S0_idx = common_idx[fin]
        S0_mask = np.zeros(cell["n_types"], dtype=bool)
        S0_mask[S0_idx] = True
        cell["S0_idx"] = S0_idx
        cell["S0_mask"] = S0_mask
        cell["n_common"] = int(common_idx.size)
        cell["n_S0"] = int(S0_idx.size)
        cell["S0_excluded_nonfinite"] = int(common_idx.size - S0_idx.size)
        # pc true role arrays full
        pc_b_full = np.array([len(l) if l is not None else -1 for l in cell["test_layouts"]["bpe"]], dtype=np.int64)
        pc_u_full = np.array([len(l) if l is not None else -1 for l in cell["test_layouts"]["unigram"]], dtype=np.int64)
        cell["pc_true_b_full"] = pc_b_full; cell["pc_true_u_full"] = pc_u_full

        idx = S0_idx
        base_l = base["arrays"]["S_letters"][idx]; base_a = base["arrays"]["S_all"][idx]; base_r = base["arrays"]["S_raw"][idx]
        y = bundle.logfreq[idx]; lengths = bundle.lengths[idx]; folds = bundle.fold_id[idx]
        pc_b = pc_b_full[idx]; pc_u = pc_u_full[idx]
        mb = {k: true_scores["bpe"][key][idx] for k, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw"))}
        mu = {k: true_scores["unigram"][key][idx] for k, key in (("l", "S_letters"), ("a", "S_all"), ("r", "S_raw"))}

        # true Q metrics S0
        q = q_metrics_rows(base_l, base_a, base_r, mb["l"], mb["a"], mb["r"], mu["l"], mu["a"], mu["r"],
                           y, lengths, pc_b, pc_u)
        # E1/E3 sensitivities
        e1_mask = bundle.e1_mask & cell["enc_ok"]["bpe"] & cell["enc_ok"]["unigram"] & S0_mask & np.isfinite(base["arrays"]["S_letters"])
        # S0_mask subset common E2; for E1/E3 use encodable + nonfinite checks separately:
        def sens_mask(m_sel):
            cand = m_sel & cell["enc_ok"]["bpe"] & cell["enc_ok"]["unigram"]
            ci = np.flatnonzero(cand)
            f = np.ones(ci.size, bool)
            for arr in [base["arrays"]["S_letters"], base["arrays"]["S_all"], base["arrays"]["S_raw"]] + \
                [true_scores[r][k] for r in ("bpe", "unigram") for k in ("S_letters", "S_all", "S_raw")]:
                f &= np.isfinite(np.asarray(arr, dtype=np.float64)[ci])
            return ci[f]
        e1_idx = sens_mask(bundle.e1_mask)
        e3_idx = sens_mask(bundle.e3_mask)
        def sens_from_idx(idx2):
            if idx2.size == 0:
                return {"n": 0, "D_letters": None, "D_all": None, "D_raw": None,
                        "Delta_b_letters": None, "Delta_u_letters": None, "rho_base_letters": None,
                        "rho_marked_b_bpe_letters": None, "rho_marked_u_unigram_letters": None}
            qb = q_metrics_for_role(base["arrays"]["S_letters"][idx2], base["arrays"]["S_all"][idx2],
                                base["arrays"]["S_raw"][idx2],
                                true_scores["bpe"]["S_letters"][idx2], true_scores["bpe"]["S_all"][idx2],
                                true_scores["bpe"]["S_raw"][idx2], bundle.logfreq[idx2], bundle.lengths[idx2],
                                pc_b_full[idx2])
            qu = q_metrics_for_role(base["arrays"]["S_letters"][idx2], base["arrays"]["S_all"][idx2],
                                base["arrays"]["S_raw"][idx2],
                                true_scores["unigram"]["S_letters"][idx2], true_scores["unigram"]["S_all"][idx2],
                                true_scores["unigram"]["S_raw"][idx2], bundle.logfreq[idx2], bundle.lengths[idx2],
                                pc_u_full[idx2])
            return {
                "n": int(idx2.size),
                "D_letters": qu["Delta_T_letters"] - qb["Delta_T_letters"],
                "D_all": qu["Delta_T_all"] - qb["Delta_T_all"],
                "D_raw": qu["Delta_T_raw"] - qb["Delta_T_raw"],
                "Delta_b_letters": qb["Delta_T_letters"],
                "Delta_u_letters": qu["Delta_T_letters"],
                "rho_base_letters": qb["rho_base_letters"],
                "rho_marked_b_bpe_letters": qb["rho_marked_letters"],
                "rho_marked_u_unigram_letters": qu["rho_marked_letters"],
            }
        e1_sens = sens_from_idx(e1_idx); e3_sens = sens_from_idx(e3_idx)

        # boundary models (true)
        words_sub = [cell["words_types"][int(i)] for i in idx.tolist()]
        morph_sub = morph_layouts(words_sub)
        bres = build_true_boundary_models(cell, idx, base["arrays"])
        preds = bres["preds"]
        cell["oof_true_full"] = full_pred_arrays(preds, cell["n_types"], idx)
        boundary = {
            "cell_id": cell["cell_id"], "mode": cell["mode"], "nominal": cell["nominal"],
            "realized": cell["realized"], "n_S0": int(idx.size),
            "rhos_b": {k: v for k, v in bres["rhos"].items() if k.endswith("_b") or k in ("rho_len", "rho_morph", "rho_char_ls", "rho_char_tfidf", "rho_char_combined", "rho_histgb_len")},
            "rhos_u": {k: v for k, v in bres["rhos"].items() if k.endswith("_u") or k in ("rho_len", "rho_morph", "rho_char_ls", "rho_char_tfidf", "rho_char_combined", "rho_histgb_len")},
            "extra_b": bres["extra_b"], "extra_u": bres["extra_u"],
            "diagnostics_b": bres["diagnostics_b"], "diagnostics_u": bres["diagnostics_u"],
            "MI_diagnostics": {"bpe": bres["diagnostics_b"], "unigram": bres["diagnostics_u"]},
            "timings": {"elapsed_seconds": None},
        }
        cell["boundary"] = boundary
        cell["MI_diagnostics"] = boundary["MI_diagnostics"]
        # metrics artifact
        metrics_true = {
            "cell_id": cell["cell_id"], "mode": cell["mode"], "nominal": cell["nominal"],
            "realized": cell["realized"],
            "n_common_E2_encodable": cell["n_common"], "n_S0": int(idx.size),
            "S0_excluded_nonfinite": cell["S0_excluded_nonfinite"],
            "metrics": q,
            "E1_sensitivity": e1_sens, "E3_sensitivity": e3_sens,
            "base_stream_len": base["stream_len"], "base_timing": base["timing"],
        }
        cell["metrics_true"] = metrics_true
        cell["E1_sensitivity"] = e1_sens
        cell["E3_sensitivity"] = e3_sens
        _write_json(root / "artifacts" / f"metrics_true_{cell['cell_id']}.json", metrics_true, indent=2)
        _write_json(root / "artifacts" / f"boundary_{cell['cell_id']}.json", boundary, indent=2)
        logger.info(f"P5/P6 {cell['cell_id']} S0={idx.size} true D_letters={q['D']['letters']:.6f} "
                    f"Delta_b_l={q['role_b']['Delta_T_letters']:.6f} Delta_u_l={q['role_u']['Delta_T_letters']:.6f} "
                    f"B_extra_b={bres['extra_b']['B_extra_T']:.6f} B_extra_u={bres['extra_u']['B_extra_T']:.6f}")
    dt = time.time() - t0
    state.phase_times["P5_P6_true_metrics"] = round(dt, 3)
    state.sample_mem("P5_P6_true_metrics")
    cp = []
    for c in cells:
        q = c["metrics_true"]["metrics"]
        cp.append({"cell_id": c["cell_id"], "S0": c["n_S0"], "D_letters": q["D"]["letters"],
                   "D_all": q["D"]["all"], "D_raw": q["D"]["raw"],
                   "Delta_b_letters": q["role_b"]["Delta_T_letters"],
                   "Delta_u_letters": q["role_u"]["Delta_T_letters"],
                   "B_extra_b": c["boundary"]["extra_b"]["B_extra_T"],
                   "B_extra_u": c["boundary"]["extra_u"]["B_extra_T"],
                   "E1_D_letters": c["E1_sensitivity"].get("D_letters"),
                   "E3_D_letters": c["E3_sensitivity"].get("D_letters")})
    state.checkpoint("phase_05_true_metrics", {"cells": cp, "elapsed_seconds": round(dt, 3)})
    logger.info(f"P5/P6 complete elapsed={dt:.1f}s")


# ---------- P7 interventions ----------
def phase_arms(state: RunState, bundle: DataBundle, cells: list[dict], base_by_mode: dict) -> dict[str, dict]:
    t0 = time.time()
    root = state.root
    arms_out: dict[str, dict] = {}
    for cell in cells:
        arms = run_arms(cell, root, cell["base_arrays"], cell["true_scores"], cell["S0_mask"],
                         cell["common_mask"], cell["S0_idx"])
        arms_out[cell["cell_id"]] = arms
        # merge oof arrays into cell for bootstrap: cell needs oof_true_full + cf/cfc arrays
        cell["cf_oof_full"] = arms["cf_oof_full"]
        cell["cfc_oof_full"] = arms["cfc_oof_full"]
        # save scores raw artifact
        n = cell["n_types"]
        arrays = {}
        map_sig = (("l", "letters"), ("a", "all"), ("r", "raw"))
        for sig, word in map_sig:
            arrays[f"base_{word}"] = cell["base_arrays"]["S_letters" if sig == "l" else "S_all" if sig == "a" else "S_raw"]
        for role in ("bpe", "unigram"):
            for sig, word in map_sig:
                key = "S_letters" if sig == "l" else "S_all" if sig == "a" else "S_raw"
                arrays[f"true_{role}_{word}"] = cell["true_scores"][role][key]
        for arm_key, source in (("cf", arms["cf_scores"]), ("cfc", arms["cfc_scores"]),
                                ("null", arms["null_scores"])):
            for role in ("bpe", "unigram"):
                for sig, word in map_sig:
                    key = "S_letters" if sig == "l" else "S_all" if sig == "a" else "S_raw"
                    arrays[f"{arm_key}_{role}_{word}"] = source[role][key]
        for sig, word in map_sig:
            key = "S_letters" if sig == "l" else "S_all" if sig == "a" else "S_raw"
            arrays[f"shared_{word}"] = arms["shared_scores"][key]
        arrays["pc_true_b"] = cell["pc_true_b_full"]
        arrays["pc_true_u"] = cell["pc_true_u_full"]
        for k, v in cell["oof_true_full"].items():
            arrays[k] = v
        for k, v in arms["cf_oof_full"].items():
            arrays[k] = v
        for k, v in arms["cfc_oof_full"].items():
            arrays[k] = v
        # masks as bool lists over all types
        score_art = {
            "cell_id": cell["cell_id"], "mode": cell["mode"], "nominal": cell["nominal"],
            "realized": cell["realized"], "n_types": n,
            "rows": "type_table.json words/counts/lengths/fold_id aligned by index",
            "mask_S0": [bool(x) for x in cell["S0_mask"]],
            "mask_cf": [bool(x) for x in arms["cf_mask"]],
            "mask_cfc": [bool(x) for x in arms["cfc_mask"]],
            "mask_cf_comparable_S0": None,
            "arrays": {k: [None if not math.isfinite(float(v)) else float(v) for v in np.asarray(arr, dtype=np.float64).tolist()] for k, arr in arrays.items()},
        }
        # replace weird mask with proper bool mask lists (np.isin on arange is silly); build
        mask_cf_comp = np.zeros(n, dtype=bool); mask_cf_comp[arms["cf_idx"]] = True
        mask_cfc_comp = np.zeros(n, dtype=bool); mask_cfc_comp[arms["cfc_idx"]] = True
        score_art["mask_cf_comparable_S0"] = [bool(x) for x in mask_cf_comp]
        score_art["mask_cfc_comparable_S0"] = [bool(x) for x in mask_cfc_comp]
        score_art["n_S0"] = int(cell["S0_idx"].size)
        score_art["n_cf_comparable_S0"] = int(arms["cf_idx"].size)
        score_art["n_cfc_comparable_S0"] = int(arms["cfc_idx"].size)
        _write_json(root / "artifacts" / f"scores_{cell['cell_id']}.json", score_art, indent=None)
        logger.info(f"P7 {cell['cell_id']} cf_donors_assigned_test={arms['cf_info']['n_assigned']} "
                    f"cf_train_untransplanted={arms['cf_train_info']['n_untransplanted_occurrences']} "
                    f"cf_test_marg_b_chi2={arms['cf_marg_test']['bpe']['chi2']:.3g} "
                    f"cf_train_marg_b_chi2={arms['cf_marg_train']['bpe']['chi2']:.3g} "
                    f"cfc_test_untrans_fraction={arms['cfc_info']['untransplanted_fraction']:.4f} "
                    f"cfc_D_letters={arms['cfc_metrics']['D']['letters']:.6f} "
                    f"shared_zero={arms['shared_exact_zero']}")
    dt = time.time() - t0
    state.phase_times["P7_interventions"] = round(dt, 3)
    state.sample_mem("P7_interventions")
    cp = []
    for cid, arms in arms_out.items():
        cp.append({
            "cell_id": cid,
            "n_cf_comparable": int(arms["cf_idx"].size),
            "n_cfc_comparable": int(arms["cfc_idx"].size),
            "cf_train_untransplanted_occ": arms["cf_train_info"]["n_untransplanted_occurrences"],
            "cf_fallback_strata": arms["cf_train_info"]["fallback_strata_count"],
            "cf_test_marginal_max_abs_diff_bpe": arms["cf_marg_test"]["bpe"]["max_abs_count_diff"],
            "cf_test_marginal_max_abs_diff_unigram": arms["cf_marg_test"]["unigram"]["max_abs_count_diff"],
            "cf_train_marginal_chi2_bpe": arms["cf_marg_train"]["bpe"]["chi2"],
            "cf_train_marginal_chi2_unigram": arms["cf_marg_train"]["unigram"]["chi2"],
            "cfc_untransplanted_test_types": arms["cfc_info"]["n_untransplanted_types"],
            "cfc_untransplanted_train_occ": arms["cfc_train_info"]["n_untransplanted_occurrences"],
            "shared_exact_zero": arms["shared_exact_zero"],
            "cf_D_letters": arms["cf_metrics"]["D"]["letters"],
            "cfc_D_letters": arms["cfc_metrics"]["D"]["letters"],
            "null_D_letters": arms["null_metrics"]["D"]["letters"],
            "shared_D_letters": arms["shared_metrics"]["D"]["letters"],
            "cf_B_extra_b": arms["cf_boundary"]["bpe"]["B_extra"],
            "cf_B_extra_u": arms["cf_boundary"]["unigram"]["B_extra"],
            "cfc_B_extra_b": arms["cfc_boundary"]["bpe"]["B_extra"],
            "cfc_B_extra_u": arms["cfc_boundary"]["unigram"]["B_extra"],
        })
    state.checkpoint("phase_06_interventions", {"cells": cp, "elapsed_seconds": round(dt, 3)})
    logger.info(f"P7 complete elapsed={dt:.1f}s")
    return arms_out


# ---------- P8 bootstrap ----------
def phase_bootstrap(state: RunState, bundle: DataBundle, cells: list[dict], arms_out: dict[str, dict],
                    B: int) -> None:
    t0 = time.time()
    root = state.root
    cp = []
    for cell in cells:
        arms = arms_out[cell["cell_id"]]
        full_bs = run_bootstrap(cell, arms, B=B, seed=BOOTSTRAP_SEED, root=root, save=True)
        bs = strip_bootstrap_arrays(full_bs)
        cell["bootstrap_summary"] = bs
        cell["bootstrap_full"] = None
        logger.info(f"P8 bootstrap {cell['cell_id']} sets={bs['meta']['sets']} elapsed={bs.get('elapsed_seconds_total')}s "
                    f"D_letters_ci=({bs['sets']['S0']['summary'].get('D__true_letters',{}).get('ci_low')}, "
                    f"{bs['sets']['S0']['summary'].get('D__true_letters',{}).get('ci_high')})")
        cp.append({"cell_id": cell["cell_id"], "meta": bs["meta"], "flags": bs.get("flags"),
                   "elapsed_seconds_total": bs.get("elapsed_seconds_total")})
        state.checkpoint(f"phase_07_bootstrap_{cell['cell_id']}", cp[-1])
        gc.collect()
    dt = time.time() - t0
    state.phase_times["P8_bootstrap"] = round(dt, 3)
    state.sample_mem("P8_bootstrap")
    state.checkpoint("phase_07_bootstrap_all", {"cells": cp, "B_requested": int(B), "elapsed_seconds": round(dt, 3)})
    logger.info(f"P8 complete elapsed={dt:.1f}s")


# ---------- P9 order slice ----------
def phase_order_slice(state: RunState, bundle: DataBundle) -> dict:
    t0 = time.time()
    root = state.root
    target = SLICE_CHARS
    sl = slice_data(bundle, target_chars=target)
    words_train = sl["words_train"]; types = sl["types"]; counts = sl["counts"]
    lengths_types = sl["lengths"]; e2_mask = sl["e2_mask"]
    vocab_words, occ_tmp = None, None
    from collections import defaultdict
    vocab_sorted = sorted(set(words_train))
    mapping = {w: i for i, w in enumerate(vocab_sorted)}
    occ_idx = np.fromiter((mapping[w] for w in words_train), dtype=np.int32, count=len(words_train))
    vocab_symbols = [np.array([ord(ch) - ord("a") if "a" <= ch <= "z" else 26 for ch in w], dtype=np.int16)
                     for w in vocab_sorted]
    symbols_test = [np.array([ord(ch) - ord("a") if "a" <= ch <= "z" else 26 for ch in w], dtype=np.int16)
                    for w in types]
    logfreq = np.log(counts.astype(np.float64))
    match = _fresh_match_order_slice(words_train, 4000, max_retrains=4)
    # F2 fallback attempt if fresh matching fails: try unigram requested realized_bpe - d for d 1..5
    matched = match["matched"]
    if not matched:
        bpe_target = match["realized_bpe"]; base_req = min(match["realized_bpe"], match["realized_unigram"])
        for d in range(1, 6):
            req = base_req - d
            if req <= 1:
                break
            ru = _fresh_tokenizer_fit("unigram", req, words_train)
            match["history"].append({"step": d, "requested_unigram_try": req, "realized_unigram": ru.get_vocab_size(),
                                    "bpe_realized": bpe_target, "matched": ru.get_vocab_size() == bpe_target})
            if ru.get_vocab_size() == bpe_target:
                match["tok_unigram"] = ru; match["matched"] = True; match["realized"] = bpe_target
                break
    result: dict[str, Any] = {
        "slice_lines": sl["slice_lines"], "slice_chars": sl["slice_chars"], "split_idx": sl["split_idx"],
        "n_train_lines": sl["n_train_lines"], "n_held_lines": sl["n_held_lines"],
        "n_words_train": sl["n_words_train"], "n_words_held": sl["n_words_held"],
        "n_types": sl["n_types"], "n_types_E2": sl["n_types_E2"],
        "vocab_ordinary_size": len(vocab_sorted),
        "order_slice_matching": {
            "matched": bool(match["matched"]), "realized": match.get("realized"),
            "realized_bpe": match["realized_bpe"], "realized_unigram": match["realized_unigram"],
            "history": match["history"],
            "tokenizer_bpe_vocab_size": match["tok_bpe"].get_vocab_size(),
            "tokenizer_unigram_vocab_size": match["tok_unigram"].get_vocab_size(),
            "viterbi": {
                "attempted": True, "available": False,
                "reason": "tokenizers.Tokenizer Python object exposes encode/encode_batch/tokenize; no public enumerator of all Viterbi segmentations with ordered scores was used; deferred per F8",
                "attrs_checked": ["model", "models", "backend_model", "get_model"],
            },
        },
        "orders": [],
        "seed": BOOTSTRAP_SEED, "B_slice": BOOTSTRAP_B_SLICE,
    }
    if not match["matched"]:
        result["deferred_F9"] = True
        result["reason"] = "order-slice realized matching failed after nominal + F2 retrain search"
        _write_json(root / "artifacts" / "order_slice.json", result, indent=2)
        state.checkpoint("phase_08_order_slice", {"deferred_F9": True, "reason": result["reason"]})
        return result
    # layouts on slice
    tok_b = match["tok_bpe"]; tok_u = match["tok_unigram"]
    lay_train_b, _ = encode_train_vocab(tok_b, vocab_sorted)
    lay_train_u, _ = encode_train_vocab(tok_u, vocab_sorted)
    lay_test_b, enc_b, _ = encode_words(tok_b, types)
    lay_test_u, enc_u, _ = encode_words(tok_u, types)
    common_mask = e2_mask & enc_b & enc_u
    # base train stream and test sequences
    stream_base = build_base_stream(vocab_symbols, occ_idx)
    seqs_base = base_test_seq_list(symbols_test)
    pc_b = np.array([len(l) if l is not None else -1 for l in lay_test_b], dtype=np.int16)
    pc_u = np.array([len(l) if l is not None else -1 for l in lay_test_u], dtype=np.int16)
    for order in SLICE_ORDERS:
        # base KN
        t1 = time.time()
        knb = build_kn_data(stream_base, order=order, discount=KN_D, keep_raw=False)
        (bl, ba, br), db = score_sequences(knb, seqs_base, np.asarray(lengths_types, dtype=np.int64))
        btim = time.time() - t1
        del knb; gc.collect()
        # marked KN per role
        s_mark = {}
        mtim = {}
        for role, lays, tok in (("bpe", lay_train_b, tok_b), ("unigram", lay_train_u, tok_u)):
            stream_m, st_m = None, None
            # build marked stream occurrence-level (reuse helper)
            from .interventions import build_true_marked_stream
            stream_m, st_m = build_true_marked_stream(occ_idx, vocab_symbols, lays)
            t2 = time.time()
            knm = build_kn_data(stream_m, order=order, discount=KN_D, keep_raw=False)
            seqs_m = test_seq_list(symbols_test, lay_test_b if role == "bpe" else lay_test_u)
            (ml, ma, mr), dm = score_sequences(knm, seqs_m, np.asarray(lengths_types, dtype=np.int64))
            mtim[role] = {"stream_len": int(stream_m.size), "skipped": st_m["skipped_occurrences"],
                          "kn_build_seconds": round(knm.build_seconds, 3), "total_seconds": round(time.time() - t2, 3),
                          "zero_prob_positions": dm.get("zero_prob_positions")}
            del knm; gc.collect()
            s_mark[role] = {"S_letters": ml, "S_all": ma, "S_raw": mr}
        # finite common mask
        ci = np.flatnonzero(common_mask)
        fin = np.ones(ci.size, bool)
        for arr in [bl, ba, br] + [s_mark[r][k] for r in ("bpe", "unigram") for k in ("S_letters", "S_all", "S_raw")]:
            fin &= np.isfinite(np.asarray(arr, dtype=np.float64)[ci])
        idx = ci[fin]
        n_slice_common = int(idx.size)
        if idx.size == 0:
            result["orders"].append({"order": order, "base_seconds": round(btim, 3),
                            "n_common": 0, "Delta_T_letters": {"bpe": None, "unigram": None},
                            "D_letters": {"point": None, "ci_low": None, "ci_high": None}})
            continue
        y = logfreq[idx]; lengths = lengths_types[idx]
        # q metrics without bootstrap first
        qb = q_metrics_for_role(bl[idx], ba[idx], br[idx], s_mark["bpe"]["S_letters"][idx],
                                s_mark["bpe"]["S_all"][idx], s_mark["bpe"]["S_raw"][idx], y, lengths, pc_b[idx])
        qu = q_metrics_for_role(bl[idx], ba[idx], br[idx], s_mark["unigram"]["S_letters"][idx],
                                s_mark["unigram"]["S_all"][idx], s_mark["unigram"]["S_raw"][idx], y, lengths, pc_u[idx])
        D = {sig: qu[f"Delta_T_{sig}"] - qb[f"Delta_T_{sig}"] for sig in ("letters", "all", "raw")}
        # bootstrap D/Delta CI
        arr = {"y": y, "base_l": bl[idx], "base_a": ba[idx], "base_r": br[idx]}
        for role in ("bpe", "unigram"):
            rr = "b" if role == "bpe" else "u"
            for sig, word, key in (("l", "letters", "S_letters"), ("a", "all", "S_all"), ("r", "raw", "S_raw")):
                arr[f"marked_true_{rr}_{sig}"] = s_mark[role][key][idx]
        val_names = [k for k in arr if k != "y"]
        bs = bootstrap_set(y, arr, val_names, z_specs=[], extra_defs=[], diff_defs=[],
                           B=BOOTSTRAP_B_SLICE, seed=BOOTSTRAP_SEED)
        summ = bs["summary"]
        D_entry = {}
        for sig in ("letters", "all", "raw"):
            s = summ.get(f"D__true_{sig}", {})
            D_entry[sig] = {"point": s.get("point"), "ci_low": s.get("ci_low"), "ci_high": s.get("ci_high"),
                            "half_width": s.get("half_width"), "ci_excludes_zero": s.get("ci_excludes_zero")}
        result["orders"].append({
            "order": int(order),
            "base_seconds": round(btim, 3),
            "n_common": n_slice_common,
            "Delta_T_letters": {"bpe": qb["Delta_T_letters"], "unigram": qu["Delta_T_letters"]},
            "Delta_T_all": {"bpe": qb["Delta_T_all"], "unigram": qu["Delta_T_all"]},
            "Delta_T_raw": {"bpe": qb["Delta_T_raw"], "unigram": qu["Delta_T_raw"]},
            "D_letters": D_entry["letters"], "D_all": D_entry["all"], "D_raw": D_entry["raw"],
            "D_point": D,
            "marked_timings": mtim,
            "n_zero_prob_positions": {"base": db.get("zero_prob_positions"),
                                     "bpe": mtim["bpe"].get("zero_prob_positions"),
                                     "unigram": mtim["unigram"].get("zero_prob_positions")},
            "bootstrap_B": BOOTSTRAP_B_SLICE, "bootstrap_seed": BOOTSTRAP_SEED,
        })
    dt = time.time() - t0
    state.phase_times["P9_order_slice"] = round(dt, 3)
    state.sample_mem("P9_order_slice")
    result["elapsed_seconds"] = round(dt, 3)
    _write_json(root / "artifacts" / "order_slice.json", result, indent=2)
    state.checkpoint("phase_08_order_slice", {
        "matched": bool(match["matched"]), "realized": match.get("realized"),
        "n_orders": len(result["orders"]),
        "D_letters_by_order": [{"order": o["order"], "point": o["D_letters"].get("point"),
                                "ci": [o["D_letters"].get("ci_low"), o["D_letters"].get("ci_high")]}
                               for o in result["orders"]],
        "elapsed_seconds": round(dt, 3),
    })
    logger.info(f"P9 order slice completed orders={len(result['orders'])} elapsed={dt:.1f}s")
    return result


# ---------- timing/memory ----------
def attach_timing(state: RunState, root: Path) -> dict:
    tm = {
        "workspace_label": state.label,
        "run_start_epoch": round(state.start_epoch, 3),
        "run_end_epoch": round(time.time(), 3),
        "wall_seconds_recorded": round(time.time() - state.start_epoch, 3),
        "phase_times_seconds": dict(state.phase_times),
        "max_observed_rss_mb": round(state.max_rss_mb, 1),
        "rss_samples": state.rss_samples,
        "cgroup_limits": None,
        "cpu_env": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM")},
        "python_version": sys.version.split()[0],
        "psutil_version": getattr(__import__("psutil"), "__version__", None),
    }
    try:
        memmax = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        cpumax = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        tm["cgroup_limits"] = {"memory.max": memmax, "cpu.max": cpumax,
                               "note": "host nproc/free values intentionally not used for sizing"}
    except Exception as exc:
        tm["cgroup_limits"] = {"error": str(exc)}
    out_path = root / "artifacts" / "timing_memory.json"
    _write_json(out_path, tm, indent=2)
    return tm


# ---------- main run ----------
def run_experiment(root: Path, smoke: bool = False, B: int | None = None) -> dict:
    root = Path(root).resolve()
    ensure_dirs(root)
    label = "smoke_run" if smoke else "full_run"
    state = RunState(root, smoke, label)
    setup_logger(root / "logs", name=label)
    logger.info(f"START {label} root={root.name} smoke={smoke} B={B}")
    B_used = int(B) if B is not None else (100 if smoke else BOOTSTRAP_B)
    bundle = phase_p1(state)
    store, matched_cells = phase_tokenizers(state, bundle)
    cells = phase_layouts(state, bundle, store, matched_cells)
    if len(cells) == 0:
        raise RuntimeError("no matched tokenizer cells")
    base_by_mode = phase_base_scores(state, bundle)
    phase_true_metrics(state, bundle, cells, base_by_mode)
    arms_out = phase_arms(state, bundle, cells, base_by_mode)
    phase_bootstrap(state, bundle, cells, arms_out, B=B_used)
    order_res = phase_order_slice(state, bundle)
    # verdicts
    cell_rows = []
    for c in cells:
        rec = dict(c)
        rec["n_cf_comparable"] = int(arms_out[c["cell_id"]]["cf_idx"].size)
        rec["n_cfc_comparable"] = int(arms_out[c["cell_id"]]["cfc_idx"].size)
        rec["cf_untransplanted_types"] = arms_out[c["cell_id"]]["cf_info"].get("n_untransplanted_types")
        rec["E2_common_coverage"] = c["E2_common_coverage"]
        rec["bootstrap_summary"] = c["bootstrap_summary"]
        rec["MI_diagnostics"] = c.get("MI_diagnostics")
        rec["piececount_partial_diagnostics"] = {"bpe": c["boundary"]["diagnostics_b"], "unigram": c["boundary"]["diagnostics_u"]}
        rec["reduction_fractions"] = c["bootstrap_summary"].get("reduction_fractions_point")
        rec["E1_sensitivity"] = c["E1_sensitivity"]; rec["E3_sensitivity"] = c["E3_sensitivity"]
        cell_rows.append(rec)
    verdict = build_verdict_table(cell_rows)
    _write_json(root / "verdict_table.json", verdict, indent=2)
    tm = attach_timing(state, root)
    # save run_facts JSON for assembly/writer (relative paths)
    facts = {
        "label": label, "smoke": smoke, "B_used": B_used, "root_rel": root.name if root != Path(".") else ".",
        "n_cells": len(cells), "cells": [c["cell_id"] for c in cells],
        "primary_cell_id": verdict.get("primary_cell_id"),
        "phase_times": tm["phase_times_seconds"], "max_rss_mb": tm["max_observed_rss_mb"],
        "verdict_table_path": "verdict_table.json",
        "order_slice_path": "artifacts/order_slice.json",
    }
    return {"state": state, "bundle": bundle, "cells": cells, "store": store,
            "matched_cells": matched_cells, "base_by_mode": base_by_mode, "arms_out": arms_out,
            "verdict": verdict, "order_slice": order_res, "timing_memory": tm, "facts": facts,
            "B_used": B_used}


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    smoke = len(sys.argv) > 2 and sys.argv[2] == "smoke"
    B = int(sys.argv[3]) if len(sys.argv) > 3 else None
    run_experiment(root, smoke=smoke, B=B)