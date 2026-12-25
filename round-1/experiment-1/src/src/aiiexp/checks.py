"""T1/T2 KN unit tests, T0 tokenizer API sanity checks, and hand scoring test."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from .kn import (BASE, V_SYMBOLS, build_kn_data, cond_prob_for_contexts,
                 nltk_validation, score_sequences, toy_validation)
from .tokenizers_mod import api_check

ID_TO_CHAR = {i: chr(ord("a") + i) for i in range(26)}
ID_TO_CHAR.update({26: "'", 27: "^", 28: "$", 29: "|"})


def _toy_stream() -> np.ndarray:
    """Repeated marked-word motif over the full 30-symbol alphabet (ids 0..29)."""
    motif = np.array([27, 19, 7, 4, 29, 2, 0, 19, 29, 19, 7, 4, 28,
                     27, 19, 7, 4, 29, 0, 2, 19, 0, 19, 29, 1, 4, 28,
                     27, 17, 14, 29, 13, 4, 29, 13, 19, 28], dtype=np.int16)
    # two words interleaved motifs; include apostrophe id 26 in a small tail
    tail = np.array([27, 2, 0, 26, 19, 29, 19, 0, 19, 28], dtype=np.int16)
    return np.concatenate([np.tile(motif, 40), np.tile(tail, 30)])


def _hand_scoring_test(order: int = 4) -> dict:
    """T2 hand test: word 'ab' layout (1,1) -> [^, a, |, b, $], contexts include pipe."""
    caret, dollar, pipe = 27, 28, 29
    a_id, b_id = 0, 1
    seq = np.array([caret, a_id, pipe, b_id, dollar], dtype=np.int16)
    stream = np.tile(seq, 60)
    kn = build_kn_data(stream, order=order, discount=0.75)
    (out0, diag1) = score_sequences(kn, [seq], np.array([2], dtype=np.int64))
    s_l, s_a, s_r = float(out0[0][0]), float(out0[1][0]), float(out0[2][0])
    # direct conditional-prob queries for letter positions only
    q_syms = np.array([a_id, b_id], dtype=np.int64)
    p_a = float(cond_prob_for_contexts(kn, np.array([a_id], dtype=np.int64),
                                      np.array([[caret]], dtype=np.int64))[0])
    p_b = float(cond_prob_for_contexts(kn, np.array([b_id], dtype=np.int64),
                                      np.array([[caret, a_id, pipe]], dtype=np.int64))[0])
    probs = np.array([p_a, p_b], dtype=np.float64)
    expected_l = float(np.mean(np.log2(probs)))
    # all 5 positions' log2 probs
    seq_arr = np.array(seq, dtype=np.int64)
    all_probs = []
    for i in range(5):
        t = min(i, order - 1)
        ctx = seq_arr[max(0, i - t):i].reshape(1, -1) if t > 0 else np.zeros((1, 0), dtype=np.int64)
        all_probs.append(float(cond_prob_for_contexts(kn, seq_arr[i:i + 1], ctx)[0]))
    expected_all = float(np.mean(np.log2(all_probs)))
    expected_raw = float(np.sum(np.log2(all_probs)))
    # also check letter-only sum excludes pipe/caret/dollar by construction
    passed = bool(abs(s_l - expected_l) < 1e-12 and abs(s_a - expected_all) < 1e-12 and
                  abs(s_r - expected_raw) < 1e-12)
    (out2, diag2) = score_sequences(kn, [seq, None], np.array([2, 3], dtype=np.int64))
    nan_ok = bool(np.isnan(out2[0][1]) and np.isnan(out2[1][1]) and np.isnan(out2[2][1]))
    return {
        "order": order, "sequence": seq.tolist(), "layout": [1, 1], "word": "ab",
        "S_letters": s_l, "S_all": s_a, "S_raw": s_r,
        "expected_letters": expected_l, "expected_all": expected_all, "expected_raw": expected_raw,
        "query_probs": probs.tolist(), "pass": passed, "none_layout_nan": nan_ok,
        "pipe_context_used": bool(seq[2] == pipe),
    }


def _sample_encode_check() -> dict:
    """T0: fresh requested-4000 BPE/Unigram encode four sample words with no UNK."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    samples = ["abandoned", "don't", "it's", "a"]
    words = [w for w in samples for _ in range(10)]
    out: dict[str, Any] = {"samples": samples, "requested": 4000}
    all_pass = True
    for kind in ("bpe", "unigram"):
        if kind == "bpe":
            tok = Tokenizer(models.BPE(unk_token="[UNK]"))
            tr = trainers.BpeTrainer(vocab_size=4000, special_tokens=["[UNK]"], show_progress=False)
        else:
            tok = Tokenizer(models.Unigram())
            tr = trainers.UnigramTrainer(vocab_size=4000, unk_token="[UNK]", special_tokens=["[UNK]"],
                                         show_progress=False)
        tok.normalizer = None
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(words, trainer=tr, length=len(words))
        rows = {}
        kind_pass = True
        for w in samples:
            enc = tok.encode(w, add_special_tokens=False)
            ok_concat = "".join(enc.tokens) == w
            ok_sum = sum(len(t) for t in enc.tokens) == len(w)
            ok_unk = "[UNK]" not in enc.tokens
            rows[w] = {"tokens": enc.tokens, "ids": enc.ids, "concat_ok": ok_concat,
                       "length_sum_ok": ok_sum, "no_unk": ok_unk}
            kind_pass = kind_pass and ok_concat and ok_sum and ok_unk
        out[kind] = {"realized": tok.get_vocab_size(), "words": rows, "pass": bool(kind_pass)}
        all_pass = all_pass and kind_pass
    out["all_pass"] = bool(all_pass)
    return out


def run_unit_checks(root: Path) -> dict:
    root = Path(root)
    out: dict[str, Any] = {}
    t0 = time.time()
    out["tokenizer_api_check"] = api_check()
    out["sample_encode_check"] = _sample_encode_check()
    out["tokenizers_version"] = out["tokenizer_api_check"].get("tokenizers_version")
    out["tokenizers_version_limit"] = "0.23.1"
    out["tokenizers_version_pass"] = bool(out["tokenizers_version"] == "0.23.1")
    toy = _toy_stream()
    out["toy_stream_len"] = int(toy.size)
    out["toy_symbol_min"] = int(toy.min())
    out["toy_symbol_max"] = int(toy.max())
    out["kn_tests"] = []
    for order in (3, 4, 5):
        tv = toy_validation(order, toy)
        nv = nltk_validation(order, toy, ID_TO_CHAR)
        rec = {
            "order": order,
            "dense_vs_slow_raw_count_mismatches": tv.get("raw_count_mismatches_dense_vs_slow"),
            "dense_vs_slow_max_count_mismatch": tv.get("max_raw_count_mismatch"),
            "slow_max_abs_diff": tv.get("slow_max_abs_diff"),
            "slow_n_queries": tv.get("slow_n_queries"),
            "slow_tolerance": 1e-12,
            "slow_pass": bool(tv.get("slow_max_abs_diff", 1.0) <= 1e-12),
            "normalization_max_abs_dev": tv.get("normalization_max_abs_dev"),
            "normalization_n_contexts": tv.get("normalization_n_contexts"),
            "normalization_tolerance": 1e-9,
            "normalization_pass": bool(tv.get("normalization_max_abs_dev", 1.0) <= 1e-9),
            "nltk_max_abs_diff": nv.get("nltk_max_abs_diff"),
            "nltk_n_queries": nv.get("nltk_n_queries"),
            "nltk_tolerance": 1e-6,
            "nltk_pass": bool(nv.get("nltk_pass")),
            "nltk_version": nv.get("nltk_version"),
            "nltk_worst": nv.get("worst"),
            "toy_stream_len": nv.get("toy_stream_len"),
        }
        rec["all_pass"] = bool(rec["slow_pass"] and rec["normalization_pass"] and rec["nltk_pass"])
        out["kn_tests"].append(rec)
    out["scoring_hand_test"] = _hand_scoring_test()
    out["all_pass"] = bool(out["tokenizers_version_pass"] and
                           out["sample_encode_check"]["all_pass"] and
                           all(r["all_pass"] for r in out["kn_tests"]) and
                           out["scoring_hand_test"]["pass"] and
                           out["scoring_hand_test"]["none_layout_nan"])
    out["elapsed_seconds"] = round(time.time() - t0, 3)
    root = Path(root)
    art_dir = root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "unit_tests.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    logger.info(f"unit tests all_pass={out['all_pass']} elapsed={out['elapsed_seconds']}s")
    if not out["all_pass"]:
        logger.error(f"unit test failure detail: {json.dumps(out)[:1200]}")
    return out


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    res = run_unit_checks(root)
    print(json.dumps(res, indent=2))
