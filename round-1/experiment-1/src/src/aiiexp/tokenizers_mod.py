"""P2 tokenizer fitting, matched-realized vocab cells, and coverage/layout encoding."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
except ImportError:  # pragma: no cover
    Tokenizer = models = pre_tokenizers = trainers = None  # type: ignore


TRAINER_ARGS_BASE = {
    "special_tokens": ["[UNK]"],
    "show_progress": False,
}


def _vocab_hash(tok: Tokenizer) -> str:
    items = sorted(tok.get_vocab().items())
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode("utf-8")).hexdigest()


def _fit_signature(mode: str, kind: str, requested: int, initial_alphabet: list[str] | None,
                   n_words: int, words_hash: str) -> str:
    payload = {
        "mode": mode,
        "kind": kind,
        "requested": int(requested),
        "trainer_args": TRAINER_ARGS_BASE,
        "initial_alphabet": initial_alphabet,
        "n_words": int(n_words),
        "words_hash": words_hash,
        "tokenizers_version": getattr(__import__("tokenizers"), "__version__", "unknown"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def words_stream_hash(words: list[str]) -> str:
    """Hash the ordered occurrence stream of words_mode (mode-specific)."""
    h = hashlib.blake2b(digest_size=16)
    b = "\x1f".join(words).encode("utf-8")
    h.update(b)
    return h.hexdigest()


def tokenizer_path(root: Path, mode: str, kind: str, requested: int, rescue: bool = False) -> Path:
    name = f"{kind}_req{requested}" + ("_rescue" if rescue else "")
    return root / "artifacts" / "tokenizers" / mode / f"{name}.json"


@dataclass
class TokenizerRecord:
    mode: str
    kind: str
    requested: int
    realized: int
    vocab_hash: str
    train_seconds: float
    path: str
    signature: str
    rescue: bool
    n_words: int
    from_cache: bool
    tok: Any


class TokenizerStore:
    """Fits tokenizers with resumable artifacts keyed by a config signature."""

    def __init__(self, root: Path, meta_path: Path | None = None):
        self.root = root
        self.meta_path = meta_path or (root / "artifacts" / "tokenizer_meta.json")
        self.records: dict[tuple, TokenizerRecord] = {}
        self.meta: dict[str, Any] = {}
        if self.meta_path.exists():
            try:
                self.meta = json.loads(self.meta_path.read_text())
            except json.JSONDecodeError:
                self.meta = {}
        self._words_hash_cache: dict[str, str] = {}

    def save_meta(self) -> None:
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(self.meta, separators=(",", ":"), allow_nan=False))

    def fit(self, mode: str, kind: str, requested: int, words: list[str],
            initial_alphabet: list[str] | None = None, force: bool = False) -> TokenizerRecord:
        if Tokenizer is None:
            raise RuntimeError("tokenizers package is unavailable")
        wh = self._words_hash_cache.get(mode)
        if wh is None:
            wh = words_stream_hash(words)
            self._words_hash_cache[mode] = wh
        sig = _fit_signature(mode, kind, requested, initial_alphabet, len(words), wh)
        rescue = initial_alphabet is not None
        path = tokenizer_path(self.root, mode, kind, requested, rescue)
        key = (mode, kind, int(requested), rescue, wh[:16])
        meta_key = f"{mode}|{kind}|{int(requested)}|{int(rescue)}|{wh[:16]}"
        if not force and path.exists() and meta_key in self.meta.get("fits_by_key", {}):
            stored = self.meta["fits_by_key"][meta_key]
            if stored.get("signature") == sig and stored.get("realized") is not None:
                try:
                    tok = Tokenizer.from_file(str(path))
                except Exception as exc:  # invalid saved JSON; refit instead
                    logger.warning(f"tokenizer cache unreadable ({path}): {exc}; refitting")
                    tok = None
                if tok is not None:
                    realized = int(tok.get_vocab_size())
                    vh = _vocab_hash(tok)
                    if realized == int(stored["realized"]) and vh == stored.get("vocab_hash"):
                        rec = TokenizerRecord(
                            mode=mode, kind=kind, requested=int(requested), realized=realized,
                            vocab_hash=vh, train_seconds=float(stored.get("train_seconds", 0.0)),
                            path=str(path.relative_to(self.root)), signature=sig, rescue=rescue, n_words=len(words),
                            from_cache=True, tok=tok,
                        )
                        self.records[key] = rec
                        logger.info(f"P2 tokenizer cache hit {mode}/{kind}/req{requested} realized={realized}")
                        return rec
                    logger.warning(f"tokenizer cache hash/realized mismatch ({path}); refitting")
        # Fit from scratch
        t0 = time.time()
        if kind == "bpe":
            tok = Tokenizer(models.BPE(unk_token="[UNK]"))
            args = dict(vocab_size=int(requested), special_tokens=["[UNK]"], show_progress=False)
            if initial_alphabet:
                args["initial_alphabet"] = list(initial_alphabet)
            trainer = trainers.BpeTrainer(**args)
            trainer_args_used = args
        elif kind == "unigram":
            tok = Tokenizer(models.Unigram())
            args = dict(vocab_size=int(requested), unk_token="[UNK]", special_tokens=["[UNK]"],
                        show_progress=False)
            if initial_alphabet:
                args["initial_alphabet"] = list(initial_alphabet)
            trainer = trainers.UnigramTrainer(**args)
            trainer_args_used = args
        else:
            raise ValueError(f"unknown tokenizer kind {kind!r}")
        tok.normalizer = None
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(words, trainer=trainer, length=len(words))
        seconds = time.time() - t0
        realized = int(tok.get_vocab_size())
        vh = _vocab_hash(tok)
        path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(path))
        rec = TokenizerRecord(
            mode=mode, kind=kind, requested=int(requested), realized=realized,
            vocab_hash=vh, train_seconds=round(seconds, 3), path=str(path.relative_to(self.root)), signature=sig,
            rescue=rescue, n_words=len(words), from_cache=False, tok=tok,
        )
        self.records[key] = rec
        # Per-fit metadata, written atomically-ish after every fit.
        self.meta.setdefault("fits_by_key", {})[meta_key] = {
            "mode": mode, "kind": kind, "requested": int(requested), "realized": realized,
            "vocab_hash": vh, "train_seconds": round(seconds, 3),
            "path": str(path.relative_to(self.root)),
            "signature": sig, "rescue": rescue, "n_words": len(words),
            "trainer_args": TRAINER_ARGS_BASE,
            "initial_alphabet": initial_alphabet,
            "normalizer": None, "pre_tokenizer": "Whitespace()",
            "words_hash": wh,
        }
        self.save_meta()
        logger.info(
            f"P2 fit {mode}/{kind}/req{requested}{' rescue' if rescue else ''}: realized={realized} "
            f"seconds={seconds:.2f} hash={vh[:12]}"
        )
        return rec

    def get(self, mode: str, kind: str, requested: int, rescue: bool = False) -> TokenizerRecord | None:
        for key, rec in self.records.items():
            if rec.mode == mode and rec.kind == kind and rec.requested == requested and rec.rescue == rescue:
                return rec
        # Try cache load (requires words hash known) handled through fit; return None
        return None


def match_cell(store: TokenizerStore, mode: str, nominal: int, words: list[str],
               initial_alphabet: list[str] | None = None, max_retrains: int = 4) -> dict:
    """P2 matching: fit BPE & Unigram at nominal, retrain larger-realized family at min(realized) up to 4."""
    history: list[dict] = []
    rescue = initial_alphabet is not None
    rb = store.fit(mode, "bpe", nominal, words, initial_alphabet=initial_alphabet)
    ru = store.fit(mode, "unigram", nominal, words, initial_alphabet=initial_alphabet)
    history.append({"step": 0, "requested_bpe": nominal, "realized_bpe": rb.realized,
                    "requested_unigram": nominal, "realized_unigram": ru.realized})
    rec_b, rec_u = rb, ru
    steps = 0
    while rec_b.realized != rec_u.realized and steps < max_retrains:
        m = min(rec_b.realized, rec_u.realized)
        if rec_b.realized > rec_u.realized:
            rec_b = store.fit(mode, "bpe", m, words, initial_alphabet=initial_alphabet)
        else:
            rec_u = store.fit(mode, "unigram", m, words, initial_alphabet=initial_alphabet)
        steps += 1
        history.append({"step": steps, "requested_bpe": rec_b.requested, "realized_bpe": rec_b.realized,
                        "requested_unigram": rec_u.requested, "realized_unigram": rec_u.realized})
    matched = rec_b.realized == rec_u.realized
    info = {
        "mode": mode,
        "nominal": nominal,
        "matched": bool(matched),
        "realized": rec_b.realized if matched else None,
        "realized_bpe": rec_b.realized,
        "realized_unigram": rec_u.realized,
        "bpe_requested_final": rec_b.requested,
        "unigram_requested_final": rec_u.requested,
        "history": history,
        "rescue": rescue,
        "vocabulary_hashes": {"bpe": rec_b.vocab_hash, "unigram": rec_u.vocab_hash},
        "tokenizer_paths": {"bpe": rec_b.path, "unigram": rec_u.path},
        "train_seconds": {"bpe": rec_b.train_seconds, "unigram": rec_u.train_seconds},
    }
    return info


def f2_primary_search(store: TokenizerStore, mode: str, nominal: int, words: list[str],
                      initial_alphabet: list[str] | None = None, tries: int = 5) -> dict:
    """F2 fallback: if ordinary-4000 pair unmatched, search Unigram requested sizes downward around min."""
    first = match_cell(store, mode, nominal, words, initial_alphabet=initial_alphabet)
    if first["matched"]:
        return {"matched": True, "info": first, "attempts": []}
    attempts = [{"attempt": 0, "requested": nominal, "realized": first["realized_unigram"],
                 "bpe_realized": first["realized_bpe"], "matched": False}]
    bpe_target = first["realized_bpe"]
    base_req = min(first["realized_bpe"], first["realized_unigram"])
    for d in range(1, tries + 1):
        req = base_req - d
        if req <= 1:
            break
        ru = store.fit(mode, "unigram", req, words, initial_alphabet=initial_alphabet)
        matched = ru.realized == bpe_target
        attempts.append({"attempt": d, "requested": req, "realized": ru.realized,
                         "bpe_realized": bpe_target, "matched": bool(matched)})
        if matched:
            info = {
                "mode": mode, "nominal": nominal, "matched": True, "realized": bpe_target,
                "realized_bpe": bpe_target, "realized_unigram": ru.realized,
                "bpe_requested_final": first["bpe_requested_final"],
                "unigram_requested_final": req, "history": first["history"] + attempts,
                "rescue": initial_alphabet is not None,
                "vocabulary_hashes": {"bpe": first["vocabulary_hashes"]["bpe"], "unigram": ru.vocab_hash},
                "tokenizer_paths": {"bpe": first["tokenizer_paths"]["bpe"], "unigram": ru.path},
                "train_seconds": {"bpe": first["train_seconds"]["bpe"], "unigram": ru.train_seconds},
                "f2_attempts": attempts,
            }
            return {"matched": True, "info": info, "attempts": attempts}
    return {"matched": False, "info": first, "attempts": attempts}


def encode_words(tok: Tokenizer, words: list[str]) -> tuple[list[tuple[int, ...] | None], np.ndarray, dict]:
    """P3 encoding: layouts as piece-length tuples, enc_ok bool, and assertion diagnostics."""
    encs = tok.encode_batch(words, add_special_tokens=False)
    unk_id = tok.token_to_id("[UNK]")
    n = len(words)
    layouts: list[tuple[int, ...] | None] = [None] * n
    enc_ok = np.zeros(n, dtype=bool)
    diag = {"unk_count": 0, "join_mismatch": 0, "len_mismatch": 0, "empty_piece": 0}
    for i, (e, w) in enumerate(zip(encs, words)):
        if unk_id is not None and unk_id in e.ids:
            diag["unk_count"] += 1
            continue
        toks = e.tokens
        joined = "".join(toks)
        if joined != w:
            diag["join_mismatch"] += 1
            continue
        p = tuple(len(t) for t in toks)
        if not p or min(p) <= 0 or sum(p) != len(w):
            diag["len_mismatch"] += 1
            continue
        layouts[i] = p
        enc_ok[i] = True
    diag["n_words"] = n
    diag["n_encodable"] = int(enc_ok.sum())
    return layouts, enc_ok, diag


def encode_train_vocab(tok: Tokenizer, vocab: list[str]) -> tuple[list[tuple[int, ...] | None], dict]:
    layouts, enc_ok, diag = encode_words(tok, vocab)
    diag["unk_unique_types"] = int(np.sum(~enc_ok))
    return layouts, diag


def api_check() -> dict:
    """P0/T0 tokenizer API sanity checks recorded into tokenizer_meta."""
    import tokenizers as tokmod
    out: dict[str, Any] = {"tokenizers_version": tokmod.__version__}
    try:
        from tokenizers.pre_tokenizers import Whitespace
        ws = Whitespace()
        def texts(x):
            # pre_tokenize_str returns (token_string, (start,end)) pairs (possibly with a third flag)
            return [p[0] if isinstance(p, (tuple, list)) else str(p) for p in x]
        hello = ws.pre_tokenize_str("Hello, world")
        dont = ws.pre_tokenize_str("don't it's")
        its = ws.pre_tokenize_str("it's")
        out["whitespace_hello_world"] = [list(p) for p in hello]
        out["whitespace_dont"] = [list(p) for p in dont]
        out["whitespace_it_s"] = [list(p) for p in its]
        out["whitespace_dont_texts"] = texts(dont)
        out["whitespace_it_s_texts"] = texts(its)
        out["apostrophe_separate_pretoken"] = "don't" not in texts(dont) and texts(dont) == ["don", "'", "t", "it", "'", "s"]
        out["no_prefix_marker"] = texts(its) == ["it", "'", "s"] and not any(t.startswith("▁") or t.startswith("\u0120") for t in texts(dont) + texts(hello))
    except Exception as exc:  # pragma: no cover
        out["whitespace_error"] = str(exc)
    return out


def determinism_check(store: TokenizerStore, mode: str, words: list[str], nominal: int = 4000) -> dict:
    """Refit BPE and Unigram fresh at nominal and compare vocab hashes to the stored first fit."""
    out = {"mode": mode, "nominal": nominal}
    for kind in ("bpe", "unigram"):
        rec_first = store.fit(mode, kind, nominal, words)
        rec_again = store.fit(mode, kind, nominal, words, force=True)
        out[kind] = {
            "hash_first": rec_first.vocab_hash,
            "hash_second": rec_again.vocab_hash,
            "realized_first": rec_first.realized,
            "realized_second": rec_again.realized,
            "equal": bool(rec_first.vocab_hash == rec_again.vocab_hash and
                         rec_first.realized == rec_again.realized),
        }
    out["all_equal"] = out["bpe"]["equal"] and out["unigram"]["equal"]
    return out


def coverage_report(mode: str, role_layouts: dict[str, list[tuple[int, ...] | None]],
                    enc_ok: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> dict:
    """P3 coverage counts on E1/E2/E3 and common mask; expected keys bpe/unigram."""
    out: dict[str, Any] = {}
    e2_count = int(masks["e2"].sum())
    for role in ("bpe", "unigram"):
        ok = enc_ok[role]
        out[role] = {
            "E1_encodable": int(np.sum(ok & masks["e1"])),
            "E2_encodable": int(np.sum(ok & masks["e2"])),
            "E3_encodable": int(np.sum(ok & masks["e3"])),
            "E1_total": int(masks["e1"].sum()),
            "E2_total": e2_count,
            "E3_total": int(masks["e3"].sum()),
            "E2_coverage": int(np.sum(ok & masks["e2"])) / max(e2_count, 1),
        }
    common = masks["e2"] & enc_ok["bpe"] & enc_ok["unigram"]
    out["common"] = {
        "n_E2": e2_count,
        "n_common": int(common.sum()),
        "E2_excluded": int(e2_count - common.sum()),
        "E2_common_coverage": int(common.sum()) / max(e2_count, 1),
        "E2_common_fraction": int(common.sum()) / max(e2_count, 1),
    }
    out["coverage_rescue_triggered"] = bool(out["common"]["E2_common_coverage"] < 0.98)
    return out
