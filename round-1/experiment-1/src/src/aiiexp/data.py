"""P1 data extraction: WikiText-2 raw train split, deterministic 80/20 line split."""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from .config import MIN_WORD_LEN, WORD_REGEX, APOSTROPHE, EXPECTED

WORD_PAT = re.compile(WORD_REGEX)


def _extract_words(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        norm = unicodedata.normalize("NFKC", line).lower()
        for w in WORD_PAT.findall(norm):
            if len(w) >= MIN_WORD_LEN:
                out.append(w)
    return out


def word_symbols(word: str) -> np.ndarray:
    """Map a regex word to int8 symbol ids: a-z -> 0..25, apostrophe -> 26."""
    arr = np.empty(len(word), dtype=np.int8)
    for i, ch in enumerate(word):
        if "a" <= ch <= "z":
            arr[i] = ord(ch) - ord("a")
        elif ch == "'":
            arr[i] = APOSTROPHE
        else:
            raise ValueError(f"unexpected character {ch!r} in word {word!r}")
    return arr


def word_symbols_list(words: list[str]) -> list[np.ndarray]:
    return [word_symbols(w) for w in words]


def blake2_fold_id(word: str) -> int:
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 5


@dataclass
class DataBundle:
    lines: list[str]
    split_idx: int
    n_lines: int
    n_chars: int
    raw_train_lines: list[str]
    words_train: list[str]
    words_held: list[str]
    types: list[str]
    counts: np.ndarray
    lengths: np.ndarray
    logfreq: np.ndarray
    seen: np.ndarray
    fold_id: np.ndarray
    e1_mask: np.ndarray
    e2_mask: np.ndarray
    e3_mask: np.ndarray
    strip_words: list[str]
    vocab_ordinary: list[str]
    occ_idx_ordinary: np.ndarray
    vocab_stripped: list[str]
    occ_idx_stripped: np.ndarray
    symbols_train_ordinary: list[np.ndarray]
    symbols_train_stripped: list[np.ndarray]
    symbols_test: list[np.ndarray]
    dataset_sha256: str
    data_signature: str


def _sha256_file(path_str: str) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_mode_vocab(words_mode: list[str]) -> tuple[list[str], np.ndarray]:
    vocab = sorted(set(words_mode))
    mapping = {w: i for i, w in enumerate(vocab)}
    occ = np.fromiter((mapping[w] for w in words_mode), dtype=np.int32, count=len(words_mode))
    return vocab, occ


def load_and_prepare(root: Path) -> DataBundle:
    """Load WikiText-2 raw train split and build all P1 arrays, saving artifacts."""
    from datasets import load_dataset

    t0 = time.time()
    cache_dir = root / "scratch" / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train",
                      cache_dir=str(cache_dir))
    lines = list(ds["text"])
    n_lines = len(lines)
    n_chars = sum(len(x) + 1 for x in lines)
    split_idx = int(0.8 * n_lines)
    train_lines = lines[:split_idx]
    held_lines = lines[split_idx:]

    words_train = _extract_words(train_lines)
    words_held = _extract_words(held_lines)
    counter = Counter(words_held)
    types = sorted(counter)
    counts = np.array([counter[w] for w in types], dtype=np.int32)
    lengths = np.array([len(w) for w in types], dtype=np.int16)
    logfreq = np.log(counts.astype(np.float64))
    train_set = set(words_train)
    seen = np.array([w in train_set for w in types], dtype=bool)
    fold_id = np.array([blake2_fold_id(w) for w in types], dtype=np.int8)
    e1_mask = counts >= 1
    e2_mask = counts >= 2
    e3_mask = counts >= 3

    e2_set = {w for w, c in counter.items() if c >= 2}
    strip_words = [w for w in words_train if w not in e2_set]

    vocab_ordinary, occ_idx_ordinary = _build_mode_vocab(words_train)
    vocab_stripped, occ_idx_stripped = _build_mode_vocab(strip_words)

    symbols_test = word_symbols_list(types)
    symbols_train_ordinary = word_symbols_list(vocab_ordinary)
    symbols_train_stripped = word_symbols_list(vocab_stripped)

    # Provenance hash of the cached arrow file used by datasets (path itself not published).
    cache_files = getattr(ds, "cache_files", None) or []
    arrow_sha = ""
    for cf in cache_files:
        fn = cf.get("filename", "") if isinstance(cf, dict) else str(cf)
        if fn.endswith("wikitext-train.arrow"):
            arrow_sha = _sha256_file(fn)
            break
    if arrow_sha == "" and cache_files:
        arrow_sha = _sha256_file(cache_files[0]["filename"]) if isinstance(cache_files[0], dict) else ""

    data_signature = hashlib.sha256(
        json.dumps(
            {
                "dataset": "Salesforce/wikitext/wikitext-2-raw-v1/train",
                "arrow_sha256": arrow_sha,
                "n_lines": n_lines,
                "split_idx": split_idx,
                "regex": WORD_REGEX,
                "min_len": MIN_WORD_LEN,
                "n_types": len(types),
                "n_occ_train": len(words_train),
                "n_occ_held": len(words_held),
            },
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    bundle = DataBundle(
        lines=lines,
        split_idx=split_idx,
        n_lines=n_lines,
        n_chars=n_chars,
        raw_train_lines=train_lines,
        words_train=words_train,
        words_held=words_held,
        types=types,
        counts=counts,
        lengths=lengths,
        logfreq=logfreq,
        seen=seen,
        fold_id=fold_id,
        e1_mask=e1_mask,
        e2_mask=e2_mask,
        e3_mask=e3_mask,
        strip_words=strip_words,
        vocab_ordinary=vocab_ordinary,
        occ_idx_ordinary=occ_idx_ordinary,
        vocab_stripped=vocab_stripped,
        occ_idx_stripped=occ_idx_stripped,
        symbols_train_ordinary=symbols_train_ordinary,
        symbols_train_stripped=symbols_train_stripped,
        symbols_test=symbols_test,
        dataset_sha256=arrow_sha,
        data_signature=data_signature,
    )

    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "train_vocab").mkdir(parents=True, exist_ok=True)
    (artifacts / "train_occ").mkdir(parents=True, exist_ok=True)

    type_table = {
        "dataset": "Salesforce/wikitext wikitext-2-raw-v1 train split; 80/20 line split",
        "n_types": len(types),
        "words": types,
        "counts": counts.astype(int).tolist(),
        "lengths": lengths.astype(int).tolist(),
        "logfreq": logfreq.tolist(),
        "seen": [bool(x) for x in seen],
        "fold_id": fold_id.astype(int).tolist(),
        "e1": [bool(x) for x in e1_mask],
        "e2": [bool(x) for x in e2_mask],
        "e3": [bool(x) for x in e3_mask],
    }
    (artifacts / "type_table.json").write_text(json.dumps(type_table, separators=(",", ":")))

    e2_seen = int(np.sum(seen & e2_mask))
    meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "train",
        "source_call": "datasets.load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')",
        "cache_file_sha256": arrow_sha,
        "data_signature": data_signature,
        "normalization": "unicodedata.normalize('NFKC', line).lower()",
        "word_regex": WORD_REGEX,
        "min_word_len": MIN_WORD_LEN,
        "n_lines": n_lines,
        "n_train_lines": split_idx,
        "n_held_lines": n_lines - split_idx,
        "n_chars": n_chars,
        "n_occurrences_train": len(words_train),
        "n_occurrences_held": len(words_held),
        "n_types_E1": int(e1_mask.sum()),
        "n_types_E2": int(e2_mask.sum()),
        "n_types_E3": int(e3_mask.sum()),
        "E2_seen_count": e2_seen,
        "E2_seen_fraction": e2_seen / max(int(e2_mask.sum()), 1),
        "strip_occurrences": len(strip_words),
        "strip_occurrences_removed": len(words_train) - len(strip_words),
        "strip_removed_fraction": (len(words_train) - len(strip_words)) / max(len(words_train), 1),
        "vocab_ordinary_size": len(vocab_ordinary),
        "vocab_stripped_size": len(vocab_stripped),
        "expected": {
            "n_lines": 36718,
            "n_train_lines": 29374,
            "n_held_lines": 7344,
            "n_chars": 10929708,
            "n_occurrences_train": 1290417,
            "n_occurrences_held": 337974,
            "n_types_E1": 26673,
            "n_types_E2": 15259,
            "n_types_E3": 11111,
            "strip_occurrences": 142947,
        },
        "load_seconds": round(time.time() - t0, 2),
        "fold_id_formula": "int.from_bytes(blake2b(w.encode(), digest_size=8).digest(), 'little') % 5",
    }
    (artifacts / "data_meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    for mode in ("ordinary", "stripped"):
        vocab, occ = (bundle.vocab_ordinary, bundle.occ_idx_ordinary) if mode == "ordinary" else (
            bundle.vocab_stripped, bundle.occ_idx_stripped
        )
        (artifacts / "train_vocab" / f"{mode}.json").write_text(
            json.dumps({"mode": mode, "words": vocab, "n_types": len(vocab)}, separators=(",", ":"))
        )
        np.savez_compressed(artifacts / "train_occ" / f"{mode}.npz", occ_idx=occ, vocab_size=len(vocab))

    logger.info(
        f"P1 data: lines={n_lines} chars={n_chars} W_train={len(words_train)} W_held={len(words_held)} "
        f"E1/E2/E3={int(e1_mask.sum())}/{int(e2_mask.sum())}/{int(e3_mask.sum())} "
        f"seen_E2={e2_seen/max(int(e2_mask.sum()),1):.5f} strip_occ={len(strip_words)} "
        f"vocab_ord={len(vocab_ordinary)} vocab_strip={len(vocab_stripped)} ({time.time()-t0:.1f}s)"
    )
    return bundle


def slice_lines(raw_train_lines: list[str], target_chars: int = 600_000):
    """Iterate raw train-split lines accumulating len(line)+1 until >= target."""
    acc = 0
    n = 0
    for line in raw_train_lines:
        acc += len(line) + 1
        n += 1
        if acc >= target_chars:
            break
    sliced = raw_train_lines[:n]
    split = int(0.8 * n)
    return sliced, split, acc, n


def slice_data(bundle: DataBundle, target_chars: int = 600_000) -> dict:
    """P9 slice words / held-out counts / E2 mask."""
    sliced, split, acc, n = slice_lines(bundle.raw_train_lines, target_chars)
    w_train = _extract_words(sliced[:split])
    w_held = _extract_words(sliced[split:])
    counter = Counter(w_held)
    types = sorted(counter)
    counts = np.array([counter[w] for w in types], dtype=np.int32)
    e2_mask = counts >= 2
    return {
        "slice_lines": n,
        "slice_chars": acc,
        "split_idx": split,
        "n_train_lines": split,
        "n_held_lines": n - split,
        "words_train": w_train,
        "words_held": w_held,
        "types": types,
        "counts": counts,
        "lengths": np.array([len(w) for w in types], dtype=np.int16),
        "e1_mask": counts >= 1,
        "e2_mask": e2_mask,
        "e3_mask": counts >= 3,
        "n_words_train": len(w_train),
        "n_words_held": len(w_held),
        "n_types": len(types),
        "n_types_E2": int(e2_mask.sum()),
    }

def build_slice_bundle(full_bundle: DataBundle, target_chars: int = 600_000) -> DataBundle:
    """Slice-bundle used by smoke run and order-slice sensitivity: first N raw train lines until >= target_chars.
    Splits sliced lines 80/20 exactly as the main protocol split."""
    sliced, split, acc, n = slice_lines(full_bundle.raw_train_lines, target_chars)
    train_lines = sliced[:split]
    held_lines = sliced[split:]
    words_train = _extract_words(train_lines)
    words_held = _extract_words(held_lines)
    counter = Counter(words_held)
    types = sorted(counter)
    counts = np.array([counter[w] for w in types], dtype=np.int32)
    lengths = np.array([len(w) for w in types], dtype=np.int16)
    logfreq = np.log(counts.astype(np.float64))
    train_set = set(words_train)
    seen = np.array([w in train_set for w in types], dtype=bool)
    fold_id = np.array([blake2_fold_id(w) for w in types], dtype=np.int8)
    e1_mask = counts >= 1
    e2_mask = counts >= 2
    e3_mask = counts >= 3
    e2_set = {w for w, c in counter.items() if c >= 2}
    strip_words = [w for w in words_train if w not in e2_set]
    vocab_ordinary, occ_idx_ordinary = _build_mode_vocab(words_train)
    vocab_stripped, occ_idx_stripped = _build_mode_vocab(strip_words)
    symbols_test = word_symbols_list(types)
    symbols_train_ordinary = word_symbols_list(vocab_ordinary)
    symbols_train_stripped = word_symbols_list(vocab_stripped)
    data_signature = hashlib.sha256(
        json.dumps({
            "dataset": "Salesforce/wikitext/wikitext-2-raw-v1/train",
            "slice_target_chars": target_chars, "slice_chars": acc, "slice_lines": n,
            "split_idx": split, "regex": WORD_REGEX, "min_len": MIN_WORD_LEN,
            "n_types": len(types), "n_occ_train": len(words_train), "n_occ_held": len(words_held),
            "parent_data_signature": full_bundle.data_signature,
        }, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return DataBundle(
        lines=sliced, split_idx=split, n_lines=n, n_chars=acc,
        raw_train_lines=train_lines, words_train=words_train, words_held=words_held,
        types=types, counts=counts, lengths=lengths, logfreq=logfreq, seen=seen, fold_id=fold_id,
        e1_mask=e1_mask, e2_mask=e2_mask, e3_mask=e3_mask, strip_words=strip_words,
        vocab_ordinary=vocab_ordinary, occ_idx_ordinary=occ_idx_ordinary,
        vocab_stripped=vocab_stripped, occ_idx_stripped=occ_idx_stripped,
        symbols_train_ordinary=symbols_train_ordinary, symbols_train_stripped=symbols_train_stripped,
        symbols_test=symbols_test, dataset_sha256=full_bundle.dataset_sha256, data_signature=data_signature,
    )


def save_bundle_artifacts(root: Path, bundle: DataBundle, mode_label: str = "full",
                          extra_meta: dict | None = None) -> dict:
    """Write type_table/data_meta/train_vocab/train_occ for a bundle (full or slice smoke)."""
    root = Path(root)
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "train_vocab").mkdir(parents=True, exist_ok=True)
    (artifacts / "train_occ").mkdir(parents=True, exist_ok=True)
    type_table = {
        "dataset": "Salesforce/wikitext wikitext-2-raw-v1 train split; 80/20 line split",
        "n_types": len(bundle.types),
        "words": bundle.types,
        "counts": bundle.counts.astype(int).tolist(),
        "lengths": bundle.lengths.astype(int).tolist(),
        "logfreq": bundle.logfreq.tolist(),
        "seen": [bool(x) for x in bundle.seen],
        "fold_id": bundle.fold_id.astype(int).tolist(),
        "e1": [bool(x) for x in bundle.e1_mask],
        "e2": [bool(x) for x in bundle.e2_mask],
        "e3": [bool(x) for x in bundle.e3_mask],
    }
    (artifacts / "type_table.json").write_text(json.dumps(type_table, separators=(",", ":")))
    e2_count = int(np.sum(bundle.e2_mask))
    e2_seen = int(np.sum(bundle.seen & bundle.e2_mask))
    meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "train",
        "source_call": "datasets.load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')",
        "cache_file_sha256": bundle.dataset_sha256,
        "data_signature": bundle.data_signature,
        "normalization": "unicodedata.normalize('NFKC', line).lower()",
        "word_regex": WORD_REGEX,
        "min_word_len": MIN_WORD_LEN,
        "mode_label": mode_label,
        "n_lines": bundle.n_lines,
        "n_train_lines": bundle.split_idx,
        "n_held_lines": bundle.n_lines - bundle.split_idx,
        "n_chars": bundle.n_chars,
        "n_occurrences_train": len(bundle.words_train),
        "n_occurrences_held": len(bundle.words_held),
        "n_types_E1": int(bundle.e1_mask.sum()),
        "n_types_E2": e2_count,
        "n_types_E3": int(bundle.e3_mask.sum()),
        "E2_seen_count": e2_seen,
        "E2_seen_fraction": e2_seen / max(e2_count, 1),
        "strip_occurrences": len(bundle.strip_words),
        "strip_occurrences_removed": len(bundle.words_train) - len(bundle.strip_words),
        "strip_removed_fraction": (len(bundle.words_train) - len(bundle.strip_words)) / max(len(bundle.words_train), 1),
        "vocab_ordinary_size": len(bundle.vocab_ordinary),
        "vocab_stripped_size": len(bundle.vocab_stripped),
        "expected": EXPECTED,
        "fold_id_formula": "int.from_bytes(blake2b(w.encode(), digest_size=8).digest(), 'little') % 5",
    }
    if extra_meta:
        meta.update(extra_meta)
    (artifacts / "data_meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    for mode in ("ordinary", "stripped"):
        vocab, occ = (bundle.vocab_ordinary, bundle.occ_idx_ordinary) if mode == "ordinary" else (
            bundle.vocab_stripped, bundle.occ_idx_stripped)
        (artifacts / "train_vocab" / f"{mode}.json").write_text(
            json.dumps({"mode": mode, "words": vocab, "n_types": len(vocab)}, separators=(",", ":")))
        np.savez_compressed(artifacts / "train_occ" / f"{mode}.npz", occ_idx=occ, vocab_size=len(vocab))
    return meta
