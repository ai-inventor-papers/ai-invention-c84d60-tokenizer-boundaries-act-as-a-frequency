#!/usr/bin/env python3
"""Build the fixed WikiText-2 raw v1 word-frequency testbed (wt2-wordfreq-v1.0).

Deterministic testbed for the tokenizer-boundary frequency-shortcut study (iteration 1):
WikiText-2 raw v1 train split, 80/20 split by lines in file order, NFKC-lowercased
letter-only words (len >= 2), a held-out type table with counts, lengths, seen flags,
shared blake2b 5-fold ids and E1/E2/E3 subsets, the E2 type-stripped training stream,
a secondary seed-1 shuffled split, and optional official validation/test tables.

No experiment metric is computed here (no correlations, Delta_T, D, B_extra, MI).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
from collections import Counter
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pyarrow.parquet as pq
import requests
from loguru import logger

# ---------------------------------------------------------------------------
# Paths and protocol constants (literal contract)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SCRATCH_DIR = ROOT / "scratch"
DATASETS_DIR = SCRATCH_DIR / "datasets"
LOGS_DIR = ROOT / "logs"

PROTOCOL_VERSION = "wt2-wordfreq-v1.0"
DATASET_NAME = "wikitext-2-raw-v1-train-80-20-heldout-types"
PRIMARY_SPLIT_ID = "first80_lines_file_order"
SECONDARY_SPLIT_ID = "secondary_shuffle_seed1_80_20"
SECONDARY_ROLE = (
    "secondary/robustness split; correlated with primary; NOT independent evidence"
)
EXTERNAL_ROLE = "external check only; not primary"

WORD_RE_PATTERN = "[a-z]+(?:'[a-z]+)?"
WORD_RE = re.compile(WORD_RE_PATTERN)
MIN_WORD_LENGTH = 2
SPLIT_FRACTION = 0.8
N_FOLDS = 5
SECONDARY_SEED = 1
FOLD_RULE_CODE = (
    "int.from_bytes(hashlib.blake2b(w.encode('utf-8'), digest_size=8).digest(), "
    "'little') % 5"
)
NORMALIZATION_RULE = "unicodedata.normalize('NFKC', line).lower()"
SPLIT_RULE_CODE = (
    "n_lines = len(norm_lines); n_train = int(0.8 * n_lines); "
    "train = norm_lines[:n_train]; held_out = norm_lines[n_train:]  # file order kept, no shuffle"
)
SECONDARY_SPLIT_RULE_CODE = (
    "rng = np.random.RandomState(1); perm = rng.permutation(len(norm_lines)); "
    "sec_train_idx = perm[:29374]; sec_test_idx = perm[29374:]  # permuted order kept"
)
LABEL_FORMULA = "ln(c) natural log"
OUTPUT_CONVENTION = (
    "output is the decimal count as a string (harness schema requires string); "
    "typed int lives in metadata_held_out_count and data/eval_types.json"
)
ROW_ORDER = "descending count, then word ascending (Python str order)"
LENGTH_DEFINITION = "len(word) in Python characters; apostrophe counts"

CITATION = (
    "Merity, Stephen; Xiong, Caiming; Bradbury, James; Socher, Richard (2016), "
    "Pointer Sentinel Mixture Models, arXiv:1609.07843"
)
PAPER_URL = "https://arxiv.org/abs/1609.07843"

HF_DATASET = "Salesforce/wikitext"
HF_CONFIG = "wikitext-2-raw-v1"
HF_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
HF_REVISION_NOTE = (
    "repo commit observed via the HTTPS x-repo-commit header at download time (2026-12-24); "
    "reproducibility is pinned by the parquet sha256, not by serving main"
)
HF_DOWNLOADS_AT_SCREENING = 4474734
HF_LIKES_AT_SCREENING = 918
LICENSE = "cc-by-sa-3.0, gfdl (WikiText dataset card tags; Wikipedia-derived text)"
LICENSE_NOTE = (
    "HF dataset card lists license: cc-by-sa-3.0 and gfdl; card summary says the data is "
    "available under the Creative Commons Attribution-ShareAlike License"
)

_SUB = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{HF_CONFIG}"

PARQUET_FILES: dict[str, dict[str, Any]] = {
    "train": {
        "config_split": "train",
        "filename": "wt2_train.parquet",
        "url": f"{_SUB}/train-00000-of-00001.parquet",
        "bytes": 6357543,
        "sha256": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
        "expected_rows": 36718,
    },
    "validation": {
        "config_split": "validation",
        "filename": "wt2_validation.parquet",
        "url": f"{_SUB}/validation-00000-of-00001.parquet",
        "bytes": 657209,
        "sha256": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
        "expected_rows": 3760,
    },
    "test": {
        "config_split": "test",
        "filename": "wt2_test.parquet",
        "url": f"{_SUB}/test-00000-of-00001.parquet",
        "bytes": 732610,
        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
        "expected_rows": 4358,
    },
}

HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{HF_CONFIG}"
HF_PARQUET_API = "https://datasets-server.huggingface.co/parquet"

# Plan-stated acceptance anchors (literal protocol) and their meanings.
ANCHOR_SPECS: list[dict[str, Any]] = [
    {"id": "n_rows", "expected": 36718, "meaning": "rows in wikitext-2-raw-v1/train parquet"},
    {"id": "n_chars_sum_len_cells", "expected": 10929708,
     "meaning": "sum(len(cell)) over raw text cells (plan wording: 10,929,708 characters)"},
    {"id": "n_train_lines", "expected": 29374, "meaning": "int(0.8 * 36718)"},
    {"id": "n_held_out_lines", "expected": 7344, "meaning": "36718 - 29374"},
    {"id": "n_words_train", "expected": 1290417, "meaning": "letter-only words len>=2 in train partition"},
    {"id": "n_words_test", "expected": 337974, "meaning": "letter-only words len>=2 in held-out partition"},
    {"id": "n_words_total", "expected": 1628391, "meaning": "1290417 + 337974"},
    {"id": "n_types_E1", "expected": 26673, "meaning": "held-out types with count >= 1"},
    {"id": "n_types_E2", "expected": 15259, "meaning": "held-out types with count >= 2 (primary subset)"},
    {"id": "n_types_E3", "expected": 11111, "meaning": "held-out types with count >= 3 (sensitivity subset)"},
    {"id": "stripped_train_words_retained", "expected": 142947,
     "meaning": "W_train occurrences kept after stripping the E2 type set"},
    {"id": "stripped_train_words_removed", "expected": 1147470, "meaning": "1290417 - 142947"},
    {"id": "seen_fraction_E2_approx", "expected": 0.89,
     "meaning": "plan's approximate '~0.89' seen-type fraction for E2", "tolerance": 0.005},
    {"id": "external_validation_rows", "expected": 3760, "meaning": "rows in wikitext-2-raw-v1/validation parquet"},
    {"id": "external_test_rows", "expected": 4358, "meaning": "rows in wikitext-2-raw-v1/test parquet"},
]

HEADER_RE = re.compile(r"^\s*=+.*=+\s*$")
SIMPLE_RE = re.compile("[a-z]+")  # only for the stripped-anchor diagnosis cross-check


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def configure_logging(verbose: bool = False) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        sys.stdout,
        level="DEBUG" if verbose else "INFO",
        format="{time:HH:mm:ss}|{level:<7}|{message}",
    )
    logger.add(str(LOGS_DIR / "run.log"), rotation="30 MB", level="DEBUG")


# ---------------------------------------------------------------------------
# Hashing helpers (deterministic, no timestamps in hashed files)
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_bytes(text: str) -> bytes:
    """Canonical bytes written to disk for a JSON payload: UTF-8 text + one trailing newline."""
    return (text + "\n").encode("utf-8")

def content_hash(items: Iterable[str]) -> str:
    """Length-prefixed sha256 over an ordered string stream.

    Per item: h.update(len(utf8).to_bytes(8, 'little')); h.update(utf8).
    Documented in data/meta.json and reproducibility.md.
    """
    h = hashlib.sha256()
    for item in items:
        b = item.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def canonical_rows_hash(rows: list[dict]) -> str:
    """Length-prefixed sha256 over canonical per-row JSON strings, rows sorted by word ascending."""
    canon = [
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for row in sorted(rows, key=lambda r: r["word"])
    ]
    return content_hash(canon)


def dumps_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def dumps_pretty(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def truncate_strings(obj: Any, limit: int = 200) -> Any:
    """Recursively truncate every string value to at most `limit` characters."""
    if isinstance(obj, str):
        return obj[:limit]
    if isinstance(obj, dict):
        return {k: truncate_strings(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [truncate_strings(v, limit) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Protocol primitives
# ---------------------------------------------------------------------------
def normalize_line(raw: str) -> str:
    return unicodedata.normalize("NFKC", raw).lower()


def extract_words(line: str) -> list[str]:
    return [w for w in WORD_RE.findall(line) if len(w) >= MIN_WORD_LENGTH]


def words_of_lines(lines: Iterable[str]) -> list[str]:
    return [w for ln in lines for w in extract_words(ln)]




def fold_id_for(word: str) -> int:
    """Deterministic 5-fold id shared across arms: blake2b(word bytes, 8) little-endian mod 5."""
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % N_FOLDS


def strip_line(line: str, strip_set: set[str]) -> str:
    """Delete every WORD_RE match with len>=2 in strip_set; keep everything else (incl. single letters)."""

    def _repl(match: re.Match[str]) -> str:
        token = match.group(0)
        return "" if len(token) >= MIN_WORD_LENGTH and token in strip_set else token

    return WORD_RE.sub(_repl, line)


def removed_token_count(line: str, strip_set: set[str]) -> int:
    return sum(
        1
        for m in WORD_RE.finditer(line)
        if len(m.group(0)) >= MIN_WORD_LENGTH and m.group(0) in strip_set
    )


def make_type_rows(
    ordered_words: list[str],
    counts: Counter,
    seen_types: set[str] | None,
) -> list[dict]:
    """Per-type rows ordered by (-count, word). `seen_types=None` omits seen_in_train (external splits)."""
    rows: list[dict] = []
    for word in ordered_words:
        cnt = int(counts[word])
        row: dict[str, Any] = {
            "word": word,
            "count": cnt,
            "length": len(word),
            "fold_id": fold_id_for(word),
        }
        if seen_types is not None:
            row["seen_in_train"] = bool(word in seen_types)
        row["in_E2"] = cnt >= 2
        row["in_E3"] = cnt >= 3
        row["in_E1"] = True
        row["log_count"] = math.log(cnt)
        rows.append(row)
    return rows


def length_histogram(seq: Iterable[str]) -> dict[str, int]:
    c = Counter(len(x) for x in seq)
    return {str(k): int(c[k]) for k in sorted(c)}


def _hist_occurrences_from_rows(rows: list[dict], subset_key: str | None = None) -> dict[str, int]:
    c = Counter()
    for row in rows:
        if subset_key is None or row[subset_key]:
            c[row["length"]] += row["count"]
    return {str(k): int(c[k]) for k in sorted(c)}


def summarize_subset(rows: list[dict], subset_key: str | None, seen_key: str | None = "seen_in_train") -> dict:
    selected = rows if subset_key is None else [r for r in rows if r[subset_key]]
    fold_counts = Counter(r["fold_id"] for r in selected)
    out: dict[str, Any] = {
        "n_types": len(selected),
        "n_occurrences_covered": int(sum(r["count"] for r in selected)),
        "fold_counts": {str(k): int(fold_counts.get(k, 0)) for k in range(N_FOLDS)},
    }
    if seen_key is not None and selected and seen_key in selected[0]:
        seen_n = sum(1 for r in selected if r[seen_key])
        out["seen_types"] = int(seen_n)
        out["seen_fraction"] = float(seen_n / len(selected))
    return out


# ---------------------------------------------------------------------------
# Parquet download, verification and loading
# ---------------------------------------------------------------------------
def _download_url_to(url: str, dest: Path, timeout: tuple[float, float] = (10.0, 300.0)) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "wt2-wordfreq-testbed/1.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)


def discover_parquet_url(kind: str) -> str | None:
    """Fallback: look up the split parquet URL from the HF tree API or the datasets-server parquet API."""
    expected_name = f"{kind}-00000-of-00001.parquet"
    try:
        resp = requests.get(
            HF_TREE_API, timeout=30, headers={"User-Agent": "wt2-wordfreq-testbed/1.0"}
        )
        resp.raise_for_status()
        for entry in resp.json():
            if str(entry.get("path", "")).endswith(expected_name):
                return f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{entry['path']}"
    except Exception as exc:  # fallback chain must not abort on one failure
        logger.warning(f"HF tree API lookup failed for {kind}: {type(exc).__name__}: {exc}")
    try:
        resp = requests.get(
            HF_PARQUET_API,
            params={"dataset": HF_DATASET},
            timeout=30,
            headers={"User-Agent": "wt2-wordfreq-testbed/1.0"},
        )
        resp.raise_for_status()
        for item in resp.json().get("parquet_files", []):
            if (
                item.get("config") == HF_CONFIG
                and item.get("split") == kind
                and item.get("url")
            ):
                return str(item["url"])
    except Exception as exc:
        logger.warning(f"datasets-server parquet lookup failed for {kind}: {type(exc).__name__}: {exc}")
    return None


def ensure_parquet(kind: str, *, allow_failure: bool = False) -> dict[str, Any] | None:
    """Download (if missing), verify PAR1 magic + byte size + pinned sha256, return provenance dict."""
    spec = PARQUET_FILES[kind]
    dest = DATASETS_DIR / spec["filename"]
    try:
        if not dest.exists():
            logger.info(f"Downloading {kind} parquet -> {dest}")
            errors: list[str] = []
            downloaded = False
            for url in [spec["url"]]:
                try:
                    _download_url_to(url, dest)
                    downloaded = True
                    break
                except Exception as exc:
                    errors.append(f"{url}: {type(exc).__name__}: {exc}")
                    logger.warning(f"Download failed for {kind} from {url}: {exc}")
            if not downloaded:
                fallback_url = discover_parquet_url(kind)
                if fallback_url and fallback_url not in [spec["url"]]:
                    logger.info(f"Fallback URL for {kind}: {fallback_url}")
                    try:
                        _download_url_to(fallback_url, dest)
                        downloaded = True
                    except Exception as exc:
                        errors.append(f"{fallback_url}: {type(exc).__name__}: {exc}")
                        logger.warning(f"Fallback download failed for {kind}: {exc}")
            if not downloaded:
                raise RuntimeError(
                    f"Could not download {kind} parquet from any source: " + " | ".join(errors)
                )
        with dest.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"PAR1":
            raise RuntimeError(f"{dest} is not a parquet file (magic={magic!r})")
        actual_bytes = dest.stat().st_size
        actual_sha = sha256_file(dest)
        if actual_bytes != spec["bytes"] or actual_sha != spec["sha256"]:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"{kind} parquet verification failed: bytes={actual_bytes} expected={spec['bytes']}; "
                f"sha256={actual_sha} expected={spec['sha256']}"
            )
        return {
            "kind": kind,
            "config_split": spec["config_split"],
            "path_relative_to_root": str(dest.relative_to(ROOT)),
            "url": spec["url"],
            "bytes": int(actual_bytes),
            "sha256": actual_sha,
            "parquet_magic": "PAR1",
        }
    except Exception as exc:
        if allow_failure:
            logger.warning(f"{kind} parquet unavailable ({type(exc).__name__}: {exc}); continuing without it")
            return {"error": f"{type(exc).__name__}: {exc}"}
        logger.error(f"{kind} parquet unavailable: {exc}")
        raise


def load_parquet_text(path: Path) -> list[str]:
    table = pq.read_table(path)
    cols = table.column_names
    if "text" in cols:
        column = table.column("text")
    elif len(cols) == 1:
        column = table.column(cols[0])
    else:
        raise ValueError(f"unexpected columns in {path}: {cols}")
    return [str(x) if x is not None else "" for x in column.to_pylist()]


def hist_types_from_rows(rows: list[dict], subset_key: str | None = None) -> dict[str, int]:
    c = Counter()
    for row in rows:
        if subset_key is None or row[subset_key]:
            c[row["length"]] += 1
    return {str(k): int(c[k]) for k in sorted(c)}


SUBSET_DEFINITIONS = {
    "E1": "count >= 1 (all held-out types)",
    "E2": "count >= 2 (primary subset)",
    "E3": "count >= 3 (sensitivity subset)",
}


def _token_diagnostics(
    norm_lines: list[str], train_words: list[str], held_words: list[str]
) -> dict[str, Any]:
    """Counts of what the word construct includes/excludes (streaming over lines; no per-token list held)."""
    n_all_matches = 0
    n_single = 0
    for ln in norm_lines:
        matches = WORD_RE.findall(ln)
        n_all_matches += len(matches)
        if matches:
            n_single += sum(1 for m in matches if len(m) < MIN_WORD_LENGTH)

    n_ws = 0
    n_digit = 0
    n_hyphen = 0
    n_nonascii_alpha = 0
    for ln in norm_lines:
        for token in ln.split():
            n_ws += 1
            if any("0" <= ch <= "9" for ch in token):
                n_digit += 1
            if "-" in token:
                n_hyphen += 1
            if any(ord(ch) > 127 and ch.isalpha() for ch in token):
                n_nonascii_alpha += 1

    total_norm_chars = sum(len(x) for x in norm_lines)
    alpha_chars = sum(sum(1 for ch in ln if ch.isalpha()) for ln in norm_lines)
    kept_chars = sum(len(w) for w in train_words) + sum(len(w) for w in held_words)
    return {
        "n_all_regex_matches": int(n_all_matches),
        "n_single_letter_tokens_dropped": int(n_single),
        "n_kept_word_occurrences_total": int(len(train_words) + len(held_words)),
        "regex_matches_minus_single_equals_kept": bool(n_all_matches - n_single == len(train_words) + len(held_words)),
        "n_total_whitespace_tokens": int(n_ws),
        "n_digit_tokens_dropped": int(n_digit),
        "n_hyphen_tokens": int(n_hyphen),
        "n_nonascii_alpha_tokens": int(n_nonascii_alpha),
        "normalized_total_chars": int(total_norm_chars),
        "normalized_alpha_chars": int(alpha_chars),
        "kept_word_chars_total": int(kept_chars),
        "char_coverage_fraction": float(kept_chars / total_norm_chars),
        "alpha_coverage_fraction": float(kept_chars / alpha_chars),
    }


def _simple_regex_diagnosis(
    train_lines: list[str], held_lines: list[str], train_words: list[str], strip_set: set[str]
) -> dict[str, Any]:
    """Cross-check: which [a-z]+ variant reproduces the plan's stripped anchors (142947 / 1147470)."""
    s_train = [m for ln in train_lines for m in SIMPLE_RE.findall(ln) if len(m) >= MIN_WORD_LENGTH]
    s_test = [m for ln in held_lines for m in SIMPLE_RE.findall(ln) if len(m) >= MIN_WORD_LENGTH]
    s_counts = Counter(s_test)
    s_S = {w for w in s_counts if s_counts[w] >= 2}
    s_retained = sum(1 for w in s_train if w not in s_S)
    s_removed = len(s_train) - s_retained
    s_train_counts = Counter(s_train)

    apostrophe_counts = {w: int(c) for w, c in sorted(Counter(w for w in train_words if "'" in w).items())}
    apostrophe_parts: dict[str, Any] = {}
    for token, cnt in apostrophe_counts.items():
        parts = []
        for part in SIMPLE_RE.findall(token):
            if len(part) >= MIN_WORD_LENGTH:
                parts.append(
                    {
                        "part": part,
                        "train_count": int(s_train_counts[part]),
                        "test_count": int(s_counts[part]),
                        "in_S_ge2": bool(s_counts[part] >= 2),
                    }
                )
        apostrophe_parts[token] = {
            "train_occurrences": cnt,
            "letter_parts_kept_by_simple_regex": parts,
            "token_in_literal_S": bool(token in strip_set),
        }

    return {
        "literal_word_regex": WORD_RE_PATTERN,
        "literal_retained": int(len([w for w in train_words if w not in strip_set])),
        "literal_removed": int(len(train_words) - len([w for w in train_words if w not in strip_set])),
        "simple_letter_regex": "[a-z]+",
        "simple_letter_regex_n_words_train": int(len(s_train)),
        "simple_letter_regex_n_words_test": int(len(s_test)),
        "simple_letter_regex_n_types": int(len(s_counts)),
        "simple_letter_regex_n_types_ge2": int(len(s_S)),
        "simple_letter_regex_n_types_ge3": int(sum(1 for v in s_counts.values() if v >= 3)),
        "simple_letter_regex_retained": int(s_retained),
        "simple_letter_regex_removed": int(s_removed),
        "apostrophe_train_tokens_not_heldout": apostrophe_parts,
        "explanation": (
            "The plan anchor '142947 retained / 1147470 removed' is exactly reproduced by the "
            "apostrophe-free regex [a-z]+ (9 fewer retained occurrences). The literal WORD_RE "
            "[a-z]+(?:'[a-z]+)? keeps 9 apostrophe-containing train occurrences (k'in, n'roll, u'll = "
            "1, 5, 3 occurrences) that are not held-out types, so they are not stripped; under [a-z]+ "
            "the letter parts in, roll, ll are E2 types (test counts 9023, 7, 14) and those 9 occurrences "
            "are stripped. Literal protocol retained = 142956, removed = 1147461."
        ),
    }


def build_split(
    norm_lines: list[str],
    train_indices: list[int],
    held_indices: list[int],
    *,
    split_id: str,
    role: str,
    with_seen: bool = True,
    is_primary: bool = False,
    raw_lines: list[str] | None = None,
) -> dict[str, Any]:
    """Build all mirrored tables for one line partition. Returns payload JSON texts, info and (primary) rows."""
    t0 = time.perf_counter()
    train_lines = [norm_lines[i] for i in train_indices]
    held_lines = [norm_lines[i] for i in held_indices]
    train_words = words_of_lines(train_lines)
    held_words = words_of_lines(held_lines)
    counts = Counter(held_words)
    ordered = sorted(counts, key=lambda w: (-counts[w], w))
    seen_types = set(train_words) if with_seen else None
    rows = make_type_rows(ordered, counts, seen_types)

    strip_set = {w for w in ordered if counts[w] >= 2}
    stripped_words = [w for w in train_words if w not in strip_set]
    stripped_lines = [strip_line(ln, strip_set) for ln in train_lines]
    retokenization_equal = words_of_lines(stripped_lines) == stripped_words
    if not retokenization_equal:
        raise AssertionError(f"{split_id}: stripping lines and filtering words disagree")
    removed_counts = [removed_token_count(ln, strip_set) for ln in train_lines]
    orig_lengths = [len(x) for x in train_lines]
    stripped_lengths = [len(x) for x in stripped_lines]
    n_removed = int(len(train_words) - len(stripped_words))
    if sum(removed_counts) != n_removed:
        raise AssertionError(f"{split_id}: removed per-line counts {sum(removed_counts)} != {n_removed}")

    strip_stats_obj = {
        "split_id": split_id,
        "dedup_note": "per-line arrays aligned to the split's train lines in split order",
        "n_lines": int(len(train_lines)),
        "orig_lengths": orig_lengths,
        "stripped_lengths": stripped_lengths,
        "removed_token_counts": removed_counts,
        "totals": {
            "orig_chars": int(sum(orig_lengths)),
            "stripped_chars": int(sum(stripped_lengths)),
            "removed_chars": int(sum(orig_lengths) - sum(stripped_lengths)),
            "orig_tokens": int(len(train_words)),
            "retained_tokens": int(len(stripped_words)),
            "removed_tokens": int(n_removed),
            "retained_token_fraction": float(len(stripped_words) / len(train_words)),
            "removed_token_fraction": float(n_removed / len(train_words)),
        },
        "definition": (
            "S = held-out types with count >= 2; per line: orig_length=len(normalized line), "
            "stripped_length=len(line after WORD_RE.sub deleting len>=2 matches in S), "
            "removed_token_counts=count of deleted matches; whitespace is not collapsed"
        ),
    }

    subsets: dict[str, Any] = {}
    for key, subset_key in [("E1", None), ("E2", "in_E2"), ("E3", "in_E3")]:
        summary = summarize_subset(rows, subset_key, "seen_in_train" if with_seen else None)
        summary["definition"] = SUBSET_DEFINITIONS[key]
        subsets[key] = summary

    seen_block: dict[str, Any] = {
        "definition": "seen_in_train = word occurs at least once in W_train (type-level, before stripping)",
    }
    if with_seen:
        for key in ["E1", "E2", "E3"]:
            seen_block[key] = {
                "n_types": subsets[key]["n_types"],
                "seen_types": subsets[key]["seen_types"],
                "fraction": subsets[key]["seen_fraction"],
            }
        e2rows = [r for r in rows if r["in_E2"]]
        occ_tot = int(sum(r["count"] for r in e2rows))
        occ_seen = int(sum(r["count"] for r in e2rows if r["seen_in_train"]))
        seen_block["E2_occurrence_weighted"] = {
            "n_occurrences": occ_tot,
            "seen_occurrences": occ_seen,
            "fraction": float(occ_seen / occ_tot),
        }
        seen_block["note"] = (
            "plan's approximate ~0.89 expectation matches E3 (0.894339), not E2 "
            "(E2 type-level seen fraction is exact 12873/15259 = 0.843633); E1 is 18825/26673 = 0.705770"
        )

    histograms = {
        "W_train_occurrences": length_histogram(train_words),
        "W_test_occurrences": length_histogram(held_words),
        "E1_types": hist_types_from_rows(rows, None),
        "E2_types": hist_types_from_rows(rows, "in_E2"),
        "E3_types": hist_types_from_rows(rows, "in_E3"),
        "stripped_train_occurrences": length_histogram(stripped_words),
        "E1_occurrences": _hist_occurrences_from_rows(rows, None),
        "E2_occurrences": _hist_occurrences_from_rows(rows, "in_E2"),
        "E3_occurrences": _hist_occurrences_from_rows(rows, "in_E3"),
    }

    info: dict[str, Any] = {
        "split_id": split_id,
        "role": role,
        "n_lines_total": int(len(norm_lines)),
        "n_train_lines": int(len(train_lines)),
        "n_held_out_lines": int(len(held_lines)),
        "n_words_train": int(len(train_words)),
        "n_words_test": int(len(held_words)),
        "n_words_total": int(len(train_words) + len(held_words)),
        "subsets": subsets,
        "seen": seen_block,
        "stripped": {
            "S_n_types": int(len(strip_set)),
            "retained": int(len(stripped_words)),
            "removed": int(n_removed),
            "retained_fraction": float(len(stripped_words) / len(train_words)),
            "removed_fraction": float(n_removed / len(train_words)),
            "distinct_types_train": int(len(set(train_words))),
            "distinct_types_retained": int(len(set(stripped_words))),
            "distinct_types_removed": int(len(set(train_words)) - len(set(stripped_words))),
            "line_totals": dict(strip_stats_obj["totals"]),
            "retokenization_equal": bool(retokenization_equal),
            "applies_to": "both tokenizer fitting and char-LM training in the experiment",
            "note": (
                "S = E2 type set only; count-1 held-out types (E1 sensitivity) are not stripped if they "
                "occur in train. stripped_train_lines preserves line structure for checks."
            ),
        },
        "length_histograms": histograms,
        "content_hashes": {
            "train_words": content_hash(train_words),
            "test_words": content_hash(held_words),
            "train_lines": content_hash(train_lines),
            "test_lines": content_hash(held_lines),
            "stripped_train_words": content_hash(stripped_words),
            "stripped_train_lines": content_hash(stripped_lines),
            "eval_types_canonical_rows": canonical_rows_hash(rows),
        },
    }

    if is_primary and raw_lines is not None:
        token_diag = _token_diagnostics(norm_lines, train_words, held_words)
        diag: dict[str, Any] = {
            "n_lines_total": int(len(norm_lines)),
            "n_empty_lines": int(sum(1 for x in raw_lines if x == "")),
            "n_whitespace_only_lines": int(sum(1 for ln in norm_lines if ln.strip() == "")),
            "n_lines_with_u2019": int(sum(1 for ln in norm_lines if "\u2019" in ln)),
            "n_u2019_chars": int(sum(ln.count("\u2019") for ln in norm_lines)),
            "n_lines_with_ascii_apostrophe": int(sum(1 for ln in norm_lines if "'" in ln)),
            "n_header_lines": int(sum(1 for ln in norm_lines if HEADER_RE.match(ln.rstrip("\n")))),
            "header_line_definition": "normalized lines matching ^\\s*=+.*=+\\s*$ after removing trailing U+000A",
            "n_apostrophe_types_E1": int(sum(1 for r in rows if "'" in r["word"])),
            "n_apostrophe_occurrences_train": int(sum(1 for w in train_words if "'" in w)),
            "n_apostrophe_occurrences_test": int(sum(1 for w in held_words if "'" in w)),
            "n_apostrophe_types_train": int(len({w for w in train_words if "'" in w})),
            "apostrophe_train_token_counts": {
                w: int(c) for w, c in sorted(Counter(w for w in train_words if "'" in w).items())
            },
            "nfkc_lower_char_delta": int(sum(len(n) for n in norm_lines) - sum(len(r) for r in raw_lines)),
            "nfkc_lower_lines_changed": int(sum(1 for r, n in zip(raw_lines, norm_lines) if len(r) != len(n))),
        }
        diag.update(token_diag)
        diag["n_distinct_train_types"] = int(len(set(train_words)))
        diag["n_distinct_stripped_types"] = int(len(set(stripped_words)))
        diag["n_distinct_heldout_types"] = int(len(rows))
        diag["word_length_histograms"] = histograms
        diag["trailing_newlines_stripped"] = False
        diag["trailing_newline_structure"] = {
            "n_nonempty_cells_ending_U000A": int(sum(1 for x in raw_lines if x != "" and x.endswith("\n"))),
            "n_nonempty_cells_not_ending_U000A": int(
                sum(1 for x in raw_lines if x != "" and not x.endswith("\n"))
            ),
            "n_empty_cells": int(sum(1 for x in raw_lines if x == "")),
            "n_cells_ending_CRLF": int(sum(1 for x in raw_lines if x.endswith("\r\n"))),
            "cells_total_chars": int(sum(len(x) for x in raw_lines)),
            "cells_total_plus_one_per_row": int(sum(len(x) + 1 for x in raw_lines)),
        }
        diag["simple_regex_diagnosis"] = _simple_regex_diagnosis(train_lines, held_lines, train_words, strip_set)
        info["diagnostics"] = diag

    payload_texts = {
        "train_words": dumps_compact(train_words),
        "test_words": dumps_compact(held_words),
        "train_lines": dumps_compact(train_lines),
        "test_lines": dumps_compact(held_lines),
        "stripped_train_words": dumps_compact(stripped_words),
        "stripped_train_lines": dumps_compact(stripped_lines),
        "stripped_train_line_stats": dumps_compact(strip_stats_obj),
    }

    eval_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": DATASET_NAME if split_id == PRIMARY_SPLIT_ID else f"{DATASET_NAME}::{split_id}",
        "split_id": split_id,
        "role": role,
        "n_types": int(len(rows)),
        "fields": (
            ["word", "count", "length", "fold_id", "seen_in_train", "in_E2", "in_E3", "in_E1", "log_count"]
            if with_seen
            else ["word", "count", "length", "fold_id", "in_E2", "in_E3", "in_E1", "log_count"]
        ),
        "field_types": {
            "word": "str",
            "count": "int",
            "length": "int",
            "fold_id": "int 0..4",
            "seen_in_train": "bool" if with_seen else None,
            "in_E2": "bool",
            "in_E3": "bool",
            "in_E1": "bool",
            "log_count": "float (natural log of count; label y = ln c)",
        },
        "label_formula": "y = log_count = math.log(count) (natural log)",
        "row_order": ROW_ORDER,
        "fold_rule": FOLD_RULE_CODE,
        "n_folds": N_FOLDS,
        "subsets": subsets,
        "seen": seen_block if with_seen else None,
    }
    payload_texts["eval_types"] = dumps_compact({"meta": eval_meta, "types": rows})

    info["build_seconds"] = float(time.perf_counter() - t0)
    return {"payload": payload_texts, "info": info, "rows": rows}


# ---------------------------------------------------------------------------
# External official validation/test splits (optional; iteration-2 external checks)
# ---------------------------------------------------------------------------
def build_external_split(
    kind: str,
    raw_lines: list[str],
    *,
    expected_rows: int,
) -> dict[str, Any]:
    """Whole official split as one partition (no 80/20); eval_types rows lack seen_in_train."""
    lines = [normalize_line(x) for x in raw_lines]
    words = words_of_lines(lines)
    counts = Counter(words)
    ordered = sorted(counts, key=lambda w: (-counts[w], w))
    rows = make_type_rows(ordered, counts, None)

    subsets: dict[str, Any] = {}
    for key, subset_key in [("E1", None), ("E2", "in_E2"), ("E3", "in_E3")]:
        summary = summarize_subset(rows, subset_key, None)
        summary["definition"] = SUBSET_DEFINITIONS[key]
        subsets[key] = summary

    info: dict[str, Any] = {
        "kind": kind,
        "split": kind,
        "role": EXTERNAL_ROLE,
        "split_id": f"official_{kind}_whole_split",
        "status": "ok",
        "n_rows": int(len(lines)),
        "expected_rows": int(expected_rows),
        "rows_match_expected": bool(len(lines) == expected_rows),
        "n_words": int(len(words)),
        "n_types": int(len(rows)),
        "n_chars_cells_sum": int(sum(len(x) for x in raw_lines)),
        "n_chars_with_line_terminators": int(sum(len(x) + 1 for x in raw_lines)),
        "normalized_total_chars": int(sum(len(x) for x in lines)),
        "nfkc_lower_char_delta": int(sum(len(n) for n in lines) - sum(len(r) for r in raw_lines)),
        "n_empty_lines": int(sum(1 for x in raw_lines if x == "")),
        "n_lines_with_u2019": int(sum(1 for ln in lines if "\u2019" in ln)),
        "subsets": subsets,
        "fold_counts_E1": subsets["E1"]["fold_counts"],
        "fold_counts_E2": subsets["E2"]["fold_counts"],
        "fold_counts_E3": subsets["E3"]["fold_counts"],
        "content_hashes": {
            "lines": content_hash(lines),
            "words": content_hash(words),
            "eval_types_canonical_rows": canonical_rows_hash(rows),
        },
    }
    eval_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": f"{DATASET_NAME}::external_{kind}",
        "split_id": f"official_{kind}_whole_split",
        "role": EXTERNAL_ROLE,
        "n_types": int(len(rows)),
        "fields": ["word", "count", "length", "fold_id", "in_E2", "in_E3", "in_E1", "log_count"],
        "field_types": {
            "word": "str",
            "count": "int",
            "length": "int",
            "fold_id": "int 0..4",
            "in_E2": "bool",
            "in_E3": "bool",
            "in_E1": "bool",
            "log_count": "float (natural log of count; label y = ln c)",
        },
        "label_formula": "y = log_count = math.log(count) (natural log)",
        "row_order": ROW_ORDER,
        "fold_rule": FOLD_RULE_CODE,
        "n_folds": N_FOLDS,
        "subsets": subsets,
        "seen": None,
        "seen_note": "official external splits carry no seen_in_train flag: they are not attached to a training partition by this dataset",
        "partition_note": "the whole official split is one partition (no 80/20 split); fold ids share the primary blake2b rule",
    }
    payload = {
        f"{kind}_lines.json": dumps_compact(lines),
        f"{kind}_words.json": dumps_compact(words),
        f"{kind}_eval_types.json": dumps_compact({"meta": eval_meta, "types": rows}),
    }
    return {"payload": payload, "info": info}


# ---------------------------------------------------------------------------
# Anchor table (plan-stated expectations vs literal-protocol observations)
# ---------------------------------------------------------------------------
def build_anchor_table(primary_info: dict[str, Any], ext_entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    diag = primary_info.get("diagnostics", {})
    tn = diag.get("trailing_newline_structure", {})
    sr = diag.get("simple_regex_diagnosis", {})
    seen = primary_info.get("seen", {})
    seen_e2 = seen.get("E2", {})
    seen_e3 = seen.get("E3", {})
    seen_e2_occ = seen.get("E2_occurrence_weighted", {})

    ext_val = ext_entries.get("validation", {})
    ext_test = ext_entries.get("test", {})
    obs: dict[str, Any] = {
        "n_rows": primary_info["n_lines_total"],
        "n_chars_sum_len_cells": tn.get("cells_total_chars"),
        "n_train_lines": primary_info["n_train_lines"],
        "n_held_out_lines": primary_info["n_held_out_lines"],
        "n_words_train": primary_info["n_words_train"],
        "n_words_test": primary_info["n_words_test"],
        "n_words_total": primary_info["n_words_total"],
        "n_types_E1": primary_info["subsets"]["E1"]["n_types"],
        "n_types_E2": primary_info["subsets"]["E2"]["n_types"],
        "n_types_E3": primary_info["subsets"]["E3"]["n_types"],
        "stripped_train_words_retained": primary_info["stripped"]["retained"],
        "stripped_train_words_removed": primary_info["stripped"]["removed"],
        "seen_fraction_E2_approx": seen_e2.get("fraction"),
        "external_validation_rows": ext_val.get("n_rows") if ext_val.get("status") == "ok" else None,
        "external_test_rows": ext_test.get("n_rows") if ext_test.get("status") == "ok" else None,
    }

    checks: list[dict[str, Any]] = []
    for spec in ANCHOR_SPECS:
        expected = spec["expected"]
        observed = obs.get(spec["id"])
        tolerance = spec.get("tolerance")
        if tolerance is not None:
            verified = observed is not None and abs(float(observed) - float(expected)) <= float(tolerance)
        else:
            verified = observed == expected
        item: dict[str, Any] = {
            "id": spec["id"],
            "expected": expected,
            "observed": observed,
            "verified": bool(verified),
            "meaning": spec["meaning"],
        }
        if tolerance is not None:
            item["tolerance"] = tolerance
        if not verified:
            if spec["id"] == "n_chars_sum_len_cells":
                alt = tn.get("cells_total_plus_one_per_row")
                item["alternate_definition"] = {
                    "definition": "sum(len(cell) + 1) over cells: one line terminator counted per row",
                    "value": alt,
                    "matches_expected": alt == expected,
                }
                item["diagnosis"] = (
                    f"sum(len(cell))={observed}; sum(len(cell)+1)={alt} matches the plan anchor. "
                    f"The parquet has {tn.get('n_empty_cells')} empty-string cells and "
                    f"{tn.get('n_nonempty_cells_ending_U000A')} non-empty cells ending U+000A "
                    f"(non-empty cells not ending U+000A: {tn.get('n_nonempty_cells_not_ending_U000A')}). "
                    "Keeping the raw cells byte-for-byte reproduces every word/type anchor; no trailing "
                    "newline was stripped."
                )
            elif spec["id"] in ("stripped_train_words_retained", "stripped_train_words_removed"):
                alt_ret = sr.get("simple_letter_regex_retained")
                alt_rem = sr.get("simple_letter_regex_removed")
                item["alternate_definition"] = {
                    "definition": f"apostrophe-free regex {sr.get('simple_letter_regex')}",
                    "retained": alt_ret,
                    "removed": alt_rem,
                    "matches_expected": (alt_ret == 142947 and alt_rem == 1147470),
                }
                item["diagnosis"] = (
                    f"literal WORD_RE {WORD_RE_PATTERN} gives retained={observed}, "
                    f"removed={obs['stripped_train_words_removed']}; apostrophe-free [a-z]+ gives "
                    f"retained={alt_ret}, removed={alt_rem}, which matches the plan anchor. The 9-token "
                    "difference is 9 train occurrences of k'in (1), n'roll (5), u'll (3): not held-out "
                    "types, kept by the literal regex; [a-z]+ splits them into in/roll/ll (E2 types) "
                    "and strips those occurrences."
                )
            elif spec["id"] == "seen_fraction_E2_approx":
                item["alternate_definition"] = {
                    "E3_seen_fraction": seen_e3.get("fraction"),
                    "E2_occurrence_weighted_seen_fraction": seen_e2_occ.get("fraction"),
                    "E2_seen_types": seen_e2.get("seen_types"),
                    "E2_n_types": seen_e2.get("n_types"),
                }
                item["diagnosis"] = (
                    f"E2 type-level seen fraction is {seen_e2.get('seen_types')}/{seen_e2.get('n_types')} "
                    f"= {observed:.6f}; the plan's ~0.89 equals the E3 seen fraction "
                    f"{seen_e3.get('seen_types')}/{seen_e3.get('n_types')} = {seen_e3.get('fraction'):.6f}. "
                    f"E2 occurrence-weighted seen fraction is "
                    f"{seen_e2_occ.get('seen_occurrences')}/{seen_e2_occ.get('n_occurrences')} = "
                    f"{seen_e2_occ.get('fraction'):.6f}. Exact E2 type-level value is recorded."
                )
            elif spec["id"].startswith("external_") and observed is None:
                key = "validation" if "validation" in spec["id"] else "test"
                item["diagnosis"] = (
                    f"external {key} split unavailable: {ext_entries.get(key, {}).get('reason', 'not fetched')}"
                )
            else:
                item["diagnosis"] = "observed value differs from the plan anchor"

        checks.append(item)

    n_verified = sum(1 for c in checks if c["verified"])
    return {
        "all_verified": bool(n_verified == len(checks)),
        "status": "verified" if n_verified == len(checks) else "partial",
        "n_verified": int(n_verified),
        "n_total": int(len(checks)),
        "checks": checks,
        "note": (
            "Anchors are plan-stated expectations. All table anchors that depend only on word "
            "extraction (rows, split line counts, word occurrences, E1/E2/E3 type counts) verify. "
            "The mismatching entries are plan-expectation conventions, not data defects; the literal "
            "protocol tables are delivered unchanged and the exact diffs are recorded here."
        ),
    }


# ---------------------------------------------------------------------------
# Assemble all deterministic JSON payloads (relpath -> exact text) + info
# ---------------------------------------------------------------------------
def build_examples(rows: list[dict]) -> list[dict]:
    return [
        {
            "input": row["word"],
            "output": str(int(row["count"])),
            "metadata_fold": int(row["fold_id"]),
            "metadata_held_out_count": int(row["count"]),
            "metadata_length": int(row["length"]),
            "metadata_seen_in_train": bool(row["seen_in_train"]),
            "metadata_in_E2": bool(row["in_E2"]),
            "metadata_in_E3": bool(row["in_E3"]),
            "metadata_in_E1": bool(row["in_E1"]),
        }
        for row in rows
    ]


def assemble_payloads(
    raw_lines: list[str],
    norm_lines: list[str],
    *,
    skip_external: bool = False,
) -> dict[str, Any]:
    """Build every deterministic output (primary, secondary, external, full/mini/preview, meta).

    Returns {"payloads": {relpath: json_text}, ...}. The only file written outside this dict is
    data/validation_report.json (it carries timings/environment and is not hashed).
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    payloads: dict[str, str] = {}
    n = len(norm_lines)
    n_train = int(SPLIT_FRACTION * n)

    # ---------------- primary split ----------------
    t0 = time.perf_counter()
    logger.info(f"Primary split: lines [0,{n_train}) train / [{n_train},{n}) held-out of {n}")
    primary = build_split(
        norm_lines,
        list(range(n_train)),
        list(range(n_train, n)),
        split_id=PRIMARY_SPLIT_ID,
        role="primary",
        with_seen=True,
        is_primary=True,
        raw_lines=raw_lines,
    )
    timings["build_primary_s"] = round(time.perf_counter() - t0, 3)
    primary_info = primary["info"]
    for name, text in primary["payload"].items():
        payloads[f"data/{name}.json"] = text
    logger.info(
        f"Primary: words train={primary_info['n_words_train']} test={primary_info['n_words_test']}; "
        f"types E1={primary_info['subsets']['E1']['n_types']} "
        f"E2={primary_info['subsets']['E2']['n_types']} E3={primary_info['subsets']['E3']['n_types']}; "
        f"stripped retained={primary_info['stripped']['retained']} "
        f"removed={primary_info['stripped']['removed']}"
    )

    # ---------------- secondary seed-1 shuffled split ----------------
    t0 = time.perf_counter()
    rng = np.random.RandomState(SECONDARY_SEED)
    perm = rng.permutation(n)
    sec_train_idx = [int(i) for i in perm[:n_train]]
    sec_test_idx = [int(i) for i in perm[n_train:]]
    logger.info("Secondary shuffled split (np.random.RandomState(1).permutation): building mirrored tables")
    secondary = build_split(
        norm_lines,
        sec_train_idx,
        sec_test_idx,
        split_id=SECONDARY_SPLIT_ID,
        role=SECONDARY_ROLE,
        with_seen=True,
    )
    timings["build_secondary_s"] = round(time.perf_counter() - t0, 3)
    sec_info = secondary["info"]
    for name, text in secondary["payload"].items():
        payloads[f"data/secondary_split/{name}.json"] = text
    payloads["data/secondary_split/train_line_indices.json"] = dumps_compact(sec_train_idx)
    payloads["data/secondary_split/test_line_indices.json"] = dumps_compact(sec_test_idx)
    sec_file_hashes = {
        rel.split("/")[-1]: sha256_bytes(file_bytes(text))
        for rel, text in payloads.items()
        if rel.startswith("data/secondary_split/")
    }
    sec_meta_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": f"{DATASET_NAME}::{SECONDARY_SPLIT_ID}",
        "split_id": SECONDARY_SPLIT_ID,
        "role": SECONDARY_ROLE,
        "independent_evidence": False,
        "note": (
            "iteration-2 robustness only; correlated with the primary split; NOT independent evidence; "
            "do not count as replication evidence"
        ),
        "rule": SECONDARY_SPLIT_RULE_CODE,
        "seed": SECONDARY_SEED,
        "n_lines_total": sec_info["n_lines_total"],
        "n_train_lines": sec_info["n_train_lines"],
        "n_held_out_lines": sec_info["n_held_out_lines"],
        "train_line_index_file": "train_line_indices.json",
        "test_line_index_file": "test_line_indices.json",
        "word_occurrences_train": sec_info["n_words_train"],
        "word_occurrences_held_out": sec_info["n_words_test"],
        "subsets": sec_info["subsets"],
        "seen": sec_info["seen"],
        "stripped": sec_info["stripped"],
        "length_histograms": sec_info["length_histograms"],
        "content_hashes": sec_info["content_hashes"],
        "hashes": {
            "files": sec_file_hashes,
            "hash_notes": "file sha256 over exact written bytes (JSON text + trailing newline); content_hash is length-prefixed sha256",
        },
    }
    payloads["data/secondary_split/meta.json"] = dumps_pretty(sec_meta_obj)
    logger.info(
        f"Secondary: words train={sec_info['n_words_train']} test={sec_info['n_words_test']}; "
        f"types E1={sec_info['subsets']['E1']['n_types']} E2={sec_info['subsets']['E2']['n_types']}; "
        f"stripped retained={sec_info['stripped']['retained']}"
    )

    # ---------------- external validation/test splits (optional) ----------------
    t0 = time.perf_counter()
    ext_entries: dict[str, dict[str, Any]] = {}
    if skip_external:
        for kind in ("validation", "test"):
            ext_entries[kind] = {
                "kind": kind,
                "split": kind,
                "role": EXTERNAL_ROLE,
                "status": "skipped",
                "reason": "--skip-external flag",
            }
        ext_status = "skipped"
        logger.info("External splits skipped (--skip-external)")
    else:
        for kind in ("validation", "test"):
            spec = PARQUET_FILES[kind]
            res = ensure_parquet(kind, allow_failure=True)
            if not isinstance(res, dict) or "error" in res:
                reason = res.get("error") if isinstance(res, dict) else "download failed"
                ext_entries[kind] = {
                    "kind": kind,
                    "split": kind,
                    "role": EXTERNAL_ROLE,
                    "status": "failed",
                    "reason": str(reason),
                }
                logger.warning(f"External {kind} unavailable: {reason}")
                continue
            raw_ext = load_parquet_text(DATASETS_DIR / spec["filename"])
            ext = build_external_split(kind, raw_ext, expected_rows=int(spec["expected_rows"]))
            ext_payload = ext["payload"]
            for fname, text in ext_payload.items():
                payloads[f"data/external/{fname}"] = text
            entry = dict(ext["info"])
            entry["source"] = {
                "dataset": HF_DATASET,
                "config": HF_CONFIG,
                "split": kind,
                "url": spec["url"],
                "bytes": spec["bytes"],
                "sha256": spec["sha256"],
                "parquet_magic": "PAR1",
                "hf_revision": HF_REVISION,
                "path_relative_to_root": res["path_relative_to_root"],
            }
            entry["files_sha256"] = {
                fname: sha256_bytes(file_bytes(text)) for fname, text in ext_payload.items()
            }
            ext_entries[kind] = entry
            logger.info(
                f"External {kind}: rows={entry['n_rows']} words={entry['n_words']} "
                f"types E1={entry['subsets']['E1']['n_types']} E2={entry['subsets']['E2']['n_types']}"
            )
        statuses = [ext_entries[k].get("status") for k in ("validation", "test")]
        ext_status = "ok" if all(s == "ok" for s in statuses) else ("partial" if any(s == "ok" for s in statuses) else "failed")
    timings["build_external_s"] = round(time.perf_counter() - t0, 3)

    ext_meta_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "role": EXTERNAL_ROLE,
        "status": ext_status,
        "note": (
            "official WikiText-2 raw v1 validation and test splits; each whole split is one partition "
            "(no 80/20 split, no seen_in_train); external check only, never the primary split"
        ),
        "splits": ext_entries,
    }
    payloads["data/external/meta.json"] = dumps_pretty(ext_meta_obj)

    # ---------------- anchor table + anchor diagnostics ----------------
    anchors_table = build_anchor_table(primary_info, ext_entries)
    pd = primary_info["diagnostics"]
    anchor_diag_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "anchor_status": anchors_table["status"],
        "all_verified": anchors_table["all_verified"],
        "n_verified": anchors_table["n_verified"],
        "n_total": anchors_table["n_total"],
        "anchors": anchors_table["checks"],
        "observed_core": {
            "n_rows": primary_info["n_lines_total"],
            "rows_char_sum_len_cells": pd["trailing_newline_structure"]["cells_total_chars"],
            "rows_char_sum_plus_one_per_row": pd["trailing_newline_structure"]["cells_total_plus_one_per_row"],
            "n_train": primary_info["n_train_lines"],
            "n_held_out": primary_info["n_held_out_lines"],
            "n_words_train": primary_info["n_words_train"],
            "n_words_test": primary_info["n_words_test"],
            "n_types_E1": primary_info["subsets"]["E1"]["n_types"],
            "n_types_E2": primary_info["subsets"]["E2"]["n_types"],
            "n_types_E3": primary_info["subsets"]["E3"]["n_types"],
            "stripped_retained": primary_info["stripped"]["retained"],
            "stripped_removed": primary_info["stripped"]["removed"],
        },
        "counts": {
            "n_lines_with_u2019": pd["n_lines_with_u2019"],
            "n_single_letter_tokens_dropped": pd["n_single_letter_tokens_dropped"],
            "n_digit_tokens_dropped": pd["n_digit_tokens_dropped"],
            "n_empty_lines": pd["n_empty_lines"],
            "n_header_lines": pd["n_header_lines"],
            "n_apostrophe_types_E1": pd["n_apostrophe_types_E1"],
            "n_apostrophe_occurrences_train": pd["n_apostrophe_occurrences_train"],
        },
        "simple_regex_diagnosis": pd["simple_regex_diagnosis"],
        "trailing_newline_structure": pd["trailing_newline_structure"],
        "note": anchors_table["note"],
    }
    payloads["data/anchor_diagnostics.json"] = dumps_pretty(anchor_diag_obj)

    # ---------------- blocks shared by full_data_out metadata and meta.json ----------------
    tn = pd["trailing_newline_structure"]
    source_block = {
        "dataset": HF_DATASET,
        "config": HF_CONFIG,
        "split": "train",
        "url": PARQUET_FILES["train"]["url"],
        "bytes": int(PARQUET_FILES["train"]["bytes"]),
        "sha256": PARQUET_FILES["train"]["sha256"],
        "parquet_magic": "PAR1",
        "hf_revision": HF_REVISION,
        "hf_revision_note": HF_REVISION_NOTE,
        "n_rows": primary_info["n_lines_total"],
        "n_chars": int(tn["cells_total_plus_one_per_row"]),
        "n_chars_definition": (
            "sum(len(cell) + 1) over raw text cells: one line terminator counted per row; "
            "equals the plan anchor 10,929,708"
        ),
        "n_chars_cells_sum": int(tn["cells_total_chars"]),
        "n_chars_note": (
            "parquet cells sum to n_chars_cells_sum; adding one per row gives the plan anchor n_chars; "
            "the literal protocol uses the cells as stored (no trailing newline stripped)"
        ),
        "license": LICENSE,
        "license_note": LICENSE_NOTE,
        "citation": CITATION,
        "paper_url": PAPER_URL,
        "hf_downloads_at_screening": HF_DOWNLOADS_AT_SCREENING,
        "hf_likes_at_screening": HF_LIKES_AT_SCREENING,
    }
    norm_block = {
        "rule": NORMALIZATION_RULE,
        "word_regex": WORD_RE_PATTERN,
        "word_regex_note": (
            "ASCII apostrophe U+0027 only; regex has no backslash; NFKC leaves U+2019 intact so "
            "curly-apostrophe contractions split (t is length 1 and dropped)"
        ),
        "min_length": MIN_WORD_LENGTH,
        "length_definition": LENGTH_DEFINITION,
        "per_line_extraction": True,
        "per_line_extraction_note": (
            "[a-z] cannot cross U+000A; per-line and newline-joined extraction give the same token order"
        ),
        "trailing_newlines_stripped": False,
        "trailing_newlines_note": (
            "cells kept byte-for-byte except NFKC/lower; non-empty cells end with U+000A which is "
            "preserved; empty cells stay ''"
        ),
        "nfkc_lower_char_delta": int(pd["nfkc_lower_char_delta"]),
        "nfkc_lower_lines_changed": int(pd["nfkc_lower_lines_changed"]),
    }
    primary_split_block = {
        "split_id": PRIMARY_SPLIT_ID,
        "role": "primary",
        "rule": SPLIT_RULE_CODE,
        "n_lines_total": primary_info["n_lines_total"],
        "n_train_lines": primary_info["n_train_lines"],
        "n_held_out_lines": primary_info["n_held_out_lines"],
        "train_line_index_range": [0, n_train],
        "held_out_line_index_range": [n_train, n],
        "line_partition_disjoint_and_covering": True,
        "word_occurrences_train": primary_info["n_words_train"],
        "word_occurrences_held_out": primary_info["n_words_test"],
        "word_occurrences_total": primary_info["n_words_total"],
    }
    eval_block = {
        "label_formula": "y = ln c; log_count = math.log(count) (natural log)",
        "row_order": ROW_ORDER,
        "fold_rule": FOLD_RULE_CODE,
        "n_folds": N_FOLDS,
        "seen_definition": primary_info["seen"]["definition"],
        "fields_eval_types": [
            "word", "count", "length", "fold_id", "seen_in_train", "in_E2", "in_E3", "in_E1", "log_count"
        ],
        "row_count": primary_info["subsets"]["E1"]["n_types"],
        "subsets": primary_info["subsets"],
        "seen": primary_info["seen"],
        "fold_counts_E1": primary_info["subsets"]["E1"]["fold_counts"],
        "fold_counts_E2": primary_info["subsets"]["E2"]["fold_counts"],
        "fold_counts_E3": primary_info["subsets"]["E3"]["fold_counts"],
    }
    stripped = primary_info["stripped"]
    mode_b_block = {
        "S_definition": "held-out types with count >= 2 (the E2 type set)",
        "S_n_types": stripped["S_n_types"],
        "stripped_train_words_retained": stripped["retained"],
        "stripped_train_words_removed": stripped["removed"],
        "retained_fraction": stripped["retained_fraction"],
        "removed_fraction": stripped["removed_fraction"],
        "distinct_types_train": stripped["distinct_types_train"],
        "distinct_types_retained": stripped["distinct_types_retained"],
        "distinct_types_removed": stripped["distinct_types_removed"],
        "line_totals": stripped["line_totals"],
        "retokenization_equal": stripped["retokenization_equal"],
        "applies_to": stripped["applies_to"],
        "note": stripped["note"],
    }
    secondary_summary = {
        "role": SECONDARY_ROLE,
        "independent_evidence": False,
        "path": "data/secondary_split/",
        "split_id": SECONDARY_SPLIT_ID,
        "rule": SECONDARY_SPLIT_RULE_CODE,
        "n_lines_total": sec_info["n_lines_total"],
        "n_train_lines": sec_info["n_train_lines"],
        "n_held_out_lines": sec_info["n_held_out_lines"],
        "word_occurrences_train": sec_info["n_words_train"],
        "word_occurrences_held_out": sec_info["n_words_test"],
        "n_types": {key: sec_info["subsets"][key]["n_types"] for key in ("E1", "E2", "E3")},
        "seen_fraction_E2": sec_info["seen"]["E2"]["fraction"],
        "stripped_retained": sec_info["stripped"]["retained"],
        "stripped_removed": sec_info["stripped"]["removed"],
        "note": "correlated with primary; NOT independent evidence; iteration-2 robustness only",
    }
    ext_splits_summary: dict[str, Any] = {}
    for kind in ("validation", "test"):
        entry = ext_entries.get(kind, {})
        if entry.get("status") == "ok":
            ext_splits_summary[kind] = {
                "status": "ok",
                "split": kind,
                "n_rows": entry["n_rows"],
                "n_words": entry["n_words"],
                "n_types": entry["n_types"],
                "subsets": {
                    key: {
                        "n_types": entry["subsets"][key]["n_types"],
                        "n_occurrences_covered": entry["subsets"][key]["n_occurrences_covered"],
                    }
                    for key in ("E1", "E2", "E3")
                },
                "fold_counts_E1": entry["fold_counts_E1"],
                "fold_counts_E2": entry["fold_counts_E2"],
                "files_sha256": entry["files_sha256"],
            }
        else:
            ext_splits_summary[kind] = {
                "status": entry.get("status", "failed"),
                "reason": entry.get("reason"),
            }
    external_block = {
        "role": EXTERNAL_ROLE,
        "meta_file": "data/external/meta.json",
        "status": ext_status,
        "splits": ext_splits_summary,
        "note": (
            "official WikiText-2 raw v1 validation/test splits; whole split per partition; no 80/20; "
            "not used for primary claims; status is ok only when both splits verified"
        ),
    }

    # ---------------- hash blocks ----------------
    data_files_sha = {
        rel: sha256_bytes(file_bytes(text))
        for rel, text in payloads.items()
        if rel.startswith("data/")
    }
    content_hashes_primary = primary_info["content_hashes"]
    canonical_primary = content_hashes_primary["eval_types_canonical_rows"]

    # ---------------- full / mini / preview outputs (schema: exp_sel_data_out) ----------------
    examples = build_examples(primary["rows"])

    full_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": DATASET_NAME,
        "source": source_block,
        "normalization": norm_block,
        "word_regex": WORD_RE_PATTERN,
        "min_word_length": MIN_WORD_LENGTH,
        "length_definition": LENGTH_DEFINITION,
        "split_rule": {
            "split_id": PRIMARY_SPLIT_ID,
            "rule": SPLIT_RULE_CODE,
            "n_lines_total": primary_info["n_lines_total"],
            "n_train": primary_info["n_train_lines"],
            "n_held_out": primary_info["n_held_out_lines"],
            "train_line_index_range": [0, n_train],
            "held_out_line_index_range": [n_train, n],
        },
        "fold_rule": FOLD_RULE_CODE,
        "n_folds": N_FOLDS,
        "label_formula": LABEL_FORMULA,
        "subsets": {
            key: {
                "definition": primary_info["subsets"][key]["definition"],
                "n_types": primary_info["subsets"][key]["n_types"],
                "n_occurrences_covered": primary_info["subsets"][key]["n_occurrences_covered"],
                "primary_subset": bool(key == "E2"),
            }
            for key in ("E1", "E2", "E3")
        },
        "occurrence_counts": {
            "W_train": primary_info["n_words_train"],
            "W_test": primary_info["n_words_test"],
            "total": primary_info["n_words_total"],
        },
        "stripped_counts": {
            "S_n_types": stripped["S_n_types"],
            "stripped_train_words_retained": stripped["retained"],
            "stripped_train_words_removed": stripped["removed"],
            "retained_fraction": stripped["retained_fraction"],
            "removed_fraction": stripped["removed_fraction"],
            "retokenization_equal": stripped["retokenization_equal"],
            "applies_to": stripped["applies_to"],
        },
        "row_order": ROW_ORDER,
        "output_convention": OUTPUT_CONVENTION,
        "secondary_split": secondary_summary,
        "hashes": {
            "data_files": data_files_sha,
            "content": content_hashes_primary,
            "eval_types_canonical_rows": canonical_primary,
            "hash_notes": (
                "data_files are sha256 of exact written bytes (JSON text + trailing newline); content "
                "hashes are length-prefixed sha256; eval_types_canonical_rows is content_hash over "
                "canonical per-row JSON strings sorted by word ascending; full/mini/preview are omitted "
                "to avoid self-reference"
            ),
        },
    }
    full_obj = {
        "metadata": full_meta,
        "datasets": [{"dataset": DATASET_NAME, "examples": examples}],
    }
    payloads["full_data_out.json"] = dumps_pretty(full_obj)

    mini_examples = examples[:3]
    mini_obj = {
        "metadata": {
            "variant": "mini",
            "n_examples": len(mini_examples),
            "protocol_version": PROTOCOL_VERSION,
            "split_id": PRIMARY_SPLIT_ID,
        },
        "datasets": [{"dataset": DATASET_NAME, "examples": mini_examples}],
    }
    payloads["mini_data_out.json"] = dumps_pretty(mini_obj)

    preview_examples = truncate_strings(examples[:10], 200)
    preview_obj = {
        "metadata": {
            "variant": "preview",
            "n_examples": len(preview_examples),
            "protocol_version": PROTOCOL_VERSION,
            "split_id": PRIMARY_SPLIT_ID,
        },
        "datasets": [{"dataset": DATASET_NAME, "examples": preview_examples}],
    }
    payloads["preview_data_out.json"] = dumps_pretty(preview_obj)

    # ---------------- main meta.json (hashes exclude meta itself + validation_report) ----------------
    all_files_sha = {
        rel: sha256_bytes(file_bytes(text)) for rel, text in payloads.items()
    }
    meta_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": DATASET_NAME,
        "source": source_block,
        "normalization": norm_block,
        "word_regex": WORD_RE_PATTERN,
        "min_word_length": MIN_WORD_LENGTH,
        "length_definition": LENGTH_DEFINITION,
        "primary_split": primary_split_block,
        "split_rule": SPLIT_RULE_CODE,
        "fold_rule": FOLD_RULE_CODE,
        "n_folds": N_FOLDS,
        "label_formula": LABEL_FORMULA,
        "eval_types": eval_block,
        "mode_b": mode_b_block,
        "secondary_split": secondary_summary,
        "external": external_block,
        "diagnostics": pd,
        "anchors_verified": anchors_table["all_verified"],
        "anchors": anchors_table,
        "row_order": ROW_ORDER,
        "output_convention": OUTPUT_CONVENTION,
        "hashes": {
            "files": all_files_sha,
            "content": content_hashes_primary,
            "eval_types_canonical_rows": canonical_primary,
            "hash_definition": {
                "file_sha256": "sha256 of exact written bytes: UTF-8 JSON text plus one trailing newline",
                "content_hash": (
                    "length-prefixed sha256 over an ordered string stream: for each item, "
                    "h.update(len(utf8).to_bytes(8,'little')); h.update(utf8)"
                ),
                "canonical_rows_hash": (
                    "content_hash over canonical per-row JSON strings (sort_keys=True, compact "
                    "separators ',', ':'), rows sorted by word ascending"
                ),
                "excluded_files": [
                    "data/meta.json (self-referential)",
                    "data/validation_report.json (carries timings/environment, not hashed)",
                ],
            },
        },
        "determinism": {
            "recorded_in": "data/validation_report.json",
            "flag": "--determinism-check",
            "note": "in-process rebuild from the parquet compared byte-wise to the written files; an external rerun of data.py compares whole-file sha256",
        },
        "reproducibility": {
            "script": "data.py",
            "how_to_run": "uv run data.py",
            "docs": "reproducibility.md",
        },
    }
    payloads["data/meta.json"] = dumps_pretty(meta_obj)

    # free large temporaries held by build results (payload texts are shared with `payloads`)
    primary.pop("payload", None)
    primary.pop("rows", None)
    secondary.pop("payload", None)
    secondary.pop("rows", None)

    timings["assemble_total_s"] = round(time.perf_counter() - t_start, 3)
    return {
        "payloads": payloads,
        "primary_info": primary_info,
        "secondary_info": sec_info,
        "ext_entries": ext_entries,
        "anchors": anchors_table,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def write_payloads(payloads: dict[str, str]) -> dict[str, str]:
    """Write relpath -> text (UTF-8 bytes + one trailing newline) under ROOT; return rel -> sha256."""
    hashes: dict[str, str] = {}
    for rel, text in sorted(payloads.items()):
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = file_bytes(text)
        path.write_bytes(data)
        hashes[rel] = sha256_bytes(data)
    logger.info(f"Wrote {len(payloads)} payload files")
    return hashes


# ---------------------------------------------------------------------------
# Independent validation: re-reads written files from disk
# ---------------------------------------------------------------------------
class _Checker:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def check(self, ident: str, condition: bool, detail: str = "") -> bool:
        ok = bool(condition)
        self.items.append({"id": ident, "passed": ok, "detail": detail})
        if not ok:
            logger.error(f"VALIDATION FAILED [{ident}] {detail}")
        return ok

    @property
    def n_failed(self) -> int:
        return sum(1 for it in self.items if not it["passed"])


def _load_json(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _environment() -> dict[str, Any]:
    pkgs: dict[str, str] = {}
    for name in ["numpy", "pyarrow", "pandas", "requests", "loguru"]:
        try:
            pkgs[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            pkgs[name] = "missing"
    return {
        "python": platform.python_version(),
        "python_full": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": pkgs,
        "run_via": "uv run data.py (uv venv .venv --python=3.12; uv sync)",
    }


def _preview_strings_ok(obj: Any, limit: int = 200) -> bool:
    if isinstance(obj, str):
        return len(obj) <= limit
    if isinstance(obj, dict):
        return all(_preview_strings_ok(v, limit) for v in obj.values())
    if isinstance(obj, list):
        return all(_preview_strings_ok(v, limit) for v in obj)
    return True


def validate_outputs(
    *,
    mode: str = "build",
    timings: dict[str, float] | None = None,
    determinism: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-read every written artifact from disk and assert the protocol, counts, flags, folds, hashes."""
    t_start = time.perf_counter()
    ck = _Checker()

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} missing; run data.py first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ck.check("meta.protocol_version", meta.get("protocol_version") == PROTOCOL_VERSION, str(meta.get("protocol_version")))

    # ---- source parquet: verify and rebuild normalized lines ----
    train_spec = PARQUET_FILES["train"]
    train_path = DATASETS_DIR / train_spec["filename"]
    exists = train_path.exists()
    ck.check("parquet.train_exists", exists, str(train_path))
    if not exists:
        raise FileNotFoundError(f"{train_path} missing; cannot validate against source")
    ck.check("parquet.train_sha256", sha256_file(train_path) == train_spec["sha256"], sha256_file(train_path))
    ck.check("parquet.train_bytes", train_path.stat().st_size == train_spec["bytes"], str(train_path.stat().st_size))
    ck.check("parquet.train_magic_PAR1", train_path.open("rb").read(4) == b"PAR1", "PAR1")
    raw_lines = load_parquet_text(train_path)
    ck.check("parquet.train_rows_36718", len(raw_lines) == 36718, f"n={len(raw_lines)}")
    norm_lines = [normalize_line(x) for x in raw_lines]
    n = len(norm_lines)
    n_train = int(SPLIT_FRACTION * n)
    ck.check("parquet.n_train_split_boundary", n == 36718 and n_train == 29374, f"n={n} n_train={n_train}")

    # ---- raw line structure / char anchors ----
    cells_sum = int(sum(len(x) for x in raw_lines))
    ck.check("raw.cells_char_sum_matches_meta", cells_sum == meta["source"]["n_chars_cells_sum"], f"{cells_sum}")
    ck.check("raw.char_anchor_identity", cells_sum + len(raw_lines) == meta["source"]["n_chars"], f"{cells_sum}+{len(raw_lines)}")
    tn = meta["diagnostics"]["trailing_newline_structure"]
    ck.check("raw.n_empty_cells_matches_meta", sum(1 for x in raw_lines if x == "") == tn["n_empty_cells"], str(tn["n_empty_cells"]))
    ck.check(
        "raw.nonempty_cells_all_end_U000A",
        sum(1 for x in raw_lines if x != "" and x.endswith("\n")) == tn["n_nonempty_cells_ending_U000A"]
        and tn["n_nonempty_cells_not_ending_U000A"] == 0,
        f"{tn['n_nonempty_cells_ending_U000A']}/{tn['n_nonempty_cells_not_ending_U000A']}",
    )
    ck.check("raw.cells_plus_anchor", tn["cells_total_plus_one_per_row"] == meta["source"]["n_chars"], str(tn["cells_total_plus_one_per_row"]))
    ck.check("raw.nfkc_lower_delta_matches_meta", int(sum(len(x) for x in norm_lines) - cells_sum) == meta["normalization"]["nfkc_lower_char_delta"], str(meta["normalization"]["nfkc_lower_char_delta"]))
    ck.check("raw.diagnostics_empty_lines", sum(1 for x in raw_lines if x == "") == meta["diagnostics"]["n_empty_lines"], str(meta["diagnostics"]["n_empty_lines"]))
    ck.check("raw.diagnostics_u2019_lines", sum(1 for ln in norm_lines if "\u2019" in ln) == meta["diagnostics"]["n_lines_with_u2019"], str(meta["diagnostics"]["n_lines_with_u2019"]))
    ck.check("raw.diagnostics_header_lines", sum(1 for ln in norm_lines if HEADER_RE.match(ln.rstrip("\n"))) == meta["diagnostics"]["n_header_lines"], str(meta["diagnostics"]["n_header_lines"]))

    # ---- primary tables on disk ----
    train_lines = _load_json("data/train_lines.json")
    test_lines = _load_json("data/test_lines.json")
    train_words = _load_json("data/train_words.json")
    test_words = _load_json("data/test_words.json")
    eval_obj = _load_json("data/eval_types.json")
    eval_meta = eval_obj["meta"]
    rows = eval_obj["types"]

    ck.check("primary.train_lines_count_29374", len(train_lines) == 29374, str(len(train_lines)))
    ck.check("primary.test_lines_count_7344", len(test_lines) == 7344, str(len(test_lines)))
    ck.check("primary.train_lines_equal_rebuilt", train_lines == norm_lines[:n_train], "list equality against rebuilt normalized train lines")
    ck.check("primary.test_lines_equal_rebuilt", test_lines == norm_lines[n_train:], "list equality against rebuilt normalized held-out lines")
    ck.check("primary.line_partition_disjoint_covering", len(train_lines) + len(test_lines) == n, f"{len(train_lines)}+{len(test_lines)}=={n}")

    ck.check("primary.train_words_count_1290417", len(train_words) == 1290417, str(len(train_words)))
    ck.check("primary.test_words_count_337974", len(test_words) == 337974, str(len(test_words)))
    rebuilt_train_words = words_of_lines(train_lines)
    rebuilt_test_words = words_of_lines(test_lines)
    ck.check("primary.train_words_equal_extract", train_words == rebuilt_train_words, "re-extraction from train_lines.json")
    ck.check("primary.test_words_equal_extract", test_words == rebuilt_test_words, "re-extraction from test_lines.json")
    ck.check("primary.occurrence_total_1628391", len(train_words) + len(test_words) == 1628391, str(len(train_words) + len(test_words)))

    counts = Counter(test_words)
    ck.check("eval_types.n_types_26673", len(rows) == 26673, str(len(rows)))
    ck.check("eval_types.n_types_E2_15259", sum(1 for r in rows if r["in_E2"]) == 15259, str(sum(1 for r in rows if r["in_E2"])))
    ck.check("eval_types.n_types_E3_11111", sum(1 for r in rows if r["in_E3"]) == 11111, str(sum(1 for r in rows if r["in_E3"])))
    ck.check("eval_types.words_equal_counter_keys", len({r["word"] for r in rows}) == len(rows) == len(counts), f"rows={len(rows)} distinct={len({r['word'] for r in rows})} counter={len(counts)}")
    bad_counts = [r["word"] for r in rows if counts.get(r["word"]) != r["count"]][:10]
    ck.check("eval_types.counts_match_recount_from_test_words", not bad_counts, f"mismatches={bad_counts}")
    ck.check("eval_types.total_count_equals_test_words", sum(r["count"] for r in rows) == len(test_words), str(sum(r["count"] for r in rows)))
    ck.check("eval_types.order_desc_count_word_asc", rows == sorted(rows, key=lambda r: (-r["count"], r["word"])), "order check")
    ck.check("eval_types.expected_fields", all(set(r.keys()) == {"word", "count", "length", "fold_id", "seen_in_train", "in_E2", "in_E3", "in_E1", "log_count"} for r in rows), "9 fields")

    bad_fmt = [r["word"] for r in rows if len(r["word"]) < 2 or WORD_RE.fullmatch(r["word"]) is None][:10]
    ck.check("eval_types.word_min_len2_fullmatch_regex", not bad_fmt, f"bad={bad_fmt}")
    bad_types = [
        r["word"] for r in rows
        if not isinstance(r["word"], str) or not isinstance(r["count"], int) or isinstance(r["count"], bool)
        or not isinstance(r["length"], int) or not isinstance(r["fold_id"], int)
        or not isinstance(r["seen_in_train"], bool) or not isinstance(r["in_E2"], bool)
        or not isinstance(r["in_E3"], bool) or not isinstance(r["in_E1"], bool)
        or not isinstance(r["log_count"], float)
    ][:10]
    ck.check("eval_types.field_types_no_null_nan", not bad_types, f"bad={bad_types}")
    ck.check("eval_types.length_equals_len_word", all(r["length"] == len(r["word"]) for r in rows), "len check")
    ck.check("eval_types.fold_ids_recompute", all(r["fold_id"] == fold_id_for(r["word"]) for r in rows), "blake2b recompute")
    ck.check("eval_types.fold_ids_in_0_4", all(0 <= r["fold_id"] < N_FOLDS for r in rows), "range check")
    bad_flags = [r["word"] for r in rows if r["in_E2"] != (r["count"] >= 2) or r["in_E3"] != (r["count"] >= 3) or r["in_E1"] is not True][:10]
    ck.check("eval_types.flags_match_counts", not bad_flags, f"bad={bad_flags}")
    ck.check("eval_types.log_count_equals_ln_count", all(r["log_count"] == math.log(r["count"]) for r in rows), "ln check")
    seen_set = set(train_words)
    bad_seen = [r["word"] for r in rows if r["seen_in_train"] != (r["word"] in seen_set)][:10]
    ck.check("eval_types.seen_in_train_recompute", not bad_seen, f"bad={bad_seen}")
    seen_e1 = sum(1 for r in rows if r["seen_in_train"])
    seen_e2 = sum(1 for r in rows if r["in_E2"] and r["seen_in_train"])
    seen_e3 = sum(1 for r in rows if r["in_E3"] and r["seen_in_train"])
    seen_block = meta["eval_types"]["seen"]
    ck.check(
        "eval_types.seen_counts_match_meta",
        seen_block["E1"]["seen_types"] == seen_e1 == 18825
        and seen_block["E2"]["seen_types"] == seen_e2 == 12873
        and seen_block["E3"]["seen_types"] == seen_e3 == 9937
        and seen_block["E2"]["n_types"] == 15259,
        f"E1={seen_e1} E2={seen_e2} E3={seen_e3}",
    )
    ck.check(
        "eval_types.seen_fraction_E2_exact",
        seen_block["E2"]["fraction"] == seen_e2 / 15259,
        f"{seen_block['E2']['fraction']} vs {seen_e2 / 15259}",
    )
    ck.check(
        "eval_types.subsets_occurrence_covered",
        meta["eval_types"]["subsets"]["E1"]["n_occurrences_covered"] == 337974
        and meta["eval_types"]["subsets"]["E2"]["n_occurrences_covered"] == 326560
        and meta["eval_types"]["subsets"]["E3"]["n_occurrences_covered"] == 318264
        and sum(r["count"] for r in rows if r["in_E2"]) == 326560
        and sum(r["count"] for r in rows if r["in_E3"]) == 318264,
        "occurrence coverage",
    )
    fc_e1 = {str(k): v for k, v in Counter(r["fold_id"] for r in rows).items()}
    fc_e2 = {str(k): v for k, v in Counter(r["fold_id"] for r in rows if r["in_E2"]).items()}
    fc_e3 = {str(k): v for k, v in Counter(r["fold_id"] for r in rows if r["in_E3"]).items()}
    ck.check("eval_types.fold_counts_E1_match_meta", fc_e1 == meta["eval_types"]["fold_counts_E1"], str(fc_e1))
    ck.check("eval_types.fold_counts_E2_match_meta", fc_e2 == meta["eval_types"]["fold_counts_E2"], str(fc_e2))
    ck.check("eval_types.fold_counts_E3_match_meta", fc_e3 == meta["eval_types"]["fold_counts_E3"], str(fc_e3))
    ck.check("eval_types.eval_meta_counts", eval_meta["n_types"] == 26673 and eval_meta["role"] == "primary", str(eval_meta.get("role")))

    # ---- mode b: E2 type-stripped stream ----
    strip_set = {r["word"] for r in rows if r["in_E2"]}
    expected_sw = [w for w in train_words if w not in strip_set]
    stripped_words = _load_json("data/stripped_train_words.json")
    stripped_lines = _load_json("data/stripped_train_lines.json")
    strip_stats = _load_json("data/stripped_train_line_stats.json")

    ck.check("mode_b.stripped_words_retained_142956", len(stripped_words) == len(expected_sw) == 142956, f"{len(stripped_words)}")
    ck.check("mode_b.stripped_words_equal_filter", stripped_words == expected_sw, "W_train filter by E2 type set")
    ck.check("mode_b.stripped_removed_1147461", len(train_words) - len(stripped_words) == 1147461, f"{len(train_words) - len(stripped_words)}")
    ck.check("mode_b.stripped_lines_count", len(stripped_lines) == 29374, str(len(stripped_lines)))
    rebuilt_stripped_lines = [strip_line(ln, strip_set) for ln in train_lines]
    ck.check("mode_b.stripped_lines_equal_WORD_RE_sub_rebuild", stripped_lines == rebuilt_stripped_lines, "WORD_RE.sub rebuild")
    ck.check("mode_b.stripped_retokenization_equal", words_of_lines(stripped_lines) == stripped_words, "re-tokenized stripped lines == stripped words")
    ck.check("mode_b.stats_array_lengths", len(strip_stats["orig_lengths"]) == len(strip_stats["stripped_lengths"]) == len(strip_stats["removed_token_counts"]) == 29374, "arrays")
    ck.check("mode_b.orig_lengths_match", strip_stats["orig_lengths"] == [len(x) for x in train_lines], "orig lengths")
    ck.check("mode_b.stripped_lengths_match", strip_stats["stripped_lengths"] == [len(x) for x in stripped_lines], "stripped lengths")
    rebuilt_removed_counts = [removed_token_count(ln, strip_set) for ln in train_lines]
    ck.check("mode_b.removed_token_counts_match", strip_stats["removed_token_counts"] == rebuilt_removed_counts, "removed counts")
    ck.check("mode_b.removed_token_counts_sum", sum(strip_stats["removed_token_counts"]) == 1147461, str(sum(strip_stats["removed_token_counts"])))
    tot = strip_stats["totals"]
    ck.check(
        "mode_b.stats_totals_match",
        tot["orig_chars"] == sum(strip_stats["orig_lengths"])
        and tot["stripped_chars"] == sum(strip_stats["stripped_lengths"])
        and tot["orig_tokens"] == 1290417
        and tot["retained_tokens"] == 142956
        and tot["removed_tokens"] == 1147461,
        str(tot),
    )
    ck.check("mode_b.meta_block_matches", meta["mode_b"]["stripped_train_words_retained"] == 142956 and meta["mode_b"]["stripped_train_words_removed"] == 1147461 and meta["mode_b"]["retokenization_equal"] is True and meta["mode_b"]["S_n_types"] == 15259)
    ck.check("mode_b.stripped_anchor_mismatch_recorded", any(c["id"] == "stripped_train_words_retained" and not c["verified"] for c in meta["anchors"]["checks"]), "plan anchor 142947 is recorded as unverified with diagnosis")

    # ---- secondary seed-1 shuffled split ----
    sec_train_idx = _load_json("data/secondary_split/train_line_indices.json")
    sec_test_idx = _load_json("data/secondary_split/test_line_indices.json")
    sec_train_lines = _load_json("data/secondary_split/train_lines.json")
    sec_test_lines = _load_json("data/secondary_split/test_lines.json")
    sec_train_words = _load_json("data/secondary_split/train_words.json")
    sec_test_words = _load_json("data/secondary_split/test_words.json")
    sec_eval_obj = _load_json("data/secondary_split/eval_types.json")
    sec_rows = sec_eval_obj["types"]
    sec_meta = _load_json("data/secondary_split/meta.json")
    sec_sw = _load_json("data/secondary_split/stripped_train_words.json")
    sec_sl = _load_json("data/secondary_split/stripped_train_lines.json")

    perm = np.random.RandomState(SECONDARY_SEED).permutation(n)
    exp_sec_train_idx = [int(i) for i in perm[:n_train]]
    exp_sec_test_idx = [int(i) for i in perm[n_train:]]
    ck.check("secondary.indices_lengths", len(sec_train_idx) == 29374 and len(sec_test_idx) == 7344, "lengths")
    ck.check("secondary.indices_match_seed1_permutation", sec_train_idx == exp_sec_train_idx and sec_test_idx == exp_sec_test_idx, "np.random.RandomState(1).permutation split")
    union = set(sec_train_idx) | set(sec_test_idx)
    ck.check("secondary.indices_disjoint", len(set(sec_train_idx) & set(sec_test_idx)) == 0, "disjoint")
    ck.check("secondary.indices_cover_all_rows", len(union) == n and union == set(range(n)), f"{len(union)}=={n}")
    ck.check("secondary.train_lines_equal", sec_train_lines == [norm_lines[i] for i in sec_train_idx], "train lines vs indices")
    ck.check("secondary.test_lines_equal", sec_test_lines == [norm_lines[i] for i in sec_test_idx], "test lines vs indices")
    ck.check("secondary.train_lines_count", len(sec_train_lines) == 29374 and len(sec_test_lines) == 7344, "counts")
    ck.check("secondary.train_words_count_1299293", len(sec_train_words) == 1299293, str(len(sec_train_words)))
    ck.check("secondary.test_words_count_329098", len(sec_test_words) == 329098, str(len(sec_test_words)))
    ck.check("secondary.train_words_equal_extract", sec_train_words == words_of_lines(sec_train_lines), "extract train")
    ck.check("secondary.test_words_equal_extract", sec_test_words == words_of_lines(sec_test_lines), "extract test")
    sec_counts = Counter(sec_test_words)
    ck.check("secondary.eval_keys_equal_counter", len({r["word"] for r in sec_rows}) == len(sec_rows) == len(sec_counts), "keys")
    ck.check("secondary.eval_counts_match", not [r["word"] for r in sec_rows if sec_counts.get(r["word"]) != r["count"]][:10], "counts")
    ck.check("secondary.eval_order", sec_rows == sorted(sec_rows, key=lambda r: (-r["count"], r["word"])), "order")
    ck.check("secondary.eval_len_29261_15790_11262", len(sec_rows) == 29261 and sum(1 for r in sec_rows if r["in_E2"]) == 15790 and sum(1 for r in sec_rows if r["in_E3"]) == 11262, "subset counts")
    ck.check("secondary.eval_fold_recompute", all(r["fold_id"] == fold_id_for(r["word"]) and 0 <= r["fold_id"] < N_FOLDS for r in sec_rows), "folds")
    ck.check("secondary.eval_flags", all(r["in_E2"] == (r["count"] >= 2) and r["in_E3"] == (r["count"] >= 3) and r["in_E1"] is True for r in sec_rows), "flags")
    sec_seen = set(sec_train_words)
    ck.check("secondary.eval_seen_recompute", all(r["seen_in_train"] == (r["word"] in sec_seen) for r in sec_rows), "seen")
    ck.check("secondary.eval_log_count", all(r["log_count"] == math.log(r["count"]) for r in sec_rows), "log_count")
    sec_strip_set = {r["word"] for r in sec_rows if r["in_E2"]}
    ck.check("secondary.stripped_words_equal_filter", sec_sw == [w for w in sec_train_words if w not in sec_strip_set], "filter")
    ck.check("secondary.stripped_retokenization_equal", words_of_lines(sec_sl) == sec_sw, "retokenize")
    ck.check("secondary.stripped_counts", len(sec_sw) == 100544 and len(sec_train_words) - len(sec_sw) == 1198749, f"{len(sec_sw)}")
    ck.check("secondary.meta_role", sec_meta["independent_evidence"] is False and "NOT independent evidence" in sec_meta["role"], str(sec_meta["role"]))
    ss = meta["secondary_split"]
    ck.check(
        "secondary.meta_summary_consistent",
        ss["n_train_lines"] == 29374
        and ss["n_held_out_lines"] == 7344
        and ss["word_occurrences_train"] == len(sec_train_words)
        and ss["word_occurrences_held_out"] == len(sec_test_words)
        and ss["n_types"]["E1"] == 29261
        and ss["n_types"]["E2"] == 15790
        and ss["n_types"]["E3"] == 11262
        and ss["stripped_retained"] == 100544
        and ss["seen_fraction_E2"] == sec_meta["seen"]["E2"]["fraction"],
        str(ss["n_types"]),
    )
    ck.check("secondary.role_mentions_non_independent_in_main_meta", "NOT independent evidence" in ss["role"] and ss["independent_evidence"] is False, ss["role"])
    ck.check("secondary.hashes_files_match_disk", all(sha256_file(ROOT / "data" / "secondary_split" / rel) == h for rel, h in sec_meta["hashes"]["files"].items()), "sec file hashes")

    # ---- external validation/test (optional) ----
    ext_block = meta["external"]
    ext_status = ext_block["status"]
    if ext_status == "ok":
        for kind in ("validation", "test"):
            spec = PARQUET_FILES[kind]
            p_ext = DATASETS_DIR / spec["filename"]
            ck.check(f"external.{kind}.parquet_sha256", p_ext.exists() and sha256_file(p_ext) == spec["sha256"], str(p_ext))
            raw_ext = load_parquet_text(p_ext)
            norm_ext = [normalize_line(x) for x in raw_ext]
            e_lines = _load_json(f"data/external/{kind}_lines.json")
            e_words = _load_json(f"data/external/{kind}_words.json")
            e_obj = _load_json(f"data/external/{kind}_eval_types.json")
            e_rows = e_obj["types"]
            ck.check(f"external.{kind}.rows_match_expected", len(e_lines) == len(raw_ext) == spec["expected_rows"], f"{len(e_lines)} vs {spec['expected_rows']}")
            ck.check(f"external.{kind}.lines_equal_rebuilt", e_lines == norm_ext, "normalized lines")
            ck.check(f"external.{kind}.words_equal_extract", e_words == words_of_lines(e_lines), "words")
            ec = Counter(e_words)
            ck.check(f"external.{kind}.eval_counts_match", len(e_rows) == len(ec) and not [r["word"] for r in e_rows if ec.get(r["word"]) != r["count"]][:10], f"n_types={len(e_rows)}")
            ck.check(f"external.{kind}.eval_order", e_rows == sorted(e_rows, key=lambda r: (-r["count"], r["word"])), "order")
            ck.check(f"external.{kind}.eval_fields_no_seen", all(set(r.keys()) == {"word", "count", "length", "fold_id", "in_E2", "in_E3", "in_E1", "log_count"} for r in e_rows), "fields")
            ck.check(f"external.{kind}.eval_fold_flags", all(r["fold_id"] == fold_id_for(r["word"]) and r["in_E2"] == (r["count"] >= 2) and r["in_E3"] == (r["count"] >= 3) and r["in_E1"] is True and r["log_count"] == math.log(r["count"]) for r in e_rows), "folds/flags")
            ck.check(f"external.{kind}.eval_word_format", all(len(r["word"]) >= 2 and WORD_RE.fullmatch(r["word"]) for r in e_rows), "format")
            em = ext_block["splits"][kind]
            ck.check(f"external.{kind}.meta_counts", em["n_rows"] == len(e_lines) and em["n_words"] == len(e_words) and em["n_types"] == len(e_rows), "meta counts")
            ck.check(f"external.{kind}.meta_subset_counts", em["subsets"]["E1"]["n_types"] == len(e_rows) and em["subsets"]["E2"]["n_types"] == sum(1 for r in e_rows if r["in_E2"]) and em["subsets"]["E3"]["n_types"] == sum(1 for r in e_rows if r["in_E3"]), "subset counts")
            ck.check(f"external.{kind}.files_sha256_match_disk", all(sha256_file(ROOT / "data" / "external" / rel) == h for rel, h in em["files_sha256"].items()), "file hashes")
        ext_meta = _load_json("data/external/meta.json")
        ck.check("external.meta_status_ok", ext_meta["status"] == "ok" and ext_meta["role"] == EXTERNAL_ROLE, str(ext_meta.get("status")))
        ck.check("external.meta_rows_3760_4358", ext_meta["splits"]["validation"]["n_rows"] == 3760 and ext_meta["splits"]["test"]["n_rows"] == 4358, "rows")
    elif ext_status == "skipped":
        ck.check("external.skipped_by_flag", ext_entries_skipped := True, "external skipped by --skip-external")
    elif ext_status == "failed":
        ck.check("external.failed_recorded", ext_block.get("splits", {}).get("validation", {}).get("status") == "failed", "recorded failure")
    else:
        ck.check("external.partial_ok", any(ext_block["splits"][k].get("status") == "ok" for k in ("validation", "test")), "partial external")

    # ---- full_data_out.json (exp_sel_data_out) ----
    full_obj = _load_json("full_data_out.json")
    exs = full_obj["datasets"][0]["examples"]
    full_meta = full_obj["metadata"]
    expected_keys = {
        "input", "output", "metadata_fold", "metadata_held_out_count", "metadata_length",
        "metadata_seen_in_train", "metadata_in_E2", "metadata_in_E3", "metadata_in_E1",
    }
    ck.check("full.structure_datasets", isinstance(full_obj.get("datasets"), list) and len(full_obj["datasets"]) == 1 and full_obj["datasets"][0].get("dataset") == DATASET_NAME, "datasets shape")
    ck.check("full.n_examples_26673", len(exs) == 26673, str(len(exs)))
    ck.check("full.example_keys_exact", all(set(e.keys()) == expected_keys for e in exs), "keys")
    ck.check("full.input_nonempty_regex_word", all(isinstance(e["input"], str) and e["input"] != "" and WORD_RE.fullmatch(e["input"]) for e in exs), "inputs")
    ck.check("full.output_is_count_string", all(isinstance(e["output"], str) and e["output"].isdigit() for e in exs), "output strings")
    ck.check("full.output_int_equals_metadata_count", all(int(e["output"]) == e["metadata_held_out_count"] for e in exs), "output == metadata_held_out_count")
    ck.check("full.words_unique", len({e["input"] for e in exs}) == 26673, "unique words")
    ck.check("full.flags_consistent", all(e["metadata_in_E2"] == (e["metadata_held_out_count"] >= 2) and e["metadata_in_E3"] == (e["metadata_held_out_count"] >= 3) and e["metadata_in_E1"] is True for e in exs), "subset flags")
    ck.check("full.length_matches_word", all(e["metadata_length"] == len(e["input"]) for e in exs), "lengths")
    ck.check("full.fold_recompute", all(e["metadata_fold"] == fold_id_for(e["input"]) for e in exs), "fold ids")
    ck.check("full.seen_recompute", all(e["metadata_seen_in_train"] == (e["input"] in seen_set) for e in exs), "seen flags")
    ck.check("full.matches_eval_types_rows_projection", exs == build_examples(rows), "examples == eval_types rows projected")
    fm_required = ["protocol_version", "dataset_name", "source", "normalization", "word_regex", "split_rule", "fold_rule", "label_formula", "subsets", "occurrence_counts", "stripped_counts", "row_order", "output_convention", "secondary_split", "hashes"]
    ck.check("full.meta_required_keys", all(k in full_meta for k in fm_required), "root metadata keys")
    ck.check(
        "full.meta_source_fields",
        full_meta["source"]["url"] == PARQUET_FILES["train"]["url"]
        and full_meta["source"]["sha256"] == PARQUET_FILES["train"]["sha256"]
        and full_meta["source"]["n_rows"] == 36718
        and full_meta["source"]["n_chars"] == 10929708
        and full_meta["source"]["license"] == LICENSE
        and full_meta["source"]["citation"] == CITATION,
        "source block",
    )
    ck.check("full.meta_split_rule", full_meta["split_rule"]["n_train"] == 29374 and full_meta["split_rule"]["n_held_out"] == 7344, str(full_meta["split_rule"]))
    ck.check("full.meta_subset_counts", full_meta["subsets"]["E1"]["n_types"] == 26673 and full_meta["subsets"]["E2"]["n_types"] == 15259 and full_meta["subsets"]["E3"]["n_types"] == 11111, "subsets")
    ck.check("full.meta_label_formula", full_meta["label_formula"] == LABEL_FORMULA, str(full_meta["label_formula"]))
    ck.check("full.meta_secondary_role", "NOT independent evidence" in full_meta["secondary_split"]["role"] and full_meta["secondary_split"]["independent_evidence"] is False, "secondary role")
    ck.check("full.meta_hashes_content", full_meta["hashes"]["content"] == meta["hashes"]["content"], "content hashes match meta")
    ck.check("full.meta_hashes_data_files_match_disk", all(sha256_file(ROOT / rel) == h for rel, h in full_meta["hashes"]["data_files"].items()), "data file hashes")

    # ---- mini / preview variants ----
    mini = _load_json("mini_data_out.json")
    prev = _load_json("preview_data_out.json")
    mini_ex = mini["datasets"][0]["examples"]
    prev_ex = prev["datasets"][0]["examples"]
    ck.check("mini.structure_first3", mini_ex == exs[:3] and len(mini_ex) == 3, "first 3 examples")
    ck.check("mini.metadata", mini["metadata"] == {"variant": "mini", "n_examples": 3, "protocol_version": PROTOCOL_VERSION, "split_id": PRIMARY_SPLIT_ID}, str(mini["metadata"]))
    ck.check("preview.structure_first10", prev_ex == truncate_strings(exs[:10], 200) and len(prev_ex) == 10, "first 10 examples, truncated")
    ck.check("preview.metadata", prev["metadata"] == {"variant": "preview", "n_examples": 10, "protocol_version": PROTOCOL_VERSION, "split_id": PRIMARY_SPLIT_ID}, str(prev["metadata"]))
    ck.check("preview.strings_le_200", _preview_strings_ok(prev, 200), "string length cap")
    ck.check("preview.word_strings_not_truncated", all(e["input"] in {r["word"] for r in rows} and len(e["input"]) <= 200 for e in prev_ex), "words intact")

    # ---- hashes: recompute and compare ----
    files_hashes = meta["hashes"]["files"]
    ck.check("hashes.files_nonempty_many", len(files_hashes) >= 20, str(len(files_hashes)))
    mismatch_files = [rel for rel, h in files_hashes.items() if sha256_file(ROOT / rel) != h][:10]
    ck.check("hashes.files_match_disk", not mismatch_files, f"mismatches={mismatch_files}")
    ck.check("hashes.meta_and_report_not_in_files", "data/meta.json" not in files_hashes and "data/validation_report.json" not in files_hashes, "exclusions")
    ck.check("hashes.files_include_required", all(rel in files_hashes for rel in ["data/train_words.json", "data/test_words.json", "data/eval_types.json", "data/meta.json".replace("meta", "eval_types"), "full_data_out.json", "mini_data_out.json", "preview_data_out.json", "data/secondary_split/eval_types.json", "data/external/meta.json"]), "required files")
    recomputed_content = {
        "train_words": content_hash(train_words),
        "test_words": content_hash(test_words),
        "train_lines": content_hash(train_lines),
        "test_lines": content_hash(test_lines),
        "stripped_train_words": content_hash(stripped_words),
        "stripped_train_lines": content_hash(stripped_lines),
        "eval_types_canonical_rows": canonical_rows_hash(rows),
    }
    ck.check("hashes.content_recomputed_equal", recomputed_content == meta["hashes"]["content"], "content hashes recomputed from disk arrays")
    ck.check("hashes.canonical_top_level_equals", meta["hashes"]["eval_types_canonical_rows"] == recomputed_content["eval_types_canonical_rows"], "canonical hash")
    ck.check("hashes.content_hash_helper_definition_present", "content_hash" in meta["hashes"]["hash_definition"], "definition")

    # ---- anchors ----
    anc = meta["anchors"]
    ck.check("anchors.table_ids", [c["id"] for c in anc["checks"]] == [s["id"] for s in ANCHOR_SPECS], "ids")
    ck.check("anchors.table_counts", anc["n_total"] == len(ANCHOR_SPECS) and anc["n_verified"] == sum(1 for c in anc["checks"] if c["verified"]), str(anc["n_verified"]))
    ck.check("anchors.flag_consistent", meta["anchors_verified"] == anc["all_verified"], str(meta["anchors_verified"]))
    core_ids = {
        "n_rows", "n_train_lines", "n_held_out_lines", "n_words_train", "n_words_test", "n_words_total",
        "n_types_E1", "n_types_E2", "n_types_E3",
    }
    if ext_status == "ok":
        core_ids |= {"external_validation_rows", "external_test_rows"}
    bad_core = [c["id"] for c in anc["checks"] if c["id"] in core_ids and not c["verified"]]
    ck.check("anchors.core_table_anchors_all_verified", not bad_core, f"failed_core={bad_core}")
    bad_diag = [c["id"] for c in anc["checks"] if (c["id"] == "n_chars_sum_len_cells" or c["id"].startswith("stripped_train_words") or c["id"] == "seen_fraction_E2_approx") and c["verified"]]
    ck.check("anchors.plan_convention_mismatches_recorded", not bad_diag and len([c for c in anc["checks"] if not c["verified"]]) == 4, f"unexpectedly_verified={bad_diag}")
    ck.check("anchors.diagnoses_present", all(c.get("diagnosis") for c in anc["checks"] if not c["verified"]), "diagnosis text on mismatches")
    anchor_diag = _load_json("data/anchor_diagnostics.json")
    ck.check("anchors.diagnostics_file_consistent", anchor_diag["all_verified"] == anc["all_verified"] and anchor_diag["n_verified"] == anc["n_verified"], "anchor_diagnostics.json")

    # ---- report ----
    n_failed = ck.n_failed
    file_sha_now: dict[str, str] = {}
    for rel in files_hashes:
        file_sha_now[rel] = sha256_file(ROOT / rel)
    file_sha_now["data/meta.json"] = sha256_file(meta_path)
    timings_out = dict(timings or {})
    timings_out["validation_s"] = round(time.perf_counter() - t_start, 3)
    det = dict(determinism or {"checked": False, "reason": "not requested"})
    if det.get("checked") and det.get("equal") is False:
        ck.check("determinism.rebuild_equal", False, str(det.get("mismatches"))[:200])
        n_failed = ck.n_failed
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "all_passed": bool(n_failed == 0),
        "n_assertions": len(ck.items),
        "n_failed": int(n_failed),
        "assertions": ck.items,
        "anchors": anc,
        "anchors_verified": bool(anc["all_verified"]),
        "determinism": det,
        "environment": _environment(),
        "timings_s": timings_out,
        "file_sha256": file_sha_now,
        "note": (
            "deterministic validation of the fixed WikiText-2 raw v1 word-frequency testbed; no model "
            "metrics; anchor mismatches are plan-expectation conventions recorded with diagnoses"
        ),
    }
    report_path = DATA_DIR / "validation_report.json"
    report_path.write_text(dumps_pretty(report) + "\n", encoding="utf-8")
    logger.info(f"Validation: mode={mode} assertions={len(ck.items)} failed={n_failed} all_passed={report['all_passed']} anchors_verified={report['anchors_verified']}")
    if n_failed > 0:
        failed_ids = [it["id"] for it in ck.items if not it["passed"]]
        raise AssertionError(f"validation failed: {len(failed_ids)} assertions: {failed_ids}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build/validate the WikiText-2 raw v1 word-frequency testbed")
    parser.add_argument(
        "--skip-external",
        action="store_true",
        help="skip fetching/validating the optional official validation/test splits",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="re-read the written artifacts and re-run all validation assertions without rebuilding",
    )
    parser.add_argument(
        "--determinism-check",
        action="store_true",
        help="after writing, rebuild all deterministic payloads in memory and compare byte-wise (sha256)",
    )
    parser.add_argument("--verbose", action="store_true", help="DEBUG logging to stdout")
    return parser.parse_args(argv)


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(args.verbose)
    t_all = time.perf_counter()

    if args.validate_only:
        prev_report: dict[str, Any] | None = None
        rep_path = DATA_DIR / "validation_report.json"
        if rep_path.exists():
            try:
                prev_report = json.loads(rep_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                logger.warning(f"could not parse previous validation_report.json: {exc}")
        det: dict[str, Any] = {"checked": False, "reason": "validate-only run does not rebuild"}
        if prev_report and prev_report.get("determinism", {}).get("checked") and prev_report.get("determinism", {}).get("equal"):
            det = dict(prev_report["determinism"])
            det["source"] = (
                "recorded by the preceding build run with --determinism-check; validate-only does not rebuild"
            )
        report = validate_outputs(mode="validate-only", timings=None, determinism=det)
        logger.info(
            f"validate-only finished: all_passed={report['all_passed']} "
            f"assertions={report['n_assertions']} elapsed={time.perf_counter() - t_all:.1f}s"
        )
        return

    timings: dict[str, float] = {}

    # ---- source ----
    t0 = time.perf_counter()
    ensure_parquet("train", allow_failure=False)
    raw_lines = load_parquet_text(DATASETS_DIR / PARQUET_FILES["train"]["filename"])
    if len(raw_lines) != PARQUET_FILES["train"]["expected_rows"]:
        raise RuntimeError(
            f"train parquet rows {len(raw_lines)} != expected {PARQUET_FILES['train']['expected_rows']}"
        )
    timings["download_check_and_load_train_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    norm_lines = [normalize_line(x) for x in raw_lines]
    timings["normalize_lines_s"] = round(time.perf_counter() - t0, 3)

    # ---- build and write all deterministic payloads ----
    t0 = time.perf_counter()
    assembled = assemble_payloads(raw_lines, norm_lines, skip_external=args.skip_external)
    timings.update(assembled["timings"])
    timings["assemble_including_hash_s"] = round(time.perf_counter() - t0, 3)
    payloads: dict[str, str] = assembled["payloads"]

    t0 = time.perf_counter()
    written_hashes = write_payloads(payloads)
    timings["write_outputs_s"] = round(time.perf_counter() - t0, 3)

    determinism: dict[str, Any] = {
        "checked": False,
        "reason": "run with --determinism-check to verify byte-level rebuild determinism",
    }
    if args.determinism_check:
        t0 = time.perf_counter()
        rebuilt = assemble_payloads(raw_lines, norm_lines, skip_external=args.skip_external)
        rebuilt_payloads: dict[str, str] = rebuilt["payloads"]
        h_written = {rel: sha256_bytes(file_bytes(text)) for rel, text in payloads.items()}
        h_rebuilt = {rel: sha256_bytes(file_bytes(text)) for rel, text in rebuilt_payloads.items()}
        mismatches = sorted(rel for rel in h_written if h_rebuilt.get(rel) != h_written[rel])
        mismatches += sorted(rel for rel in h_rebuilt if rel not in h_written)
        disk_mismatches = sorted(
            rel for rel, h in written_hashes.items() if sha256_file(ROOT / rel) != h
        )
        determinism = {
            "checked": True,
            "equal": bool(len(mismatches) == 0),
            "method": (
                "in-process rebuild of all deterministic payloads from the same normalized lines, "
                "compared byte-wise (sha256) with the payload written by this run"
            ),
            "compared_files": len(h_written),
            "mismatches": mismatches,
            "disk_matches_written": bool(len(disk_mismatches) == 0),
            "disk_mismatches": disk_mismatches,
            "note": (
                "an external rerun of `uv run data.py --determinism-check` compares whole-file sha256; "
                "see reproducibility.md"
            ),
        }
        timings["determinism_rebuild_s"] = round(time.perf_counter() - t0, 3)
        logger.info(
            f"Determinism check: compared={len(h_written)} equal={determinism['equal']} "
            f"mismatches={mismatches[:5]}"
        )

    # ---- independent validation re-reads everything from disk ----
    report = validate_outputs(mode="build", timings=timings, determinism=determinism)
    logger.info(
        f"Build finished: all_passed={report['all_passed']} assertions={report['n_assertions']} "
        f"anchors_verified={report['anchors_verified']} valid={report['anchors_verified']} "
        f"elapsed={time.perf_counter() - t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
