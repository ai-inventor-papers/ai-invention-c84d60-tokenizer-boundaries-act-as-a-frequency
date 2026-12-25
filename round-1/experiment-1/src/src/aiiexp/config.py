"""Pre-registered constants, shared by all phases."""
from __future__ import annotations

import os
from pathlib import Path

# Symbol alphabet: a-z -> 0..25, apostrophe -> 26, ^ -> 27, $ -> 28, | -> 29.
V_SYMBOLS = 30
BASE = 32  # dense table base (padding uses id 30, never observed in stream)
PAD = 30
APOSTROPHE = 26
CARET = 27
DOLLAR = 28
PIPE = 29

KN_ORDER = 4
KN_D = 0.75
NOMINAL_SIZES = [4000, 8000]
MODES = ["ordinary", "stripped"]

BOOTSTRAP_B = 2000
BOOTSTRAP_B_SLICE = 500
BOOTSTRAP_SEED = 0

LAYOUT_SEEDS = {"cf": 7, "cf_content": 11, "null": 13, "shared": 17}

# Backoff strategy for donor assignment in the main frequency-blind transplant:
# exact-marginal permutation at the occurrence level (preserves the recipient layout
# multiset exactly within each length stratum), with iid occurrence-weighted sampling
# only for strata where an exact derangement is infeasible.
CF_TRAIN_EXACT_MARGINAL = True
CF_TEST_EXACT_MARGINAL = True

# Primary thresholds
TH_Q_D = 0.010
TH_B_EXTRA = 0.03
TH_D_CF = 0.005
TH_B_EXTRA_CF = 0.01
UNDERPOWERED_HALF_WIDTH = 0.010

# Order-slice sensitivity
SLICE_CHARS = 600_000
SLICE_ORDERS = [3, 4, 5]

# Morphological suffix list (fixed longest-match, frequency-free).
MORPH_SUFFIXES = [
    "ation", "ition", "tion", "sion", "ing", "ed", "ment", "ness", "less", "ful",
    "able", "ible", "ly", "er", "est", "ize", "ise", "ist", "ism", "ity", "ies",
    "es", "s", "al", "ic", "ous", "ive", "ary", "ory", "ance", "ence", "ant",
    "ent", "age", "ate",
]

# Feature definitions
N_BOUND_FEATURES = 17
N_BOUND_NO_LEN = 16

# Word-extraction regex and minimum length
WORD_REGEX = r"[a-z]+(?:'[a-z]+)?"
MIN_WORD_LEN = 2

# Dataset identifier
HF_DATASET = "Salesforce/wikitext"
HF_CONFIG = "wikitext-2-raw-v1"
HF_SPLIT = "train"

# Expected counts from the plan (used only for reporting, never as gates except hard floors)
EXPECTED = {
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
    "strip_removed_fraction": 0.8892,
}

# Workspace-local paths
ROOT = Path(os.environ.get("AII_EXPERIMENT_ROOT", ".")).resolve()
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CHECKPOINTS = ROOT / "checkpoints"
LOGS = ROOT / "logs"
SCRATCH = ROOT / "scratch"
SRC_DATA = ROOT / "src" / "data"

DEFAULT_REALIZED_ORDERS = {"ordinary": 4000, "stripped": 4000}


def cell_id(mode: str, nominal: int, realized: int) -> str:
    return f"{mode}_nom{nominal}_real{realized}"


def ensure_dirs(root: Path | None = None) -> None:
    base = Path(root) if root is not None else ROOT
    for d in [
        base / "artifacts",
        base / "artifacts" / "tokenizers",
        base / "artifacts" / "layouts",
        base / "results",
        base / "figures",
        base / "checkpoints",
        base / "logs",
    ]:
        d.mkdir(parents=True, exist_ok=True)
