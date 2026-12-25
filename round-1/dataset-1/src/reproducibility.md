# Reproducing the WikiText-2 word-frequency testbed

Fixed WikiText-2 raw v1 word-frequency testbed (`wikitext2-wordfreq-testbed`, version 1.0.0, protocol `wt2-wordfreq-v1.0`) reproduced on Ubuntu-family Linux from a clone of the public repository. It produces input tables only, with no experiment metrics.

## Getting the artifact

Clone the public repository, then `cd` into the artifact folder containing `data.py`. That script anchors its root on `Path(__file__)`, so all reads and writes stay under that folder. All commands and paths below are relative to it, with no absolute server path. The published upload omits regenerable `.venv/` and `scratch/`, recreated below. Inputs are only public WikiText-2 parquets, downloaded with `requests` into `scratch/datasets/` when missing.

## Environment

The tested platform was Ubuntu-family Linux x86_64 with glibc 2.36 and Linux kernel `6.8.0-155-generic`, on CPU-only hardware with 2 vCPUs, 16 GB RAM, 40 GB disk, and no GPU. Python was 3.12.14 (CPython), uv 0.6.14 was preinstalled, and no additional apt or system packages were installed.

```bash
uv venv .venv --python=3.12
uv sync
```

`pyproject.toml` has `[tool.uv] package = false`. Its 11 pins match `uv.lock`, and `uv sync` installs them exactly:

| Package | Version |
|---|---|
| certifi | 2026.11.20 |
| charset-normalizer | 3.5.3 |
| idna | 3.22 |
| loguru | 0.8.0 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| pyarrow | 27.0.0 |
| python-dateutil | 4.0.0 |
| requests | 2.34.2 |
| tzdata | 2026.6 |
| urllib3 | 2.8.1 |

The import check prints `3.1.2 27.0.0 2.5.5 2.34.2 0.8.0`.

## Downloads and environment variables

`data.py` downloads these three public HuggingFace parquets into `scratch/datasets/` if missing:

```text
train:      https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet
validation: https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet
test:       https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet
```

| File | Bytes | SHA-256 | PAR1 rows |
|---|---:|---|---:|
| `scratch/datasets/wt2_train.parquet` | 6,357,543 | `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` | 36,718 |
| `scratch/datasets/wt2_validation.parquet` | 657,209 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` | 3,760 |
| `scratch/datasets/wt2_test.parquet` | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` | 4,358 |

All begin with PAR1 magic. The HF repo commit recorded at download time was `b08601e04326c79dfdd32d625aee71d232d685c3`, but reproducibility is pinned by parquet SHA-256. No API key is needed. If `HF_TOKEN` is set in the environment, the downloader sends it in the `Authorization` header. No value is recorded here. `data.py` checks PAR1 magic, byte count, and SHA-256 before use, and has HuggingFace tree API and datasets-server URL-discovery fallbacks. A train download failure stops the build loudly. The `.aii/manifest.yaml` source names curl fallback, for example:

```bash
mkdir -p scratch/datasets
for s in train validation test; do
  curl -sL -o "scratch/datasets/wt2_$s.parquet" \
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/$s-00000-of-00001.parquet"
done
```

After curl download, `data.py` verifies SHA-256.

## Commands and run behavior

Run these exact commands in order from the artifact folder:

```bash
uv venv .venv --python=3.12
uv sync
uv run data.py --determinism-check
```

The `--determinism-check` run is the measured build. It downloads missing parquets, normalizes lines, builds primary, secondary, and external tables, writes 31 payloads, rebuilds them in-process for byte-wise SHA-256 comparison, then re-reads everything from disk and validates. The 31 payloads are the 30 files in `data/meta.json` `hashes.files` plus `data/meta.json`. `data/validation_report.json` is written but not hashed.

A wrapper measured wall 34.26 s (script logged 33.5 s elapsed). Child CPU utime 33.32 s plus stime 1.46 s, peak RSS 1,390,780 KB, about 1.39 GB via `/proc` VmHWM. The first run including downloads is under a minute. `logs/run.log` finishes `all_passed=True`, `assertions=155`, `anchors_verified=False`, with exit code 0.

Optional commands exist too. `uv run data.py --validate-only` is a disk-only recheck that does not rebuild (about 5.8 s, 155 assertions). `uv run data.py --skip-external` skips official validation/test downloads and records external status `skipped` with reason `--skip-external flag`, primary unaffected. `--verbose` enables debug logging.

The only random seed is secondary shuffle `numpy.random.RandomState(1)` with `perm = rng.permutation(36,718)`. Primary uses file order, no shuffle. Fold ids are deterministic blake2b(word UTF-8, digest_size 8, little-endian) % 5. No tokenizer or model training runs, and no GPU config exists.

After the build, use these tested schema-validation commands against `exp_sel_data_out`, with relative `--file` paths:

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_sel_data_out --file full_data_out.json
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_sel_data_out --file mini_data_out.json
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_sel_data_out --file preview_data_out.json
```

All print `Validation PASSED`. Hash verification over `data/meta.json` `hashes.files` uses this portable snippet:

```bash
python3 - <<'EOF'
import hashlib, json
m = json.load(open("data/meta.json"))
bad = [rel for rel, sha in m["hashes"]["files"].items() if hashlib.sha256(open(rel, "rb").read()).hexdigest() != sha]
assert not bad, bad
print("verified", len(m["hashes"]["files"]), "files in data/meta.json hashes.files")
EOF
```

It expects `verified 30 files in data/meta.json hashes.files`. Direct `sha256sum` examples:

```bash
sha256sum scratch/datasets/wt2_train.parquet scratch/datasets/wt2_validation.parquet scratch/datasets/wt2_test.parquet
sha256sum full_data_out.json mini_data_out.json preview_data_out.json data/meta.json data/eval_types.json
```

Parquet hashes are in the download table. Expected key output hashes:

| File | Expected `sha256sum` |
|---|---|
| `full_data_out.json` | `1881fd9c72e7783243ab734d50699eaca122ee1b59576f4f9c27a078fe12c0c6` |
| `mini_data_out.json` | `34e87b0282bc665fa55c441f6955cd38c0581ef0967dd28031cc151551dbc292` |
| `preview_data_out.json` | `1c32adf284a76f659ed1ab84a7c1883e6b814c6351e4a116be31a6da3cfb18c9` |
| `data/meta.json` | `cbe4e0f118399e534d03a9d8ed8aeb720ed053e43d6eea32b9b699f7adaa235b` |
| `data/eval_types.json` | `911ed7cd16dd6aa56f3c2a9c6c2a598111eb5c0f64437ee300dde0f79a09eedd` |

## Protocol definitions and numbers

Normalization is `unicodedata.normalize('NFKC', line).lower()` per line. NFKC leaves U+2019 intact, cells are kept byte-for-byte except NFKC/lower, and `trailing_newlines_stripped` is false. Word regex is `[a-z]+(?:'[a-z]+)?`, matching ASCII apostrophe U+0027 only, with no backslash. Matches are kept when `len(w) >= 2`. Length is `len(word)` in characters, apostrophe counted. U+000A cannot be crossed, so per-line and joined extraction give the same token order.

The primary split rule is `n_lines = len(norm_lines); n_train = int(0.8 * n_lines); train = norm_lines[:n_train]; held_out = norm_lines[n_train:]`, keeping file order with no shuffle. With n_lines 36,718, n_train is `int(0.8 * 36,718)` = 29,374 and held-out is 7,344. Line ranges `[0,29374)` and `[29374,36718)` are disjoint and covering. W_train has 1,290,417 occurrences, W_test 337,974, total 1,628,391. Held-out c(w) counts w in W_test, and y = ln c(w) is `math.log(count)`.

The held-out type table has 26,673 rows, ordered by descending count then word ascending (Python str order). Fields are `word`, int `count`, `length`, `fold_id`, bool `seen_in_train`, `in_E2`, `in_E3`, `in_E1`, and float `log_count`. Schema output is decimal count as string (harness requires string output). The typed int lives in `metadata_held_out_count` and `data/eval_types.json`.

E1 is count >= 1 with 26,673 types covering 337,974 occurrences. E2 is count >= 2 (primary) with 15,259 types covering 326,560. E3 is count >= 3 (sensitivity) with 11,111 types covering 318,264. Fold ids use `int.from_bytes(hashlib.blake2b(w.encode('utf-8'), digest_size=8).digest(), 'little') % 5`, n_folds 5, recomputed from word never row order, shared across tokenizer comparisons. Fold counts E1 `{0:5,356, 1:5,298, 2:5,361, 3:5,323, 4:5,335}`, E2 `{0:3,016, 1:2,951, 2:3,084, 3:3,093, 4:3,115}`, E3 `{0:2,248, 1:2,120, 2:2,223, 3:2,251, 4:2,269}`.

`seen_in_train` is true iff the word occurs at least once in W_train, type-level before stripping. Seen type fractions are E1 18,825/26,673 = 0.705770, E2 12,873/15,259 = 0.843633, and E3 9,937/11,111 = 0.894339. E2 occurrence-weighted seen is 315,336/326,560 = 0.965630.

Mode-b stripped stream S is E2 type set (15,259 held-out types count >= 2). `stripped_train_words` removes S occurrences from W_train, leaving 142,956 retained and 1,147,461 removed (retained 0.1107827935, removed 0.8892172065). Distinct train types 54,013, retained 41,140, removed 12,873. Line totals are 8,620,277 original chars, 3,188,641 stripped chars, and 5,431,636 removed chars. Token totals are 1,290,417 original, 142,956 retained, and 1,147,461 removed. `stripped_train_lines` replaces each WORD_RE match with len >= 2 in S by empty string, without collapsing whitespace or deleting punctuation and single-letter tokens. Retokenization equals stripped words exactly, verified true. Count-1 held-out types are not stripped if occurring in train, and stripping applies to both tokenizer fitting and char-LM training.

Secondary split is iteration-2 robustness only, id `secondary_shuffle_seed1_80_20`, rule `rng = np.random.RandomState(1); perm = rng.permutation(36,718); sec_train_idx = perm[:29374]; sec_test_idx = perm[29374:]`, permuted order kept. It has 29,374 train lines and 7,344 held-out lines, with 1,299,293 train words and 329,098 held-out words. The same functions and fold rule apply. E1 29,261 types covering 329,098 occurrences, folds `{0:5,850, 1:5,728, 2:5,889, 3:5,955, 4:5,839}`, seen 23,393 (0.799460). E2 15,790 types covering 315,627 occurrences, folds `{0:3,133, 1:3,050, 2:3,234, 3:3,184, 4:3,189}`, seen 15,020 (0.9512349588), occurrence-weighted 313,828/315,627 = 0.9943002341. E3 11,262 types covering 306,571 occurrences, folds `{0:2,216, 1:2,170, 2:2,303, 3:2,231, 4:2,342}`, seen 11,087 (0.9844610194). Stripping retains 100,544 and removes 1,189,749 (retained 0.0773836232). Distinct train types are 55,993, retained 40,973, removed 15,020. Secondary files mirror primary tables with the same fields, with seen measured against secondary train. Role `secondary/robustness split; correlated with primary; NOT independent evidence`, `independent_evidence` false, not replication evidence.

Official validation and test are external checks only, role `external check only; not primary`, status `ok`, each whole split one partition with no 80/20 and no `seen_in_train`. Fields word, count, length, fold_id, in_E2, in_E3, in_E1, same fold rule and row order, never primary. Validation has 3,760 rows, 170,177 words, E1 16,447 types covering 170,177 occurrences, E2 9,246 covering 162,976, and E3 6,566 covering 157,616. Raw cells sum 1,142,150, normalized chars 1,142,170, empty lines 1,299, U+2019 lines 27, and NFKC/lower delta +20 chars. Test has 4,358 rows, 191,847 words, E1 17,659 covering 191,847, E2 9,971 covering 184,159, and E3 7,226 covering 178,669. Raw cells sum 1,285,622, normalized chars 1,285,626, empty lines 1,467, U+2019 lines 22, NFKC/lower delta +4 chars.

`data/meta.json` diagnostics record 36,718 lines, 12,951 empty and 12,951 whitespace-only lines, 225 lines with U+2019 and 363 U+2019 chars, and 8,246 lines with ASCII apostrophe. Another 6,211 header lines match `^\s*=+.*=+\s*$` after trailing U+000A removal. E1 apostrophe types are 0. Train has 9 occurrences across 3 types (`k'in` 1, `n'roll` 5, `u'll` 3), and test has 0. Regex matching gives 1,694,388 all matches, 65,997 single-letter tokens dropped, and 1,628,391 kept (`matches - single-letter = kept` true). Whitespace tokens 2,051,910, digit tokens dropped 65,853, hyphen tokens 17,325, non-ASCII alpha tokens 5,213. Coverage values are normalized_total_chars 10,893,095, normalized_alpha_chars 8,252,437, kept_word_chars_total 8,179,134, char_coverage_fraction 0.7508549223, and alpha_coverage_fraction 0.9911174117. Distinct types are train 54,013, stripped 41,140, held-out 26,673. NFKC/lower adds 105 chars and changes 49 lines. Word-length histograms cover W_train/W_test occurrences, E1/E2/E3 types and occurrences, and stripped_train occurrences. The longest word is 25 characters in W_train.

The simple-regex diagnosis records that literal WORD_RE gives retained 142,956, removed 1,147,461. Apostrophe-free `[a-z]+` gives retained 142,947, removed 1,147,470, with the same word and type counts (1,290,417 / 337,974 and 26,673 / 15,259 / 11,111). The 9-token difference is train `k'in`, `n'roll`, `u'll`, not held-out types, kept by the literal regex. Under `[a-z]+` their letter parts `in` (train 36,004/test 9,023), `roll` (62/7), and `ll` (68/14) are all E2 types, so stripped.

Of 15 plan anchors, 11 verify and 4 are convention mismatches diagnosed in `data/anchor_diagnostics.json` and `data/meta.json`.

1. `n_chars_sum_len_cells` expected 10,929,708, observed 10,892,990. Alternate `sum(len(cell)+1)` = 10,929,708 matches. Diagnosis identifies 12,951 empty-string cells and 23,767 non-empty cells ending U+000A, with 0 non-empty not ending U+000A and 0 CRLF. Raw cells kept byte-for-byte reproduce word/type anchors, and no trailing newline is stripped.
2. `stripped_train_words_retained` expected 142,947, observed 142,956. Alternate `[a-z]+` gives retained 142,947 and removed 1,147,470. Diagnosed difference is 9 apostrophe tokens (`k'in` 1, `n'roll` 5, `u'll` 3).
3. `stripped_train_words_removed` expected 1,147,470, observed 1,147,461, with the same `[a-z]+` alternate.
4. `seen_fraction_E2_approx` expected 0.89 (tolerance 0.005), observed 0.843633 (12,873/15,259). The diagnosis is that 0.89 matches E3 9,937/11,111 = 0.894339, not E2. E2 occurrence-weighted seen is 0.965630.

All core word, type, and line anchors verify. Overall `all_verified` false, status `partial`, and `anchors_verified` false in `data/meta.json` and `data/validation_report.json`.

## Output payloads and written files

`full_data_out.json` (8,636,181 bytes) has root `metadata` and `datasets` with one dataset entry `wikitext-2-raw-v1-train-80-20-heldout-types` and 26,673 examples, all E1 types in row order. Root metadata keys: protocol_version, dataset_name, source, normalization, word_regex, min_word_length, length_definition, split_rule, fold_rule, n_folds, label_formula, subsets, occurrence_counts, stripped_counts, row_order, output_convention, secondary_split, hashes. Each example has exactly 9 keys: `input`, `output`, `metadata_fold`, `metadata_held_out_count`, `metadata_length`, `metadata_seen_in_train`, `metadata_in_E2`, `metadata_in_E3`, and `metadata_in_E1`. Output is decimal count as string. The typed int is in `metadata_held_out_count`.

`mini_data_out.json` uses the same grouped schema with the first 3 examples and metadata exactly `{variant: "mini", n_examples: 3, protocol_version: "wt2-wordfreq-v1.0", split_id: "first80_lines_file_order"}`. `preview_data_out.json` has the first 10 examples with strings truncated to 200 chars and metadata exactly `{variant: "preview", n_examples: 10, protocol_version: "wt2-wordfreq-v1.0", split_id: "first80_lines_file_order"}`.

The typed and companion files are:

- `data/eval_types.json`: 3,701,415 bytes, `meta` and `types`, 26,673 typed rows (int count, length, fold_id, bool flags, float log_count).
- `data/train_words.json`: 1,290,417 token strings, compact JSON, 10,337,655 bytes. `data/test_words.json`: 337,974 token strings, 2,726,656 bytes.
- `data/train_lines.json`: 29,374 normalized lines, blank lines preserved as `""`, 8,766,398 bytes. `data/test_lines.json`: 7,344 normalized lines, 2,310,683 bytes.
- `data/stripped_train_words.json`: 142,956 token strings, 1,463,636 bytes. `data/stripped_train_lines.json`: 29,374 stripped lines, 3,334,762 bytes. `data/stripped_train_line_stats.json`: 29,374 per-line entries, 256,475 bytes, with original length, stripped length, removed-token count, and totals.
- `data/anchor_diagnostics.json`: 8,238 bytes, 15 checks with observed/expected values, alternates, and diagnoses. `data/meta.json`: 29,323 bytes, provenance, protocol definitions, split/subset counts, folds, seen fractions, stripped counts, secondary/external summaries, diagnostics, anchors, hashes, determinism, reproducibility pointer. `data/validation_report.json`: about 29 KB, documented under validation.

Complete list of written data files, relative paths:

```text
full_data_out.json
mini_data_out.json
preview_data_out.json
data/train_words.json
data/test_words.json
data/train_lines.json
data/test_lines.json
data/stripped_train_words.json
data/stripped_train_lines.json
data/stripped_train_line_stats.json
data/eval_types.json
data/anchor_diagnostics.json
data/meta.json
data/validation_report.json
data/secondary_split/train_line_indices.json
data/secondary_split/test_line_indices.json
data/secondary_split/train_lines.json
data/secondary_split/test_lines.json
data/secondary_split/train_words.json
data/secondary_split/test_words.json
data/secondary_split/stripped_train_words.json
data/secondary_split/stripped_train_lines.json
data/secondary_split/stripped_train_line_stats.json
data/secondary_split/eval_types.json
data/secondary_split/meta.json
data/external/validation_lines.json
data/external/validation_words.json
data/external/validation_eval_types.json
data/external/test_lines.json
data/external/test_words.json
data/external/test_eval_types.json
data/external/meta.json
```

## Validation and determinism

In-script validation re-reads all written files from disk and checks 155 assertions, with `all_passed=true` and `n_failed=0`. Coverage includes:

- parquet SHA-256, bytes, PAR1 magic, and rows
- line, word, and type counts, plus Counter equality from `test_words.json`
- row order by descending count then ascending word
- regex fullmatch and len >= 2, absence of NaN and None
- fold recomputation into 0 to 4, flags, log_count, and seen recomputation
- stripped counts and retokenization
- secondary index partition disjointness and coverage, plus rebuild
- external rows, words, and types
- `full_data_out.json` projection and key sets, required metadata
- content, canonical, and file hashes, anchors, and determinism

All checks pass. The report `data/validation_report.json` has mode build and carries the assertions list, anchors table, anchors_verified false, determinism record, environment versions, timings, a 31-payload file_sha256 map, and a note.

Schema validation with `aii-json` against `exp_sel_data_out` returns `Validation PASSED` for full, mini, and preview. In-process determinism on `--determinism-check` gives `checked=true`, `equal=true`, `mismatches=[]`, `disk_matches_written=true` across 31 compared files (30 in `hashes.files` plus `data/meta.json`). `data/validation_report.json` is not hashed or compared. Two full reruns gave identical whole-file SHA-256 for all 31 payload files. No timestamp lies inside any hashed data file, while `data/validation_report.json` carries timings and environment and is excluded. Anchors are 11/15 verified, 4 mismatches above, `anchors_verified=false`, status `partial`. All core word/type/line anchors verify.

## Hash definitions

Hash definitions in `data/meta.json`:

- `file_sha256`: SHA-256 of exact written bytes, UTF-8 JSON text plus one trailing newline.
- `content_hash`: length-prefixed SHA-256 over ordered string stream, `h.update(len(utf8).to_bytes(8, 'little'))` then `h.update(utf8)` per item.
- `canonical_rows_hash`: `content_hash` over canonical per-row JSON strings with `sort_keys=True`, compact separators `,` and `:`, rows sorted by word ascending.

`data/meta.json` (self-referential) and `data/validation_report.json` (timings/environment) are excluded from `hashes.files`, which covers 30 files: all data tables, secondary and external files, `anchor_diagnostics.json`, and full/mini/preview.

Six content hashes plus canonical eval_types row hash:

| Stream | Content hash |
|---|---|
| train_words | `3ce91ce523c072355dcf3cd85593d77f8c759f613787b0d2ba2224c965289d38` |
| test_words | `3742219abb78c679858cb3f9b3fb911f2e66aa3c0af45c7cf69bc2d658285592` |
| train_lines | `50e3d09d256f980f318db739a3ebd6dbc9083972983c40d204ff588a5cd9ace7` |
| test_lines | `bb7e893216b5680b6bd7c4b9e2855da5abe78b6bdfee06da914e8b3956ad6734` |
| stripped_train_words | `d03fbe507cee38e6b79030225693c2e42da8f2ea49e4165e67de4b74b49511b6` |
| stripped_train_lines | `0442d471317714a567a110c6fa59e4b50027f96d1851ed8eb566619c089b99a1` |
| eval_types_canonical_rows | `9656c509de956ec311e0b8c458b64f1f747e152038913ee42b7751aba4eead50` |

All 30 `meta.hashes.files` entries match on-disk SHA-256, and the six content hashes plus canonical row hash recompute exactly.

## Outputs and their place in the paper

This is the fixed dataset/testbed for the iteration-1 tokenizer-boundary study (BPE vs Unigram at matched realized vocabulary, evaluated on held-out word frequency). Canonical numbers in `data/meta.json`, `data/eval_types.json`, `full_data_out.json`, and `data/validation_report.json` are quoted in the paper's data/protocol section: 36,718 lines, the 29,374/7,344 split, 1,290,417/337,974 word occurrences, 26,673/15,259/11,111 types for E1/E2/E3, fold counts, seen fractions, stripped 142,956 retained, secondary and external roles. The experiment consumes `data/eval_types.json`, `full_data_out.json`, `data/train_words.json`/`test_words.json`, `data/stripped_train_words.json`/`stripped_train_lines.json`, `data/train_lines.json`/`test_lines.json`, `data/secondary_split/*`, and `data/external/*`. The artifact computes no tokenizer results or model metrics (no correlations, Delta_T, D, B_extra, MI). Those belong to the experiment and paper.

## License and citation

Dataset card license tags `cc-by-sa-3.0` and `gfdl`, Creative Commons Attribution-ShareAlike, Wikipedia-derived text. Recorded citation `Merity, Stephen; Xiong, Caiming; Bradbury, James; Socher, Richard (2016), Pointer Sentinel Mixture Models, arXiv:1609.07843` (`https://arxiv.org/abs/1609.07843`).

## Optional external checks and failure handling

Official validation/test are optional. `--skip-external` skips downloads and records external status `skipped` reason `--skip-external flag`, primary unaffected. If fetch or parse fails, status is `failed` with reason recorded and the script continues. Primary does not depend on external. External rows count as verified anchors only when external status is `ok`. Train source failure fails loudly.

The known limits and trade-offs are as follows. The testbed uses one English Wikipedia-derived corpus, WikiText-2 raw v1, with a primary line-order split that cuts articles. The secondary split is correlated with primary and is not independent evidence, and external splits are article-disjoint checks only. The literal word definition excludes digits, single letters, hyphens, non-ASCII letters, and curly-apostrophe contractions. No raw text is kept in the deliverable, while parquets are re-downloaded into `scratch/`. The E2 seen fraction is 0.843633, not the approximate 0.89. `.venv/` (about 304 MB) and `scratch/` (about 7.5 MB) are regenerable.
