# Desk research on tokenizer boundaries and word frequency

This repository is a desk-research artifact. It records the searches, fetches, greps, and local checks used to review prior work on tokenizer boundary layout as a source of word-frequency information beyond word length, together with the statistical and word-count estimation norms relevant to comparing such results. The work is desk research only. Web search, page and PDF fetch, and full-text keyword greps were used, and no experiments, datasets, model training, or paid LLM calls were run.

The recorded search date is 2026-12-24. The result is bounded to the recorded queries and hit sets. An external work performing a frequency-blind boundary-layout transplant at a matched realized vocabulary was not found in the searches listed. The closest direct predecessor is the own-run ffe51d record, and the closest related-setting partial is Du and Chen's document-level cut-placement control.

## Layout

Kept deliverables, shown by relative path:

- `README.md`
- `research_out.json`
- `research_report.md`
- `sources_registry.json`
- `search_log.json`
- `verification.json`
- `reproducibility.md`
- `.aii/manifest.yaml`
- `tools/`
- `scratch/` (removed from the published artifact, regenerable)

Batch helpers in `tools/`:

- `tools/run_search_batch.py`
- `tools/run_fetch_batch.py`
- `tools/run_grep_batch.py`

Job lists in `tools/`:

- `tools/jobs_locate.json` (16 search jobs)
- `tools/jobs_landing.json` (16 fetch jobs)
- `tools/jobs_leadcheck.json` (16 fetch jobs)
- `tools/jobs_grep_adj.json` (5 grep jobs)
- `tools/jobs_grep_adj2.json` (5 grep jobs)
- `tools/jobs_grep_premise.json` (4 grep jobs)
- `tools/jobs_grep_carried.json` (7 grep jobs)
- `tools/jobs_norms.json` (14 search jobs)
- `tools/jobs_norms2.json` (4 search jobs)
- `tools/jobs_grep_norms.json` (13 grep jobs)
- `tools/jobs_normfetch.json` (15 fetch jobs)
- `tools/jobs_sat.json` (40 search jobs)
- `tools/jobs_cites.json` (6 citation fetch jobs, attempted only)

## How to run

Run from the repository root with a Python interpreter that can invoke the aii-web-tools skill scripts. The batch helpers read a JSON job list, write evidence under `scratch/fetched`, and append one JSON record per job to `scratch/search_records.jsonl`, `scratch/fetch_records.jsonl`, or `scratch/grep_records.jsonl`. Each record carries the job id, query or URL, hit count or saved characters, return code, and elapsed time.

The skill scripts called are `scripts/aii_fast_web_search.py`, `scripts/aii_fast_web_fetch.py`, and `scripts/aii_verify_quotes.py`, relative to the skill directory.

Environment setup for portable invocation:

- `AII_WEB_TOOLS_DIR`: the aii-web-tools skill directory that contains `scripts/`.
- `PY`: the ability-client venv interpreter used to call those scripts.

The retained helpers read `AII_WEB_TOOLS_DIR` for the skill directory and `PY` for the interpreter, falling back to the running interpreter when `PY` is unset. Set those variables when running outside the original environment. API and search provider names come from environment variables. Their values are never printed or recorded.

Examples, run from the repository root:

```
python3 tools/run_search_batch.py tools/jobs_locate.json 4
python3 tools/run_fetch_batch.py tools/jobs_landing.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_adj.json 4
python3 tools/run_search_batch.py tools/jobs_sat.json 4
```

The worker count is an optional second positional integer, default 4. The code reads a bare integer there, so write `4` rather than `--workers 4`, even though the helper usage line shows that flag form. `tools/run_search_batch.py` fixes the search date at 2026-12-24 in every search record.

## Restoring removed files

In `.aii/manifest.yaml`, `scratch/` has a delete entry marked regenerable with source required. It is removed from the published artifact because its contents can be rebuilt from the retained tools and job lists.

`scratch/` holds:

- `scratch/fetched/search/<job_id>/stdout.txt` and `stderr.txt`: raw search outputs, one directory per search job.
- `scratch/fetched/pages/*.txt`: fetched pages, abstracts, source text, and PDF text.
- `scratch/fetched/grep/*.txt`: grep matches with surrounding context.
- `scratch/search_records.jsonl`, `scratch/fetch_records.jsonl`, `scratch/grep_records.jsonl`: one JSON record per job.
- `scratch/build_registry.py` and `scratch/build_verification.py`: trial builders that write `sources_registry.json` and `verification.json`.
- Direct fetch and custom grep outputs saved after the restart, plus the evidence files referenced by the builders.

To restore, rerun the batches from the retained `tools/jobs_*.json` lists in this order:

```
python3 tools/run_search_batch.py tools/jobs_locate.json 4
python3 tools/run_fetch_batch.py tools/jobs_landing.json 4
python3 tools/run_fetch_batch.py tools/jobs_leadcheck.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_adj.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_adj2.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_premise.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_carried.json 4
python3 tools/run_search_batch.py tools/jobs_norms.json 4
python3 tools/run_search_batch.py tools/jobs_norms2.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_norms.json 4
python3 tools/run_fetch_batch.py tools/jobs_normfetch.json 4
python3 tools/run_search_batch.py tools/jobs_sat.json 4
```

Then, if the trial builders are restored alongside the rebuilt evidence, rerun the two builders in order:

```
python3 scratch/build_registry.py
python3 scratch/build_verification.py
```

A few evidence files used by the builders were saved by direct fetch or grep calls rather than by a jobs list, such as `scratch/fetched/pages/ffe_exp6.txt`, `scratch/fetched/pages/yavuz_acl.txt`, and `scratch/fetched/grep/lexground_html.txt`. Re-run those direct calls with the skill scripts against the same URLs if a full rebuild of `verification.json` is intended. Other landing abstracts were also saved directly.

Re-running searches may yield a different hit set because search engines drift. `search_log.json` is the recorded snapshot for the 2026-12-24 queries and should be used as the reference when comparing a new run. The environment was restarted mid-task and all processes stopped. If a long-running batch was interrupted, rerun that batch from its retained job list. Because the helpers append records, begin a clean restore with fresh `scratch/*_records.jsonl` files.

The retained tools and generated deliverables are kept outside the delete entry. This guide refers to workspace files by relative path only, with no absolute server path.

## Deliverables and audit pointers

- `sources_registry.json` holds 44 source records. Four own-run AI-inventor records are excluded from the numbered bibliography. The bibliography lists 40 external sources.
- `search_log.json` records 74 queries and 639 returned hits. All 639 hits were screened, with at most 10 hits per query and `screened_top_k` equal to `hit_count` in every record. Groups: locate 16 queries and 134 hits, norm 18 queries and 149 hits, saturation 40 queries and 356 hits.
- `verification.json` lists 79 quote checks, with 79 local matches and 0 local mismatches. Local checks use case and whitespace normalization against saved evidence. The official publication gate independently re-fetches each source URL and runs `scripts/aii_verify_quotes.py`. That gate is pending here and was not claimed as run.
- `verification.json` also records URL status, metadata checks, discrepancies, and limitations. Citation chasing through OpenAlex and Semantic Scholar APIs failed with HTTP 429, so forward citation lists were not enumerated.
