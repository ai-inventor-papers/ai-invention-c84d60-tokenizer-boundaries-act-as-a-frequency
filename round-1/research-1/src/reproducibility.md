# Reproducing the desk research

## Scope and recorded date

This artifact is desk research only. The work used web search, page and PDF fetch, full-text keyword greps, and local quote checks. No experiments were run, no datasets were downloaded, no model training was carried out, and no paid LLM calls were made.

The recorded search date is 2026-12-24. A later harness header showed a different calendar date, so these records keep the plan date 2026-12-24. `tools/run_search_batch.py` also fixes 2026-12-24 as the date written into every search record.

## Skills, tools, and environment

The searches and fetches use the aii-web-tools skill. The skill directory is represented here by the placeholder `AII_WEB_TOOLS_DIR`. The scripts used, named relative to that directory, are:

- `scripts/aii_fast_web_search.py`
- `scripts/aii_fast_web_fetch.py`
- `scripts/aii_verify_quotes.py`

Local batch helpers call the first two scripts through the ability-client venv interpreter represented by the placeholder `PY`. `AII_WEB_TOOLS_DIR` and `PY` are setup variables for portable invocation, not search values. The retained helpers read `AII_WEB_TOOLS_DIR` for the skill directory and `PY` for the interpreter, falling back to the running interpreter when `PY` is unset. Set those variables when retracing outside the original layout. No install path is recorded in this guide.

Search jobs used the modes `general` and `scholarly` as recorded in the job lists. Search records report the engines `ddgs`, `exa`, `serper`, `crossref`, and `openalex`.

Environment variable names consulted or relevant were:

- Search provider and model names: `SERPER_API_KEY`, `EXA_API_KEY`, `LINKUP_API_KEY`, `TAVILY_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `OR_API_KEY`, `LEANEXPLORE_API_KEY`.
- Harness, state, and proxy names: `AII_COST_LEDGER`, `AII_DATA_DIR`, `AII_FREE_TOOLS`, `AII_KEENABLE`, `AII_POLITE_CONTACT`, `AII_ABILITY_CLIENT_ENABLED`, `AII_PORT_BASE`, `AII_PORT_COUNT`, `AII_TURN_DEADLINE_EPOCH`, `AII_TURN_DEADLINE_STATE`, `AII_TURN_LIMIT_S`, `AII_LOCAL_HELD_SINCE`, `AII_LOCAL_HELD_FILE`, `HTTP_PROXY`, `HTTPS_PROXY`.

Only these names were recorded. Their values were never printed or stored. `AII_ABILITY_CLIENT_ENABLED` was used only as a standalone setting name, without a recorded value.

## Restart and what survived

The environment was restarted mid-task and all processes stopped. Pre-restart scratch trial files were not kept, per the restart note. The tool helpers and job lists survived. Work resumed by rebuilding search, fetch, and grep evidence in `scratch`, then rerunning the registry and verification builders. The rebuilt evidence has 74 search records, 47 fetch records, and 34 grep records, plus direct fetches and custom greps for lead abstracts and HTML checks. No experiment was restarted because none was run.

Long-running batch processes that were interrupted must be rerun from their retained job lists. The helpers append one record per job, so a clean restore starts from fresh `scratch/*_records.jsonl` files.

## Recorded queries and screening

`search_log.json` records 74 queries and 639 returned hits. All returned hits were screened. The screening rule is `screened_top_k` equal to `hit_count` for every query, with at most 10 hits per query. By group: 16 locate queries returned 134 hits, 18 norm queries returned 149 hits, and 40 saturation queries returned 356 hits.

The job ids are L01 to L10 plus scholarly variants L01s to L06s for locate, N01 to N18 for norm, and S01g to S20g plus S01s to S20s for saturation. Engine counts across the 74 queries are ddgs 29, exa 15, crossref 14, openalex 8, and serper 8.

`search_log.json` lists the queries in recorded order, with locate first, norm next, and saturation last. The full ordered query list is inserted here by the assembler:

1. `L02` [general via ddgs; 2026-12-24; 7 hits] No Single Tokenizer Feature Reliably Predicts Downstream LM Performance Lopardo
2. `L02s` [scholarly via crossref; 2026-12-24; 10 hits] No Single Tokenizer Feature Reliably Predicts Downstream Language Model Performance
3. `L03s` [scholarly via openalex; 2026-12-24; 9 hits] TokSuite tokenizer benchmark suite evaluation
4. `L04` [general via ddgs; 2026-12-24; 7 hits] The Price of Token Boundaries Du Chen arXiv
5. `L01s` [scholarly via serper; 2026-12-24; 9 hits] Objective vs Search Decomposing What Makes a Good Tokeniser
6. `L01` [general via exa; 2026-12-24; 9 hits] Objective vs. Search: Decomposing What Makes a Good Tokeniser Yavuz
7. `L05` [general via ddgs; 2026-12-24; 7 hits] Tokenization Is More Than Compression Schmidt arXiv
8. `L03` [general via exa; 2026-12-24; 10 hits] TokSuite tokenizer evaluation benchmark ICML 2026
9. `L05s` [scholarly via serper; 2026-12-24; 9 hits] Tokenization Is More Than Compression
10. `L04s` [scholarly via crossref; 2026-12-24; 10 hits] The Price of Token Boundaries tokenizer
11. `L06` [general via ddgs; 2026-12-24; 7 hits] "Lexically Grounded Subword Segmentation" EMNLP 2024
12. `L08` [general via ddgs; 2026-12-24; 7 hits] Tokenization Is More Than Compression Schmidt 2402.18376
13. `L09` [general via ddgs; 2026-12-24; 7 hits] "The Price of Token Boundaries"
14. `L06s` [scholarly via crossref; 2026-12-24; 10 hits] Lexically Grounded Subword Segmentation
15. `L10` [general via ddgs; 2026-12-24; 7 hits] No Single Tokenizer Feature Reliably Predicts findings emnlp 2026 aclanthology
16. `L07` [general via exa; 2026-12-24; 9 hits] toksuite github tokenizer benchmark word frequency slice
17. `N03` [scholarly via openalex; 2026-12-24; 10 hits] An Empirical Investigation of Statistical Significance in NLP Berg-Kirkpatrick
18. `N01` [general via ddgs; 2026-12-24; 7 hits] Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing Dror
19. `N04` [general via ddgs; 2026-12-24; 7 hits] Bootstrapping clustered data Field Welsh 2007
20. `N02` [general via ddgs; 2026-12-24; 7 hits] Statistical Significance Tests for Machine Translation Evaluation Koehn 2004
21. `N05` [general via ddgs; 2026-12-24; 7 hits] hierarchical bootstrap two-level resampling clusters units confidence interval
22. `N06` [scholarly via openalex; 2026-12-24; 10 hits] cluster bootstrap standard errors clustered data
23. `N07` [general via ddgs; 2026-12-24; 7 hits] The preregistration revolution Nosek 2018 PNAS
24. `N11` [general via ddgs; 2026-12-24; 7 hits] Kneser-Ney interpolated formula discount continuation counts
25. `N10` [scholarly via crossref; 2026-12-24; 10 hits] An Empirical Study of Smoothing Techniques for Language Modeling Chen Goodman
26. `N08` [general via exa; 2026-12-24; 10 hits] A manifesto for reproducible science Munafo 2017
27. `N13` [general via ddgs; 2026-12-24; 7 hits] srilm ngram-discount kneser ney discount 0.75 kenlm
28. `N14` [scholarly via openalex; 2026-12-24; 10 hits] Improved backing-off for m-gram language modeling Kneser Ney 1995
29. `N09` [general via exa; 2026-12-24; 10 hits] preregistered decision rules outcome mapping machine learning
30. `N12` [general via exa; 2026-12-24; 10 hits] NLTK KneserNeyInterpolated source nltk lm models.py
31. `N15` [general via ddgs; 2026-12-24; 7 hits] An Empirical Investigation of Statistical Significance in NLP Berg-Kirkpatrick 2014 aclanthology
32. `N18` [general via ddgs; 2026-12-24; 7 hits] hierarchical bootstrap resampling two levels examples psychology paper
33. `N16` [general via ddgs; 2026-12-24; 7 hits] "An Empirical Study of Smoothing Techniques for Language Modeling" Chen Goodman pdf
34. `N17` [general via exa; 2026-12-24; 9 hits] Jurafsky Martin Speech and Language Processing chapter 3 n-gram pdf
35. `S01g` [general via ddgs; 2026-12-24; 7 hits] character n-gram word frequency tokenizer boundaries
36. `S01s` [scholarly via serper; 2026-12-24; 9 hits] character n-gram word frequency tokenizer boundaries
37. `S03g` [general via ddgs; 2026-12-24; 7 hits] tokenizer piece boundary frequency code
38. `S02s` [scholarly via crossref; 2026-12-24; 10 hits] boundary layout frequency side channel
39. `S03s` [scholarly via serper; 2026-12-24; 9 hits] tokenizer piece boundary frequency code
40. `S04g` [general via ddgs; 2026-12-24; 7 hits] tokenizer boundaries predict word frequency
41. `S05g` [general via ddgs; 2026-12-24; 7 hits] boundary-aware character n-gram word frequency
42. `S05s` [scholarly via serper; 2026-12-24; 9 hits] boundary-aware character n-gram word frequency
43. `S04s` [scholarly via crossref; 2026-12-24; 10 hits] tokenizer boundaries predict word frequency
44. `S02g` [general via exa; 2026-12-24; 10 hits] boundary layout frequency side channel
45. `S07g` [general via ddgs; 2026-12-24; 7 hits] token count correlates with word frequency subword
46. `S07s` [scholarly via serper; 2026-12-24; 9 hits] token count correlates with word frequency subword
47. `S08g` [general via ddgs; 2026-12-24; 7 hits] BPE unigram matched vocabulary character n-gram word frequency
48. `S06s` [scholarly via crossref; 2026-12-24; 10 hits] subword segmentation frequency leakage character n-gram
49. `S08s` [scholarly via crossref; 2026-12-24; 10 hits] BPE unigram matched vocabulary character n-gram word frequency
50. `S09g` [general via exa; 2026-12-24; 10 hits] symbol-normalized character n-gram word frequency
51. `S09s` [scholarly via serper; 2026-12-24; 9 hits] symbol-normalized character n-gram word frequency
52. `S06g` [general via exa; 2026-12-24; 10 hits] subword segmentation frequency leakage character n-gram
53. `S10s` [scholarly via openalex; 2026-12-24; 10 hits] frequency-blind boundary transplant
54. `S12g` [general via ddgs; 2026-12-24; 7 hits] permuting token boundaries counterfactual
55. `S11s` [scholarly via crossref; 2026-12-24; 9 hits] boundary-layout transplant
56. `S12s` [scholarly via crossref; 2026-12-24; 10 hits] permuting token boundaries counterfactual
57. `S10g` [general via exa; 2026-12-24; 10 hits] frequency-blind boundary transplant
58. `S11g` [general via exa; 2026-12-24; 10 hits] boundary-layout transplant
59. `S14s` [scholarly via crossref; 2026-12-24; 10 hits] tokenizer boundary intervention causal mediation
60. `S15g` [general via ddgs; 2026-12-24; 7 hits] Huffman code length word frequency tokenizer
61. `S15s` [scholarly via openalex; 2026-12-24; 10 hits] Huffman code length word frequency tokenizer
62. `S13g` [general via exa; 2026-12-24; 9 hits] counterfactual token segmentation word frequency
63. `S13s` [scholarly via serper; 2026-12-24; 9 hits] counterfactual token segmentation word frequency
64. `S16g` [general via ddgs; 2026-12-24; 7 hits] frequent words fewer tokens subword segmentation
65. `S14g` [general via exa; 2026-12-24; 10 hits] tokenizer boundary intervention causal mediation
66. `S17g` [general via ddgs; 2026-12-24; 7 hits] word frequency prediction from tokenizer boundaries
67. `S18g` [general via ddgs; 2026-12-24; 7 hits] do tokenizer boundaries leak word frequency
68. `S16s` [scholarly via crossref; 2026-12-24; 10 hits] frequent words fewer tokens subword segmentation
69. `S19s` [scholarly via openalex; 2026-12-24; 10 hits] piece count word frequency correlation subword segmentation analysis
70. `S18s` [scholarly via crossref; 2026-12-24; 10 hits] do tokenizer boundaries leak word frequency
71. `S17s` [scholarly via crossref; 2026-12-24; 10 hits] word frequency prediction from tokenizer boundaries
72. `S20g` [general via ddgs; 2026-12-24; 7 hits] character n-gram predicts word frequency across tokenizers
73. `S20s` [scholarly via openalex; 2026-12-24; 10 hits] character n-gram predicts word frequency across tokenizers
74. `S19g` [general via exa; 2026-12-24; 10 hits] piece count word frequency correlation subword segmentation analysis

## Batch order and exact commands

The batch sequence was locate searches, landing and leadcheck fetches, adjacent and carried greps, norm searches and norm greps, norm fetches, saturation searches, and registry/verification synthesis. All commands run from the repository root.

The worker count is an optional second positional integer, default 4. The helper docstring shows a `--workers 4` style usage, but the code reads `sys.argv[2]` as a bare integer. Write `4` there, not `--workers 4`.

Locate and landing stage, producing 16 search records and 32 fetch records:

```
python3 tools/run_search_batch.py tools/jobs_locate.json 4
python3 tools/run_fetch_batch.py tools/jobs_landing.json 4
python3 tools/run_fetch_batch.py tools/jobs_leadcheck.json 4
```

Adjacent, premise, and carried grep stage, producing 21 grep records:

```
python3 tools/run_grep_batch.py tools/jobs_grep_adj.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_adj2.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_premise.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_carried.json 4
```

Norm search, norm grep, and norm fetch stage, producing 18 search records, 13 grep records, and 15 fetch records:

```
python3 tools/run_search_batch.py tools/jobs_norms.json 4
python3 tools/run_search_batch.py tools/jobs_norms2.json 4
python3 tools/run_grep_batch.py tools/jobs_grep_norms.json 4
python3 tools/run_fetch_batch.py tools/jobs_normfetch.json 4
```

Saturation stage, producing 40 search records:

```
python3 tools/run_search_batch.py tools/jobs_sat.json 4
```

The batch totals are 74 search records, 47 fetch records, and 34 grep records. The two builders write the generated deliverables:

```
python3 scratch/build_registry.py
python3 scratch/build_verification.py
```

`build_registry.py` writes `sources_registry.json`. `build_verification.py` reads that registry, checks each quote against saved evidence, and writes `verification.json`.

`tools/jobs_cites.json` was attempted only. Citation chasing through OpenAlex and Semantic Scholar APIs returned HTTP 429, so the six citation fetch jobs did not produce evidence and the forward citation chase was not done.

## Fetching, grepping, and timings

Landing pages and lead abstracts were capped at 3500 to 8000 characters. Norm source pages were capped from 1500 to 16000 characters. PDF fetch and grep jobs received full extracted text through PyMuPDF inside the skill. Grep jobs requested 25 to 30 matches with 280 to 360 characters of context, with one NLTK source grep requesting 40 matches.

Recorded per-job elapsed times are:

- Search: 74 records, 2.1 to 15.6 seconds per job.
- Fetch: 47 records, 0.9 to 24.8 seconds per job.
- Grep: 34 records, 1.1 to 25.0 seconds per job.

The batches ran concurrently with the default four workers, so these are per-job elapsed times rather than batch wall times.

After the restart, a few evidence files were saved by direct fetch or grep calls rather than by a jobs list. Examples are `scratch/fetched/pages/ffe_exp6.txt`, `scratch/fetched/pages/yavuz_acl.txt`, `scratch/fetched/grep/lexground_html.txt`, and directly saved landing abstracts. They are part of the evidence used by the builders.

Access limits recorded during fetching:

- The OpenReview forum page for Du and Chen returned 224 characters with a browser challenge. Peer-review status remained preprint from the arXiv PDF header.
- The PMLR TokSuite PDF returned 0 characters. The arXiv PDF 2512.20757 was substituted for full-text greps, while the PMLR landing page supplied the abstract and metadata.
- One OpenAlex DOI probe used a mis-guessed DOI and saved 0 characters.
- Citation API requests returned HTTP 429 as noted above.

## Quote checks and publication gate

Each quote was checked locally by case- and whitespace-normalized exact substring matching against saved fetch or grep evidence. `verification.json` reports 79 quote checks with 79 local matches and 0 local mismatches. It also lists URL status for the 44 registry records, metadata checks, discrepancies, and limitations. Metadata was checked on fetched landing pages, PDF headers, or arXiv comments.

Local checks are complete for this artifact. The official publication gate independently re-fetches each source URL and runs `scripts/aii_verify_quotes.py`. That gate is pending here and is not claimed as run. Since a source page can change or block re-fetching, a quote that matched locally could still fail the gate.

## Retrace steps for a reader

1. Work from the repository root with a Python interpreter able to invoke the aii-web-tools skill scripts. Patch the helpers to read `AII_WEB_TOOLS_DIR` and `PY`, and let provider values come from environment variables without printing them.
2. Restore `scratch` from the retained `tools/jobs_*.json` lists by running the locate, landing, and leadcheck commands in the batch section. Each command writes raw output under `scratch/fetched` and appends records to the matching JSONL file.
3. Run the four adjacent, premise, and carried grep batches, then the norm searches, norm grep, and norm fetch batches.
4. Run the saturation search batch. Check the resulting hit tables against `search_log.json`, which is the recorded 2026-12-24 snapshot. Engines drift, so a new run can return a different hit set.
5. Re-run direct fetch or grep calls for evidence files not covered by the job lists, such as the prior-run Experiment 6 README, the Yavuz ACL Anthology page, and the Lexically Grounded arXiv HTML premise grep.
6. If the trial builders are restored with the evidence, run `python3 scratch/build_registry.py` first and `python3 scratch/build_verification.py` second.
7. Compare the rebuilt local quote checks with the 79 recorded matches and keep the publication gate as a separate pending check that re-fetches URLs and runs `scripts/aii_verify_quotes.py`.
8. Treat `tools/jobs_cites.json` as an optional citation chase. It is expected to encounter HTTP 429 in this environment, and the recorded saturation remains limited to the listed queries and top hits.
