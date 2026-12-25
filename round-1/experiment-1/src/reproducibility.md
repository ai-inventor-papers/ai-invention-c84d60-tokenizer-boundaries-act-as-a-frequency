# Reproducibility

Clone the repository and cd into its root before running the commands below. All paths in this document and in the scripts are relative to that root.

## Environment and pinned packages

requirements.txt pins 46 packages with exact versions, including tokenizers==0.23.1, numpy==2.5.5, scipy==1.18.1, pandas==3.1.2, scikit-learn==1.10.0, nltk==3.10.4, datasets==5.2.0, huggingface-hub==1.33.0, psutil==7.2.2, loguru==0.8.0 and matplotlib==3.11.2. pyproject.toml requires Python >=3.12, lists the same dependencies and sets uv package false. logs/tokenizers_pin.stdout recorded tokenizers 0.23.1 replacing 1.0.1 and huggingface-hub 1.33.0 replacing 2.8.0.

The run used Python 3.12.14 and psutil 7.2.2 on CPU-only hardware with 16 GiB memory, 2 CPUs and 40 GB storage, with no GPU. The cgroup limits were memory.max 17179869184 and cpu.max 200000 100000. OMP_NUM_THREADS was 1 and TOKENIZERS_PARALLELISM was recorded as null.

Create the project virtual environment with uv and install the pinned requirements.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python requirements.txt
```

## Dataset download and cache

The dataset call is datasets.load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train'). Only the train split is used, and artifacts/data_meta.json records cache_file_sha256 57947bc7b58df4b19662c0609cc30651bc84328dab5fd588860b752072911789 and data_signature c8210f8ff4f4ead6452c907603aef54dd3ad40b03dad8f6905d80429df6b89a9.

The split has 36,718 lines and 10,929,708 characters. P1 reported 26,673 E1 types, 15,259 E2 types and 11,111 E3 types, with 1,290,417 train word occurrences and 337,974 held-out occurrences. It also reported 142,956 strip occurrences, vocab ordinary 54,013 and vocab stripped 41,140.

HF_HOME and the other Hugging Face cache environment variables are left at host defaults and are never overridden by the scripts. The optional AII_EXPERIMENT_ROOT environment variable defaults to the current directory. The Hugging Face dataset cache is under scratch/hf_cache.

Text normalization applies unicodedata.normalize('NFKC', line).lower(), a word regex of [a-z]+(?:'[a-z]+)? with min_word_len 2, and fold_id int.from_bytes(blake2b(w.encode(), digest_size=8).digest(), 'little') % 5. The five fold sizes were 5356, 5298, 5361, 5323 and 5335.

## Exact commands

```bash
./.venv/bin/python method.py . full
./.venv/bin/python method.py smoke_run smoke 10
./.venv/bin/python src/aiiexp/resume_full.py . 5
./.venv/bin/python results/headline_audit.py --root . --B 5
./.venv/bin/python method.py . full --assemble-only
```

The recorded full run began with the full command and was interrupted at P8. It was resumed with the resume driver at B 5 from saved P1-P7 artifacts. The uninterrupted full command defaults to requested B 2000, so the recorded tables correspond to actual B 5 and not to default B 2000. The resume driver reconstructs cell arrays from raw score artifacts without recomputing P5 or P7, then runs paired bootstrap, order slice, verdict, audit and assembly.

The smoke run uses its own root and the smoke target with B 10. Add --execute-only to stop before output assembly, --no-audit to skip the separate audit, or --assemble-only to rebuild full_method_out.json from saved artifacts.

## Seeds and configuration

src/aiiexp/config.py sets KN_ORDER 4, KN_D 0.75, NOMINAL_SIZES 4000 and 8000, MODES ordinary and stripped, BOOTSTRAP_SEED 0, BOOTSTRAP_B 2000, BOOTSTRAP_B_SLICE 500, SLICE_CHARS 600000 and SLICE_ORDERS 3, 4 and 5. Layout seeds are cf 7, cf_content 11, null 13 and shared 17. Symbol ids map a-z to 0..25, apostrophe 26, caret 27, dollar 28 and pipe 29, with V_SYMBOLS 30, BASE 32 and PAD 30. The verdict thresholds are TH_Q_D 0.010, TH_B_EXTRA 0.03, TH_D_CF 0.005, TH_B_EXTRA_CF 0.01 and UNDERPOWERED_HALF_WIDTH 0.010.

## Run protocol and actual bootstrap

Unit checks T0 to T2 precede P1 to P10, which are orchestrated by src/aiiexp/pipeline.py, and P11 assembles full_method_out.json. P1 loads and prepares the train split. P2 fits and matches BPE and Unigram tokenizers in ordinary and stripped modes at nominal 4000 and 8000. P3 encodes train and held-out layouts and coverage. P4 computes base character Kneser-Ney scores. P5 and P6 compute true marked scores, Q metrics and OOF boundary baselines. P7 assigns cf, cf_content, null and shared interventions. P8 runs paired bootstrap. P9 runs order 3, 4 and 5 sensitivity on a 600k-character slice. P10 writes verdict_table.json.

The four matched cells are ordinary_nom4000_real4000, ordinary_nom8000_real8000, stripped_nom4000_real4000 and stripped_nom8000_real8000, realized 4000 and 8000 as named. The primary cell is ordinary_nom4000_real4000. The actual full bootstrap used B 5 per cell, recorded as deviation D_reduced_bootstrap_B_due_interrupt, whereas the plan requested B 2000 for primary and secondaries with a 1000 fallback allowed only under F6 slow fallback. Order-slice bootstrap uses B 500 and seed 0.

Because actual B is 5, metadata checks F6_bootstrap_B_reporting and F5_cut_order failed. The T8 verdict result was read directly and records half_width_D_letters 0.0027081145 for the primary cell, underpowered false and cells_underpowered_count 0. The measured value at B 5 is not a planned B 2000 power calculation.

## Runtime and output locations

artifacts/timing_memory.json records wall_seconds_recorded 5273.314, max_observed_rss_mb 1027.3 and phase times P1_data 8.097, P2_tokenizers 38.3, P3_layouts 14.2, P4_base_scores 0.694, P5_P6_true_metrics 1978.9, P7_interventions 1571.1, P8_bootstrap 10.099 and P9_order_slice 16.521 seconds. results/run_facts.json records B_requested 2000, B_used 5, elapsed_seconds 5273.39, unit_all_pass true, n_cells 4 and order_slice_B 500.

The full run writes full_method_out.json at repository root with 32,472,681 bytes, 15,259 examples and 45 metadata checks. It also writes verdict_table.json at repository root, with raw and intermediate files in artifacts/, results/, logs/ and checkpoints/. The smoke run writes smoke_run/full_method_out.json with 5,171,586 bytes and 1,871 examples, a valid schema_validation.json of format exp_gen_sol_out, elapsed_seconds 65.41, B_requested 10, B_used 10 and 4 cells.

The three figures under figures/ are fig1_D_letters_by_cell.pdf and .png, fig2_primary_interventions.pdf and .png, and fig3_D_letters_ci_endpoints.pdf and .png. They are rendered from results/chart_spec_fig1.json, results/chart_spec_fig2.json and results/chart_spec_fig3.json with chart_gen.py under the project venv. The specs render deterministically, and the exact plotted numbers for every row are recorded in results/fig_plotted_values.json.

## Audit re-derivation and placebo tests

The independent audit script is results/headline_audit.py with audit_B 5. results/headline_audit_run.json records returncode 0 and elapsed_seconds 19.971, and results/headline_audit.json records elapsed_seconds 19.393.

The audit recomputes ranks with np.unique inverse-index group average ranks, uses centered-rank dot product divided by sqrt(norms) for Spearman, and runs bootstrap with a fresh np.random.default_rng(0), one integers(0,n,size=n) draw per replicate and hand linear percentile interpolation. It is explicitly independent of aiiexp.features.spearman and aiiexp.bootstrap.bootstrap_set. It reads the four scores artifacts and artifacts/type_table.json, and reads the four bootstrap JSON artifacts only for reported comparison.

Each cell has ci_comparison_count 8. Across all four cells max_abs_point_diff was 0.0, and max_abs_ci_diff was 6.288372600415926e-18. The primary cell largest CI diff was 3.469446951953614e-18 for D_cf_letters. Tolerance was 1e-8 for points and 1e-6 for CIs, and independent_rederivation_pass is true. Reformulated primary points matched reported values: D_true_letters 0.05264106740253066 with CI 0.0504598636089992 to 0.055876092695807816, B_extra_T__b 0.2775708643589997, B_extra_T__u 0.3146502202896878, diff_extra_T -0.03707935593068812, D_null_letters 0.007239724825684857 and D_shared_letters 0.0.

Determinism checked donor_test_equal true and donor_train_equal true for all four cells with n_common 15259. determinism_pass is true, and the overall audit fields report independent_rederivation_pass true, placebo_confirmed_fail true, max_abs_ci_diff 6.288372600415926e-18, max_abs_point_diff 0.0, ci_tolerance 1e-6 and point_tolerance 1e-8.

All five placebo tests have expected_fail true and confirmed_fail true, so placebo_confirmed_fail is true. Their thresholds are absolute mean D at least 0.010 with CI excluding zero for Q tests, and ordinary side-channel B_extra at least 0.03 with CI excluding zero for both roles for M tests.

- Shuffled y primary Q used 256 independent shuffles, mean_point_D_letters 0.00023680364637714268, sd 0.00525822592503449, CI -0.00040732902943958234 to 0.0008809363221938676, half_width 0.000644132675816725, fraction_replicates_abs_D_ge_0_010 0.0546875, reference_true_D_letters 0.05264106740253066 and reference permutation p-value 0.0038910505836575876. significant_gap false and confirmed_fail true.
- Shuffled marked boundary scores primary Q used 256 shuffles, mean_point_D_letters 0.0004368359221503396, sd 0.0114663725478139, CI -0.0009677947149568631 to 0.0018414665592575423, half_width 0.0014046306371072027 and fraction_replicates_abs_D_ge_0_010 0.38671875. significant_gap false and confirmed_fail true.
- Role placeholder primary Q replaced the Unigram marked score vector by the BPE vector. D_letters was identically 0 with CI 0 to 0, sd 0 and half_width 0 at n_bootstrap 5. significant_gap false and confirmed_fail true.
- Shuffled y primary M B_extra used 256 shuffles. BPE mean_point_B_extra_b was -0.00040664809268351637 with CI -0.001450554737184979 to 0.0006372585518179463. Unigram mean_point_B_extra_u was -0.00017583133757061146 with CI -0.0013039997568546997 to 0.0009523370817134768. sidechannel_ordinary false and confirmed_fail true.
- Boundary equals length placeholder primary M set boundary-layout OOF predictions equal to length-only OOF predictions. B_extra was identically 0 for both roles with CI 0 to 0 at n_bootstrap 5. sidechannel_ordinary false and confirmed_fail true.

The permutation CI method was mean plus or minus 1.96 times sd divided by sqrt(reps) across independent permutation draws.

## Deviations

The metadata records D_reduced_bootstrap_B_due_interrupt and D_bootstrap_B_actual. The full run was interrupted at P8 and resumed with B 5 in all four cells, so F6_bootstrap_B_reporting and F5_cut_order failed while 45 metadata checks contain 43 PASS and 2 FAIL. D_smoke_scale records the 600k-character slice and B 10 dry run without verdict adjudication. D_order_slice_B records B 500 seed 0 in all runs. D_order_slice_slice_source gives the 600k-character train slice with 1,923 lines, 601,055 characters, 1,871 E2 types and realized 4000. F10_actual_dataset_counts records strip occurrences 142,956 against planning 142,947. F8_viterbi_deferred records that no HF Unigram all-segmentation or Viterbi enumerator was available. D_donor_assignment_exact_marginal_implementation documents exact-marginal donor assignment and fallback counts of 1. D_T5_timing_measurement records direct full-run timing and RSS with no separate B 100 projection. F3 coverage rescue was not triggered and F4 dense KN matched NLTK KneserNeyInterpolated on toy orders 3, 4 and 5.
