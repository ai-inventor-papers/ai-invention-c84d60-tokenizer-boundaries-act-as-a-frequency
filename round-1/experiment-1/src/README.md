# Tokenizer boundaries as word-frequency codes

The experiment tests how BPE and Unigram tokenizer boundary layouts encode word frequency beyond a character Kneser-Ney baseline on the WikiText-2 train split. It compares matched realized vocabularies in ordinary and stripped modes at nominal sizes 4000 and 8000. The primary cell is ordinary_nom4000_real4000.

## What the experiment tests

The data came from the Salesforce/wikitext wikitext-2-raw-v1 train split with 36,718 lines, 10,929,708 characters, 1,290,417 train word occurrences and 337,974 held-out occurrences. Normalization applies unicodedata.normalize('NFKC', line).lower(), then the regex [a-z]+(?:'[a-z]+)? with minimum word length 2. The type partitions were E1 26,673, E2 15,259 and E3 11,111, and fold ids use blake2b mod 5. Ordinary mode keeps all 1,290,417 train occurrences with vocab 54,013. Stripped mode strips train occurrences of E2 held-out types (count at least 2), keeping 142,956 occurrences and removing 1,147,461 (0.889217 fraction), with vocab 41,140. The E2 type set has 12,873 types seen in train, fraction 0.8436332656.

The base scores come from a dense character Kneser-Ney model of order 4 with discount 0.75 in letters, all and raw conventions. Delta_T_sig is marked Spearman correlation minus base Spearman correlation, and D_sig is Unigram Delta_T minus BPE Delta_T. B_extra_T is the OOF boundary-layout correlation minus the length-only OOF correlation. OOF boundary baselines include length-only ridge, a 17-column boundary ridge, content char TF-IDF and linear ridge, morph, density, no-length and HistGB variants.

Layout interventions are cf, cf_content, null and shared. The cf transplant uses exact-marginal derangement on test and train occurrences, while cf_content uses content-matched suffix-stratum donors. Null uses length-conditioned random cuts, and shared uses one realization for both roles so D_shared is exactly zero. Paired bootstrap CIs use seed 0, and the verdict thresholds are TH_Q_D 0.010, TH_B_EXTRA 0.03, TH_D_CF 0.005, TH_B_EXTRA_CF 0.01 and UNDERPOWERED_HALF_WIDTH 0.010.

Four matched cells were realized as ordinary_nom4000_real4000, ordinary_nom8000_real8000, stripped_nom4000_real4000 and stripped_nom8000_real8000, with E2 common encodability 1.0 in each cell.

## Repository layout

- `method.py` is the root entry point. It accepts root, target full or smoke, bootstrap B, --execute-only, --assemble-only, --no-audit and --summary-file, then delegates to the package.
- `src/aiiexp/` holds the implementation modules pipeline.py, cells.py, bootstrap.py, config.py, tokenizers_mod.py, features.py, data.py, kn.py, verdicts.py, checks.py, interventions.py, method.py, logging_util.py, assembly.py and resume_full.py.
- `full_method_out.json` is the assembled exp_gen_sol_out result with 32,472,681 bytes, 15,259 examples and 45 metadata checks. It contains the verdict, checks, deviations, headline audit and summary.
- `verdict_table.json` contains thresholds, primary_cell_id, replication, aggregates and the four cell verdict rows.
- `artifacts/` holds raw outputs including tokenizers, layouts, scores, metrics_true, boundary, interventions, bootstrap JSON and NPZ files, order_slice.json, data_meta.json, type_table.json and timing_memory.json.
- `results/` holds run_facts.json, headline_audit.py, headline_audit.json, headline_audit_run.json, summary_text.json, summary.txt, chart_spec_fig1.json, chart_spec_fig2.json, chart_spec_fig3.json and fig_plotted_values.json.
- `logs/` holds venv_setup.stdout, pip_install.stdout, tokenizers_pin.stdout, pip_freeze.txt, full_run.log, full_method_run.stdout and resume_full.stdout.
- `checkpoints/` holds phase_01_data to phase_06_interventions and phase_08_order_slice JSON checkpoints.
- `scratch/` holds the working dataset cache under scratch/hf_cache and load_test.py, and is deleted before publication.
- `smoke_run/` is the dry run on a 600k-character slice with B 10 and elapsed 65.41 seconds. It has four cells ordinary_nom4000_real4000, ordinary_nom8000_real5779, stripped_nom4000_real4000 and stripped_nom8000_real5471, a valid schema_validation.json and full_method_out.json with 5,171,586 bytes and 1,871 examples.
- `requirements.txt` pins 46 packages with exact versions.
- `pyproject.toml` declares project aiiexp version 0.1.0, requires Python >=3.12, lists the dependencies and sets uv package false.
- `figures/` holds three figures, each as a PDF and PNG pair: fig1_D_letters_by_cell, fig2_primary_interventions and fig3_D_letters_ci_endpoints. They are listed in the Figures section below.

## Figures

Three figures are stored under `figures/` as PDF and PNG pairs, rendered from their JSON specs in `results/` with `chart_gen.py`.

- `fig1_D_letters_by_cell` is a bar chart of D_letters point estimates for Ordinary 4000 (primary), Ordinary 8000, Stripped 4000 and Stripped 8000, with values 0.052641, 0.067461, 0.006824 and 0.007891.
- `fig2_primary_interventions` is a bar chart of primary-cell D_letters for true boundaries, cf transplant, cf content, null and shared, with values 0.052641, 0.017300, 0.018100, 0.007240 and 0.0.
- `fig3_D_letters_ci_endpoints` is a dumbbell chart of the bootstrap 95% CI lower and upper endpoints for D_letters across the four cells, with each CI width shown as a label.

Exact plotted values are recorded in `results/fig_plotted_values.json`.

## Running the experiment

From the repository root, create the virtual environment and install the pinned requirements.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python requirements.txt
./.venv/bin/python method.py . full
```

The full command requests the planned bootstrap B 2000 by default. The recorded full execution was interrupted at P8 and finished from saved P1-P7 artifacts with the resume driver.

```bash
./.venv/bin/python src/aiiexp/resume_full.py . 5
```

The resume driver reconstructs cell arrays from raw score artifacts without recomputing P5 or P7. It then runs paired bootstrap at B 5, order slice, verdict, headline audit and assembly unless --execute-only is given.

The smoke dry run uses its own root and target.

```bash
./.venv/bin/python method.py smoke_run smoke 10
```

To rerun the independent audit directly, use the audit script.

```bash
./.venv/bin/python results/headline_audit.py --root . --B 5
```

To rebuild full_method_out.json from saved artifacts, use --assemble-only. To skip output assembly during execution add --execute-only, and to skip the audit add --no-audit.

## Output locations

The full run writes full_method_out.json and verdict_table.json at repository root. Raw and intermediate files go to artifacts/, results/, logs/ and checkpoints/, while smoke output goes to smoke_run/.

results/run_facts.json records target full, B_requested 2000, B_used 5, elapsed_seconds 5273.39, unit_all_pass true, primary_cell_id ordinary_nom4000_real4000, n_cells 4 and order_slice_B 500. timing_memory.json records wall seconds 5273.314 and max RSS 1027.3 MB. Phase times were P1 8.097, P2 38.3, P3 14.2, P4 0.694, P5/P6 1978.9, P7 1571.1, P8 10.099 and P9 16.521 seconds.

## Headline results and verdict

On the primary cell ordinary_nom4000_real4000, D_letters was 0.0526410674 with CI 0.0504598636 to 0.0558760927 and half-width 0.0027081145. The D_letters value is above TH_Q_D 0.010, so outcome_class and primary_outcome_flag are yes_gap_at_least_threshold. D_all was 0.0047160826 (CI 0.0024601886 to 0.0100987811) and D_raw was 0.0433666408 (CI 0.0408540626 to 0.0487570801), with both CIs excluding zero. D_all is below the 0.010 threshold and D_raw is above it in the alternative scoring convention.

Ordinary B_extra_T was 0.2775708644 for BPE (CI 0.2737254568 to 0.3024026312) and 0.3146502203 for Unigram (CI 0.3056869158 to 0.3306840550). Both points exceed TH_B_EXTRA 0.03 and both CIs exclude zero, so ordinary_cells_all_sidechannel_ordinary is true. Ordering diff_extra_T was -0.0370793559 (CI -0.0485379648 to -0.0200934387), so order_consistent_with_D_letters is true and ordering_unresolved is false. The aggregate cells_ordering_consistent_count is 1.

Transplant D_cf_letters was 0.0172998137 (CI 0.0111089728 to 0.0272074777). It exceeds TH_D_CF 0.005, its CI excludes zero, and D_cf_halved_relative_to_D_true is true, so transplant_criteria_ok is false and cells_transplant_criteria_ok_count is 0. B_extra_cf was -0.0016096303 for BPE (CI -0.0043413408 to -0.0004524091) and -0.0013714742 for Unigram (CI -0.0069503691 to -0.0003888704), both at or below the TH_B_EXTRA_CF 0.010 floor, with cells_B_extra_cf_floor_both_ok_count 4.

Controls had D_cf_content_letters 0.0180995058 (CI 0.0168956633 to 0.0209943877) and D_null_letters 0.0072397248 (CI 0.0029711382 to 0.0089569701), with both CIs excluding zero. D_shared_letters was exactly 0 with CI endpoints 0 in all four cells. Aggregate counts are 4 content CI exclusions, 2 null CI exclusions and 4 shared exact zeros.

Replication among the other three cells is partial. ordinary_nom8000_real8000 had D_letters 0.0674612385 (CI 0.0656303426 to 0.0732410180) and is significant same sign. stripped_nom4000_real4000 had 0.0068238543 (CI 0.0010810460 to 0.0117994499) and stripped_nom8000_real8000 had 0.0078910200 (CI 0.0011847190 to 0.0121584713), both below threshold. n_significant_same_sign is 1 and verdict_flag is partial_replication_some_same_sign. Aggregates also report stripped_cells_all_ci_pair_excludes_zero true, stripped_cells_any_strong_sidechannel true and cells_underpowered_count 0.

The verdict records power underpowered false and half_width_D_letters 0.0027081145 for the primary cell. Metadata check T8_ci_half_width_D_letters_target PASS therefore reads the verdict result directly, and cells_underpowered_count is 0. This measured verdict result reflects the actual B 5 bootstrap and is not a planned B 2000 power calculation.

## Independent audit

results/headline_audit.py ran with audit B 5 in 19.393 seconds and wrote results/headline_audit.json. Its ranks use np.unique inverse-index group average ranks, its Spearman uses centered-rank dot product divided by sqrt(norms), and its bootstrap uses fresh np.random.default_rng(0) with one integers(0,n,size=n) draw per replicate and hand linear percentile interpolation. The audit is independent of aiiexp.features.spearman and aiiexp.bootstrap.bootstrap_set. It reads the score artifacts and type_table.json, and reads bootstrap artifacts only for reported comparison.

Across all four cells max_abs_point_diff was 0.0 and max_abs_ci_diff was 6.288372600415926e-18, with ci_comparison_count 8 per cell. Tolerances were 1e-8 for points and 1e-6 for CIs, so independent_rederivation_pass is true. Audit determinism checked donor_test_equal and donor_train_equal true in all four cells with n_common 15259, and determinism_pass is true.

For the primary cell the audit re-derived D_true_letters 0.0526410674 (CI 0.0504598636 to 0.0558760927), rho_base_letters 0.2779252774, rho_marked_true_b_letters 0.1930264051, rho_marked_true_u_letters 0.2456674725, B_extra_T__b 0.2775708644, B_extra_T__u 0.3146502203, diff_extra_T -0.0370793559, D_null_letters 0.0072397248, D_shared_letters 0.0, D_cf_letters 0.0172998137 and D_cfc_letters 0.0180995058. Primary point diffs were 0.0, and the largest primary CI diff was 3.469446951953614e-18 for D_cf_letters.

All five placebo tests were confirmed fail, with expected_fail and confirmed_fail true for each. Shuffled y on primary Q had mean D_letters 0.00023680 (CI -0.00040733 to 0.00088094) over 256 shuffles, and fraction_replicates_abs_D_ge_0_010 0.0546875. Shuffled marked boundary scores had mean 0.00043684 (CI -0.00096779 to 0.00184147) over 256 shuffles, and fraction 0.38671875. Shuffled y on primary M B_extra gave BPE mean -0.00040665 (CI -0.00145055 to 0.00063726) and Unigram mean -0.00017583 (CI -0.00130399 to 0.00095234). Role placeholder and boundary-equals-length placeholder had zero values, each with n_bootstrap 5. Overall placebo_confirmed_fail is true, and audit elapsed seconds was 19.393.

## Deviations and failed checks

resume_full.stdout reports 45 metadata checks. Of these, 43 are PASS and 2 are FAIL. The failed IDs are F6_bootstrap_B_reporting and F5_cut_order. F6 reports primary_B 5 against the required primary 2000 and secondaries in {2000,1000}. F5 reports B 5 in every cell even though RSS 1027.3 MB is <=4096 and wall seconds 5273.314 are <=14400.

The reduced bootstrap deviation is D_reduced_bootstrap_B_due_interrupt. The full run was interrupted at P8 and resumed with B 5 per cell, while the plan requested B 2000 for primary and secondaries with a 1000 fallback only under F6 slow fallback. This deviation therefore causes F6 and F5 to fail. The metadata deviation D_bootstrap_B_actual records 5 for all four cells.

- D_smoke_scale records that smoke_run used a 600k-character slice and smaller bootstrap B, with B_used 10. It was a dry run and schema estimate only, with no verdict adjudication.
- D_order_slice_B records that order-slice bootstrap uses B 500 and seed 0 in all runs including smoke, independent of main B.
- D_order_slice_slice_source records that order slice iterates stored train-split lines for the first 600k characters then splits 80/20. The full slice has 1,923 lines, 601,055 characters, 1,871 E2 types and realized 4000. Smoke order slice nests into its remaining train lines of about 470k characters.
- F10_actual_dataset_counts records actual strip occurrences 142,956 against planning expectation 142,947, a difference of 9, with removed fraction 0.8892172065 against expected 0.8892. Actual n_lines 36,718, W_train 1,290,417, W_held 337,974, E2 15,259 and E2 seen fraction 0.8436332656 are recorded.
- F8_viterbi_deferred records that HF tokenizers Unigram does not expose an all-segmentation or Viterbi lattice enumerator. Attribute inspection was attempted, the feature was deferred and no lattice sensitivity run was carried out.
- D_donor_assignment_exact_marginal_implementation records that cf test and train use cyclic exact-marginal derangement with Hall-condition occurrence-weighted fallback instead of iid rng.choice pseudocode. cf_content test uses suffix-stratum uniform donors with trailing1 fallback, and train uses occurrence-weighted donors. Null and shared use vectorized random cuts, and untransplanted rows are retained and reported. In every cell cf fallback_strata is 1, untransplanted train occurrences 1 and untransplanted test types 1. For cf_content, untransplanted test types 1, untransplanted train occurrences 1 and empty donor types 1.
- F3_coverage_rescue was not triggered, and E2 common encodability was 1.0 for all four cells.
- F4_kn_nltk_semantics records that dense KN uses continuation-count interpolation matched to installed NLTK KneserNeyInterpolated on toy orders 3, 4 and 5.
- D_realized_sizes_recorded records realized sizes 4000, 8000, 4000 and 8000 matching the cell ids, with no retrain attempts recorded for F2 matching.
- D_T5_timing_measurement records that full-scale time and RSS were measured directly during the full run. Smoke B 10 gave the pre-run estimate, and no separate one-cell B 100 bootstrap projection artifact was written.

## Restoring removed files

- `.venv/` was deleted. Restore it with `uv venv --python 3.12 .venv` followed by `uv pip install --python .venv/bin/python requirements.txt`.
- `scratch/` was deleted. Restore it by downloading the dataset with `./.venv/bin/python method.py . full`, which loads Salesforce/wikitext wikitext-2-raw-v1 train split and writes the cache under `scratch/hf_cache`.
- `checkpoints/` was deleted. Restore it by running the full protocol with `./.venv/bin/python method.py . full`, which regenerates phase checkpoints.
- `src/aiiexp/__pycache__/` was deleted. Restore it by running `./.venv/bin/python method.py . full`, whose module imports regenerate the bytecode cache.
- `smoke_run/checkpoints/` was deleted. Restore it by rerunning `./.venv/bin/python method.py smoke_run smoke 10`.

The kept `results/`, `artifacts/` and `logs/` stay on the run volume. The published repository skips files of 100 MB or larger.
