# Protocol

This protocol records the preregistered design, scoring rules, verdict rules and recorded deviations for the BPE and Unigram tokenizer-boundary experiment on WikiText-2.

## Cells, sets and preprocessing

The dataset is Salesforce/wikitext wikitext-2-raw-v1 train split, loaded only on the train split with 36,718 lines and 10,929,708 characters. The 80/20 line split gives 29,374 train lines and 7,344 held-out lines. Normalization applies unicodedata.normalize('NFKC', line).lower(), followed by regex [a-z]+(?:'[a-z]+)? and minimum word length 2. Held-out word types are partitioned by held-out count. E1 has count at least 1 (26,673 types), E2 has count at least 2 (15,259 types) and E3 has count at least 3 (11,111 types). The E2 type set has 12,873 types also seen in train, a fraction of 0.8436332656. Fold ids are int.from_bytes(blake2b(w.encode(), digest_size=8).digest(), 'little') % 5, with fold sizes 5356, 5298, 5361, 5323 and 5335.

Ordinary mode uses all 1,290,417 train word occurrences and 54,013 types. Stripped mode removes train occurrences of E2 held-out types (count at least 2), leaving 142,956 occurrences, removing 1,147,461 or 0.8892172065 of train occurrences, and leaving 41,140 types.

There are two modes ordinary and stripped and two nominal sizes 4000 and 8000. The four matched tokenizer cells are ordinary_nom4000_real4000, ordinary_nom8000_real8000, stripped_nom4000_real4000 and stripped_nom8000_real8000. BPE and Unigram share the same realized size in each cell, and the recorded realized sizes are 4000, 8000, 4000 and 8000 for the cells in that order. E2 encodability was 1.0 in every cell and F3 coverage rescue was not triggered. The primary cell is ordinary_nom4000_real4000.

The primary evaluation set S0 is E2 types encodable in both roles with finite base and marked scores, n 15,259 in every cell. E1 and E3 are sensitivity sets. Transplant-comparable sets S_cf and S_cfc each have n 15,258.

## Scores, metrics and baselines

The base model is a dense character Kneser-Ney model of order 4 with discount 0.75 and symbol alphabet 30, using continuation-count interpolation matched to NLTK KneserNeyInterpolated on toy orders 3, 4 and 5. Characters are scored under letters, all and raw conventions. The primary scoring convention letters is mean log2 P over word-character positions only, with denominator L.

For each role, rho_base_sig is the Spearman correlation between base scores and held-out log frequency, and rho_marked_sig is the marked-score correlation. Delta_T_sig is rho_marked_sig minus rho_base_sig. D_sig is Delta_T_unigram minus Delta_T_bpe. The primary statistic is D_letters. Partial Spearman and mutual-information quartile diagnostics are reported alongside these metrics.

The boundary-layout baseline is an out-of-fold 5-fold ridge model with alpha 1.0 and standard scaling. B_extra_T is rho_boundary minus rho_length for each tokenizer role. Further role contrasts are B_extra_content_T against char_combined, B_extra_layout_T against density, B_extra_morph_T and B_extra_no_len_T. The fitted baselines are length-only ridge, 17-column boundary ridge, 16-column boundary ridge without length, length-plus-piece-count density ridge, morph suffix layout ridge, character TF-IDF with ngram range (2,4) and sublinear_tf, char LS ridge, combined TF-IDF and LS ridge, and HistGB. All folds use fold_id.

## Interventions and bootstrap

The cf intervention is a frequency-blind boundary-only transplant using layout seed 7. Test and train donor assignment use exact-marginal cyclic derangement with Hall-condition occurrence-weighted fallback. The cf_content intervention is a content-matched transplant using seed 11, with test donors stratified by (L, last2 if L>=3 else last1) and trailing1 fallback, and occurrence-weighted train donors. The null intervention uses length-conditioned random cuts with seed 13. The shared intervention uses one realization fed to both roles with seed 17, making D_shared exactly zero. Untransplanted rows are retained and reported.

Paired bootstrap resampling uses sets S0, S_cf and S_cfc and seed 0. The plan requested BOOTSTRAP_B 2000 for the primary and secondaries, with 1000 fallback only under F6 slow fallback. The actual full bootstrap used B 5 in every cell because the run was interrupted at P8 and resumed through the resume driver. The interruption deviation is D_reduced_bootstrap_B_due_interrupt, and D_bootstrap_B_actual records 5 for all four cells. Order-slice bootstrap uses B 500 and seed 0 independently of main B. Smoke uses B 10.

## Preregistered steps

1. T0 to T2 unit checks run before the pipeline and report all_pass true.
2. P1 loads and prepares the WikiText-2 train split, token positions, type table, E1/E2/E3 masks and mode vocabularies.
3. P2 fits BPE and Unigram tokenizers for ordinary and stripped modes at nominal 4000 and 8000, applies matching and coverage rescue, and checks determinism by refit hashes.
4. P3 encodes train and held-out layouts for both roles, reports coverage and builds the E2 common mask.
5. P4 builds dense character Kneser-Ney base score streams for each mode.
6. P5 and P6 compute true marked scores per role, Q metrics on S0, E1/E3 sensitivities, and out-of-fold boundary baselines.
7. P7 assigns cf, cf_content, null and shared interventions and stores score arrays and masks.
8. P8 runs paired bootstrap on S0, S_cf and S_cfc.
9. P9 builds a 600k-character train slice and runs order 3, 4 and 5 sensitivity with bootstrap B 500.
10. P10 builds verdict_table.json with thresholds, replication, aggregates and cell verdict rows. P11 assembles full_method_out.json.

## Verdict thresholds and flags

Thresholds are TH_Q_D 0.010, TH_B_EXTRA 0.03, TH_D_CF 0.005, TH_B_EXTRA_CF 0.01 and UNDERPOWERED_HALF_WIDTH 0.010.

A Q gap outcome is yes_gap_at_least_threshold when |D| is at least 0.010 with CI excluding zero, no_gap_below_threshold when |D| is below 0.010 with CI excluding zero, undecided_ci_contains_zero when CI contains zero, or undetermined_power and undecided_power under power flags. scoring_sign_sensitivity is true when signs differ across letters, all and raw. underpowered is true when a CI half-width exceeds UNDERPOWERED_HALF_WIDTH.

An ordinary sidechannel is called when both B_extra_T points for BPE and Unigram are at least TH_B_EXTRA 0.03 with CIs excluding zero. Stripped cells report CI-pair exclusion and strong sidechannel status separately. Strong stripped status requires both B_extra_T points at least 0.03 with CIs excluding zero.

Transplant criteria require |D_cf| at most TH_D_CF 0.005, D_cf CI containing zero, and |D_cf| at most half |D_true|. The B_extra_cf floor is satisfied when both roles are at most TH_B_EXTRA_CF 0.01. Controls are D_cf_content, D_null and D_shared. Ordering uses diff_extra_T equal to B_extra_T_b minus B_extra_T_u. order_consistent_with_D_letters is true when sign(D_letters) is nonzero, sign(diff_extra_T) is the opposite sign and the diff CI excludes zero. replication and verdict_flag summarize same-sign significant gaps in the other cells.

## Recorded primary verdict

For ordinary_nom4000_real4000, D_letters is 0.0526410674 with CI 0.0504598636 to 0.0558760927, half-width 0.0027081145 and CI excluding zero, giving yes_gap_at_least_threshold. D_all is 0.0047160826 (CI 0.0024601886 to 0.0100987811), D_raw is 0.0433666408 (CI 0.0408540626 to 0.0487570801) and scoring_sign_sensitivity is false. underpowered is false.

B_extra_T_b is 0.2775708644 (CI 0.2737254568 to 0.3024026312) and B_extra_T_u is 0.3146502203 (CI 0.3056869158 to 0.3306840550), so sidechannel_ordinary_cell and ordinary_cells_all_sidechannel_ordinary are true. diff_extra_T is -0.0370793559 (CI -0.0485379648 to -0.0200934387), so order_consistent_with_D_letters true, ordering_unresolved false and cells_ordering_consistent_count 1.

D_cf_letters is 0.0172998137 (CI 0.0111089728 to 0.0272074777). It exceeds 0.005, CI excludes zero and D_cf_halved_relative_to_D_true is true, so transplant_criteria_ok false and cells_transplant_criteria_ok_count 0. B_extra_cf_b is -0.0016096303 (CI -0.0043413408 to -0.0004524091) and B_extra_cf_u is -0.0013714742 (CI -0.0069503691 to -0.0003888704), so floor_both_le_0_010 true and cells_B_extra_cf_floor_both_ok_count 4.

D_cf_content_letters is 0.0180995058 (CI 0.0168956633 to 0.0209943877), D_null_letters is 0.0072397248 (CI 0.0029711382 to 0.0089569701), and D_shared_letters is exactly 0 with CI endpoints 0. Aggregate counts are 4 cf_content CI exclusions, 2 null CI exclusions and 4 shared exact zeros.

ordinary_nom8000_real8000 has D_letters 0.0674612385 (CI 0.0656303426 to 0.0732410180) and is significant same sign. stripped_nom4000_real4000 has 0.0068238543 (CI 0.0010810460 to 0.0117994499) and stripped_nom8000_real8000 has 0.0078910200 (CI 0.0011847190 to 0.0121584713), both below threshold. n_significant_same_sign is 1 and verdict_flag is partial_replication_some_same_sign. Aggregates report stripped_cells_all_ci_pair_excludes_zero true, stripped_cells_any_strong_sidechannel true and cells_underpowered_count 0.

## Checks, deviations and measured status

resume_full.stdout reports 45 metadata checks with 43 PASS and 2 FAIL. The failed IDs are F6_bootstrap_B_reporting and F5_cut_order. F6 reports primary_B 5 against required primary 2000 and secondaries {2000,1000}. F5 reports B 5 in every cell although RSS 1027.3 MB is at most 4096 MB and wall seconds 5273.314 are at most 14400 seconds.

The interruption deviation D_reduced_bootstrap_B_due_interrupt makes the actual B 5, and this causes F6 and F5 failure. T8_ci_half_width_D_letters_target is PASS from the measured verdict. The measured verdict records half_width_D_letters 0.0027081145, underpowered false, cells_underpowered_count 0 and a half-width limit at most 0.010. The recorded T8 PASS is based on actual B 5 and is not an assumed B 2000 power result.

- D_smoke_scale records smoke_run at 600k characters and B 10, a dry run for schema estimation only, with no verdict adjudication. Smoke full_method_out.json is 5,171,586 bytes with 1,871 examples, schema validation format exp_gen_sol_out and elapsed 65.41 seconds. Smoke realized cells were ordinary_nom4000_real4000, ordinary_nom8000_real5779, stripped_nom4000_real4000 and stripped_nom8000_real5471.
- D_order_slice_B records order-slice bootstrap B 500 seed 0 in all runs, independent of main B. D_order_slice_slice_source records the full 600k-character slice from train lines as 1,923 lines, 601,055 characters, 1,871 E2 types and realized 4000.
- F10_actual_dataset_counts records actual strip occurrences 142,956 against planned expectation 142,947, a difference of 9. Actual removed fraction is 0.8892172065 against expected 0.8892. The recorded actual W_train, W_held, E2 and E2 seen fraction match the values above.
- F8_viterbi_deferred records that HF tokenizers Unigram has no public all-segmentation or Viterbi lattice enumerator. Attribute inspection was attempted, the feature was deferred and no lattice sensitivity run was carried out.
- D_donor_assignment_exact_marginal_implementation records actual donor assignment and fallback. In each cell cf has fallback_strata 1, untransplanted train occurrences 1 and untransplanted test types 1. cf_content has untransplanted test types 1, untransplanted train occurrences 1 and empty donor types 1.
- D_realized_sizes_recorded records realized sizes 4000, 8000, 4000 and 8000 matching the cell ids, with no retrain attempts recorded for F2 matching.
- D_T5_timing_measurement records direct full-run wall seconds 5273.314, max RSS 1027.3 MB and phase times P1_data 8.097, P2_tokenizers 38.3, P3_layouts 14.2, P4_base_scores 0.694, P5_P6_true_metrics 1978.9, P7_interventions 1571.1, P8_bootstrap 10.099 and P9_order_slice 16.521 seconds. results/run_facts.json records elapsed_seconds 5273.39. Smoke B 10 gave the pre-run estimate and no separate one-cell B 100 bootstrap projection artifact was written.
- F4_kn_nltk_semantics records dense KN continuation-count interpolation matched to installed NLTK on toy orders 3, 4 and 5. F3 coverage rescue was not triggered, with E2 common encodability 1.0 in all four cells.
