## 0 Scope, timing, searches and limits

This is desk research carried out on 2026-12-24. It comprises web search, landing-page and PDF fetches, and full-text keyword searches over tokenizer literature and language models (LMs). No experiments, datasets or paid large language model (LLM) calls were run, and no model training or evaluation was carried out.

Searches used ddgs, exa, serper, crossref and openalex. Engine counts are ddgs 29, exa 15, crossref 14, openalex 8 and serper 8. The 74 queries split into 16 locate, 18 norm and 40 saturation queries. They returned 639 hits in total, with 134 from locate queries, 149 from norm queries and 356 from saturation queries. Every returned hit was screened, with screened_top_k equal to the hit count and at most 10 hits per query, so 639 hits were screened.

The review is bounded to these records. Saturation was limited by HTTP 429 responses from citation application programming interfaces (APIs), which blocked forward citation chasing. Search engines are date-sensitive, so hit sets can drift on a rerun and the verdict covers the 2026-12-24 records. Version differences exist between arXiv and ACL Anthology versions. Wolleb et al. [3] report 90%-95% in the arXiv v3 abstract while the EAMT landing abstract states approximately 90%, and the quoted passage comes from arXiv v3 while venue metadata comes from the EAMT landing. The TokSuite PMLR PDF returned 0 characters, so full-text searches used the arXiv PDF and formal abstract and metadata came from the PMLR landing page [11]. The Du and Chen OpenReview forum was blocked, so peer-review status remains unconfirmed from the arXiv preprint [12]. Quotes were verified locally against saved texts by case and whitespace normalized substring matching, then the publication gate re-fetches every source URL and runs the official quote checker independently. A source page that changes or blocks re-fetch is an unverified-quote risk at the publication gate. One OpenAlex metadata lookup guessed a wrong digital object identifier (DOI) for Wolleb and was replaced by the arXiv and EAMT landing pages.

## 1 Short answer

Desk research on 2026-12-24 screened 74 queries and all 639 returned hits. The bounded verdict is that the combination sought here was not found in the searches listed. The target is a work that combines (i) a symbol-normalized character n-gram word-frequency score at matched realized vocabulary with (ii) a frequency-blind boundary-layout transplant. Five adjacent flagged works neither test a boundary-only word-frequency predictor beyond length nor carry out such a transplant [9], [10], [11], [12], [13]. Du and Chen [12] are the closest related-setting partial. Their document-level cut-placement control permutes cuts while preserving cut count and piece-length multiset, not per-word frequency-blind boundaries at matched vocabulary. Four premise papers state that frequent words receive fewer tokens [8] and that tokenizer artifacts encode training frequency [3], [4], [5], but they provide neither criterion. The nearest causal vocabulary intervention, Lesci et al. [28], changes vocabulary inclusion around a cutoff, affecting character probability up to 17 times, not boundary layout. Direct prior AI-inventor runs are carried as internal context and are not numbered external citations. The saturation segment ran 40 queries and returned 356 hits, and the full set returned 639 screened hits. Citation services returned HTTP 429, blocking forward citation chasing.

## 2 Direct prior AI-inventor runs carried from the dependency

Three prior AI-inventor research runs are carried from the dependency review as internal context: ffe51d, d356b7 and 19da68. They are not numbered external citations and no repository URLs are given here. Each compares tokenization arms through feature, score or cross-entropy contrasts. None is a symbol-normalized matched-realized-vocabulary transplant and none is a causal boundary-layout transplant.

ffe51d has two artifacts. Its main README reports that in the fully cross-fitted Experiment 6 over eight cells the unigram-minus-BPE difference is positive in all eight cells from +0.002 to +0.006 Spearman, while other leak-free designs reverse the sign by 0.01 to 0.02. The exact passage reads "In the fully cross-fitted Experiment 6 (eight cells), the unigram-minus-BPE difference is positive in all eight cells, from +0.002 to +0.006 Spearman. Other leak-free designs reverse the sign by 0.01 to 0.02, so the effect is small and its direction depends on the design." Its locator is README.md, TLDR paragraph.

The Experiment 6 README asks whether switching from Byte-Pair Encoding (BPE) to unigram language model tokenization changes how well a character-level 5-gram Kneser-Ney model combined with tokenizer boundary features predicts log word frequency across all WikiText-103 word types. Its exact framing reads "This experiment asks whether switching the tokenizer from Byte-Pair Encoding (BPE) to unigram language model tokenization changes how well a character-level 5-gram Kneser-Ney model, combined with tokenizer boundary features, predicts log word frequency across all word types in WikiText-103." Its locator is README.md, Summary section. The population is 218,224 lowercase ASCII letter runs of length at least 2 with corpus count at least 3, split into 1,000 common types (rank 1 to 1000) and 217,224 rare types. Evaluation uses two-fold cross-fitting over types with held-out types stripped from the tokenizer training text. The primary contrast is D = (boundary gain from unigram) minus (boundary gain from BPE), scored as Spearman correlation against ln(count), with 2,000 paired stratified bootstrap resamples and 95% percentile intervals. D is positive in all eight design cells (two training-text sizes, two vocabulary sizes, two learners), from about +0.002 to +0.006, with intervals excluding zero everywhere, but the stricter 0.02 margin is not met in any cell. The raw boundary contrast without the per-algorithm piece-count baseline has no consistent sign across cells, so the difference appears only after controlling for piece count. The exact control statement reads "The random-cut control contrast D_randomcut is within about 0.001 of zero in every cell, so boundary identity adds little beyond piece count in these models." Its locator is README.md, Summary section. Placebo Spearman on the rare band is near zero at about -0.06 to +0.02 depending on the cell, and common-band placebo intervals include zero. Differential: ffe51d is the closest direct predecessor with cross-fitting and 95% intervals, but it compares boundary-feature-gain contrasts in two feature models, ridge regression and HistGradientBoostingRegressor, on WikiText-103 word types. It has a random-cut control matched to piece counts but no symbol-normalized matched-realized-vocabulary transplant and no frequency-blind boundary-layout transplant. It also does not test held-out synthetic types across variant vocabularies.

d356b7 uses an interpolated character-level Kneser-Ney model over tokenizer pieces joined by pipe symbols. Its report defines the metric as "The metric is the Spearman rank correlation between the total log-probability score and the log held-out tail count across word types." Its locator is report.md, opening definition of metric. The report states "At vocabulary size 16,000, unigram correlates better than BPE by about 0.022 on average across three draws" with locator report.md, main findings. At vocabulary size 16,000 unigram correlates better by about 0.022 across three draws and all three draws replicate the pre-registered gap. At vocabulary size 8,000 unigram also correlates better, but the mean gap of about 0.009 is below the pre-registered 0.02 protocol threshold. Intervals use 2,000 paired resamples over word types with percentile 95% intervals. The model is scored at orders 1, 3 and 5, with discount chosen on the official validation split from a grid of 0.5 to 0.9. Partial order-5 Spearman correlation controlling for piece count and word length removes most of the 8,000 gap but not the 16,000 gap. At order 3 the same partial control enlarges the gap to about -0.05 at 8,000 and -0.07 at 16,000. The per-symbol score comparison reverses sign, so the direction of the gap depends on the normalization used. Differential: d356b7 compares character-Kneser-Ney scores on pipe-joined tokenizer pieces. It has partial piece-count and word-length controls and 2,000 paired resamples, but it is not the proposed symbol-normalized matched-realized-vocabulary score and it is not a frequency-blind boundary-layout transplant.

19da68 compares SentencePiece BPE and SentencePiece unigram tokenizers through count-based word-level subword n-gram models on WikiText-103 and Project Gutenberg, with cross-entropy (CE) in bits per word token as the primary measure. The exact summary statement reads "At matched model size (number of stored n-grams) the unigram tokenizer is better by about 0.16-0.18 bits per word at order 2 and 50,000 stored n-grams, BPE is better by 0.03 bits at order 3 and 200,000 on WikiText, and the two are undecided at order 2 and 20,000 on both corpora." Its locator is README.md, Summary paragraph. The experiment trains SentencePiece BPE and unigram tokenizers at eight vocabulary sizes from 150 to 6,000, plus 9,000 on Gutenberg, on lowercased English text. Each corpus has five disjoint replicates of about 5 million training, 0.5 million development and 1 million test words. Models use modified Kneser-Ney smoothing with discounts tuned on held-out development words, Witten-Bell smoothing as a robustness check, and a character n-gram baseline at orders 1 to 7. Primary comparisons use matched numbers of stored n-grams (20,000, 50,000 and 200,000) obtained by interpolating on log model size. Gap = CE(BPE) minus CE(unigram), so a positive gap means unigram predicts better. On Gutenberg the gaps are about +0.175 at order 2 and 50,000 stored n-grams and -0.034 at order 3 and 200,000. A decomposition crossing each tokenizer's vocabulary with a common segmentation rule, Viterbi or greedy longest match, shows at order 2 that the vocabulary term and segmentation-rule term have opposite signs, so neither factor alone explains the gap there, and which term is larger changes with model size. The gap is small relative to the gain from subword modelling over a character baseline. Differential: 19da68 uses bits per word token at matched stored n-gram counts and crosses vocabularies with a common segmentation rule, not a character n-gram score matched on realized vocabulary and not a frequency-blind transplant. It is a CE contrast, not a causal boundary-layout intervention.

## 3 Adjacent flagged works

Four of these works are from 2025-26 (Yavuz et al., Lopardo et al., TokSuite and Du and Chen are 2026), and Schmidt et al. [13] is EMNLP 2024 retained as an adjacent baseline. They are listed in bibliography order [9] to [13]. The same five-column schema is used below and in Section 4.

| work | what it tests | boundary-only frequency beyond length? | boundary-layout transplant? | differential from this study |
|---|---|---|---|---|
| Yavuz, Meister and Pimentel [9] | EMNLP 2026 (ACL Anthology 2026.emnlp-main.2307, pages 52425-52444). Tests a 2x2 design space of objective (likelihood versus compression) and search (BottomUpLL versus TopDownComp), training language models varying model size, vocabulary size and English-only versus multilingual domain. It evaluates bits-per-byte and BLiMP and finds the search procedure, not the objective, is the dominant factor, with bottom-up tokenisers consistently achieving lower bits-per-byte in most settings, while BLiMP shows no consistent relationship. It also reports intrinsic token-frequency shape metrics Zipf alpha and Coverage 50%. | no | no | Tests tokenizer objective and search design on language-model bits-per-byte and BLiMP. Token-frequency shape metrics are intrinsic tokenizer diagnostics, not a boundary-only word-frequency predictor beyond length, and there is no boundary-layout transplant. |
| Lopardo et al. [10] | Findings of EMNLP 2026 (ACL Anthology 2026.findings-emnlp.96, pages 1968-2014). Analyzes approximately 200 language models trained on nine languages and tests the claim that intrinsic tokenizer metrics predict downstream performance across model suites, languages and tasks. The main finding is that no intrinsic tokenizer metric reliably predicts downstream performance, while idiosyncratic correlations exist and do not generalize. It also finds intrinsic metrics highly redundant and orthographic tasks not correlating. | no | no | It is a metric-to-downstream correlation study across model suites, languages and tasks, with no character n-gram word-frequency predictor and no boundary-layout transplant. |
| TokSuite [11] | ICML 2026 (PMLR 306:2134-2179). Releases fourteen otherwise-identical pretrained models differing only in off-the-shelf tokenizers with the same architecture, dataset, training budget and initialization, plus a multilingual robustness benchmark for perturbations in English, Chinese, Farsi, Italian and Turkish. Tests tokenizer effects on LM behavior and robustness. | no | no | Isolates tokenizer effects on LM behavior and robustness through fourteen identical models. There is no word-frequency prediction slice, no boundary-only character n-gram word-frequency predictor and no boundary-layout transplant, and its metrics include subword fertility and parity. |
| Du and Chen [12] | arXiv 2609.35869v1 preprint, submitted 26 Sep 2026, with the OpenReview page blocked and peer-review status unconfirmed. Studies pre-tokenization cut boundaries as constraints on tokenizer vocabularies, with compression certificates for optimal token count and bits-per-byte. Compares constrained versus unrestricted dictionaries and boundary licences and includes a K = 8,192 document-level cut-placement control permuting piece-length order. Reports that BPE lies 2.1% above the constrained lower bound but 10.9% above the unrestricted bound, that compression and prediction favour different dictionaries, and that unrestricted fitting yields higher mean held-out bits per byte under a common unrestricted decoder in all 12 languages in the paired study and 11 of 12 under independent tuning and evaluation. | no (related-setting partial: document-level cut-placement control) | no | Closest related-setting partial: "cut-placement control preserves each document’s cut count and Unicode-character piece-length multiset while permuting their order." That control is document-level compression randomization, not a per-word frequency-blind boundary-layout transplant at matched realized vocabulary, and the paper has no character n-gram word-frequency predictor. |
| Schmidt et al. [13] | EMNLP 2024 (ACL Anthology 2024.emnlp-main.40, pages 678-702). Introduces PathPiece minimum-token segmentation. Trains 64 language models with varying tokenization from 350M to 2.4B parameters, varying pre-tokenization, vocabulary construction and segmentation. Tests the hypothesis that fewer tokens lead to better downstream performance and finds it false. | no | no | It tests the compression hypothesis via PathPiece minimum-token segmentation and 64 language-model trainings, with no character n-gram word-frequency predictor and no boundary-layout transplant. |

Related context carried in the dependency list is cited outside the flagged rows. Nguyen and Arehalli [1] compare 100 BPE tokenizer vocabularies from 257 to 50,257 and find tokenizer-vocabulary effects primarily affect words split by the tokenizer. Bostrom and Durrett [2] find unigram matches or outperforms BPE across English and Japanese downstream tasks. Land and Meister [6] test atomic explicit boundary markers for vocabularies and find the best marker scheme stays within one percent of baseline characters per token across six languages. Pimentel et al. [7] compare Zipf frequency, channel-capacity and surprisal accounts of word length across 13 languages and find frequency predicts length better.

## 4 Premise papers

Four premise papers support one or both parts of the premise behind this study, that frequent words receive fewer tokens and that tokenizer artifacts encode training frequency. They are listed in bibliography order [8], [3], [4], [5]. Wolleb et al. [3] evaluate neural machine translation (NMT) on CS-DE, EN-FR and EN-DE. None of the four provides a boundary-only word-frequency predictor beyond length or a boundary-layout transplant. Wolleb is partial because it gives frequency-only coding evidence, while the other three are no on both flags.

| work | what it tests | boundary-only frequency beyond length? | boundary-layout transplant? | differential from this study |
|---|---|---|---|---|
| Lexically Grounded Subword Segmentation [8] | EMNLP 2024 (ACL Anthology 2024.emnlp-main.421). Premise quote: "We posit that a strong segmentation retains the property of the statistical approaches, i.e., that frequent words are split into fewer tokens than rare words." Scope: proposes Morfessor-style unsupervised morphological pre-tokenization, algebraic subword embeddings grounded in word-embedding space, cosine-similarity-minus-length segmentation and subword bigram beam search. Evaluates morphological boundary precision, Renyi efficiency, part-of-speech (POS) tagging and machine translation in eight languages. | no | no | Premise evidence, not a boundary-only predictor or transplant. The paper also states "the subword boundaries should ideally match the actual morpheme boundaries". It grounds segmentation with Morfessor-style pre-tokenization and word/subword embeddings, measured by morphological precision, Renyi efficiency and POS/machine-translation evaluation, not by character n-gram word-frequency scoring. |
| Wolleb et al. [3] | EAMT 2023 (ACL Anthology 2023.eamt-1.14, arXiv:2306.01393v3). Premise quotes: "Experiments with CS-DE, EN-FR and EN-DE NMT show that frequency alone accounts for 90%-95% of the scores reached by BPE, hence compositionality has less importance than previously thought." and "The approach uses Huffman coding to tokenize words, by order of frequency, using a fixed amount of symbols." Scope: separates frequency from compositionality using Huffman coding by word frequency with a fixed number of symbols. Huffman vocabularies of 32k symbols are within 10-12% of BPE BLEU and 4-8% of BPE COMET. | partial | no | Premise evidence, not a boundary-only predictor or transplant. Uses Huffman coding by word frequency and reports frequency alone accounts for 90%-95% of BPE scores, with Huffman 32k-symbol vocabularies within 10-12% BLEU and 4-8% COMET. It isolates a frequency-only code but does not derive a boundary-only character n-gram word-frequency predictor or transplant boundary layouts. |
| Hayase et al. [4] | NeurIPS 2024 (arXiv:2407.16607). Premise quote: "Our key insight is that the ordered list of merge rules learned by a BPE tokenizer naturally reveals information about the token frequencies in its training data." Scope: given a tokenizer's merge list plus example data for each category of interest, formulates a linear program that solves for the proportion of each category in the tokenizer's training set, recovering mixture ratios on controlled mixtures and inferring proportions for GPT-4O, Mistral Nemo, Llama 3, GPT-3.5 and Claude. | no | no | Premise evidence, not a boundary-only predictor or transplant. It reads training token frequencies from ordered merge rules and uses a linear program to infer training-data mixture proportions, not a boundary-only word-frequency predictor and not a boundary-layout transplant. |
| Tong et al. [5] | USENIX Security 2026 (35th USENIX Security Symposium, August 12-14, 2026). Premise quote: "we present the first study on membership leakage through tokenizers and explore five attack methods to infer dataset membership." Scope: tests membership inference via tokenizer merge order and other tokenizer artifacts with five attack methods on millions of Internet samples, and proposes an adaptive defense. | no | no | Premise evidence, not a boundary-only predictor or transplant. Tokenizer merge order and other artifacts encode training-data frequency or membership, and the paper is a privacy attack with five attack methods, not a boundary-only word-frequency predictor or a boundary-layout transplant. |

## 5 Saturation screening and nearest partial matches

| query | engine | date | hits | screened |
|---|---|---|---|---|
| No Single Tokenizer Feature Reliably Predicts Downstream LM Performance Lopardo | ddgs | 2026-12-24 | 7 | 7 |
| No Single Tokenizer Feature Reliably Predicts Downstream Language Model Performance | crossref | 2026-12-24 | 10 | 10 |
| TokSuite tokenizer benchmark suite evaluation | openalex | 2026-12-24 | 9 | 9 |
| The Price of Token Boundaries Du Chen arXiv | ddgs | 2026-12-24 | 7 | 7 |
| Objective vs Search Decomposing What Makes a Good Tokeniser | serper | 2026-12-24 | 9 | 9 |
| Objective vs. Search: Decomposing What Makes a Good Tokeniser Yavuz | exa | 2026-12-24 | 9 | 9 |
| Tokenization Is More Than Compression Schmidt arXiv | ddgs | 2026-12-24 | 7 | 7 |
| TokSuite tokenizer evaluation benchmark ICML 2026 | exa | 2026-12-24 | 10 | 10 |
| Tokenization Is More Than Compression | serper | 2026-12-24 | 9 | 9 |
| The Price of Token Boundaries tokenizer | crossref | 2026-12-24 | 10 | 10 |
| "Lexically Grounded Subword Segmentation" EMNLP 2024 | ddgs | 2026-12-24 | 7 | 7 |
| Tokenization Is More Than Compression Schmidt 2402.18376 | ddgs | 2026-12-24 | 7 | 7 |
| "The Price of Token Boundaries" | ddgs | 2026-12-24 | 7 | 7 |
| Lexically Grounded Subword Segmentation | crossref | 2026-12-24 | 10 | 10 |
| No Single Tokenizer Feature Reliably Predicts findings emnlp 2026 aclanthology | ddgs | 2026-12-24 | 7 | 7 |
| toksuite github tokenizer benchmark word frequency slice | exa | 2026-12-24 | 9 | 9 |
| An Empirical Investigation of Statistical Significance in NLP Berg-Kirkpatrick | openalex | 2026-12-24 | 10 | 10 |
| Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing Dror | ddgs | 2026-12-24 | 7 | 7 |
| Bootstrapping clustered data Field Welsh 2007 | ddgs | 2026-12-24 | 7 | 7 |
| Statistical Significance Tests for Machine Translation Evaluation Koehn 2004 | ddgs | 2026-12-24 | 7 | 7 |
| hierarchical bootstrap two-level resampling clusters units confidence interval | ddgs | 2026-12-24 | 7 | 7 |
| cluster bootstrap standard errors clustered data | openalex | 2026-12-24 | 10 | 10 |
| The preregistration revolution Nosek 2018 PNAS | ddgs | 2026-12-24 | 7 | 7 |
| Kneser-Ney interpolated formula discount continuation counts | ddgs | 2026-12-24 | 7 | 7 |
| An Empirical Study of Smoothing Techniques for Language Modeling Chen Goodman | crossref | 2026-12-24 | 10 | 10 |
| A manifesto for reproducible science Munafo 2017 | exa | 2026-12-24 | 10 | 10 |
| srilm ngram-discount kneser ney discount 0.75 kenlm | ddgs | 2026-12-24 | 7 | 7 |
| Improved backing-off for m-gram language modeling Kneser Ney 1995 | openalex | 2026-12-24 | 10 | 10 |
| preregistered decision rules outcome mapping machine learning | exa | 2026-12-24 | 10 | 10 |
| NLTK KneserNeyInterpolated source nltk lm models.py | exa | 2026-12-24 | 10 | 10 |
| An Empirical Investigation of Statistical Significance in NLP Berg-Kirkpatrick 2014 aclanthology | ddgs | 2026-12-24 | 7 | 7 |
| hierarchical bootstrap resampling two levels examples psychology paper | ddgs | 2026-12-24 | 7 | 7 |
| "An Empirical Study of Smoothing Techniques for Language Modeling" Chen Goodman pdf | ddgs | 2026-12-24 | 7 | 7 |
| Jurafsky Martin Speech and Language Processing chapter 3 n-gram pdf | exa | 2026-12-24 | 9 | 9 |
| character n-gram word frequency tokenizer boundaries | ddgs | 2026-12-24 | 7 | 7 |
| character n-gram word frequency tokenizer boundaries | serper | 2026-12-24 | 9 | 9 |
| tokenizer piece boundary frequency code | ddgs | 2026-12-24 | 7 | 7 |
| boundary layout frequency side channel | crossref | 2026-12-24 | 10 | 10 |
| tokenizer piece boundary frequency code | serper | 2026-12-24 | 9 | 9 |
| tokenizer boundaries predict word frequency | ddgs | 2026-12-24 | 7 | 7 |
| boundary-aware character n-gram word frequency | ddgs | 2026-12-24 | 7 | 7 |
| boundary-aware character n-gram word frequency | serper | 2026-12-24 | 9 | 9 |
| tokenizer boundaries predict word frequency | crossref | 2026-12-24 | 10 | 10 |
| boundary layout frequency side channel | exa | 2026-12-24 | 10 | 10 |
| token count correlates with word frequency subword | ddgs | 2026-12-24 | 7 | 7 |
| token count correlates with word frequency subword | serper | 2026-12-24 | 9 | 9 |
| BPE unigram matched vocabulary character n-gram word frequency | ddgs | 2026-12-24 | 7 | 7 |
| subword segmentation frequency leakage character n-gram | crossref | 2026-12-24 | 10 | 10 |
| BPE unigram matched vocabulary character n-gram word frequency | crossref | 2026-12-24 | 10 | 10 |
| symbol-normalized character n-gram word frequency | exa | 2026-12-24 | 10 | 10 |
| symbol-normalized character n-gram word frequency | serper | 2026-12-24 | 9 | 9 |
| subword segmentation frequency leakage character n-gram | exa | 2026-12-24 | 10 | 10 |
| frequency-blind boundary transplant | openalex | 2026-12-24 | 10 | 10 |
| permuting token boundaries counterfactual | ddgs | 2026-12-24 | 7 | 7 |
| boundary-layout transplant | crossref | 2026-12-24 | 9 | 9 |
| permuting token boundaries counterfactual | crossref | 2026-12-24 | 10 | 10 |
| frequency-blind boundary transplant | exa | 2026-12-24 | 10 | 10 |
| boundary-layout transplant | exa | 2026-12-24 | 10 | 10 |
| tokenizer boundary intervention causal mediation | crossref | 2026-12-24 | 10 | 10 |
| Huffman code length word frequency tokenizer | ddgs | 2026-12-24 | 7 | 7 |
| Huffman code length word frequency tokenizer | openalex | 2026-12-24 | 10 | 10 |
| counterfactual token segmentation word frequency | exa | 2026-12-24 | 9 | 9 |
| counterfactual token segmentation word frequency | serper | 2026-12-24 | 9 | 9 |
| frequent words fewer tokens subword segmentation | ddgs | 2026-12-24 | 7 | 7 |
| tokenizer boundary intervention causal mediation | exa | 2026-12-24 | 10 | 10 |
| word frequency prediction from tokenizer boundaries | ddgs | 2026-12-24 | 7 | 7 |
| do tokenizer boundaries leak word frequency | ddgs | 2026-12-24 | 7 | 7 |
| frequent words fewer tokens subword segmentation | crossref | 2026-12-24 | 10 | 10 |
| piece count word frequency correlation subword segmentation analysis | openalex | 2026-12-24 | 10 | 10 |
| do tokenizer boundaries leak word frequency | crossref | 2026-12-24 | 10 | 10 |
| word frequency prediction from tokenizer boundaries | crossref | 2026-12-24 | 10 | 10 |
| character n-gram predicts word frequency across tokenizers | ddgs | 2026-12-24 | 7 | 7 |
| character n-gram predicts word frequency across tokenizers | openalex | 2026-12-24 | 10 | 10 |
| piece count word frequency correlation subword segmentation analysis | exa | 2026-12-24 | 10 | 10 |

The saturation scan returned 356 hits across 40 queries and supplemented the locate and norm query hits. The nearest partial matches cluster in five areas: causal vocabulary interventions, frequency-driven vocabulary scaling, token granularity, and compression-oriented renumbering and token-count optimization. Each is excluded because it lacks a drawn boundary-layout transplant or a symbol-normalized character n-gram word-frequency score criterion, and at most it shares one side of the problem.

Du and Chen [12] are the closest partial for criterion (ii) in a related compression and prediction setting. Their paper studies pre-tokenization cut boundaries as constraints on tokenizer vocabularies and includes a K = 8,192 document-level cut-placement control. The registry quote reads "cut-placement control preserves each document’s cut count and Unicode-character piece-length multiset while permuting their order." The paper also states "Thus cut placement affects optimal compression even when the cut count and Unicode-character piece-length multiset are fixed." That control permutes document-level cuts while preserving cut count and piece-length multiset. It is not a per-word frequency-blind boundary-layout transplant at matched realized vocabulary, and the paper has no symbol-normalized character n-gram word-frequency score.

Lesci et al. [28] are the closest causal vocabulary intervention partial for a criterion (ii)-related idea. They estimate the causal effect of a subword's inclusion in a tokenizer vocabulary on the probability of its characters using regression discontinuity around vocabulary cutoff K. Experimentally, tokenization consistently affects models' outputs across scales, vocabularies and tokenizers, and the presence of a subword in a small model's vocabulary can increase its characters' probability by up to 17 times. The intervention changes vocabulary inclusion around a cutoff, not per-word boundary layout. Its dependent variable is character-string probability of language models, not a word-frequency score from a character n-gram model. Lesci is the closest causal vocab-intervention partial for criterion (ii)-related evidence but not a transplant.

Chung [29] is the nearest frequency-segmentation partial. Holding data, computation and optimization fixed, the paper scales vocabulary from 24K to 196K. The exact sentence reads "Above 24K, every common word is already tokenized as a single token, so enlarging vocabulary only deepens the relative token-frequency imbalance." Word-level loss decomposition shows larger vocabularies reduce cross-entropy almost exclusively by lowering uncertainty on the 2,500 most frequent words. This measures language-model loss and tokenized-text complexity, not a boundary-only character n-gram word-frequency predictor beyond length, and there is no transplant.

Oh and Schuler [30] manipulate subword token granularity and vocabulary size and evaluate LM surprisal against naturalistic reading times and garden-path constructions, reporting that the 8,000-vocabulary setting is most predictive for naturalistic reading times. The paper notes granularity explicitly encodes information about word length and frequency. This is vocabulary-size manipulation and LM surprisal evaluation, not a boundary-only character n-gram word-frequency score, and there is no boundary-layout transplant.

Kalcher [31] presents Frequency-Ordered Tokenization, which segments text into the frozen vocabulary of a pretrained BPE tokenizer, renumbers tokens by frequency with a fixed table, and writes short byte codes before a standard compressor. It improves zlib/xz/brotli/zstd compression on enwik8/enwik9. Frequency affects token ID numbering and byte-code output for compression, not boundary layout, and there is no character n-gram word-frequency predictor or transplant.

Raj et al. [32] optimize BPE configurations to reduce token count compared with greedy segmentation, reporting token-saving percentages and performance benefits especially for smaller and multilingual low-resource models. This is token-count optimization and segmentation compression, not a boundary-only word-frequency predictor and not a transplant.

The remaining screened works [33] to [40] have one-line exclusion reasons:

- Roberts et al. [33]: empirical token-length and compression statistics across tokenizers and domains, challenging token-length heuristics. Excluded because there is no word-frequency predictor and no transplant.
- Arnett et al. [34]: MorphScore morphological token-boundary alignment expanded to 70 languages and correlated with downstream performance across five pretrained models and seven tasks, finding alignment explains little variance. Excluded because there is no frequency-only predictor or transplant.
- Vemula et al. [35]: BPE versus unigram tokenizers with small BERT models on Telugu and Hindi and English using gold morpheme segmentations, with tokenizer algorithm most significant and unigram outperforming BPE across most settings. Excluded because there is no frequency predictor and no transplant.
- Oh and Schuler [36]: leading whitespaces in subword vocabularies confound aggregating subword language-model probabilities into word probabilities, with a decoding correction. Excluded because there is no character n-gram word-frequency predictor or transplant.
- TokEval [37]: tokenizer evaluation metric suite beyond fertility and compression capturing UTF-8 character boundary integrity and digit place-value boundaries, with controlled pretraining varying data mixture, pretokenization and training algorithm, and information-theoretic metrics predict LM abilities. Excluded because there is no boundary-only word-frequency predictor or transplant.
- Schaeffer and Koyejo [38]: challenges three tokenization myths, including the claim that bits-per-byte is tokenizer and vocabulary-size agnostic and that lower bits-per-byte does not imply better models, and presents a tokenizer trilemma. Excluded because there is no word-frequency predictor or transplant.
- Yang [39]: tokenizer-design proposal with Principle of Least Effort and the Less-is-Better model integrating subwords, words and multiword expressions, with token count and type comparisons. Excluded because there is no predictor or transplant.
- Ayoobi et al. [40]: tokenization one-to-many token ID mappings betraying language-model reasoning, using a tokenization-consistency probe over 11,000 replacement trials and a taxonomy of eight tokenizer artifacts including whitespace-boundary shifts. Excluded because there is no predictor or transplant.

Verdict. Among the 40 saturation queries and their 356 hits, and across the full 74 queries and 639 screened hits, no screened work combines both criteria. Criterion (i) is a symbol-normalized character n-gram word-frequency score at matched realized vocabulary, and criterion (ii) is a frequency-blind boundary-layout transplant. Du and Chen [12] cover only a related-setting document-level cut-placement control, and Lesci et al. [28] cover only a causal vocabulary-inclusion intervention. The verdict is bounded to the searches listed and the 2026-12-24 records. One saturation hit was the prior ffe51d repository page, an own-run repository hit excluded as a self-hit. No screened candidate in the saturation segment or the full set meets both criteria.

## 6 Methodology norms for the planned CPU experiment

These norms prepare the planned central processing unit (CPU) experiment.

### Paired bootstrap

The paired-bootstrap convention resamples held-out word types with replacement. The planned CPU experiment uses B = 2,000 resamples at fixed seed 0, with one identical draw applied to both tokenizer arms and to controlled baselines. Each resample yields the paired difference D and B_extra, and inference uses the percentile 95% confidence interval and the standard error (SE).

Sources are Dror et al. [14], Koehn [15] and Berg-Kirkpatrick et al. [16].

> Paired bootstrap test This test is very similar to approximate randomization of the permutation test, with the difference that the sampling is done with replacements

Locator: PDF p. 1388, sampling-based tests, 'Paired bootstrap test' subsection (source [14]).

> Given a small collection of translated sentences, we repeatedly (say, 1000 times) create new virtual test sets

Locator: PDF Section 6 'Paired Bootstrap Resampling', procedure paragraph (source [15]).

> We call this method paired bootstrap resampling, since we compare a pair of systems.

Locator: PDF Section 6 'Paired Bootstrap Resampling' (source [15]).

Berg-Kirkpatrick et al. describe bootstrap samples drawn from the observed test items with replacement, sampling n items from the observed sample [16].

Locator: PDF bootstrap procedure section, Figure 1 procedure description (source [16]).

Implication. For the planned CPU experiment, generate the 2,000 held-out-type resamples once with seed 0, save the sampled type indices, and reuse the identical indices across the two tokenizer arms and controlled baselines. Compute D and B_extra on each resample from the two arms' scores on that same virtual held-out set, then report percentile 95% confidence intervals and SE. The shared draw is required because unpaired draws do not pair arm scores on the same virtual held-out set.

### Hierarchical two-level bootstrap

The hierarchical bootstrap convention resamples two nested levels. First it resamples the highest clusters, the primary and secondary splits, with replacement. Then it resamples the lower units within each selected cluster with replacement. Correlated splits are never treated as independent replications because nested observations share higher-level units. The hierarchical bootstrap keeps the Type-I error bound and preserves power relative to summarizing at one level.

Sources are Field and Welsh [17] and Saravanan et al. [18].

> discussed the randomized cluster bootstrap

Locator: PDF introduction reviewing bootstrap methods for clustered data (source [17]).

> the two-stage bootstrap

Locator: PDF introduction reviewing bootstrap methods for clustered data (source [17]).

> clusters are selected by simple random sampling with replacement

Locator: PDF introduction reviewing bootstrap methods for clustered data (source [17]).

> we perform the hierarchical bootstrap on the two highest level groups (drug versus control group in Fig 1d)

Locator: Methods, 'Bootstrap' method paragraph (source [18]).

> First, we sample with replacement (i.e., we sample from the current distribution in such a way that replications of previously drawn samples are allowed) from the subjects in the group.

Locator: Methods, 'Bootstrap' method paragraph (source [18]).

> Then, for the subjects selected, we then sample with replacement from the individual neurons for the number of neurons that were recorded.

Locator: Methods, 'Bootstrap' method paragraph (source [18]).

Implication. For the planned CPU experiment, resample the primary and secondary splits with replacement at the top level and then resample the lower units, held-out word types, within each selected split, reusing the same split draw across arms. Treating correlated splits or nested word types as independent replications overstates effective sample size and weakens Type-I error control.

### Pre-registration with exhaustive outcome mapping

The pre-registration convention fixes the design and decision mapping before any outcome is scored. protocol.md fixes the thresholds |D| >= 0.010, B_extra >= 0.03 and transplant <= 0.005, and fixes an exhaustive decision table mapping literal outcome Q and mechanism outcome M to verdicts. verdict_table.json extracts pass/fail per cell mechanically from the table, and no prose adjudication occurs after outcomes are seen.

Sources are Nosek et al. [19] and Munafo et al. [20].

> An effective solution is to define the research questions and analysis plan before observing the research outcomes

Locator: Abstract/introduction paragraph (source [19]).

> Preregistration distinguishes analyses and outcomes that result from predictions from those that result from postdictions.

Locator: Article text (source [19]).

> Pre-registration of the study design, primary outcome(s) and analysis plan

Locator: Main text, paragraph introducing pre-registration (source [20]).

Implication. For the planned CPU experiment, protocol.md must be written before scoring cells and must contain the thresholds and the complete Q-versus-M decision table. A script then fills verdict_table.json from numeric per-cell outcomes, and no prose re-ranking or relabeling happens after seeing results. This keeps predicted analyses separate from postdictions [19].

### Interpolated Kneser-Ney semantics including NLTK specifics

The interpolated Kneser-Ney convention uses the lower-order distribution for all words, not only for words with zero count at the higher order. Lower-order counts are continuation counts N1+(context·), the number of unique types that can precede the context, rather than raw instance counts. The unigram continuation is N1+(·w)/N1+(··), the highest-order term uses the raw count c, and recursive interpolation uses lambda = D * N1+(context) / sum of counts with the uniform distribution as the base. Modified Kneser-Ney uses three discounts D1, D2 and D3+ on n-grams with one, two and at least three counts. Ordinary single-discount Kneser-Ney in Chen and Goodman [21] has a single D, and 0.75 is not prescribed by Chen and Goodman. The 0.75 value is Church and Gale's empirical held-out observation reported in Jurafsky's Chapter C draft dated August 19, 2026 [22]. Jurafsky gives the general recursive formulation, with the count definition depending on whether the n-gram is the highest order being interpolated, and termination interpolates unigrams with the uniform distribution.

For the Natural Language Toolkit (NLTK), the KneserNeyInterpolated class signature is order, discount=0.1, **kwargs, so default discount is 0.1 rather than 0.75. The planned experiment must pass discount=0.75 and order=4 explicitly [24], [25]. In nltk/lm/smoothing.py, alpha_gamma uses raw prefix_counts when len(context)+1 == self._order (highest order) and continuation counts otherwise. gamma = discount * count_values_gt_zero(prefix_counts) / total_count, unigram_score uses continuation_count / total_count, and _continuation_counts counts unique ngram types > 0 [26]. NLTK preprocessing pads both ends of a sentence to length specified by the ngram order with left_pad_symbol "~~" and right_pad_symbol "~~ " [27]. The planned sentinel mapping (^, $, |) must therefore be documented. A toy-sequence conditional probability must match NLTK to 1e-6 and seen-context distributions must sum to 1. No explicit order >= 2 guard was found in fetched NLTK docs or source, so the plan-lead expectation of a minimum order 2 is unconfirmed.

Sources for Kneser-Ney semantics are Chen and Goodman [21], Jurafsky and Martin [22], SRILM documentation [23], and NLTK documentation and source [24], [25], [26], [27].

> That is, we interpolate the lower-order distribution for all words, not just for words that have zero counts in the

Locator: Section 2.7, immediately after Equation (13) discussion (source [21]).

> we have three different parameters, D1, D2, and D3+, that are applied to n-grams with one, two, and three or more counts, respectively.

Locator: Section 3 'Modified Kneser-Ney smoothing' (following the sentence defining modified Kneser-Ney) (source [21]).

Jurafsky reports that Church and Gale's held-out bigram counts are estimated well by subtracting 0.75 from the training count, apart from the held-out counts for 0 and 1 [22]. Locator: Chapter C, Section C.1, Fig. C.1 discussion (source [22]).

> The general recursive formulation is as follows

Locator: Chapter C, Section C.2, Equation C.9 (source [22]).

> where the definition of the count cKN depends on whether we are counting the highest-order n-gram being interpolated

Locator: Chapter C, Section C.2, Equation C.10 (source [22]).

> At the termination of the recursion, unigrams are interpolated with the uniform distribution

Locator: Chapter C, Section C.2, Equation C.11 (source [22]).

> The continuation count of a string

Locator: Chapter C, Section C.2, continuation count definition (source [22]).

> is the number of unique single word contexts for that string

Locator: Chapter C, Section C.2, continuation count definition (source [22]).

> The main idea of Kneser-Ney is to use a modified probability estimate for lower order N-grams used for backoff.

Locator: ngram-discount man page, DESCRIPTION paragraph (source [23]).

> Specifically, the modified probability for a lower order N-gram is taken to be proportional to the number of unique words that precede it in the training data.

Locator: ngram-discount man page, DESCRIPTION paragraph (source [23]).

> Interpolated version of Kneser-Ney smoothing.

Locator: nltk.lm.KneserNeyInterpolated class description (source [24]).

`discount =0.1`
Locator: nltk.lm.KneserNeyInterpolated constructor signature (source [24]).

`def __init__(self, order, discount=0.1, **kwargs):`
Locator: models.py, KneserNeyInterpolated constructor (source [25]).

`class KneserNeyInterpolated(InterpolatedLanguageModel):`
Locator: models.py, class definition (source [25]).

`alpha = max(word_continuation_count - self.discount, 0.0) / total_count`
Locator: smoothing.py, KneserNey.alpha_gamma (source [26]).

> Continuations track unique ngram "types", regardless of how many instances were observed for each "type".

Locator: smoothing.py, KneserNey._continuation_counts docstring (source [26]).

> This is different than raw ngram counts which track number of instances.

Locator: smoothing.py, KneserNey._continuation_counts docstring (source [26]).

`word_continuation_count, total_count =`
Locator: smoothing.py, KneserNey.alpha_gamma code selecting raw vs continuation counts (source [26]).

> Pads both ends of a sentence to length specified by ngram order.

Locator: preprocessing.py, pad_both_ends docstring (source [27]).

`right_pad_symbol="~~ "`
Locator: preprocessing.py, pad_both_ends definition (right pad symbol includes trailing space in source) (source [27]).

`pad_left=True, left_pad_symbol="~~"`
Locator: preprocessing.py, pad_both_ends definition (source [27]).

Implication. For the planned CPU experiment, implement order-4 interpolated Kneser-Ney with discount=0.75 explicitly, raw counts only at the highest order, continuation counts at lower orders, and all-word interpolation to the uniform unigram base. Document the sentinel mapping (^, $, |) and compare conditional probabilities for a toy sequence. They must match NLTK to 1e-6, and seen-context distributions must sum to 1. Because no explicit order >= 2 guard was found, add the experiment's own order check rather than relying on NLTK to reject an order below 2.

## 7 Novelty boundary

The premise is already established. Frequent words receive fewer tokens [8], and tokenizer artifacts encode training frequency through Huffman frequency coding [3], ordered merge rules [4] and membership leakage [5]. The five flagged works [9], [10], [11], [12], [13] neither test a boundary-only word-frequency predictor beyond length nor carry out a boundary-layout transplant. Du and Chen [12] provide only a related-setting partial. Their document-level cut-placement control permutes cuts while preserving cut count and piece-length multiset, not per-word frequency-blind boundaries at matched realized vocabulary. Novelty is claimed only for two criteria: (i) a symbol-normalized character n-gram word-frequency measurement at matched realized vocabulary, and (ii) a frequency-blind boundary-layout transplant treated as causal mediation. No screened work found in the searches listed combines both criteria. The claim is bounded to the 74 queries and 639 screened hits recorded on 2026-12-24.

## 8 Bibliography

Citations [1]-[40] refer to the external bibliography assembled below. Entries marked "+new" were located by searches in this study, while entries marked "+carried from art_Fst8lZdI7TSQ" were supplied by the dependency review and then checked against fetched sources.

[1] Kien Nguyen, Suhas Arehalli. (2026) *Word predictability estimates from language models are not robust to tokenizer vocabulary*. CoNLL 2026 (Proceedings of the 30th Conference on Computational Natural Language Learning). Peer review status: peer-reviewed conference paper (ACL Anthology). URL: https://aclanthology.org/2026.conll-main.3/ — key verified quote: "these differences primarily affect words that are split by the tokenizer" (+carried from art_Fst8lZdI7TSQ)

[2] Kaj Bostrom, Greg Durrett. (2020) *Byte Pair Encoding is Suboptimal for Language Model Pretraining*. Findings of the Association for Computational Linguistics: EMNLP 2020. Peer review status: peer-reviewed conference paper (ACL Anthology). URL: https://aclanthology.org/2020.findings-emnlp.414/ — key verified quote: "Across downstream tasks and two languages (English and Japanese), we find that the unigram LM tokenization method matches or outperforms BPE." (+carried from art_Fst8lZdI7TSQ)

[3] Benoist Wolleb, Romain Silvestri, Georgios Vernikos, Ljiljana Dolamic, Andrei Popescu-Belis. (2023) *Assessing the Importance of Frequency versus Compositionality for Subword-based Tokenization in NMT*. Proceedings of the 24th Annual Conference of the European Association for Machine Translation (EAMT 2023). Peer review status: peer-reviewed conference paper (EAMT 2023, ACL Anthology). URL: https://arxiv.org/abs/2306.01393 — key verified quote: "Experiments with CS-DE, EN-FR and EN-DE NMT show that frequency alone accounts for 90%-95% of the scores reached by BPE, hence compositionality has less importance than previously thought." (+carried from art_Fst8lZdI7TSQ)

[4] Jonathan Hayase, Alisa Liu, Yejin Choi, Sewoong Oh, Noah A. Smith. (2024) *Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?*. 38th Conference on Neural Information Processing Systems (NeurIPS 2024). Peer review status: peer-reviewed conference paper (NeurIPS 2024). URL: https://arxiv.org/abs/2407.16607 — key verified quote: "Our key insight is that the ordered list of merge rules learned by a BPE tokenizer naturally reveals information about the token frequencies in its training data." (+carried from art_Fst8lZdI7TSQ)

[5] Meng Tong, Yuntao Du, Kejiang Chen, Weiming Zhang, Ninghui Li. (2026) *Membership Inference Attacks on Tokenizers of Large Language Models*. 35th USENIX Security Symposium (August 12-14, 2026). Peer review status: peer-reviewed conference proceedings (USENIX Security 2026). URL: https://www.usenix.org/system/files/usenixsecurity26-tong.pdf — key verified quote: "we present the first study on membership leakage through tokenizers and explore five attack methods to infer dataset membership." (+carried from art_Fst8lZdI7TSQ)

[6] Sander Land, Clara Meister. (2026) *Explicit Boundary Markers for Subword Vocabularies*. arXiv:2608.08847; accepted at EACL 2027 per arXiv comments. Peer review status: accepted at EACL 2027 (per arXiv comments; proceedings not verified); arXiv preprint. URL: https://arxiv.org/abs/2608.08847 — key verified quote: "Switching to this convention mitigates the duplicate-entry issue, but does not improve compression: for both vocabulary-learning algorithms, the best marker scheme stays within one percent of the baseline in characters per token, averaged across six languages." (+carried from art_Fst8lZdI7TSQ)

[7] Tiago Pimentel, Clara Meister, Ethan Gotlieb Wilcox, Kyle Mahowald, Ryan Cotterell. (2023) *Revisiting the Optimality of Word Lengths*. arXiv:2312.03897; published at EMNLP 2023 per arXiv comments. Peer review status: peer-reviewed (EMNLP 2023 per arXiv comments). URL: https://arxiv.org/abs/2312.03897 — key verified quote: "Across 13 languages and several experimental settings, we find that length is better predicted by frequency than either of the other hypotheses." (+carried from art_Fst8lZdI7TSQ)

[8] Jindrich Libovicky, Jindrich Helcl. (2024) *Lexically Grounded Subword Segmentation*. EMNLP 2024 (ACL Anthology 2024.emnlp-main.421; arXiv:2406.13560). Peer review status: peer-reviewed conference paper (EMNLP 2024). URL: https://arxiv.org/html/2406.13560v2 — key verified quote: "We posit that a strong segmentation retains the property of the statistical approaches, i.e., that frequent words are split into fewer tokens than rare words." (+new)

[9] Ahmetcan Yavuz, Clara Meister, Tiago Pimentel. (2026) *Objective vs. Search: Decomposing What Makes a Good Tokeniser*. EMNLP 2026 (ACL Anthology 2026.emnlp-main.2307, pages 52425-52444). Peer review status: peer-reviewed conference paper (EMNLP 2026). URL: https://aclanthology.org/2026.emnlp-main.2307/ — key verified quote: "Evaluating models on bits-per-byte, we find that the search procedure, not the objective, is the dominant factor: bottom-up tokenisers consistently achieve lower bits-per-byte in most settings." (+new)

[10] Antonio Lopardo, Luis Frentzen Salim, Shikhar Srivastava, Kevin Jiang, Mridul Sharma, Catherine Arnett. (2026) *No Single Tokenizer Feature Reliably Predicts Downstream Language Model Performance*. Findings of the Association for Computational Linguistics: EMNLP 2026 (pages 1968-2014). Peer review status: peer-reviewed conference paper (Findings of EMNLP 2026). URL: https://aclanthology.org/2026.findings-emnlp.96.pdf — key verified quote: "predicts downstream performance across model suites, languages, and tasks." (+new)

[11] Gul Sena Altintas, Malikeh Ehghaghi, Brian Lester, Fengyuan Liu, Wanru Zhao, Marco Ciccone, Colin Raffel. (2026) *TokSuite: Measuring the Impact of Tokenizer Choice on Language Model Behavior*. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306:2134-2179, 2026. Peer review status: peer-reviewed conference proceedings (ICML 2026). URL: https://proceedings.mlr.press/v306/altintas26a.html — key verified quote: "we release fourteen pre-trained models that use different off-the-shelf tokenizers but are otherwise identical, using the same architecture, dataset, training budget, and initialization." (+new)

[12] Yuhao Du, Shunian Chen. (2026) *The Price of Token Boundaries: Compression Certificates and Prediction*. arXiv:2609.35869v1 (submitted 26 Sep 2026); preprint. Peer review status: preprint (not peer-reviewed; OpenReview page blocked by browser check). URL: https://arxiv.org/pdf/2609.35869 — key verified quote: "Byte pair encoding lies 2.1% above the constrained lower bound, but 10.9% above the unrestricted bound." (+new)

[13] Craig W Schmidt, Varshini Reddy, Haoran Zhang, Alec Alameddine, Omri Uzan, Yuval Pinter, Chris Tanner. (2024) *Tokenization Is More Than Compression*. EMNLP 2024 (ACL Anthology 2024.emnlp-main.40, pages 678-702). Peer review status: peer-reviewed conference paper (EMNLP 2024). URL: https://aclanthology.org/2024.emnlp-main.40.pdf — key verified quote: "We test the hypothesis that fewer tokens lead to better downstream performance" (+new)

[14] Rotem Dror, Gili Baumer, Segev Shlomov, Roi Reichart. (2018) *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing*. ACL 2018 (Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics, Melbourne, July 15-20, 2018), pages 1383-1392. Peer review status: peer-reviewed conference paper (ACL 2018). URL: https://aclanthology.org/P18-1128.pdf — key verified quote: "Paired bootstrap test This test is very similar to approximate randomization of the permutation test, with the difference that the sampling is done with replacements" (+new)

[15] Philipp Koehn. (2004) *Statistical Significance Tests for Machine Translation Evaluation*. EMNLP 2004 (ACL Anthology W04-3250, Barcelona, July 2004). Peer review status: peer-reviewed conference paper (EMNLP 2004). URL: https://aclanthology.org/W04-3250.pdf — key verified quote: "Given a small collection of translated sentences, we repeatedly (say, 1000 times) create new virtual test sets" (+new)

[16] Taylor Berg-Kirkpatrick, David Burkett, Dan Klein. (2012) *An Empirical Investigation of Statistical Significance in NLP*. EMNLP-CoNLL 2012 (Jeju Island, Korea, July 12-14, 2012), pages 995-1005. Peer review status: peer-reviewed conference paper (EMNLP-CoNLL 2012). URL: https://aclanthology.org/D12-1091.pdf — key verified quote: "The bootstrap therefore draws each x(i) from x itself, sampling n items from x with replacement; these new test sets are called bootstrap samples." (+new)

[17] C. A. Field, A. H. Welsh. (2007) *Bootstrapping clustered data*. Journal of the Royal Statistical Society: Series B, 69(3):369-390. Peer review status: peer-reviewed journal article. URL: https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf — key verified quote: "discussed the randomized cluster bootstrap" (+new)

[18] Varun Saravanan, Gordon J. Berman, Samuel J. Sober. (2020) *Application of the hierarchical bootstrap to multi-level data in neuroscience*. Neuron, Behavior, and Data Analysis Theory, 3(5) (PMC7906290). Peer review status: peer-reviewed journal article (PMC author manuscript). URL: https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC7906290&blobtype=pdf — key verified quote: "we perform the hierarchical bootstrap on the two highest level groups (drug versus control group in Fig 1d)" (+new)

[19] Brian A. Nosek, Charles R. Ebersole, Alexander C. DeHaven, David T. Mellor. (2018) *The preregistration revolution*. Proceedings of the National Academy of Sciences (PNAS) 115(11):2600-2606, 2018. Peer review status: peer-reviewed journal article. URL: https://www.pnas.org/doi/10.1073/pnas.1708274114 — key verified quote: "An effective solution is to define the research questions and analysis plan before observing the research outcomes" (+new)

[20] Marcus R. Munafo, Brian A. Nosek, Dorothy V. M. Bishop, Katherine S. Button, Christopher D. Chambers, Nathalie Percie du Sert, Uri Simonsohn, Eric-Jan Wagenmakers, Jennifer J. Ware, John P. A. Ioannidis. (2017) *A manifesto for reproducible science*. Nature Human Behaviour 1, Article 0021 (10 January 2017). Peer review status: peer-reviewed journal article (open access Perspective). URL: https://www.nature.com/articles/s41562-016-0021 — key verified quote: "Pre-registration of the study design, primary outcome(s) and analysis plan" (+new)

[21] Stanley F. Chen, Joshua Goodman. (1999) *An empirical study of smoothing techniques for language modeling*. Computer Speech and Language 13:359-394 (1999). Peer review status: peer-reviewed journal article. URL: https://u.cs.biu.ac.il/~yogo/courses/mt2013/papers/chen-goodman-99.pdf — key verified quote: "That is, we interpolate the lower-order distribution for all words, not just for words that have zero counts in the" (+new)

[22] Daniel Jurafsky, James H. Martin. (2026) *Speech and Language Processing (3rd edition draft), Chapter C: Kneser-Ney Smoothing*. Textbook draft chapter, draft of August 19, 2026. Peer review status: textbook draft; not peer-reviewed. URL: https://web.stanford.edu/~jurafsky/slp3/C.pdf — key verified quote: "except for the held-out counts for 0 and 1, all the other bigram counts in the held-out set could be estimated pretty well by just subtracting 0.75 from the count in the training set!" (+new)

[23] author not listed. (year not listed) *SRILM ngram-discount documentation*. SRILM documentation man page (ngram-discount). Peer review status: technical documentation; not peer-reviewed. URL: https://www.speech.sri.com/projects/srilm/manpages/ngram-discount.7.html — key verified quote: "The main idea of Kneser-Ney is to use a modified probability estimate for lower order N-grams used for backoff." (+new)

[24] NLTK Team. (year not listed) *nltk.lm.KneserNeyInterpolated - NLTK API documentation*. NLTK documentation API reference. Peer review status: open-source documentation (not peer-reviewed). URL: https://www.nltk.org/api/nltk.lm.KneserNeyInterpolated.html — key verified quote: "Interpolated version of Kneser-Ney smoothing." (+new)

[25] NLTK developers. (year not listed) *nltk/lm/models.py - NLTK source code*. NLTK source code repository (develop branch). Peer review status: open-source code; not peer-reviewed. URL: https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/models.py — key verified quote: "def __init__(self, order, discount=0.1, **kwargs):" (+new)

[26] NLTK developers. (year not listed) *nltk/lm/smoothing.py - NLTK source code*. NLTK source code repository (develop branch). Peer review status: open-source code; not peer-reviewed. URL: https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/smoothing.py — key verified quote: "alpha = max(word_continuation_count - self.discount, 0.0) / total_count" (+new)

[27] NLTK developers. (year not listed) *nltk/lm/preprocessing.py - NLTK source code*. NLTK source code repository (develop branch). Peer review status: open-source code; not peer-reviewed. URL: https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/preprocessing.py — key verified quote: "Pads both ends of a sentence to length specified by ngram order." (+new)

[28] Pietro Lesci, Clara Meister, Thomas Hofmann, Andreas Vlachos, Tiago Pimentel. (2025) *Causal Estimation of Tokenisation Bias*. ACL 2025 (per arXiv comments). Peer review status: peer-reviewed conference paper (ACL 2025 per arXiv comments). URL: https://arxiv.org/abs/2506.03149 — key verified quote: "Experimentally, we find that tokenisation consistently affects models' outputs across scales, vocabularies, and tokenisers." (+new)

[29] Woojin Chung. (2025) *Exploiting Vocabulary Frequency Imbalance in Language Model Pre-training*. NeurIPS 2025 (per arXiv comments). Peer review status: peer-reviewed conference paper (NeurIPS 2025 per arXiv comments). URL: https://arxiv.org/abs/2508.15390 — key verified quote: "Above 24K, every common word is already tokenized as a single token, so enlarging vocabulary only deepens the relative token-frequency imbalance." (+new)

[30] Byung-Doh Oh, William Schuler. (2025) *The Impact of Token Granularity on the Predictive Power of Language Model Surprisal*. ACL 2025 (per arXiv comments). Peer review status: peer-reviewed conference paper (ACL 2025 per arXiv comments). URL: https://arxiv.org/abs/2412.11940 — key verified quote: "One factor that has been overlooked in cognitive modeling is the granularity of subword tokens, which explicitly encodes information about word length and frequency" (+new)

[31] Maximilian Kalcher. (2026) *Frequency-Ordered Tokenization for Better Text Compression*. arXiv:2602.22958v3; accepted at DCC 2027 per arXiv comments. Peer review status: accepted at DCC 2027 (per arXiv comments); arXiv preprint. URL: https://arxiv.org/abs/2602.22958 — key verified quote: "FOT segments text into the frozen vocabulary of a pretrained Byte Pair Encoding (BPE) tokenizer, renumbers tokens by frequency with a fixed table" (+new)

[32] Bharath Raj, Garvit Suri, Vikrant Dewangan, Raghav Sonavane. (2024) *When Every Token Counts: Optimal Segmentation for Low-Resource Language Models*. arXiv:2412.06926v5; LoResLM @ COLING 2025 per arXiv comments. Peer review status: workshop paper accepted at LoResLM @ COLING 2025 (per arXiv comments); arXiv preprint. URL: https://arxiv.org/abs/2412.06926 — key verified quote: "an optimal BPE configuration significantly reduces token count compared to greedy segmentation" (+new)

[33] Jonathan Roberts, Kai Han, Samuel Albanie. (2026) *How Long Is a Piece of String? A Brief Empirical Analysis of Tokenizers*. arXiv:2601.11518v1, submitted 16 Jan 2026; preprint. Peer review status: preprint. URL: https://arxiv.org/abs/2601.11518 — key verified quote: "Our analysis challenges commonly held heuristics about token lengths, finding them to be overly simplistic." (+new)

[34] Catherine Arnett, Marisa Hudspeth, Brendan O'Connor. (2025) *Evaluating Morphological Alignment of Tokenizers in 70 Languages*. Tokenization Workshop at ICML 2025 per arXiv comments. Peer review status: workshop paper accepted at the Tokenization Workshop at ICML 2025 (per arXiv comments). URL: https://arxiv.org/abs/2507.06378 — key verified quote: "We find that morphological alignment does not explain very much variance in model performance" (+new)

[35] Saketh Reddy Vemula, Sandipan Dandapat, Dipti Misra Sharma, Parameswari Krishnamurthy. (2025) *Rethinking Tokenization for Rich Morphology: The Dominance of Unigram over BPE and Morphological Alignment*. arXiv:2508.08424v3, submitted Aug 2025; preprint. Peer review status: preprint. URL: https://arxiv.org/abs/2508.08424 — key verified quote: "the choice of tokenizer algorithm is the most significant factor influencing performance, with Unigram-based tokenizers consistently outperforming BPE across most settings." (+new)

[36] Byung-Doh Oh, William Schuler. (2024) *Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities*. EMNLP 2024 per arXiv comments. Peer review status: peer-reviewed conference paper (EMNLP 2024 per arXiv comments). URL: https://arxiv.org/abs/2406.10851 — key verified quote: "there is a confound posed by the most common method of aggregating subword probabilities" (+new)

[37] Clara Meister. (2026) *TokEval: A Tokenizer Evaluation Suite*. Published as a conference paper at COLM 2026 per arXiv comments. Peer review status: peer-reviewed conference paper (COLM 2026 per arXiv comments). URL: https://arxiv.org/abs/2608.18062 — key verified quote: "information-theoretic metrics predict language modeling abilities" (+new)

[38] Rylan Schaeffer, Sanmi Koyejo. (2026) *Tokenizer Myths and Where To Find Them*. arXiv:2611.04215v1, submitted Nov 2026; preprint. Peer review status: preprint. URL: https://arxiv.org/abs/2611.04215 — key verified quote: "We identify and challenge three myths in the tokenization research literature." (+new)

[39] Jinbiao Yang. (2024) *Rethinking Tokenization: Crafting Better Tokenizers for Large Language Models*. arXiv:2403.00417v1, submitted 1 Mar 2024; preprint. Peer review status: preprint. URL: https://arxiv.org/abs/2403.00417 — key verified quote: "the Less-is-Better (LiB) model could be a new approach for LLM tokenizer." (+new)

[40] Navid Ayoobi, Marcus I. Armstrong, Arjun Mukherjee. (2026) *Say Anything but This: When Tokenizer Betrays Reasoning in LLMs*. arXiv:2601.14658v1, submitted Jan 2026; preprint. Peer review status: preprint. URL: https://arxiv.org/abs/2601.14658 — key verified quote: "tokenization can betray LLM reasoning through one-to-many token ID mappings." (+new)

## 9 Follow-up questions

1. How does a frequency-blind boundary-layout transplant at matched realized vocabulary change the symbol-normalized character n-gram word-frequency score when tokenizer training text excludes held-out word types?
2. How do hierarchical two-level bootstrap intervals over primary and secondary splits compare with paired bootstrap intervals over held-out word types for the planned transplant contrast?
3. How should an order-4 interpolated Kneser-Ney model use the planned caret, dollar and pipe sentinels so that toy-sequence conditional probabilities match NLTK to 1e-6 and seen-context distributions sum to 1?
