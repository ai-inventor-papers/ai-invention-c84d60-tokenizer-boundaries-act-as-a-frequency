# Can tokenizer boundaries reveal word frequency?

## Summary

This desk-research artifact reports an external-literature check carried out on 2026-12-24 and gives methodology norms for a planned experiment. It contains a research report, a registry of 40 external sources, 79 locally verified quotes and follow-up questions. No experiments, datasets or paid large language model (LLM) calls were run. The 74 queries split into 16 locate, 18 norm and 40 saturation queries across five engines and returned 639 hits, with 134 locate, 149 norm and 356 saturation hits. Every returned hit was screened, with screened_top_k equal to hit count and at most 10 hits per query.

The bounded verdict is that the target combination was not found in the searches listed. The target combines (i) a symbol-normalized character n-gram word-frequency score at matched realized vocabulary and (ii) a frequency-blind boundary-layout transplant. Five flagged adjacent works [9], [10], [11], [12], [13] do neither. Du and Chen [12] are the closest related-setting partial for (ii). Their document-level cut-placement control preserves each document's cut count and piece-length multiset while permuting order. It is compression randomization, not a per-word frequency-blind transplant at matched vocabulary. Four premise papers state that frequent words receive fewer tokens [8] and that tokenizer artifacts encode training frequency [3], [4], [5], but provide neither criterion. Lesci et al. [28] show a vocabulary-cutoff regression-discontinuity intervention affecting character probabilities up to 17 times. No screened work supplies both criteria. One own-run repository hit was excluded as a self-hit.

Three prior AI-inventor runs are carried as internal context and are not numbered external citations. ffe51d Experiment 6 uses character 5-gram Kneser-Ney plus boundary features on 218,224 WikiText-103 types with cross-fitting and 2,000 paired bootstrap resamples. D is +0.002 to +0.006 in all eight cells but misses the 0.02 margin. Leak-free designs reverse sign by 0.01 to 0.02, and random-cut control contrast is within about 0.001. d356b7 scores pipe-joined tokenizer pieces with interpolated character Kneser-Ney. Unigram is better by about 0.022 at 16,000 vocabulary across three draws. The 8,000 gap about 0.009 is below the 0.02 protocol threshold. 19da68 compares SentencePiece Byte-Pair Encoding (BPE) and unigram by subword n-gram cross-entropy at matched stored n-gram counts. Unigram is better by 0.16 to 0.18 bits per word at order 2 and 50,000 n-grams, and BPE by 0.03 bits at order 3 and 200,000 on WikiText. These are feature, score or cross-entropy contrasts, not symbol-normalized matched-realized-vocabulary transplants.

The first methodology norm is paired bootstrap. It uses B = 2,000 held-out word-type resamples with one identical draw across arms and controls, paired D and B_extra, and percentile 95% intervals with standard error (SE). The second is hierarchical two-level bootstrap. It resamples top clusters with replacement and lower units. The third is preregistration. It fixes thresholds |D| >= 0.010, B_extra >= 0.03 and transplant <= 0.005, with an exhaustive decision table mapping outcomes to verdicts before scoring. The fourth is interpolated Kneser-Ney semantics. It uses all-word interpolation, unique-type continuation counts, N1+(·w)/N1+(··) unigram continuation, and modified Kneser-Ney discounts D1, D2 and D3+. Chen and Goodman do not prescribe 0.75. The Natural Language Toolkit (NLTK) defaults to 0.1 and pads with '~~' and '~~ ', so the order-4 experiment must set discount=0.75 explicitly.

Limits include bounded absence and arXiv-versus-ACL Anthology version differences. Citation services returned HTTP 429, blocking forward citation chasing. TokSuite PMLR PDF returned 0 characters, so the arXiv PDF supplied full text. The blocked Du OpenReview forum leaves peer-review status unconfirmed. Local quote verification matched saved texts, while the publication gate re-fetches URLs. Hit sets are date-sensitive for the 74 queries run on 2026-12-24.

## Research Findings

This external-evidence check asks for work that satisfies two criteria together. Criterion (i) is a symbol-normalized character n-gram word-frequency score at a matched realized vocabulary, and criterion (ii) is a frequency-blind boundary-layout transplant that permutes word boundaries while holding realized vocabulary and frequency information fixed. The bounded verdict is that this combination was not found in the searches listed.

The premise behind criterion (i) is established in prior literature. Lexically Grounded Subword Segmentation posits that frequent words are split into fewer tokens than rare words [8]. Wolleb et al. report that frequency alone accounts for 90%-95% of neural machine translation (NMT) scores reached by Byte-Pair Encoding (BPE) on CS-DE, EN-FR and EN-DE, using Huffman coding by frequency with a fixed symbol count, and 32,000-symbol Huffman vocabularies are within 10-12% BLEU and 4-8% COMET [3]. Hayase et al. show that ordered BPE merge rules reveal token frequencies in training data and use a linear program to estimate training-data mixture proportions [4]. Tong et al. show membership leakage through tokenizers using merge order and other artifacts with five attack methods [5]. These works show that tokenizer artifacts encode training frequency, but none derives a symbol-normalized character n-gram word-frequency measurement at matched realized vocabulary or carries out a frequency-blind boundary-layout transplant [8], [3], [4], [5].

Broader tokenizer results include vocabulary-size effects on language-model surprisal mainly for words split by the tokenizer [1], unigram matching or outperforming BPE across English and Japanese downstream tasks [2], explicit boundary markers staying within one percent of baseline characters per token across six languages [6], and frequency predicting word length better than channel-capacity or surprisal accounts across 13 languages [7].

Five flagged adjacent works neither test a boundary-only word-frequency predictor beyond length nor carry out a boundary-layout transplant. Yavuz, Meister and Pimentel test a 2x2 objective-by-search design space and find the search procedure, not the objective, dominates bits-per-byte [9]. Lopardo et al. analyze about 200 language models in nine languages and find no intrinsic tokenizer metric reliably predicts downstream performance, while idiosyncratic correlations do not generalize [10]. TokSuite releases fourteen otherwise-identical pretrained models differing only in off-the-shelf tokenizers and a multilingual robustness benchmark [11]. Du and Chen study pre-tokenization cuts as constraints on tokenizer vocabularies and report that compression and prediction favour different dictionaries [12]. Schmidt et al. introduce PathPiece minimum-token segmentation, train 64 models from 350M to 2.4B parameters, and find the fewer-tokens hypothesis false [13]. None of these five tests a boundary-only word-frequency predictor beyond length or carries out a boundary-layout transplant [9], [10], [11], [12], [13].

Du and Chen [12] are the closest related-setting partial for criterion (ii). Their K = 8,192 document-level cut-placement control preserves each document's cut count and Unicode-character piece-length multiset while permuting cuts, and cut placement affects optimal compression even at fixed cut count and length multiset [12]. That control is document-level compression randomization, not a per-word frequency-blind boundary-layout transplant at matched realized vocabulary, and the paper has no symbol-normalized character n-gram word-frequency score [12]. Lesci et al. [28] are the closest causal vocabulary intervention partial. They estimate a causal effect of a subword's vocabulary inclusion on character probabilities via regression discontinuity around the vocabulary cutoff and report increases up to 17 times for a small model's vocabulary [28]. This intervenes on vocabulary inclusion around a cutoff, not per-word boundary layout [28]. Chung [29] holds data, computation and optimization fixed while scaling vocabulary from 24K to 196K, reports common words become single tokens above 24K, and shows word-level loss gains concentrate on the 2,500 most frequent words [29]. Oh and Schuler [30] manipulate token granularity and vocabulary size and evaluate language-model surprisal against reading times [30]. Kalcher [31] renumbers BPE token IDs by frequency into short byte codes for compression [31]. Raj et al. [32] optimize BPE configurations to reduce token count versus greedy segmentation [32]. None supplies a boundary-only word-frequency predictor or transplant [28], [29], [30], [31], [32].

Roberts et al. study token-length compression statistics without a word-frequency predictor [33]. Arnett et al. correlate morphological boundary alignment across 70 languages with downstream performance [34]. Vemula et al. compare unigram and BPE with morphological alignment on Telugu [35]. Oh and Schuler show leading-whitespace aggregation confounds for language-model word probabilities [36]. TokEval supplies tokenizer evaluation metrics [37]. Schaeffer and Koyejo critique tokenization metrics [38]. Yang proposes a Less-is-Better tokenizer design [39]. Ayoobi et al. study tokenizer artifacts in language-model reasoning [40]. None supplies both criteria.

The verdict rests on 40 saturation queries with 356 hits and the full 74 queries with 639 screened hits, and is bounded to the records for 2026-12-24. Citation services returned HTTP 429, so forward citation chasing was unavailable. Three direct prior AI-inventor runs are carried as internal context in Section 2, and the artifact does not cite their repository URLs as external bibliography entries.

## Sources

[1] [Word predictability estimates from language models are not robust to tokenizer vocabulary](https://aclanthology.org/2026.conll-main.3/) (Kien Nguyen, Suhas Arehalli; 2026) — Compares 100 BPE tokenizer vocabularies from 257 to 50,257 on morphological plausibility, 5-gram/LSTM/GPT-2 surprisal and reading times, finding that differences primarily affect words split by the tokenizer.

> these differences primarily affect words that are split by the tokenizer

Locator: Abstract, ACL Anthology landing page

[2] [Byte Pair Encoding is Suboptimal for Language Model Pretraining](https://aclanthology.org/2020.findings-emnlp.414/) (Kaj Bostrom, Greg Durrett; 2020) — Compares BPE and unigram language-model tokenization for masked language-model pretraining and downstream task performance across English and Japanese, finding unigram matches or outperforms BPE and better aligns morphology.

> Across downstream tasks and two languages (English and Japanese), we find that the unigram LM tokenization method matches or outperforms BPE.

Locator: Abstract, ACL Anthology landing page

[3] [Assessing the Importance of Frequency versus Compositionality for Subword-based Tokenization in NMT](https://arxiv.org/abs/2306.01393) (Benoist Wolleb, Romain Silvestri, Georgios Vernikos, Ljiljana Dolamic, Andrei Popescu-Belis; 2023) — Decomposes BPE benefits into frequency and compositionality using Huffman coding by word frequency with a fixed symbol count, reporting that frequency alone accounts for 90%-95% of BPE neural machine translation scores and that Huffman 32k-symbol vocabularies are within 10-12% BLEU and 4-8% COMET.

> Experiments with CS-DE, EN-FR and EN-DE NMT show that frequency alone accounts for 90%-95% of the scores reached by BPE, hence compositionality has less importance than previously thought.

Locator: Abstract, arXiv:2306.01393

> The approach uses Huffman coding to tokenize words, by order of frequency, using a fixed amount of symbols.

Locator: Abstract, arXiv:2306.01393

[4] [Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?](https://arxiv.org/abs/2407.16607) (Jonathan Hayase, Alisa Liu, Yejin Choi, Sewoong Oh, Noah A. Smith; 2024) — Shows that the ordered list of BPE merge rules reveals token frequencies in training data and uses a linear program with example data per category to estimate training-data mixture proportions for GPT-4O, Mistral Nemo, Llama 3, GPT-3.5 and Claude.

> Our key insight is that the ordered list of merge rules learned by a BPE tokenizer naturally reveals information about the token frequencies in its training data.

Locator: Abstract, arXiv:2407.16607

> Given a tokenizer's merge list along with example data for each category of interest, we formulate a linear program that solves for the proportion of each category in the tokenizer's training set.

Locator: Abstract, arXiv:2407.16607

[5] [Membership Inference Attacks on Tokenizers of Large Language Models](https://www.usenix.org/system/files/usenixsecurity26-tong.pdf) (Meng Tong, Yuntao Du, Kejiang Chen, Weiming Zhang, Ninghui Li; 2026) — Presents membership inference attacks on large language models through tokenizer merge order and other artifacts, with five attack methods on millions of Internet samples and an adaptive defense.

> we present the first study on membership leakage through tokenizers and explore five attack methods to infer dataset membership.

Locator: PDF abstract

[6] [Explicit Boundary Markers for Subword Vocabularies](https://arxiv.org/abs/2608.08847) (Sander Land, Clara Meister; 2026) — Introduces atomic explicit word-boundary markers in pretraining for BPE and unigram vocabularies, finding the best marker scheme stays within one percent of baseline characters per token across six languages while improving language modeling for some languages.

> Switching to this convention mitigates the duplicate-entry issue, but does not improve compression: for both vocabulary-learning algorithms, the best marker scheme stays within one percent of the baseline in characters per token, averaged across six languages.

Locator: Abstract, arXiv:2608.08847

> It does result in better language modeling performance for some languages.

Locator: Abstract, arXiv:2608.08847

[7] [Revisiting the Optimality of Word Lengths](https://arxiv.org/abs/2312.03897) (Tiago Pimentel, Clara Meister, Ethan Gotlieb Wilcox, Kyle Mahowald, Ryan Cotterell; 2023) — Compares Zipf frequency, channel-capacity and surprisal accounts of word length across 13 languages, finding frequency predicts length better than the other hypotheses.

> Across 13 languages and several experimental settings, we find that length is better predicted by frequency than either of the other hypotheses.

Locator: Abstract, arXiv:2312.03897

[8] [Lexically Grounded Subword Segmentation](https://arxiv.org/html/2406.13560v2) (Jindrich Libovicky, Jindrich Helcl; 2024) — Proposes Morfessor-style unsupervised morphological pre-tokenization, algebraic subword embeddings grounded in word-embedding space, cosine-similarity-minus-length segmentation and subword bigram beam search, evaluated through morphological boundary precision, Renyi efficiency, part-of-speech tagging and machine translation in eight languages.

> We posit that a strong segmentation retains the property of the statistical approaches, i.e., that frequent words are split into fewer tokens than rare words.

Locator: Section 1 Introduction, arXiv HTML 2406.13560v2

> the subword boundaries should ideally match the actual morpheme boundaries

Locator: Section 1 Introduction, arXiv HTML 2406.13560v2

[9] [Objective vs. Search: Decomposing What Makes a Good Tokeniser](https://aclanthology.org/2026.emnlp-main.2307/) (Ahmetcan Yavuz, Clara Meister, Tiago Pimentel; 2026) — Tests a 2x2 design space of objective (likelihood versus compression) and search (BottomUpLL versus TopDownComp) for tokenizers, finding the search procedure, not the objective, is the dominant factor for language-model bits-per-byte, while BLiMP shows no consistent relationship.

> Evaluating models on bits-per-byte, we find that the search procedure, not the objective, is the dominant factor: bottom-up tokenisers consistently achieve lower bits-per-byte in most settings.

Locator: Abstract, ACL Anthology landing page

[10] [No Single Tokenizer Feature Reliably Predicts Downstream Language Model Performance](https://aclanthology.org/2026.findings-emnlp.96.pdf) (Antonio Lopardo, Luis Frentzen Salim, Shikhar Srivastava, Kevin Jiang, Mridul Sharma, Catherine Arnett; 2026) — Analyzes approximately 200 language models trained on nine languages and finds no intrinsic tokenizer metric reliably predicts downstream performance across model suites, languages and tasks, while idiosyncratic correlations exist and do not generalize.

> predicts downstream performance across model suites, languages, and tasks.

Locator: PDF introduction, main findings list RQ1 (follows 'No intrinsic tokenizer metric reli-')

> While idiosyncratic correlations exist, they do not generalize.

Locator: PDF introduction, main findings list RQ1

[11] [TokSuite: Measuring the Impact of Tokenizer Choice on Language Model Behavior](https://proceedings.mlr.press/v306/altintas26a.html) (Gul Sena Altintas, Malikeh Ehghaghi, Brian Lester, Fengyuan Liu, Wanru Zhao, Marco Ciccone, Colin Raffel; 2026) — Releases fourteen otherwise-identical pretrained models differing only in off-the-shelf tokenizers and a multilingual robustness benchmark for perturbations in English, Chinese, Farsi, Italian and Turkish.

> we release fourteen pre-trained models that use different off-the-shelf tokenizers but are otherwise identical, using the same architecture, dataset, training budget, and initialization.

Locator: PMLR landing abstract, Proceedings of ICML 2026

[12] [The Price of Token Boundaries: Compression Certificates and Prediction](https://arxiv.org/pdf/2609.35869) (Yuhao Du, Shunian Chen; 2026) — Studies pre-tokenization cut boundaries as constraints on tokenizer vocabularies with compression certificates and boundary licences, reports that compression and prediction favour different dictionaries, and includes a K = 8,192 document-level cut-placement control permuting piece-length order.

> Byte pair encoding lies 2.1% above the constrained lower bound, but 10.9% above the unrestricted bound.

Locator: PDF abstract

> Compression and prediction favour different dictionaries

Locator: PDF abstract

> unrestricted fitting yields higher mean held-out bits per byte under a common unrestricted decoder in all 12 languages in the paired study and 11 of 12 under independent tuning and evaluation.

Locator: PDF abstract

> cut-placement control preserves each document’s cut count and Unicode-character piece-length multiset while permuting their order.

Locator: PDF section on cut-placement control, near Tables 12-13

> Thus cut placement affects optimal compression even when the cut count and Unicode-character piece-length multiset are fixed.

Locator: PDF section on cut-placement control

[13] [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40.pdf) (Craig W Schmidt, Varshini Reddy, Haoran Zhang, Alec Alameddine, Omri Uzan, Yuval Pinter, Chris Tanner; 2024) — Introduces PathPiece minimum-token segmentation, trains 64 language models from 350M to 2.4B parameters varying tokenization, and finds the fewer-tokens hypothesis false.

> We test the hypothesis that fewer tokens lead to better downstream performance

Locator: PDF abstract

> We train 64 language models with varying tokenization, ranging in size from 350M to 2.4B parameters

Locator: PDF introduction

[14] [The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing](https://aclanthology.org/P18-1128.pdf) (Rotem Dror, Gili Baumer, Segev Shlomov, Roi Reichart; 2018) — Provides a paired bootstrap test convention for natural language processing significance testing with sampling done with replacement, and reviews permutation and bootstrap tests.

> Paired bootstrap test This test is very similar to approximate randomization of the permutation test, with the difference that the sampling is done with replacements

Locator: PDF p. 1388, sampling-based tests, 'Paired bootstrap test' subsection

[15] [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250.pdf) (Philipp Koehn; 2004) — Proposes paired bootstrap resampling for machine translation evaluation, creating virtual test sets by drawing sentences with replacement and comparing a pair of systems.

> Given a small collection of translated sentences, we repeatedly (say, 1000 times) create new virtual test sets

Locator: PDF Section 6 'Paired Bootstrap Resampling', procedure paragraph

> with replacement from the collection.

Locator: PDF Section 6 'Paired Bootstrap Resampling', procedure paragraph

> We call this method paired bootstrap resampling, since we compare a pair of systems.

Locator: PDF Section 6 'Paired Bootstrap Resampling'

[16] [An Empirical Investigation of Statistical Significance in NLP](https://aclanthology.org/D12-1091.pdf) (Taylor Berg-Kirkpatrick, David Burkett, Dan Klein; 2012) — Uses paired bootstrap resampling over test items in machine translation evaluation, drawing each bootstrap sample of n items from the observed data with replacement.

> The bootstrap therefore draws each x(i) from x itself, sampling n items from x with replacement; these new test sets are called bootstrap samples.

Locator: PDF bootstrap procedure section, Figure 1 procedure description

[17] [Bootstrapping clustered data](https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf) (C. A. Field, A. H. Welsh; 2007) — Reviews and derives theoretical results for cluster bootstrap methods for clustered data, including randomized cluster bootstrap and two-stage bootstrap with clusters selected by simple random sampling with replacement.

> discussed the randomized cluster bootstrap

Locator: PDF introduction reviewing bootstrap methods for clustered data

> the two-stage bootstrap

Locator: PDF introduction reviewing bootstrap methods for clustered data

> clusters are selected by simple random sampling with replacement

Locator: PDF introduction reviewing bootstrap methods for clustered data

[18] [Application of the hierarchical bootstrap to multi-level data in neuroscience](https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC7906290&blobtype=pdf) (Varun Saravanan, Gordon J. Berman, Samuel J. Sober; 2020) — Shows the hierarchical bootstrap for multi-level neuroscience data, resampling subjects with replacement and then neurons within selected subjects, keeping the Type-I error bound and power relative to summarizing.

> we perform the hierarchical bootstrap on the two highest level groups (drug versus control group in Fig 1d)

Locator: Methods, 'Bootstrap' method paragraph

> First, we sample with replacement (i.e., we sample from the current distribution in such a way that replications of previously drawn samples are allowed) from the subjects in the group.

Locator: Methods, 'Bootstrap' method paragraph

> Then, for the subjects selected, we then sample with replacement from the individual neurons for the number of neurons that were recorded.

Locator: Methods, 'Bootstrap' method paragraph

[19] [The preregistration revolution](https://www.pnas.org/doi/10.1073/pnas.1708274114) (Brian A. Nosek, Charles R. Ebersole, Alexander C. DeHaven, David T. Mellor; 2018) — Explains preregistration as defining research questions and analysis plans before observing outcomes, and distinguishes predicted analyses and outcomes from postdictions.

> An effective solution is to define the research questions and analysis plan before observing the research outcomes

Locator: Abstract/introduction paragraph

> Preregistration distinguishes analyses and outcomes that result from predictions from those that result from postdictions.

Locator: Article text

[20] [A manifesto for reproducible science](https://www.nature.com/articles/s41562-016-0021) (Marcus R. Munafo, Brian A. Nosek, Dorothy V. M. Bishop, Katherine S. Button, Christopher D. Chambers, Nathalie Percie du Sert, Uri Simonsohn, Eric-Jan Wagenmakers, Jennifer J. Ware, John P. A. Ioannidis; 2017) — Presents a reproducible-science manifesto covering preregistration of study design, primary outcomes and analysis plan, blinding, replication and reporting, and argues preregistration is effective blinding because outcomes are not yet known.

> Pre-registration of the study design, primary outcome(s) and analysis plan

Locator: Main text, paragraph introducing pre-registration

> is a highly effective form of blinding because the data do not exist and the outcomes are not yet known.

Locator: Main text, paragraph introducing pre-registration

[21] [An empirical study of smoothing techniques for language modeling](https://u.cs.biu.ac.il/~yogo/courses/mt2013/papers/chen-goodman-99.pdf) (Stanley F. Chen, Joshua Goodman; 1999) — Derives interpolated Kneser-Ney with the lower-order distribution for all words and introduces modified Kneser-Ney with three discounts D1, D2 and D3+, while ordinary single-discount Kneser-Ney uses one discount D.

> That is, we interpolate the lower-order distribution for all words, not just for words that have zero counts in the

Locator: Section 2.7, immediately after Equation (13) discussion

> we have three different parameters, D1, D2, and D3+, that are applied to n-grams with one, two, and three or more counts, respectively.

Locator: Section 3 'Modified Kneser-Ney smoothing' (following the sentence defining modified Kneser-Ney)

> Solving for pKN(wi), we obtain

Locator: Section 2.7, derivation of continuation unigram

[22] [Speech and Language Processing (3rd edition draft), Chapter C: Kneser-Ney Smoothing](https://web.stanford.edu/~jurafsky/slp3/C.pdf) (Daniel Jurafsky, James H. Martin; 2026) — Textbook draft chapter on Kneser-Ney smoothing gives the general recursive formulation, continuation counts and uniform unigram termination, and reports Church and Gale's empirical 0.75 discount observation.

> except for the held-out counts for 0 and 1, all the other bigram counts in the held-out set could be estimated pretty well by just subtracting 0.75 from the count in the training set!

Locator: Chapter C, Section C.1, Fig. C.1 discussion

> The general recursive formulation is as follows

Locator: Chapter C, Section C.2, Equation C.9

> where the definition of the count cKN depends on whether we are counting the highest-order n-gram being interpolated

Locator: Chapter C, Section C.2, Equation C.10

> At the termination of the recursion, unigrams are interpolated with the uniform distribution

Locator: Chapter C, Section C.2, Equation C.11

> is the number of unique single word contexts for that string

Locator: Chapter C, Section C.2, continuation count definition

> The continuation count of a string

Locator: Chapter C, Section C.2, continuation count definition

[23] [SRILM ngram-discount documentation](https://www.speech.sri.com/projects/srilm/manpages/ngram-discount.7.html) — Documents Kneser-Ney discounting options and explains that lower-order estimates are proportional to the number of unique words preceding them, with interpolation options.

> The main idea of Kneser-Ney is to use a modified probability estimate for lower order N-grams used for backoff.

Locator: ngram-discount man page, DESCRIPTION paragraph

> Specifically, the modified probability for a lower order N-gram is taken to be proportional to the number of unique words that precede it in the training data.

Locator: ngram-discount man page, DESCRIPTION paragraph

[24] [nltk.lm.KneserNeyInterpolated - NLTK API documentation](https://www.nltk.org/api/nltk.lm.KneserNeyInterpolated.html) (NLTK Team) — Documentation reference for nltk.lm.KneserNeyInterpolated gives the class description and constructor signature with default discount 0.1.

> Interpolated version of Kneser-Ney smoothing.

Locator: nltk.lm.KneserNeyInterpolated class description

> discount =0.1

Locator: nltk.lm.KneserNeyInterpolated constructor signature

[25] [nltk/lm/models.py - NLTK source code](https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/models.py) (NLTK developers) — NLTK source defines the KneserNeyInterpolated class with constructor default discount 0.1 and passes the KneserNey estimator to the interpolation base.

> def __init__(self, order, discount=0.1, **kwargs):

Locator: models.py, KneserNeyInterpolated constructor

> class KneserNeyInterpolated(InterpolatedLanguageModel):

Locator: models.py, class definition

[26] [nltk/lm/smoothing.py - NLTK source code](https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/smoothing.py) (NLTK developers) — NLTK source implements Kneser-Ney alpha and gamma, uses raw counts at the highest order and continuation counts at lower orders, uses continuation counts in unigram_score, and sets gamma proportional to nonzero prefix values.

> alpha = max(word_continuation_count - self.discount, 0.0) / total_count

Locator: smoothing.py, KneserNey.alpha_gamma

> Continuations track unique ngram "types", regardless of how many instances were observed for each "type".

Locator: smoothing.py, KneserNey._continuation_counts docstring

> This is different than raw ngram counts which track number of instances.

Locator: smoothing.py, KneserNey._continuation_counts docstring

> word_continuation_count, total_count =

Locator: smoothing.py, KneserNey.alpha_gamma code selecting raw vs continuation counts

[27] [nltk/lm/preprocessing.py - NLTK source code](https://raw.githubusercontent.com/nltk/nltk/develop/nltk/lm/preprocessing.py) (NLTK developers) — NLTK source defines pad_both_ends with left pad symbol '~~' and right pad symbol '~~ ' and provides padded_everygrams for language-model training streams.

> Pads both ends of a sentence to length specified by ngram order.

Locator: preprocessing.py, pad_both_ends docstring

> right_pad_symbol="~~ "

Locator: preprocessing.py, pad_both_ends definition (right pad symbol includes trailing space in source)

> pad_left=True, left_pad_symbol="~~"

Locator: preprocessing.py, pad_both_ends definition

[28] [Causal Estimation of Tokenisation Bias](https://arxiv.org/abs/2506.03149) (Pietro Lesci, Clara Meister, Thomas Hofmann, Andreas Vlachos, Tiago Pimentel; 2025) — Estimates causal effects of subword vocabulary inclusion on character probabilities using regression discontinuity around a vocabulary cutoff, reporting effects across scales, vocabularies and tokenizers and character probability increases up to 17 times.

> Experimentally, we find that tokenisation consistently affects models' outputs across scales, vocabularies, and tokenisers.

Locator: Abstract, arXiv:2506.03149

[29] [Exploiting Vocabulary Frequency Imbalance in Language Model Pre-training](https://arxiv.org/abs/2508.15390) (Woojin Chung; 2025) — Scales vocabulary from 24K to 196K holding data, computation and optimization fixed, shows common words become single tokens above 24K, and finds word-level loss gains concentrate on the 2,500 most frequent words.

> Above 24K, every common word is already tokenized as a single token, so enlarging vocabulary only deepens the relative token-frequency imbalance.

Locator: Abstract, arXiv:2508.15390

[30] [The Impact of Token Granularity on the Predictive Power of Language Model Surprisal](https://arxiv.org/abs/2412.11940) (Byung-Doh Oh, William Schuler; 2025) — Manipulates subword token granularity and vocabulary size, evaluates language-model surprisal against naturalistic reading times and garden-path constructions, and reports the 8,000-vocabulary setting most predictive for naturalistic reading times.

> One factor that has been overlooked in cognitive modeling is the granularity of subword tokens, which explicitly encodes information about word length and frequency

Locator: Abstract, arXiv:2412.11940

[31] [Frequency-Ordered Tokenization for Better Text Compression](https://arxiv.org/abs/2602.22958) (Maximilian Kalcher; 2026) — Presents Frequency-Ordered Tokenization, renumbering pretrained BPE token IDs by frequency with a fixed table and writing short byte codes, improving zlib/xz/brotli/zstd compression on enwik8 and enwik9.

> FOT segments text into the frozen vocabulary of a pretrained Byte Pair Encoding (BPE) tokenizer, renumbers tokens by frequency with a fixed table

Locator: Abstract, arXiv:2602.22958

[32] [When Every Token Counts: Optimal Segmentation for Low-Resource Language Models](https://arxiv.org/abs/2412.06926) (Bharath Raj, Garvit Suri, Vikrant Dewangan, Raghav Sonavane; 2024) — Optimizes BPE configurations to reduce token count compared with greedy segmentation, reporting token-saving percentages and performance benefits especially for smaller and multilingual low-resource models.

> an optimal BPE configuration significantly reduces token count compared to greedy segmentation

Locator: Abstract, arXiv:2412.06926

[33] [How Long Is a Piece of String? A Brief Empirical Analysis of Tokenizers](https://arxiv.org/abs/2601.11518) (Jonathan Roberts, Kai Han, Samuel Albanie; 2026) — Empirically analyzes token compression across tokenizers and domains and challenges commonly held token-length heuristics as overly simplistic.

> Our analysis challenges commonly held heuristics about token lengths, finding them to be overly simplistic.

Locator: Abstract, arXiv:2601.11518

[34] [Evaluating Morphological Alignment of Tokenizers in 70 Languages](https://arxiv.org/abs/2507.06378) (Catherine Arnett, Marisa Hudspeth, Brendan O'Connor; 2025) — Expands MorphScore morphological token-boundary alignment to 70 languages and correlates alignment with downstream performance across five pretrained models and seven tasks, finding alignment explains little variance.

> We find that morphological alignment does not explain very much variance in model performance

Locator: Abstract, arXiv:2507.06378

[35] [Rethinking Tokenization for Rich Morphology: The Dominance of Unigram over BPE and Morphological Alignment](https://arxiv.org/abs/2508.08424) (Saketh Reddy Vemula, Sandipan Dandapat, Dipti Misra Sharma, Parameswari Krishnamurthy; 2025) — Evaluates BPE versus unigram tokenizers with small BERT models on Telugu plus Hindi and English using gold morpheme segmentations, finding tokenizer algorithm most significant with unigram outperforming BPE across most settings.

> the choice of tokenizer algorithm is the most significant factor influencing performance, with Unigram-based tokenizers consistently outperforming BPE across most settings.

Locator: Abstract, arXiv:2508.08424

[36] [Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities](https://arxiv.org/abs/2406.10851) (Byung-Doh Oh, William Schuler; 2024) — Shows that leading whitespaces in tokenizer subword vocabularies confound aggregating subword language-model probabilities into word probabilities, proposes a decoding correction, and tests garden-path and reading-time effects.

> there is a confound posed by the most common method of aggregating subword probabilities

Locator: Abstract, arXiv:2406.10851

[37] [TokEval: A Tokenizer Evaluation Suite](https://arxiv.org/abs/2608.18062) (Clara Meister; 2026) — Introduces TokEval, a tokenizer evaluation metric suite beyond fertility and compression capturing UTF-8 character boundary integrity and digit place-value boundaries, tested with controlled pretraining, and information-theoretic metrics predict language-model abilities with Spearman rho up to 0.80.

> information-theoretic metrics predict language modeling abilities

Locator: Abstract, arXiv:2608.18062

[38] [Tokenizer Myths and Where To Find Them](https://arxiv.org/abs/2611.04215) (Rylan Schaeffer, Sanmi Koyejo; 2026) — Identifies and challenges three tokenization myths, including that bits-per-byte is not tokenizer or vocabulary-size agnostic and that lower bits-per-byte does not imply better models, and presents a tokenizer trilemma.

> We identify and challenge three myths in the tokenization research literature.

Locator: Abstract, arXiv:2611.04215

[39] [Rethinking Tokenization: Crafting Better Tokenizers for Large Language Models](https://arxiv.org/abs/2403.00417) (Jinbiao Yang; 2024) — Traces word-to-subword tokenizer evolution and proposes the Principle of Least Effort and the Less-is-Better model integrating subwords, words and multiword expressions with token count and type comparisons.

> the Less-is-Better (LiB) model could be a new approach for LLM tokenizer.

Locator: Abstract, arXiv:2403.00417

[40] [Say Anything but This: When Tokenizer Betrays Reasoning in LLMs](https://arxiv.org/abs/2601.14658) (Navid Ayoobi, Marcus I. Armstrong, Arjun Mukherjee; 2026) — Shows that tokenization can betray language-model reasoning through one-to-many token ID mappings, using a tokenization-consistency probe over 11,000 replacement trials and a taxonomy of eight tokenizer artifacts including whitespace-boundary shifts.

> tokenization can betray LLM reasoning through one-to-many token ID mappings.

Locator: Abstract, arXiv:2601.14658

## Verification

Numbered citations resolve to unique listed sources. Passage checks test text occurrence, not claim truth or entailment. Author/year metadata and locators are not independently verified. Details: `research_verification.json`.

- Source [1]: UNVERIFIED — these differences primarily affect words that are split by the tokenizer
- Source [2]: UNVERIFIED — Across downstream tasks and two languages (English and Japanese), we find that the unigram LM tokeni
- Source [3]: UNVERIFIED — Experiments with CS-DE, EN-FR and EN-DE NMT show that frequency alone accounts for 90%-95% of the sc
- Source [3]: UNVERIFIED — The approach uses Huffman coding to tokenize words, by order of frequency, using a fixed amount of s
- Source [4]: UNVERIFIED — Our key insight is that the ordered list of merge rules learned by a BPE tokenizer naturally reveals
- Source [4]: UNVERIFIED — Given a tokenizer's merge list along with example data for each category of interest, we formulate a
- Source [5]: UNVERIFIED — we present the first study on membership leakage through tokenizers and explore five attack methods 
- Source [6]: UNVERIFIED — Switching to this convention mitigates the duplicate-entry issue, but does not improve compression: 
- Source [6]: UNVERIFIED — It does result in better language modeling performance for some languages.
- Source [7]: UNVERIFIED — Across 13 languages and several experimental settings, we find that length is better predicted by fr
- Source [8]: UNVERIFIED — We posit that a strong segmentation retains the property of the statistical approaches, i.e., that f
- Source [8]: UNVERIFIED — the subword boundaries should ideally match the actual morpheme boundaries
- Source [9]: UNVERIFIED — Evaluating models on bits-per-byte, we find that the search procedure, not the objective, is the dom
- Source [10]: UNVERIFIED — predicts downstream performance across model suites, languages, and tasks.
- Source [10]: UNVERIFIED — While idiosyncratic correlations exist, they do not generalize.
- Source [11]: UNVERIFIED — we release fourteen pre-trained models that use different off-the-shelf tokenizers but are otherwise
- Source [12]: UNVERIFIED — Byte pair encoding lies 2.1% above the constrained lower bound, but 10.9% above the unrestricted bou
- Source [12]: UNVERIFIED — Compression and prediction favour different dictionaries
- Source [12]: UNVERIFIED — unrestricted fitting yields higher mean held-out bits per byte under a common unrestricted decoder i
- Source [12]: UNVERIFIED — cut-placement control preserves each document’s cut count and Unicode-character piece-length multise
- Source [12]: UNVERIFIED — Thus cut placement affects optimal compression even when the cut count and Unicode-character piece-l
- Source [13]: UNVERIFIED — We test the hypothesis that fewer tokens lead to better downstream performance
- Source [13]: UNVERIFIED — We train 64 language models with varying tokenization, ranging in size from 350M to 2.4B parameters
- Source [14]: UNVERIFIED — Paired bootstrap test This test is very similar to approximate randomization of the permutation test
- Source [15]: UNVERIFIED — Given a small collection of translated sentences, we repeatedly (say, 1000 times) create new virtual
- Source [15]: UNVERIFIED — with replacement from the collection.
- Source [15]: UNVERIFIED — We call this method paired bootstrap resampling, since we compare a pair of systems.
- Source [16]: UNVERIFIED — The bootstrap therefore draws each x(i) from x itself, sampling n items from x with replacement; the
- Source [17]: UNVERIFIED — discussed the randomized cluster bootstrap
- Source [17]: UNVERIFIED — the two-stage bootstrap
- Source [17]: UNVERIFIED — clusters are selected by simple random sampling with replacement
- Source [18]: UNVERIFIED — we perform the hierarchical bootstrap on the two highest level groups (drug versus control group in 
- Source [18]: UNVERIFIED — First, we sample with replacement (i.e., we sample from the current distribution in such a way that 
- Source [18]: UNVERIFIED — Then, for the subjects selected, we then sample with replacement from the individual neurons for the
- Source [19]: UNVERIFIED — An effective solution is to define the research questions and analysis plan before observing the res
- Source [19]: UNVERIFIED — Preregistration distinguishes analyses and outcomes that result from predictions from those that res
- Source [20]: UNVERIFIED — Pre-registration of the study design, primary outcome(s) and analysis plan
- Source [20]: UNVERIFIED — is a highly effective form of blinding because the data do not exist and the outcomes are not yet kn
- Source [21]: UNVERIFIED — That is, we interpolate the lower-order distribution for all words, not just for words that have zer
- Source [21]: UNVERIFIED — we have three different parameters, D1, D2, and D3+, that are applied to n-grams with one, two, and 
- Source [21]: UNVERIFIED — Solving for pKN(wi), we obtain
- Source [22]: UNVERIFIED — except for the held-out counts for 0 and 1, all the other bigram counts in the held-out set could be
- Source [22]: UNVERIFIED — The general recursive formulation is as follows
- Source [22]: UNVERIFIED — where the definition of the count cKN depends on whether we are counting the highest-order n-gram be
- Source [22]: UNVERIFIED — At the termination of the recursion, unigrams are interpolated with the uniform distribution
- Source [22]: UNVERIFIED — is the number of unique single word contexts for that string
- Source [22]: UNVERIFIED — The continuation count of a string
- Source [23]: UNVERIFIED — The main idea of Kneser-Ney is to use a modified probability estimate for lower order N-grams used f
- Source [23]: UNVERIFIED — Specifically, the modified probability for a lower order N-gram is taken to be proportional to the n
- Source [24]: UNVERIFIED — Interpolated version of Kneser-Ney smoothing.
- Source [24]: UNVERIFIED — discount =0.1
- Source [25]: UNVERIFIED — def __init__(self, order, discount=0.1, **kwargs):
- Source [25]: UNVERIFIED — class KneserNeyInterpolated(InterpolatedLanguageModel):
- Source [26]: UNVERIFIED — alpha = max(word_continuation_count - self.discount, 0.0) / total_count
- Source [26]: UNVERIFIED — Continuations track unique ngram "types", regardless of how many instances were observed for each "t
- Source [26]: UNVERIFIED — This is different than raw ngram counts which track number of instances.
- Source [26]: UNVERIFIED — word_continuation_count, total_count =
- Source [27]: UNVERIFIED — Pads both ends of a sentence to length specified by ngram order.
- Source [27]: UNVERIFIED — right_pad_symbol="~~ "
- Source [27]: UNVERIFIED — pad_left=True, left_pad_symbol="~~"
- Source [28]: UNVERIFIED — Experimentally, we find that tokenisation consistently affects models' outputs across scales, vocabu
- Source [29]: UNVERIFIED — Above 24K, every common word is already tokenized as a single token, so enlarging vocabulary only de
- Source [30]: UNVERIFIED — One factor that has been overlooked in cognitive modeling is the granularity of subword tokens, whic
- Source [31]: UNVERIFIED — FOT segments text into the frozen vocabulary of a pretrained Byte Pair Encoding (BPE) tokenizer, ren
- Source [32]: UNVERIFIED — an optimal BPE configuration significantly reduces token count compared to greedy segmentation
- Source [33]: UNVERIFIED — Our analysis challenges commonly held heuristics about token lengths, finding them to be overly simp
- Source [34]: UNVERIFIED — We find that morphological alignment does not explain very much variance in model performance
- Source [35]: UNVERIFIED — the choice of tokenizer algorithm is the most significant factor influencing performance, with Unigr
- Source [36]: UNVERIFIED — there is a confound posed by the most common method of aggregating subword probabilities
- Source [37]: UNVERIFIED — information-theoretic metrics predict language modeling abilities
- Source [38]: UNVERIFIED — We identify and challenge three myths in the tokenization research literature.
- Source [39]: UNVERIFIED — the Less-is-Better (LiB) model could be a new approach for LLM tokenizer.
- Source [40]: UNVERIFIED — tokenization can betray LLM reasoning through one-to-many token ID mappings.

## Follow-up Questions

- How does a frequency-blind boundary-layout transplant at matched realized vocabulary change the symbol-normalized character n-gram word-frequency score when tokenizer training text excludes held-out word types?
- How do hierarchical two-level bootstrap intervals over primary and secondary splits compare with paired bootstrap intervals over held-out word types for the planned transplant contrast?
- How should an order-4 interpolated Kneser-Ney model use the planned caret, dollar and pipe sentinels so that toy-sequence conditional probabilities match NLTK to 1e-6 and seen-context distributions sum to 1?

---
The agent's own notes, with what this report leaves out: `research_notes.md`.

*Generated by AI Inventor Pipeline*
