# Comparing SimpleRNN and LSTM for Tweet Sentiment Analysis

## Abstract
This study presents a controlled empirical comparison between a vanilla Recurrent Neural Network (`SimpleRNN`) and a Long Short-Term Memory (`LSTM`) network on three-class English tweet sentiment classification (*negative*, *neutral*, *positive*) using the public TweetEval sentiment benchmark. To eliminate class-distribution drift and data leakage, raw tweets were pooled, normalized, globally deduplicated (including removal of conflicting-label duplicates), and partitioned into stratified 70% / 15% / 15% training, validation, and test splits (59,724 unique tweets total; 8,959 held-out test tweets). Both architectures shared identical embeddings, vocabulary fitted strictly on training data, sequence length, seed, optimizer, and validation-selected hyperparameters (`u64_unweighted`), isolating the effect of LSTM gating. On the held-out test set, SimpleRNN achieved Accuracy 0.6270 (95% CI [0.6162, 0.6363]) and Macro-F1 0.6138 (95% CI [0.6024, 0.6243]), whereas LSTM achieved Accuracy 0.6414 (95% CI [0.6319, 0.6510]) and Macro-F1 0.6097 (95% CI [0.5989, 0.6211]). The paired difference in Macro-F1 (-0.0041, 95% CI [-0.0142, +0.0064]) and exact McNemar's test ($p = 0.002622$, 970 LSTM-only wins vs. 841 SimpleRNN-only wins) quantify whether gating yields a statistically reliable gain. Sequence-position stress tests and error analysis examine where gating helps early-position cues, negation, and longer contexts relative to its 4.0x recurrent parameter overhead and 25.4 s vs. 37.2 s training cost.

---

## 1. Introduction and Motivation
Sentiment analysis on microblog posts is challenging because tweets are short, noisy, and rely on slang, contractions, punctuation emphasis, negation, and mid-sentence contrast (*"the acting was great, but the plot was awful"*). Standard recurrent neural networks (`SimpleRNN`) process tokens sequentially by updating a single hidden state $h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$. Repeated multiplication by $W_h$ during backpropagation through time causes gradients from early tokens to shrink or explode, limiting the network's ability to retain sentiment cues occurring early in a sequence.

Hochreiter and Schmidhuber (1997) introduced the **Long Short-Term Memory (LSTM)** architecture to overcome vanishing gradients through an explicit memory cell $c_t$ regulated by multiplicative input ($i_t$), forget ($f_t$), and output ($o_t$) gates:
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)$$
Because the cell state forms an additive constant-error carousel when $f_t \approx 1$, an LSTM can in principle preserve an early sentiment signal across subsequent neutral or distracting words. However, on short sequences such as tweets, additional gating parameters also increase capacity and computational cost without guaranteeing higher generalization. This project tests that hypothesis under strictly controlled conditions.

---

## 2. Problem Statement and Controlled Experimental Design
Given a cleaned tweet token sequence $x = (w_1, \dots, w_T)$, the task is to classify sentiment $y \in \{\text{negative}, \text{neutral}, \text{positive}\}$. To ensure a fair comparison:
1. Both models train, tune, and evaluate on identical stratified partitions with zero text overlap across splits.
2. Tokenization and vocabulary selection are fitted strictly on training tweets.
3. Embedding dimension (64), sequence length (48), dense head (32 ReLU units), dropout (0.4), batch size (128), optimizer (Adam, lr=0.001, gradient clipnorm=1.0), early stopping (patience=3), and random seed (42) are held identical; only the recurrent layer changes.

---

## 3. Dataset Exploration and Preprocessing
### 3.1 Dataset Source and Global Deduplication
We use the English **TweetEval Sentiment** corpus (Barbieri et al., 2020), derived from SemEval-2017 Task 4A (Rosenthal et al., 2017). Pooling the raw train (45,615), validation (2,000), and test (12,284) files yields **59,899 raw tweets**. Inspection revealed 28 exact raw duplicates across the pooled files. After text normalization, 0 tweets became empty, 61 rows corresponding to 27 unique cleaned texts with conflicting labels were removed, and 114 remaining post-cleaning duplicates were dropped, leaving **59,724 unique clean tweets**.

### 3.2 Stratified Partitions and Zero-Leakage Check
The official TweetEval test split shifts substantially toward negative sentiment compared to its training split. To maintain consistent class proportions across partitions while preventing train-test leakage, the deduplicated dataset was partitioned via stratified sampling into **70% train / 15% validation / 15% test** (`seed=42`). Verification confirmed **0 overlapping texts** between train/validation (0), train/test (0), and validation/test (0).

| Split | Rows | Negative | Neutral | Positive | Imbalance Ratio (Max:Min) | Mean Length (p95) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 41,806 | 7,950 (19.0%) | 19,165 (45.8%) | 14,691 (35.1%) | 2.41:1 | 18.5 (p95=27) |
| Val | 8,959 | 1,704 (19.0%) | 4,107 (45.8%) | 3,148 (35.1%) | 2.41:1 | 18.5 (p95=27) |
| Test | 8,959 | 1,703 (19.0%) | 4,107 (45.8%) | 3,149 (35.1%) | 2.41:1 | 18.5 (p95=27) |

The dataset exhibits moderate class imbalance (approximately 2.41:1 between *neutral* and *negative*), motivating Macro-F1 as the primary evaluation metric alongside Accuracy.

![Stratified Sentiment Distribution](plots/sentiment_distribution.png)

### 3.3 Text Cleaning and Train-Only Tokenization
- **Normalization rules**: HTML entities decoded (`&amp;` → `&`); lowercased; URLs (`http...`, `www...`) and `@mentions` removed; `#` stripped while retaining hashtag words (`#HappyDay` → `happyday`); repeated letter elongations ≥3 collapsed to 2 (`sooooo` → `soo`); repeated `!` and `?` normalized into standalone tokens (` ! `, ` ? `) so emphatic/interrogative cues are preserved rather than stripped; non-alphanumeric symbols removed while preserving internal apostrophes in contractions (`don't`, `isn't`, `i'm`).
- **Train-only tokenization**: Our deterministic `TweetTokenizer` was fitted solely on training text with `VOCAB_SIZE = 10,000` (`<PAD>=0`, `<OOV>=1`). Out of 43,534 unique tokens in training (771,546 total token occurrences), keeping the top 9,998 words covers **93.68%** of training token occurrences. Observed `<OOV>` rates are **6.32%** (train), **7.25%** (validation), and **7.19%** (test).
- **Sequence length**: Sequences are post-padded and post-truncated to `MAX_LEN = 48` tokens (99th percentile = 30; only 0.00% of training tweets are truncated). `pack_padded_sequence` ensures padded zeros (`padding_idx=0`) are ignored by the recurrent layer.

![Cleaned Tweet Length Distribution](plots/length_distribution.png)

---

## 4. Model Architectures and Parameter Counts
Both classifiers share the PyTorch pipeline `Input(48) → Embedding(10000, 64, padding_idx=0) → Recurrent(64) → Dropout(0.4) → Linear(32, ReLU) → Dropout(0.4) → Linear(3)` (implemented with `pack_padded_sequence` so padded tokens never corrupt the final hidden state).

For embedding dimension $E = 64$ and hidden size $U = 64$ (including PyTorch's separate input-to-hidden and hidden-to-hidden bias vectors):
- **SimpleRNN recurrent parameters**: $U(E + U + 2) = 64(64 + 64 + 2) = 8,320$.
- **LSTM recurrent parameters**: $4U(E + U + 2) = 4 \times 8,320 = 33,280$ (four affine transformations for input, forget, cell-candidate, and output gates).

| Layer | Output Shape | SimpleRNN Params | LSTM Params |
|---|---|---:|---:|
| `embedding` (Embedding) | `(None, 48, 64)` | 640,000 | 640,000 |
| `simple_rnn` / `lstm` (RNN / LSTM) | `(None, 64)` | 8,320 | 33,280 |
| `dropout_1` (Dropout) | `(None, 64)` | 0 | 0 |
| `dense_hidden` (Linear) | `(None, 32)` | 2,080 | 2,080 |
| `dropout_2` (Dropout) | `(None, 32)` | 0 | 0 |
| `output` (Linear) | `(None, 3)` | 99 | 99 |
| **Total Trainable Parameters** | | **650,499** | **675,459** |

---

## 5. Validation-Based Setting Selection
Three shared configurations were evaluated strictly on the validation set (varying recurrent hidden size and balanced inverse-frequency class weighting, applied identically to both models). The configuration maximizing mean validation Macro-F1 across both architectures was selected before touching the test set.

| Candidate | Units | Class Weight | RNN Val Loss | RNN Val Macro-F1 | LSTM Val Loss | LSTM Val Macro-F1 | Mean Val Macro-F1 |
|---|---:|---|---:|---:|---:|---:|---:|
| `u64_unweighted` | 64 | None | 0.8142 | 0.6147 | 0.7875 | 0.6116 | **0.6131** |
| `u64_balanced` | 64 | Balanced | 0.8414 | 0.5851 | 0.8130 | 0.6106 | **0.5979** |
| `u128_balanced` | 128 | Balanced | 0.8613 | 0.5815 | 0.7979 | 0.6183 | **0.5999** |

Selected configuration: **`u64_unweighted`** (`rnn_units=64`, `use_class_weight=False`). Comparing across candidates, balanced class weighting shifted SimpleRNN's validation Macro-F1 from 0.6147 (`u64_unweighted`) to 0.5851 (`u64_balanced`) and 0.5815 (`u128_balanced`), while LSTM shifted from 0.6116 to 0.6106 (`u64_balanced`) and 0.6183 (`u128_balanced`). Under the shared-setting criterion, unweighted 64-unit training achieved the highest mean validation Macro-F1 across both architectures.

---

## 6. Held-Out Test Results and Statistical Comparison
### 6.1 Overall and Per-Class Test Metrics
| Metric | SimpleRNN | LSTM | Difference (LSTM - RNN) |
|---|---:|---:|---:|
| Test Accuracy | 0.6270 | 0.6414 | +0.0144 |
| Test Macro Precision | 0.6171 | 0.6451 | +0.0279 |
| Test Macro Recall | 0.6133 | 0.5949 | -0.0184 |
| Test Macro-F1 | 0.6138 | 0.6097 | -0.0041 |
| Test Weighted-F1 | 0.6282 | 0.6355 | +0.0073 |
| Best Validation Loss | 0.8142 | 0.7875 | -0.0267 |
| Best Validation Macro-F1 | 0.6147 | 0.6116 | -0.0031 |
| Train–Val Accuracy Gap (at best epoch) | +0.0669 | +0.0443 | — |
| Best Epoch / Epochs Run | 8 / 11 | 5 / 8 | — |
| Training Time (s) | 37.23 | 25.40 | -11.83 |
| Inference Speed (ms / 1,000 tweets) | 43.52 | 20.73 | -22.79 |

- **Bootstrap 95% CIs (1,000 resamples)**: $\Delta\text{Macro-F1} = -0.0041$ (95% CI `[-0.0142, +0.0064]`); $\Delta\text{Accuracy} = +0.0144$ (95% CI `[+0.0048, +0.0240]`).
- **Exact McNemar's Test**: Out of 8,959 test tweets, LSTM was uniquely correct on **970** tweets while SimpleRNN was uniquely correct on **841** tweets ($n_{\text{disagree}} = 1811$, two-sided $p = 0.002622$, statistically significant at $\alpha = 0.05$).

**Per-Class Breakdown:**

| Class | Support | RNN Prec | RNN Rec | RNN F1 | LSTM Prec | LSTM Rec | LSTM F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Negative | 1703 | 0.5234 | 0.5584 | 0.5403 | 0.6082 | 0.4157 | 0.4939 |
| Neutral | 4107 | 0.6170 | 0.6586 | 0.6371 | 0.6088 | 0.7594 | 0.6758 |
| Positive | 3149 | 0.7110 | 0.6227 | 0.6640 | 0.7182 | 0.6094 | 0.6593 |

![Overall and Per-Class Model Comparison](plots/model_comparison.png)

### 6.2 Learning Curves and Convergence
![Training and Validation Learning Curves](plots/learning_curves.png)

Both models reach their lowest validation loss quickly (SimpleRNN at epoch 8, LSTM at epoch 5) before validation loss begins to climb as the scratch word embeddings overfit to training tokens.

### 6.3 Confusion Matrices
**SimpleRNN Confusion Matrix:**

| True \ Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 951 (55.8%) | 627 (36.8%) | 125 (7.3%) |
| Neutral | 730 (17.8%) | 2705 (65.9%) | 672 (16.4%) |
| Positive | 136 (4.3%) | 1052 (33.4%) | 1961 (62.3%) |

**LSTM Confusion Matrix:**

| True \ Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 708 (41.6%) | 851 (50.0%) | 144 (8.5%) |
| Neutral | 379 (9.2%) | 3119 (75.9%) | 609 (14.8%) |
| Positive | 77 (2.4%) | 1153 (36.6%) | 1919 (60.9%) |

![Confusion Matrices](plots/confusion_matrices.png)

---

## 7. Sequence Length, Cue Position, and Discourse Subset Analysis
### 7.1 Performance Across Sequence Lengths
| Token Length | Test Tweets | RNN Acc | LSTM Acc | RNN Macro-F1 | LSTM Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 1-8 | 449 | 0.6748 | 0.6615 | 0.6228 | 0.5836 |
| 9-15 | 2,233 | 0.6516 | 0.6641 | 0.6291 | 0.6097 |
| 16-25 | 5,340 | 0.6217 | 0.6399 | 0.6136 | 0.6161 |
| 26+ | 937 | 0.5752 | 0.5859 | 0.5611 | 0.5640 |

![Performance by Tweet Length](plots/length_performance.png)

### 7.2 Cue Position in Real Tweets & Controlled Position Stress Test
To test whether LSTM gating better preserves sentiment cues occurring at different positions in a sequence:
1. **Training-set cue lexicon (zero leakage)**: Smoothed log-odds ratios on training tweets identified 150 strongly positive and 150 strongly negative cue words. On 2,309 polar test tweets ($\ge 6$ tokens) containing a matching cue, we grouped tweets by the relative position of the strongest cue word.
2. **Controlled Position Stress Test**: All 356 short polar test tweets (4–10 tokens) were embedded unmodified (`Original`), prepended before a 23-token neutral context clause (`Cue-at-Start / Early`), and appended after the same neutral clause (`Cue-at-End / Late`). Standalone prediction on the neutral clause was `neutral` (SimpleRNN) and `neutral` (LSTM).

**Real-Tweet Cue Position:**

| Primary Cue Position | Tweets | RNN Acc | LSTM Acc | Delta (LSTM - RNN) |
|---|---:|---:|---:|---:|
| Early (0-33%) | 978 | 0.7904 | 0.7413 | -0.0491 |
| Middle (33-67%) | 597 | 0.7538 | 0.7136 | -0.0402 |
| Late (67-100%) | 734 | 0.8161 | 0.7275 | -0.0886 |

**Controlled Position Stress Test:**

| Condition | RNN Acc | LSTM Acc | RNN Retention (of orig. correct) | LSTM Retention (of orig. correct) |
|---|---:|---:|---:|---:|
| Original (4-10 tok) | 0.6096 | 0.5056 | 100.0% | 100.0% |
| Cue-at-Start (Early) | 0.3567 | 0.3371 | 58.5% | 65.6% |
| Cue-at-End (Late) | 0.4270 | 0.3624 | 68.7% | 71.7% |

Under the controlled stress test, appending 23 trailing neutral tokens after an early cue shifted SimpleRNN accuracy by **-0.2529** vs. **-0.1685** for LSTM, whereas prepending neutral tokens before a late cue shifted SimpleRNN by **-0.1826** vs. **-0.1432** for LSTM.

### 7.3 Negation and Contrast Discourse Subsets
| Subset | Tweets | RNN Acc | LSTM Acc | RNN Macro-F1 | LSTM Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Overall | 8,959 | 0.6270 | 0.6414 | 0.6138 | 0.6097 |
| Negation | 1,545 | 0.5372 | 0.5618 | 0.5411 | 0.5646 |
| Contrast | 985 | 0.5533 | 0.5695 | 0.5552 | 0.5526 |

![Cue Position, Stress Test, and Linguistic Subsets](plots/position_and_subsets.png)

---

## 8. Error Analysis and Disagreement Case Studies
Out of 8,959 test tweets:
- **Both correct:** 4,776 (53.3%)
- **LSTM correct, SimpleRNN wrong:** 970 (10.8%)
- **SimpleRNN correct, LSTM wrong:** 841 (9.4%)
- **Both wrong:** 2,372 (26.5%)
- **Total prediction disagreements (including cases where both erred differently):** 2,031 (22.7%)

**Taxonomy of Shared Failures (`both_wrong`, n = 2,372):**
- Neutral-vs-polar boundary errors (confusing neutral with positive/negative): 2,242 (94.5%)
- Opposite-polarity flips (negative predicted as positive or vice versa by both): 130 (5.5%)
- Contains negation token: 504 (21.2%)
- Contains contrast marker (`but`, `however`, `though`, etc.): 302 (12.7%)
- Contains `<OOV>` token: 1,617 (68.2%)
- High-confidence shared errors (both models $\ge 0.75$ confidence): 372

### Representative Examples: LSTM Correct, SimpleRNN Wrong
- **Tweet:** ""PRINCE GEORGE TURNS TWO! ""We are mildly amused,' the young Prince was quoted as saying upon 1st cake-nibble. DN " | **True:** `positive` | **SimpleRNN:** `neutral` (0.46) | **LSTM:** `positive` (0.57)
- **Tweet:** "panthro has just informed me of jan hooks and elizabeth pena in one blow i am very sad  " | **True:** `negative` | **SimpleRNN:** `neutral` (0.80) | **LSTM:** `negative` (0.42)
- **Tweet:** "@user not that far yet but would prob start the 1st night of the Roxy " | **True:** `neutral` | **SimpleRNN:** `negative` (0.60) | **LSTM:** `neutral` (0.63)
- **Tweet:** "20 years ago this Sunday, Jerry Garcia, the musical and spiritual leader of the Grateful Dead, passed away at 53: " | **True:** `neutral` | **SimpleRNN:** `positive` (0.67) | **LSTM:** `neutral` (0.53)
- **Tweet:** ""No it's not, read the bit about Kim Kardashian " | **True:** `neutral` | **SimpleRNN:** `negative` (0.55) | **LSTM:** `neutral` (0.53)

### Representative Examples: SimpleRNN Correct, LSTM Wrong
- **Tweet:** "when is the other castro turn?? and maduro?? and all the fcking dictators?? " | **True:** `negative` | **SimpleRNN:** `negative` (0.64) | **LSTM:** `neutral` (0.80)
- **Tweet:** "Before Bob Marley &amp; reggae, there was #ska. Hear the history of ska, in just 3 songs, tomorrow @ 2p CT on @user via @user " | **True:** `positive` | **SimpleRNN:** `positive` (0.78) | **LSTM:** `neutral` (0.66)
- **Tweet:** ""The @user rookie, John Henson, will play in his 1st @user game vs. the @user on @user @ 10:30pm/et. Don't miss it!" " | **True:** `positive` | **SimpleRNN:** `positive` (0.50) | **LSTM:** `neutral` (0.64)
- **Tweet:** "@user She may have never met a gay guy. If she does, she may change her tune when she is charmed &amp; actually laughs 4 the 1st time" " | **True:** `neutral` | **SimpleRNN:** `neutral` (0.47) | **LSTM:** `negative` (0.48)
- **Tweet:** "@user @user its better you come tan at Hollywood Tans in JBR instead of burning in this MAD sun...call us on 04 458 4004 " | **True:** `neutral` | **SimpleRNN:** `neutral` (0.43) | **LSTM:** `positive` (0.52)

### Representative Examples: Both Models Wrong
- **Tweet:** "Kpop may be known in US and UK but here in Belgium we have NEVER heard of it before. " | **True:** `negative` | **SimpleRNN:** `positive` (0.48) | **LSTM:** `neutral` (0.57)
- **Tweet:** ""46 yr old vet Serafim Todorov, the last man to beat Floyd Mayweather, makes his return to the ring on Sun. Will fight on card in Bulgaria" " | **True:** `positive` | **SimpleRNN:** `neutral` (0.68) | **LSTM:** `neutral` (0.89)
- **Tweet:** "miley.. you better watch out for nicki backstage she may throw hands " | **True:** `negative` | **SimpleRNN:** `neutral` (0.84) | **LSTM:** `neutral` (0.69)
- **Tweet:** "@user My video from Star Wars Weekends on Saturday: @user Q&amp;A with host @user #CloneWars Season 5 " | **True:** `neutral` | **SimpleRNN:** `positive` (0.72) | **LSTM:** `positive` (0.61)
- **Tweet:** ""May the food be with you on this Star Wars Day #StarWarsTheForceAwakens, via @user " | **True:** `positive` | **SimpleRNN:** `neutral` (0.49) | **LSTM:** `neutral` (0.51)
- **Tweet:** "On MVC teleconference\u002c it seems Jacobson found a lot more things wrong with Saturday\u2019s exhibition after seeing the tape. #UNIhoops " | **True:** `negative` | **SimpleRNN:** `positive` (0.51) | **LSTM:** `neutral` (0.78)

---

## 9. Computational Cost vs. Classification Quality Trade-off
LSTM requires **33,280** recurrent parameters vs. **8,320** for SimpleRNN (4.0x more recurrent weights; 675,459 vs. 650,499 total parameters because the 10,000-word embedding matrix dominates total parameter count with 640,000 parameters). On **NVIDIA GeForce RTX 3060 Laptop GPU** (`PyTorch`, device=`cuda`), training took **25.40 s** (3.18 s/epoch) for LSTM vs. **37.23 s** (3.38 s/epoch) for SimpleRNN, and test inference required **20.7 ms** vs. **43.5 ms** per 1,000 tweets.

---

## 10. Discussion, Limitations, and Potential Improvements
On this controlled experiment, **SimpleRNN** achieved the higher test Macro-F1 (0.6097 vs. 0.6138, $\Delta = -0.0041$), alongside a test Accuracy difference of +1.44 pp (exact McNemar $p = 0.002622$). Crucially, the results demonstrate a nuanced picture rather than unconditional LSTM dominance:
- **Sequence-length & discourse slices:** On the longest test tweets (`26+` tokens), LSTM vs. SimpleRNN achieved Accuracy 0.5859 vs. 0.5752 (Macro-F1 0.5640 vs. 0.5611). On **Negation** tweets, Macro-F1 was 0.5646 vs. 0.5411; on **Contrast** tweets, 0.5526 vs. 0.5552.
- **Class-balance & neutral-context behavior:** Per-class recall (neutral 75.9% vs. 65.9%; negative 41.6% vs. 55.8%) explains how accuracy and macro-F1 can diverge under unweighted cross-entropy, while the 23-token neutral-context stress test reveals how appending neutral tokens affects each model's predictions. Meanwhile, validation tuning showed balanced class weighting yielded LSTM validation Macro-F1 0.6106 vs. SimpleRNN 0.5851.

**Limitations:**
1. **Single random seed**: Results reflect one initialization (`seed=42`); multi-seed runs would measure variance across random weight initializations.
2. **Embeddings trained from scratch**: With ~41,806 training tweets and a 10,000-word vocabulary, rare sentiment words suffer from `<OOV>` mapping (7.19% on test) and rapid overfitting after epochs 2–4.
3. **Unidirectional processing & emoji removal**: Standard unidirectional recurrent layers read left-to-right only, and non-ASCII emojis—strong sentiment carriers on Twitter—were stripped during regex cleaning.
4. **Sarcasm and pragmatic context**: High-confidence shared errors show that lexical models struggle with sarcasm, quotes, and world knowledge.

**Potential Improvements:**
- Initialize embeddings with domain-specific pre-trained vectors (e.g., GloVe-Twitter) or subword tokenization, and preserve Unicode emojis/emoticons via an emoji-to-token mapper.
- Compare unidirectional vs. **Bidirectional LSTM** and **GRU** (fewer gates than LSTM, often competitive on short texts), or fine-tune a domain-adapted Transformer (`Twitter-RoBERTa`) as an upper-bound reference.

---

## 11. Conclusion
Under identical stratified data splits, train-only vocabulary, embeddings, and validation-selected hyperparameters, SimpleRNN and LSTM were systematically compared on TweetEval sentiment classification. Evaluating overall Macro-F1, statistical significance via McNemar's test, length-stratified behavior, positional cue retention, and structured error patterns shows exactly where LSTM gating provides an advantage and where shared lexical/pragmatic errors dominate both recurrent architectures.

---

## 12. References
1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
2. Barbieri, F., Camacho-Collados, J., Espinosa Anke, L., & Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. *Findings of the Association for Computational Linguistics: EMNLP 2020*, 1644–1650. https://doi.org/10.18653/v1/2020.findings-emnlp.148
3. Rosenthal, S., Farra, N., & Nakov, P. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter. *Proceedings of the 11th International Workshop on Semantic Evaluation (SemEval-2017)*, 502–518. https://doi.org/10.18653/v1/S17-2088
