<div align="center">

# 💬 SimpleRNN vs. LSTM for Tweet Sentiment Analysis

**DEPI Graduation Project — a controlled empirical comparison of recurrent architectures on three-class tweet sentiment classification**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-TweetEval%20Sentiment-1DA1F2?logo=x&logoColor=white)

</div>

---

## 📌 Overview

Does LSTM gating actually help on short, noisy texts like tweets? This project answers that question with a **fair, leakage-free, statistically tested** comparison between a vanilla `SimpleRNN` and an `LSTM` classifier on the public **TweetEval (sentiment)** benchmark (*negative / neutral / positive*).

Both models share **identical** data splits, train-only vocabulary, embedding size, sequence length, classification head, optimizer, random seed, and validation-selected hyperparameters — **only the recurrent layer changes**, isolating the effect of gating.

### ✨ Highlights

- 🧹 **Leakage-free data pipeline** — pooled, normalized, globally deduplicated (incl. conflicting-label removal), stratified 70/15/15 split with verified **zero text overlap**.
- 🔤 **Custom train-only tokenizer** — preserves `!` / `?`, contractions and hashtag words; vocabulary of 10,000 tokens.
- 🧠 **Controlled PyTorch architectures** — `pack_padded_sequence` so padding never corrupts the hidden state; GPU (CUDA) training.
- 🎯 **Validation-only model selection** — hidden size & class weighting chosen on validation Macro-F1 before touching the test set.
- 📊 **Rigorous evaluation** — bootstrap 95% CIs, exact McNemar's test, length buckets, cue-position stress tests, negation/contrast subsets and an error taxonomy.
- 🖥️ **Interactive Streamlit dashboard** — live predictions, performance curves, sequence analysis and error exploration.

---

## 🏆 Key Results (held-out test set, n = 8,959)

| Metric | SimpleRNN | LSTM | Δ (LSTM − RNN) |
|---|---:|---:|---:|
| **Accuracy** | 0.6270 | **0.6414** | **+0.0144** |
| **Macro-F1** | **0.6138** | 0.6097 | −0.0041 |
| Macro Precision | 0.6171 | **0.6451** | +0.0279 |
| Macro Recall | **0.6133** | 0.5949 | −0.0184 |
| Weighted-F1 | 0.6282 | **0.6355** | +0.0073 |
| Recurrent parameters | **8,320** | 33,280 | 4.0× |
| Total parameters | **650,499** | 675,459 | — |
| Training time (RTX 3060 Laptop) | 37.2 s | **25.4 s** | −11.8 s |
| Inference (ms / 1,000 tweets) | 43.5 | **20.7** | −22.8 |

**Takeaways**

- ✅ **LSTM is significantly more accurate** — +1.44 pp accuracy (bootstrap 95% CI `[+0.48, +2.40]` pp; exact McNemar `p = 0.0026`, 970 LSTM-only vs. 841 RNN-only wins).
- ⚖️ **Macro-F1 is statistically tied** — Δ = −0.0041 with 95% CI `[−0.0142, +0.0064]` (includes zero). LSTM favours the majority *neutral* class (recall 75.9% vs. 65.9%) at the cost of *negative* recall (41.6% vs. 55.8%).
- 🧩 **LSTM helps on harder slices** — negation tweets (Macro-F1 0.565 vs. 0.541) and long tweets (26+ tokens), and retains early sentiment cues better when neutral context is appended (65.6% vs. 58.5% retention).
- ⚡ **Gating is not more expensive here** — thanks to cuDNN-fused kernels and earlier convergence, LSTM trained and ran faster on GPU.

> 📄 The full write-up (methodology, tables, figures and discussion) is in [`outputs/report.md`](outputs/report.md).

---

## 🖼️ Results Gallery

| Model Comparison | Confusion Matrices |
|:---:|:---:|
| ![Model comparison](outputs/plots/model_comparison.png) | ![Confusion matrices](outputs/plots/confusion_matrices.png) |
| **Learning Curves** | **Performance by Tweet Length** |
| ![Learning curves](outputs/plots/learning_curves.png) | ![Length performance](outputs/plots/length_performance.png) |
| **Cue Position, Stress Test & Subsets** | **Sentiment Distribution** |
| ![Position and subsets](outputs/plots/position_and_subsets.png) | ![Sentiment distribution](outputs/plots/sentiment_distribution.png) |

---

## 🧠 Model Architecture

Both classifiers use the exact same pipeline — only the recurrent block differs:

```mermaid
flowchart LR
    A["Tweet tokens (max 48)"] --> B["Embedding 10000 x 64 (padding_idx=0)"]
    B --> C["pack_padded_sequence"]
    C --> D{"Recurrent layer (64 units)"}
    D -->|"Model A"| E1["SimpleRNN"]
    D -->|"Model B"| E2["LSTM"]
    E1 --> F["Dropout 0.4"]
    E2 --> F
    F --> G["Linear 32 + ReLU"]
    G --> H["Dropout 0.4"]
    H --> I["Linear 3 (neg / neu / pos)"]
```

| Shared hyperparameter | Value |
|---|---|
| Vocabulary size / Max length | 10,000 / 48 |
| Embedding dim / Hidden units | 64 / 64 |
| Dense head / Dropout | 32 (ReLU) / 0.4 |
| Optimizer | Adam (lr = 1e-3, grad-clip norm = 1.0) |
| Batch size / Max epochs | 128 / 15 (early stopping, patience = 3) |
| Seed | 42 |
| Selected setting (validation) | `u64_unweighted` (64 units, no class weights) |

---

## 📚 Dataset

[**TweetEval — Sentiment**](https://github.com/cardiffnlp/tweeteval) (Barbieri et al., 2020), derived from SemEval-2017 Task 4A.

| Step | Count |
|---|---:|
| Raw tweets (train + val + test pooled) | 59,899 |
| Conflicting-label rows removed | 61 |
| Post-cleaning duplicates removed | 114 |
| **Unique clean tweets** | **59,724** |

| Split | Rows | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|
| Train (70%) | 41,806 | 19.0% | 45.8% | 35.1% |
| Validation (15%) | 8,959 | 19.0% | 45.8% | 35.1% |
| Test (15%) | 8,959 | 19.0% | 45.8% | 35.1% |

**Cleaning rules:** HTML-entity decoding · lowercasing · URL & `@mention` removal · hashtag words kept (`#HappyDay` → `happyday`) · elongation normalization (`sooooo` → `soo`) · `!` and `?` kept as standalone tokens · contractions preserved (`don't`, `i'm`).

---

## 📁 Project Structure

```text
DEPI-Graduation-Project/
├── data/                     # TweetEval raw files + frozen clean stratified CSV splits
├── models/
│   ├── rnn_model.pt          # trained SimpleRNN checkpoint
│   ├── lstm_model.pt         # trained LSTM checkpoint
│   ├── tokenizer.json        # train-only fitted tokenizer
│   └── run_config.json       # exact configuration of the final run
├── notebooks/
│   └── experiments.ipynb     # full 5-stage analysis notebook
├── outputs/
│   ├── plots/                # all generated figures
│   ├── metrics.json          # test metrics, CIs, McNemar, slices
│   ├── history.json          # per-epoch training curves
│   ├── val_tuning.json       # validation candidate results
│   ├── split_info.json       # dataset / split statistics
│   ├── test_predictions.csv  # per-tweet predictions of both models
│   └── report.md             # full research report
├── config.py                 # paths, split ratios, shared hyperparameters, candidates
├── preprocess.py             # download, cleaning, dedup, stratified split, tokenizer
├── train.py                  # validation selection & training of both models
├── evaluate.py               # metrics, statistical tests, stress tests, plots, report
├── app.py                    # interactive Streamlit dashboard
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/AhmedML-Prog/DEPI-Graduation-Project.git
cd DEPI-Graduation-Project

python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate

pip install -r requirements.txt

# (Optional) GPU build of PyTorch, e.g. CUDA 12.6:
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

> Tested with **Python 3.11** and **PyTorch 2.x + CUDA 12.6** on an NVIDIA RTX 3060 Laptop GPU. CPU also works (slower training).

---

## 🚀 Usage

Trained models and all outputs are already included, so you can launch the dashboard immediately:

```bash
streamlit run app.py          # opens http://localhost:8501
```

To reproduce the whole pipeline from scratch:

```bash
python preprocess.py   # download TweetEval, clean, deduplicate, create 70/15/15 stratified splits
python train.py        # validation-based selection + training of SimpleRNN and LSTM
python evaluate.py     # test metrics, CIs, McNemar, position analysis, plots, report.md
```

> 💡 If the automatic download fails (offline), place `train_text.txt`, `train_labels.txt`, `val_text.txt`, `val_labels.txt`, `test_text.txt` and `test_labels.txt` from the [TweetEval sentiment folder](https://github.com/cardiffnlp/tweeteval/tree/main/datasets/sentiment) inside `data/`.

### 🖥️ Dashboard tabs

| Tab | What it shows |
|---|---|
| **Overview** | Headline Macro-F1, McNemar p-value, parameter counts, split distribution and validation tuning table |
| **Live Prediction** | Type any tweet (or pick a preset) and compare SimpleRNN vs. LSTM class probabilities, with cleaned tokens and `<OOV>` highlighting |
| **Performance & Curves** | Metric tables, per-class F1, interactive learning curves and confusion matrices |
| **Sequence & Position Analysis** | Length buckets, real-tweet cue position, controlled stress test and negation/contrast subsets |
| **Error Analysis** | Agreement breakdown plus a filterable table of test predictions (disagreements, shared errors, negation, contrast) |

---

## 🔬 Evaluation Methodology

1. **Overall metrics** — Accuracy, Macro Precision / Recall / F1 (primary metric due to 2.41 : 1 class imbalance), Weighted-F1.
2. **Uncertainty** — 1,000-resample bootstrap 95% confidence intervals for each model and for the paired difference.
3. **Significance** — exact McNemar's test on paired per-tweet correctness.
4. **Length analysis** — performance in 1–8, 9–15, 16–25 and 26+ token buckets.
5. **Cue-position analysis** — train-only log-odds sentiment lexicon locates the strongest cue (early / middle / late) in real tweets.
6. **Controlled stress test** — short polar tweets placed before / after a 23-token neutral clause to measure cue retention.
7. **Linguistic subsets** — negation and contrast (`but`, `however`, `though`, …) tweets.
8. **Error taxonomy** — neutral-vs-polar boundary errors, polarity flips, OOV impact and high-confidence shared errors.

---

## ⚠️ Limitations & Future Work

- Single random seed — multi-seed runs would quantify initialization variance.
- Embeddings trained from scratch (≈7% OOV on test) — try **GloVe-Twitter** or subword tokenization.
- Emojis are stripped during cleaning — an emoji-to-token mapper could recover strong sentiment signals.
- Unidirectional models only — compare against **BiLSTM**, **GRU**, and a fine-tuned **Twitter-RoBERTa** upper bound.
- Sarcasm and world knowledge remain hard for purely lexical recurrent models.

---

## 📖 References

1. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780.
2. Barbieri, F., Camacho-Collados, J., Espinosa Anke, L., & Neves, L. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.* Findings of EMNLP 2020, 1644–1650.
3. Rosenthal, S., Farra, N., & Nakov, P. (2017). *SemEval-2017 Task 4: Sentiment Analysis in Twitter.* SemEval-2017, 502–518.

---

<div align="center">

Developed as a graduation project for the **Digital Egypt Pioneers Initiative (DEPI)** 🇪🇬

</div>
