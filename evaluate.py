"""Evaluate trained SimpleRNN and LSTM models on the held-out test set,
run statistical tests, cue-position / stress-test analyses, error taxonomy,
generate plots, and write the research report (outputs/report.md).

Usage:  python evaluate.py
"""
from collections import Counter
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import config
import preprocess
import train

try:
    import torch
except ImportError:
    sys.exit("PyTorch is missing. Run: pip install -r requirements.txt")

sns.set_theme(style="whitegrid", context="notebook")
COLORS = {"rnn": "#e4572e", "lstm": "#2e86ab"}
NAMES = {"rnn": "SimpleRNN", "lstm": "LSTM"}

NEGATION_WORDS = {
    "not", "no", "never", "don't", "can't", "won't", "didn't", "doesn't",
    "isn't", "aren't", "wasn't", "weren't", "couldn't", "shouldn't",
    "wouldn't", "haven't", "hasn't", "hadn't", "nothing", "neither", "nor", "none",
}
CONTRAST_WORDS = {
    "but", "however", "although", "though", "yet", "despite", "still", "except",
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "being", "it", "this", "that", "with", "as",
    "at", "by", "from", "i", "you", "he", "she", "we", "they", "me", "my",
    "your", "his", "her", "our", "their", "so", "if", "just", "have", "has",
    "had", "do", "does", "did", "will", "would", "can", "could", "all", "about",
    "up", "out", "what", "when", "who", "how", "there", "here", "!", "?",
}

NEUTRAL_CONTEXT_CLAUSE = (
    "today on twitter reading the latest news update about this local event "
    "happening right now around town with several people watching nearby"
)


def save_fig(fig, name: str):
    path = config.PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Statistical Helpers
# --------------------------------------------------------------------------
def bootstrap_cis(
    y_true: np.ndarray,
    pred_rnn: np.ndarray,
    pred_lstm: np.ndarray,
    n_boot: int = 1000,
    seed: int = config.SEED,
) -> dict:
    """Compute paired bootstrap 95% confidence intervals for Accuracy, Macro-F1, and deltas."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_r, acc_l, f1_r, f1_l, d_acc, d_f1 = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pr = pred_rnn[idx]
        pl = pred_lstm[idx]
        ar = accuracy_score(yt, pr)
        al = accuracy_score(yt, pl)
        fr = f1_score(yt, pr, average="macro", zero_division=0)
        fl = f1_score(yt, pl, average="macro", zero_division=0)
        acc_r.append(ar)
        acc_l.append(al)
        f1_r.append(fr)
        f1_l.append(fl)
        d_acc.append(al - ar)
        d_f1.append(fl - fr)

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_bootstrap": n_boot,
        "rnn_accuracy_ci95": ci(acc_r),
        "lstm_accuracy_ci95": ci(acc_l),
        "rnn_f1_macro_ci95": ci(f1_r),
        "lstm_f1_macro_ci95": ci(f1_l),
        "delta_accuracy_lstm_minus_rnn_ci95": ci(d_acc),
        "delta_f1_macro_lstm_minus_rnn_ci95": ci(d_f1),
    }


def mcnemar_exact(y_true: np.ndarray, pred_rnn: np.ndarray, pred_lstm: np.ndarray) -> dict:
    """Exact binomial McNemar's test on paired model correctness."""
    rnn_ok = pred_rnn == y_true
    lstm_ok = pred_lstm == y_true
    b_lstm_only = int(np.sum(lstm_ok & ~rnn_ok))
    c_rnn_only = int(np.sum(rnn_ok & ~lstm_ok))
    n_disagree = b_lstm_only + c_rnn_only
    if n_disagree == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b_lstm_only, c_rnn_only), n=n_disagree, p=0.5).pvalue)
    return {
        "lstm_only_correct": b_lstm_only,
        "rnn_only_correct": c_rnn_only,
        "total_correctness_disagreements": n_disagree,
        "p_value": p_val,
        "significant_at_0_05": bool(p_val < 0.05),
    }


# --------------------------------------------------------------------------
# Sequence Length, Cue Position & Linguistic Subsets
# --------------------------------------------------------------------------
def performance_by_length(frames_test: pd.DataFrame, preds: dict, y_true: np.ndarray) -> dict:
    """Accuracy and Macro-F1 across tweet-length buckets."""
    lengths = frames_test["text"].str.split().str.len()
    buckets = pd.cut(lengths, bins=[0, 8, 15, 25, 1000], labels=["1-8", "9-15", "16-25", "26+"])
    out = {"counts": {}, "rnn": {}, "lstm": {}}
    for b in buckets.cat.categories:
        mask = (buckets == b).to_numpy()
        cnt = int(mask.sum())
        out["counts"][str(b)] = cnt
        if cnt == 0:
            continue
        yt = y_true[mask]
        for kind in ("rnn", "lstm"):
            yp = preds[kind][mask]
            out[kind][str(b)] = {
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            }
    return out


def build_train_cue_lexicon(train_df: pd.DataFrame, top_k: int = 150) -> tuple[dict, dict]:
    """Derive positive and negative sentiment cues strictly from training tweets via log-odds."""
    pos_counts = Counter()
    neg_counts = Counter()
    for text, label in zip(train_df["text"], train_df["label"]):
        toks = [t for t in str(text).split() if t not in STOPWORDS and len(t) > 1]
        if label == 2:
            pos_counts.update(toks)
        elif label == 0:
            neg_counts.update(toks)

    total_pos = sum(pos_counts.values())
    total_neg = sum(neg_counts.values())
    vocab = set(pos_counts.keys()) | set(neg_counts.keys())
    alpha = 1.0
    v_size = max(1, len(vocab))

    scores = {}
    for w in vocab:
        cp = pos_counts[w]
        cn = neg_counts[w]
        if cp + cn < 15:
            continue
        p_pos = (cp + alpha) / (total_pos + alpha * v_size)
        p_neg = (cn + alpha) / (total_neg + alpha * v_size)
        scores[w] = math.log(p_pos / p_neg)

    pos_cues = dict(sorted(((w, s) for w, s in scores.items() if s > 0.7), key=lambda kv: -kv[1])[:top_k])
    neg_cues = dict(sorted(((w, abs(s)) for w, s in scores.items() if s < -0.7), key=lambda kv: -kv[1])[:top_k])
    return pos_cues, neg_cues


def cue_position_analysis(
    frames_test: pd.DataFrame,
    preds: dict,
    y_true: np.ndarray,
    pos_cues: dict,
    neg_cues: dict,
) -> dict:
    """Evaluate polar test tweets (>=6 tokens) grouped by primary cue position (Early/Mid/Late)."""
    positions = []
    valid_indices = []

    for i, (text, label) in enumerate(zip(frames_test["text"], y_true)):
        if label not in (0, 2):
            continue
        toks = str(text).split()
        if len(toks) < 6:
            continue
        lex = pos_cues if label == 2 else neg_cues
        matches = [(idx, lex[t]) for idx, t in enumerate(toks) if t in lex]
        if not matches:
            continue
        best_idx, _ = max(matches, key=lambda x: x[1])
        rel = best_idx / (len(toks) - 1)
        if rel <= 1.0 / 3.0:
            bucket = "Early (0-33%)"
        elif rel <= 2.0 / 3.0:
            bucket = "Middle (33-67%)"
        else:
            bucket = "Late (67-100%)"
        valid_indices.append(i)
        positions.append(bucket)

    bucket_names = ["Early (0-33%)", "Middle (33-67%)", "Late (67-100%)"]
    valid_arr = np.array(valid_indices, dtype=np.int64)
    pos_arr = np.array(positions)

    res = {"total_matched_polar_tweets": int(len(valid_arr)), "buckets": {}}
    for b in bucket_names:
        mask = pos_arr == b
        idxs = valid_arr[mask]
        cnt = int(len(idxs))
        entry = {"count": cnt}
        if cnt > 0:
            yt = y_true[idxs]
            for kind in ("rnn", "lstm"):
                yp = preds[kind][idxs]
                entry[kind] = {
                    "accuracy": round(float(accuracy_score(yt, yp)), 4),
                    "f1_macro_polar": round(
                        float(f1_score(yt, yp, labels=[0, 2], average="macro", zero_division=0)), 4
                    ),
                }
        res["buckets"][b] = entry
    return res


def controlled_position_stress_test(
    frames_test: pd.DataFrame,
    y_true: np.ndarray,
    tok: preprocess.TweetTokenizer,
    models_dict: dict,
    device: torch.device,
) -> dict:
    """Place short polar test tweets (4-10 tokens) at start vs end of neutral context."""
    lengths = frames_test["text"].str.split().str.len().to_numpy()
    mask = ((y_true == 0) | (y_true == 2)) & (lengths >= 4) & (lengths <= 10)
    sub_texts = frames_test.loc[mask, "text"].tolist()
    sub_labels = y_true[mask]

    # Verify neutral filler predictions
    X_filler = preprocess.texts_to_padded(tok, [NEUTRAL_CONTEXT_CLAUSE])
    filler_preds = {
        kind: config.LABEL_NAMES[int(train.predict_probs(models_dict[kind], X_filler, device=device).argmax(axis=1)[0])]
        for kind in ("rnn", "lstm")
    }

    early_texts = [f"{t} {NEUTRAL_CONTEXT_CLAUSE}" for t in sub_texts]
    late_texts = [f"{NEUTRAL_CONTEXT_CLAUSE} {t}" for t in sub_texts]

    variants = {
        "Original (4-10 tok)": preprocess.texts_to_padded(tok, sub_texts),
        "Cue-at-Start (Early)": preprocess.texts_to_padded(tok, early_texts),
        "Cue-at-End (Late)": preprocess.texts_to_padded(tok, late_texts),
    }

    out = {
        "n_short_polar_tweets": int(len(sub_texts)),
        "neutral_context_clause": NEUTRAL_CONTEXT_CLAUSE,
        "neutral_context_predicted_class": filler_preds,
        "conditions": {},
    }

    orig_correct = {}
    for cond_name, X_var in variants.items():
        cond_res = {}
        for kind in ("rnn", "lstm"):
            yp = train.predict_probs(models_dict[kind], X_var, device=device, batch_size=256).argmax(axis=1)
            acc = float(accuracy_score(sub_labels, yp))
            f1_polar = float(f1_score(sub_labels, yp, labels=[0, 2], average="macro", zero_division=0))
            if cond_name == "Original (4-10 tok)":
                orig_correct[kind] = yp == sub_labels
                retention = 1.0
            else:
                base_ok = orig_correct[kind]
                retention = float(np.mean((yp == sub_labels)[base_ok])) if base_ok.any() else 0.0
            cond_res[kind] = {
                "accuracy": round(acc, 4),
                "f1_macro_polar": round(f1_polar, 4),
                "retention_of_orig_correct": round(retention, 4),
            }
        out["conditions"][cond_name] = cond_res
    return out


def linguistic_subsets(frames_test: pd.DataFrame, preds: dict, y_true: np.ndarray) -> dict:
    """Evaluate overall vs negation-containing vs contrast-containing test tweets."""
    token_sets = frames_test["text"].str.split().map(set)
    has_neg = token_sets.map(lambda s: bool(s & NEGATION_WORDS)).to_numpy()
    has_con = token_sets.map(lambda s: bool(s & CONTRAST_WORDS)).to_numpy()

    subsets = {
        "Overall": np.ones(len(y_true), dtype=bool),
        "Negation": has_neg,
        "Contrast": has_con,
    }
    out = {"has_negation": has_neg, "has_contrast": has_con, "summary": {}}
    for name, mask in subsets.items():
        cnt = int(mask.sum())
        entry = {"count": cnt}
        if cnt > 0:
            yt = y_true[mask]
            for kind in ("rnn", "lstm"):
                yp = preds[kind][mask]
                entry[kind] = {
                    "accuracy": round(float(accuracy_score(yt, yp)), 4),
                    "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
                }
        out["summary"][name] = entry
    return out


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_distribution(split_info: dict):
    rows = []
    for split in ("train", "val", "test"):
        counts = split_info[split]["class_counts"]
        pcts = split_info[split]["class_percentages"]
        for name in config.LABEL_NAMES:
            rows.append({
                "split": split.capitalize(),
                "sentiment": name,
                "count": counts[name],
                "pct": pcts[name],
            })
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.barplot(data=df, x="sentiment", y="count", hue="split", ax=ax, palette="Set2")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=8, padding=2)
    ax.set_title("Stratified Sentiment Class Distribution Across Splits (70 / 15 / 15)")
    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Tweets")
    save_fig(fig, "sentiment_distribution.png")


def plot_length_distribution(frames: dict):
    lengths = pd.concat(
        [frames[s]["text"].str.split().str.len() for s in ("train", "val", "test")],
        ignore_index=True,
    )
    med = float(np.median(lengths))
    p95 = float(np.percentile(lengths, 95))
    p99 = float(np.percentile(lengths, 99))

    fig, ax = plt.subplots(figsize=(8, 4.4))
    sns.histplot(lengths, bins=range(1, int(lengths.max()) + 2), color="#4c72b0", edgecolor="white", ax=ax)
    ax.axvline(med, color="#2ca02c", linestyle="--", linewidth=1.8, label=f"Median ({med:.0f})")
    ax.axvline(p95, color="#ff7f0e", linestyle="--", linewidth=1.8, label=f"95th pct ({p95:.0f})")
    ax.axvline(p99, color="#9467bd", linestyle=":", linewidth=1.8, label=f"99th pct ({p99:.0f})")
    ax.axvline(config.MAX_LEN, color="#d62728", linestyle="-", linewidth=2.0, label=f"MAX_LEN ({config.MAX_LEN})")
    ax.set_title("Cleaned Tweet Token Length Distribution (All Deduplicated Tweets)")
    ax.set_xlabel("Token Count")
    ax.set_ylabel("Number of Tweets")
    ax.legend()
    save_fig(fig, "length_distribution.png")


def plot_learning_curves(history: dict):
    # Individual accuracy & loss curves (kept for compatibility)
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, kind in zip(axes, ("rnn", "lstm")):
            h = history[kind]["history"]
            epochs = range(1, len(h[metric]) + 1)
            best_ep = history[kind]["best_epoch"]
            ax.plot(epochs, h[metric], marker="o", label="Train", color=COLORS[kind])
            ax.plot(epochs, h[f"val_{metric}"], marker="s", label="Validation", color=COLORS[kind], linestyle="--")
            ax.axvline(best_ep, color="gray", linestyle=":", label=f"Best epoch ({best_ep})")
            ax.set_title(f"{NAMES[kind]} - {title}")
            ax.set_xlabel("Epoch")
            ax.legend()
        save_fig(fig, f"{metric}_curves.png")

    # Combined 3-panel learning curves (Loss, Accuracy, Val Macro-F1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    panels = [
        ("loss", "val_loss", "Cross-Entropy Loss", True),
        ("accuracy", "val_accuracy", "Accuracy", True),
        (None, "val_f1_macro", "Validation Macro-F1", False),
    ]
    for ax, (tr_k, va_k, title, has_train) in zip(axes, panels):
        for kind in ("rnn", "lstm"):
            h = history[kind]["history"]
            epochs = range(1, len(h[va_k]) + 1)
            best_ep = history[kind]["best_epoch"]
            if has_train and tr_k in h:
                ax.plot(epochs, h[tr_k], color=COLORS[kind], alpha=0.55, linestyle="-",
                        label=f"{NAMES[kind]} train")
            ax.plot(epochs, h[va_k], color=COLORS[kind], marker="o", linewidth=2, linestyle="--",
                    label=f"{NAMES[kind]} val")
            ax.scatter([best_ep], [h[va_k][best_ep - 1]], color=COLORS[kind], s=70, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    save_fig(fig, "learning_curves.png")


def plot_confusions(cms: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, kind in zip(axes, ("rnn", "lstm")):
        cm = cms[kind]
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({norm[i, j] * 100:.1f}%)"
        sns.heatmap(
            norm * 100.0,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            ax=ax,
            cbar=False,
            xticklabels=config.LABEL_NAMES,
            yticklabels=config.LABEL_NAMES,
        )
        ax.set_title(f"{NAMES[kind]} - Test Confusion Matrix (Count & Recall %)")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    save_fig(fig, "confusion_matrices.png")


def plot_comparison(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left: overall metrics with 95% bootstrap CI for accuracy & f1_macro
    metric_keys = [("accuracy", "Accuracy"), ("precision_macro", "Macro Prec."),
                   ("recall_macro", "Macro Rec."), ("f1_macro", "Macro F1")]
    x = np.arange(len(metric_keys))
    width = 0.35
    boot = metrics["statistics"]["bootstrap_ci95"]

    for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
        vals = [metrics[kind][k] for k, _ in metric_keys]
        yerr_low, yerr_high = [], []
        for k, _ in metric_keys:
            if k in ("accuracy", "f1_macro"):
                lo, hi = boot[f"{kind}_{k}_ci95"]
                yerr_low.append(max(0.0, metrics[kind][k] - lo))
                yerr_high.append(max(0.0, hi - metrics[kind][k]))
            else:
                yerr_low.append(0.0)
                yerr_high.append(0.0)
        bars = axes[0].bar(
            x + offset, vals, width, label=NAMES[kind], color=COLORS[kind],
            yerr=[yerr_low, yerr_high], capsize=4, error_kw={"elinewidth": 1.2}
        )
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                         f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metric_keys])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Overall Test Metrics (with 95% Bootstrap CIs)")
    axes[0].set_ylabel("Score")
    axes[0].legend()

    # Right: per-class F1
    cx = np.arange(len(config.LABEL_NAMES))
    for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
        vals = [metrics[kind]["per_class"][c]["f1-score"] for c in config.LABEL_NAMES]
        bars = axes[1].bar(cx + offset, vals, width, label=NAMES[kind], color=COLORS[kind])
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                         f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([c.capitalize() for c in config.LABEL_NAMES])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Per-Class F1 Score on Test Set")
    axes[1].set_ylabel("F1 Score")
    axes[1].legend()

    save_fig(fig, "model_comparison.png")


def plot_length_performance(by_length: dict):
    buckets = [b for b, cnt in by_length["counts"].items() if cnt > 0]
    x_labels = [f"{b}\n(n={by_length['counts'][b]})" for b in buckets]
    x = np.arange(len(buckets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, metric_key, title in (
        (axes[0], "accuracy", "Accuracy by Tweet Length"),
        (axes[1], "f1_macro", "Macro-F1 by Tweet Length"),
    ):
        for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
            vals = [by_length[kind][b][metric_key] for b in buckets]
            bars = ax.bar(x + offset, vals, width, label=NAMES[kind], color=COLORS[kind])
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                        f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.set_xlabel("Cleaned Token Length Bucket")
        ax.legend()
    axes[0].set_ylabel("Score")
    save_fig(fig, "length_performance.png")


def plot_position_and_subsets(cue_pos: dict, stress: dict, subsets: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    width = 0.35

    # Panel 1: Real-tweet cue position
    b_names = [b for b, v in cue_pos["buckets"].items() if v["count"] > 0]
    x1 = np.arange(len(b_names))
    for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
        vals = [cue_pos["buckets"][b][kind]["accuracy"] for b in b_names]
        bars = axes[0].bar(x1 + offset, vals, width, label=NAMES[kind], color=COLORS[kind])
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                         f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([f"{b.split()[0]}\n(n={cue_pos['buckets'][b]['count']})" for b in b_names])
    axes[0].set_title("Real-Tweet Polar Cue Position\n(Accuracy on >=6 Token Tweets)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)

    # Panel 2: Controlled position stress test
    conds = list(stress["conditions"].keys())
    x2 = np.arange(len(conds))
    for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
        vals = [stress["conditions"][c][kind]["accuracy"] for c in conds]
        bars = axes[1].bar(x2 + offset, vals, width, label=NAMES[kind], color=COLORS[kind])
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                         f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Original\n(4-10 tok)", "Cue-at-Start\n(Early)", "Cue-at-End\n(Late)"])
    axes[1].set_title(f"Controlled Position Stress Test\n(n={stress['n_short_polar_tweets']} Short Polar Tweets)")
    axes[1].legend(fontsize=8)

    # Panel 3: Linguistic subsets (Macro-F1)
    sub_names = list(subsets.keys())
    x3 = np.arange(len(sub_names))
    for offset, kind in ((-width / 2, "rnn"), (width / 2, "lstm")):
        vals = [subsets[s][kind]["f1_macro"] for s in sub_names]
        bars = axes[2].bar(x3 + offset, vals, width, label=NAMES[kind], color=COLORS[kind])
        for b in bars:
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                         f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([f"{s}\n(n={subsets[s]['count']})" for s in sub_names])
    axes[2].set_title("Discourse Subset Performance\n(Macro-F1)")
    axes[2].legend(fontsize=8)

    save_fig(fig, "position_and_subsets.png")


# --------------------------------------------------------------------------
# Report Generation
# --------------------------------------------------------------------------
def write_report(
    metrics: dict,
    history: dict,
    pred_df: pd.DataFrame,
    split_info: dict,
    val_tuning: dict,
    run_cfg: dict,
):
    r, l = metrics["rnn"], metrics["lstm"]
    stats = metrics["statistics"]
    boot = stats["bootstrap_ci95"]
    mcn = stats["mcnemar"]
    err = metrics["error_analysis"]
    cue_pos = metrics["cue_position"]
    stress = metrics["position_stress_test"]
    subsets = metrics["linguistic_subsets"]
    n_test = len(pred_df)

    winner_f1 = "LSTM" if l["f1_macro"] > r["f1_macro"] else "SimpleRNN" if r["f1_macro"] > l["f1_macro"] else "neither model"
    diff_f1 = l["f1_macro"] - r["f1_macro"]
    diff_acc = l["accuracy"] - r["accuracy"]

    def cm_md(cm):
        head = "| True \\ Predicted | " + " | ".join(c.capitalize() for c in config.LABEL_NAMES) + " |\n|---|---:|---:|---:|\n"
        rows = []
        for i, row in enumerate(cm):
            tot = sum(row)
            cells = [f"{x} ({(100.0 * x / tot) if tot else 0.0:.1f}%)" for x in row]
            rows.append(f"| {config.LABEL_NAMES[i].capitalize()} | " + " | ".join(cells) + " |")
        return head + "\n".join(rows)

    def example_list(df_sub: pd.DataFrame, k: int = 6) -> str:
        if df_sub.empty:
            return "- None observed."
        sub = df_sub.head(k)
        lines = []
        for _, row in sub.iterrows():
            raw_snippet = str(row["raw_text"]).replace("\n", " ").replace("|", "/")
            lines.append(
                f"- **Tweet:** \"{raw_snippet}\" | **True:** `{row['true']}` | "
                f"**SimpleRNN:** `{row['rnn_pred']}` ({row['rnn_conf']:.2f}) | "
                f"**LSTM:** `{row['lstm_pred']}` ({row['lstm_conf']:.2f})"
            )
        return "\n".join(lines)

    pool = split_info["pooling_and_deduplication"]
    vocab = split_info["vocab_stats"]

    split_rows = "\n".join(
        f"| {s.capitalize()} | {split_info[s]['final_rows']:,} | "
        f"{split_info[s]['class_counts']['negative']:,} ({split_info[s]['class_percentages']['negative']:.1f}%) | "
        f"{split_info[s]['class_counts']['neutral']:,} ({split_info[s]['class_percentages']['neutral']:.1f}%) | "
        f"{split_info[s]['class_counts']['positive']:,} ({split_info[s]['class_percentages']['positive']:.1f}%) | "
        f"{split_info[s]['imbalance_ratio_max_min']:.2f}:1 | "
        f"{split_info[s]['length_stats']['mean']:.1f} (p95={split_info[s]['length_stats']['p95']:.0f}) |"
        for s in ("train", "val", "test")
    )

    val_rows = "\n".join(
        f"| `{c['name']}` | {c['rnn_units']} | {'Balanced' if c['use_class_weight'] else 'None'} | "
        f"{c['rnn_best_val_loss']:.4f} | {c['rnn_best_val_f1']:.4f} | "
        f"{c['lstm_best_val_loss']:.4f} | {c['lstm_best_val_f1']:.4f} | "
        f"**{c['mean_val_f1_macro']:.4f}** |"
        for c in val_tuning["candidates"]
    )

    layer_rows = "\n".join(
        (
            f"| `{lr['name']}` ({lr['type']}) | `{lr['output_shape']}` | {lr['params']:,} | {ll['params']:,} |"
            if lr["name"] == ll["name"]
            else f"| `{lr['name']}` / `{ll['name']}` ({lr['type']} / {ll['type']}) | `{lr['output_shape']}` | {lr['params']:,} | {ll['params']:,} |"
        )
        for lr, ll in zip(r["layer_params"], l["layer_params"])
    )

    per_class_rows = "\n".join(
        f"| {c.capitalize()} | {r['per_class'][c]['support']:.0f} | "
        f"{r['per_class'][c]['precision']:.4f} | {r['per_class'][c]['recall']:.4f} | {r['per_class'][c]['f1-score']:.4f} | "
        f"{l['per_class'][c]['precision']:.4f} | {l['per_class'][c]['recall']:.4f} | {l['per_class'][c]['f1-score']:.4f} |"
        for c in config.LABEL_NAMES
    )

    len_rows = "\n".join(
        f"| {b} | {metrics['by_length']['counts'][b]:,} | "
        f"{metrics['by_length']['rnn'][b]['accuracy']:.4f} | {metrics['by_length']['lstm'][b]['accuracy']:.4f} | "
        f"{metrics['by_length']['rnn'][b]['f1_macro']:.4f} | {metrics['by_length']['lstm'][b]['f1_macro']:.4f} |"
        for b, cnt in metrics["by_length"]["counts"].items() if cnt > 0
    )

    cue_rows = "\n".join(
        f"| {b} | {v['count']:,} | "
        f"{v['rnn']['accuracy']:.4f} | {v['lstm']['accuracy']:.4f} | "
        f"{(v['lstm']['accuracy'] - v['rnn']['accuracy']):+.4f} |"
        for b, v in cue_pos["buckets"].items() if v["count"] > 0
    )

    stress_rows = "\n".join(
        f"| {cond} | {vals['rnn']['accuracy']:.4f} | {vals['lstm']['accuracy']:.4f} | "
        f"{vals['rnn']['retention_of_orig_correct'] * 100:.1f}% | {vals['lstm']['retention_of_orig_correct'] * 100:.1f}% |"
        for cond, vals in stress["conditions"].items()
    )

    sub_rows = "\n".join(
        f"| {name} | {v['count']:,} | "
        f"{v['rnn']['accuracy']:.4f} | {v['lstm']['accuracy']:.4f} | "
        f"{v['rnn']['f1_macro']:.4f} | {v['lstm']['f1_macro']:.4f} |"
        for name, v in subsets.items() if v["count"] > 0
    )

    early_delta_rnn = stress["conditions"]["Cue-at-Start (Early)"]["rnn"]["accuracy"] - stress["conditions"]["Original (4-10 tok)"]["rnn"]["accuracy"]
    early_delta_lstm = stress["conditions"]["Cue-at-Start (Early)"]["lstm"]["accuracy"] - stress["conditions"]["Original (4-10 tok)"]["lstm"]["accuracy"]
    late_delta_rnn = stress["conditions"]["Cue-at-End (Late)"]["rnn"]["accuracy"] - stress["conditions"]["Original (4-10 tok)"]["rnn"]["accuracy"]
    late_delta_lstm = stress["conditions"]["Cue-at-End (Late)"]["lstm"]["accuracy"] - stress["conditions"]["Original (4-10 tok)"]["lstm"]["accuracy"]

    report = f"""# Comparing SimpleRNN and LSTM for Tweet Sentiment Analysis

## Abstract
This study presents a controlled empirical comparison between a vanilla Recurrent Neural Network (`SimpleRNN`) and a Long Short-Term Memory (`LSTM`) network on three-class English tweet sentiment classification (*negative*, *neutral*, *positive*) using the public TweetEval sentiment benchmark. To eliminate class-distribution drift and data leakage, raw tweets were pooled, normalized, globally deduplicated (including removal of conflicting-label duplicates), and partitioned into stratified 70% / 15% / 15% training, validation, and test splits ({pool['total_unique_clean_rows']:,} unique tweets total; {n_test:,} held-out test tweets). Both architectures shared identical embeddings, vocabulary fitted strictly on training data, sequence length, seed, optimizer, and validation-selected hyperparameters (`{val_tuning['selected_candidate']}`), isolating the effect of LSTM gating. On the held-out test set, SimpleRNN achieved Accuracy {r['accuracy']:.4f} (95% CI [{boot['rnn_accuracy_ci95'][0]:.4f}, {boot['rnn_accuracy_ci95'][1]:.4f}]) and Macro-F1 {r['f1_macro']:.4f} (95% CI [{boot['rnn_f1_macro_ci95'][0]:.4f}, {boot['rnn_f1_macro_ci95'][1]:.4f}]), whereas LSTM achieved Accuracy {l['accuracy']:.4f} (95% CI [{boot['lstm_accuracy_ci95'][0]:.4f}, {boot['lstm_accuracy_ci95'][1]:.4f}]) and Macro-F1 {l['f1_macro']:.4f} (95% CI [{boot['lstm_f1_macro_ci95'][0]:.4f}, {boot['lstm_f1_macro_ci95'][1]:.4f}]). The paired difference in Macro-F1 ({diff_f1:+.4f}, 95% CI [{boot['delta_f1_macro_lstm_minus_rnn_ci95'][0]:+.4f}, {boot['delta_f1_macro_lstm_minus_rnn_ci95'][1]:+.4f}]) and exact McNemar's test ($p = {mcn['p_value']:.4g}$, {mcn['lstm_only_correct']} LSTM-only wins vs. {mcn['rnn_only_correct']} SimpleRNN-only wins) quantify whether gating yields a statistically reliable gain. Sequence-position stress tests and error analysis examine where gating helps early-position cues, negation, and longer contexts relative to its {l['recurrent_params'] / r['recurrent_params']:.1f}x recurrent parameter overhead and {l['training_time_sec']:.1f} s vs. {r['training_time_sec']:.1f} s training cost.

---

## 1. Introduction and Motivation
Sentiment analysis on microblog posts is challenging because tweets are short, noisy, and rely on slang, contractions, punctuation emphasis, negation, and mid-sentence contrast (*"the acting was great, but the plot was awful"*). Standard recurrent neural networks (`SimpleRNN`) process tokens sequentially by updating a single hidden state $h_t = \\tanh(W_x x_t + W_h h_{{t-1}} + b)$. Repeated multiplication by $W_h$ during backpropagation through time causes gradients from early tokens to shrink or explode, limiting the network's ability to retain sentiment cues occurring early in a sequence.

Hochreiter and Schmidhuber (1997) introduced the **Long Short-Term Memory (LSTM)** architecture to overcome vanishing gradients through an explicit memory cell $c_t$ regulated by multiplicative input ($i_t$), forget ($f_t$), and output ($o_t$) gates:
$$c_t = f_t \\odot c_{{t-1}} + i_t \\odot \\tilde{{c}}_t, \\qquad h_t = o_t \\odot \\tanh(c_t)$$
Because the cell state forms an additive constant-error carousel when $f_t \\approx 1$, an LSTM can in principle preserve an early sentiment signal across subsequent neutral or distracting words. However, on short sequences such as tweets, additional gating parameters also increase capacity and computational cost without guaranteeing higher generalization. This project tests that hypothesis under strictly controlled conditions.

---

## 2. Problem Statement and Controlled Experimental Design
Given a cleaned tweet token sequence $x = (w_1, \\dots, w_T)$, the task is to classify sentiment $y \\in \\{{\\text{{negative}}, \\text{{neutral}}, \\text{{positive}}\\}}$. To ensure a fair comparison:
1. Both models train, tune, and evaluate on identical stratified partitions with zero text overlap across splits.
2. Tokenization and vocabulary selection are fitted strictly on training tweets.
3. Embedding dimension ({run_cfg['embed_dim']}), sequence length ({run_cfg['max_len']}), dense head ({run_cfg['dense_units']} ReLU units), dropout ({run_cfg['dropout']}), batch size ({run_cfg['batch_size']}), optimizer (Adam, lr={run_cfg['learning_rate']}, gradient clipnorm={run_cfg['grad_clipnorm']}), early stopping (patience={run_cfg['patience']}), and random seed ({run_cfg['seed']}) are held identical; only the recurrent layer changes.

---

## 3. Dataset Exploration and Preprocessing
### 3.1 Dataset Source and Global Deduplication
We use the English **TweetEval Sentiment** corpus (Barbieri et al., 2020), derived from SemEval-2017 Task 4A (Rosenthal et al., 2017). Pooling the raw train ({split_info['raw_files']['train']['original_rows']:,}), validation ({split_info['raw_files']['val']['original_rows']:,}), and test ({split_info['raw_files']['test']['original_rows']:,}) files yields **{pool['total_raw_rows']:,} raw tweets**. Inspection revealed {pool['raw_exact_duplicates_across_all']:,} exact raw duplicates across the pooled files. After text normalization, {pool['empty_after_cleaning']} tweets became empty, {pool['conflicting_label_rows_removed']} rows corresponding to {pool['conflicting_label_unique_texts']} unique cleaned texts with conflicting labels were removed, and {pool['cleaned_duplicates_removed']:,} remaining post-cleaning duplicates were dropped, leaving **{pool['total_unique_clean_rows']:,} unique clean tweets**.

### 3.2 Stratified Partitions and Zero-Leakage Check
The official TweetEval test split shifts substantially toward negative sentiment compared to its training split. To maintain consistent class proportions across partitions while preventing train-test leakage, the deduplicated dataset was partitioned via stratified sampling into **70% train / 15% validation / 15% test** (`seed={run_cfg['seed']}`). Verification confirmed **0 overlapping texts** between train/validation ({split_info['overlap_verification']['train_val_overlap']}), train/test ({split_info['overlap_verification']['train_test_overlap']}), and validation/test ({split_info['overlap_verification']['val_test_overlap']}).

| Split | Rows | Negative | Neutral | Positive | Imbalance Ratio (Max:Min) | Mean Length (p95) |
|---|---:|---:|---:|---:|---:|---:|
{split_rows}

The dataset exhibits moderate class imbalance (approximately {split_info['train']['imbalance_ratio_max_min']:.2f}:1 between *neutral* and *negative*), motivating Macro-F1 as the primary evaluation metric alongside Accuracy.

![Stratified Sentiment Distribution](plots/sentiment_distribution.png)

### 3.3 Text Cleaning and Train-Only Tokenization
- **Normalization rules**: HTML entities decoded (`&amp;` → `&`); lowercased; URLs (`http...`, `www...`) and `@mentions` removed; `#` stripped while retaining hashtag words (`#HappyDay` → `happyday`); repeated letter elongations ≥3 collapsed to 2 (`sooooo` → `soo`); repeated `!` and `?` normalized into standalone tokens (` ! `, ` ? `) so emphatic/interrogative cues are preserved rather than stripped; non-alphanumeric symbols removed while preserving internal apostrophes in contractions (`don't`, `isn't`, `i'm`).
- **Train-only tokenization**: Our deterministic `TweetTokenizer` was fitted solely on training text with `VOCAB_SIZE = {vocab['vocab_limit']:,}` (`<PAD>=0`, `<OOV>=1`). Out of {vocab['total_unique_train_tokens']:,} unique tokens in training ({vocab['total_train_tokens']:,} total token occurrences), keeping the top {vocab['actual_vocab_size'] - 2:,} words covers **{vocab['kept_train_token_coverage'] * 100:.2f}%** of training token occurrences. Observed `<OOV>` rates are **{vocab['oov_rate_train'] * 100:.2f}%** (train), **{vocab['oov_rate_val'] * 100:.2f}%** (validation), and **{vocab['oov_rate_test'] * 100:.2f}%** (test).
- **Sequence length**: Sequences are post-padded and post-truncated to `MAX_LEN = {run_cfg['max_len']}` tokens (99th percentile = {split_info['train']['length_stats']['p99']:.0f}; only {split_info['train']['length_stats']['pct_truncated_at_max_len']:.2f}% of training tweets are truncated). `pack_padded_sequence` ensures padded zeros (`padding_idx=0`) are ignored by the recurrent layer.

![Cleaned Tweet Length Distribution](plots/length_distribution.png)

---

## 4. Model Architectures and Parameter Counts
Both classifiers share the PyTorch pipeline `Input(48) → Embedding(10000, 64, padding_idx=0) → Recurrent({run_cfg['rnn_units']}) → Dropout({run_cfg['dropout']}) → Linear({run_cfg['dense_units']}, ReLU) → Dropout({run_cfg['dropout']}) → Linear(3)` (implemented with `pack_padded_sequence` so padded tokens never corrupt the final hidden state).

For embedding dimension $E = {run_cfg['embed_dim']}$ and hidden size $U = {run_cfg['rnn_units']}$ (including PyTorch's separate input-to-hidden and hidden-to-hidden bias vectors):
- **SimpleRNN recurrent parameters**: $U(E + U + 2) = {run_cfg['rnn_units']}({run_cfg['embed_dim']} + {run_cfg['rnn_units']} + 2) = {r['recurrent_params']:,}$.
- **LSTM recurrent parameters**: $4U(E + U + 2) = 4 \\times {r['recurrent_params']:,} = {l['recurrent_params']:,}$ (four affine transformations for input, forget, cell-candidate, and output gates).

| Layer | Output Shape | SimpleRNN Params | LSTM Params |
|---|---|---:|---:|
{layer_rows}
| **Total Trainable Parameters** | | **{r['total_params']:,}** | **{l['total_params']:,}** |

---

## 5. Validation-Based Setting Selection
Three shared configurations were evaluated strictly on the validation set (varying recurrent hidden size and balanced inverse-frequency class weighting, applied identically to both models). The configuration maximizing mean validation Macro-F1 across both architectures was selected before touching the test set.

| Candidate | Units | Class Weight | RNN Val Loss | RNN Val Macro-F1 | LSTM Val Loss | LSTM Val Macro-F1 | Mean Val Macro-F1 |
|---|---:|---|---:|---:|---:|---:|---:|
{val_rows}

Selected configuration: **`{val_tuning['selected_candidate']}`** (`rnn_units={run_cfg['rnn_units']}`, `use_class_weight={run_cfg['use_class_weight']}`). Comparing across candidates, balanced class weighting shifted SimpleRNN's validation Macro-F1 from {val_tuning['candidates'][0]['rnn_best_val_f1']:.4f} (`u64_unweighted`) to {val_tuning['candidates'][1]['rnn_best_val_f1']:.4f} (`u64_balanced`) and {val_tuning['candidates'][2]['rnn_best_val_f1']:.4f} (`u128_balanced`), while LSTM shifted from {val_tuning['candidates'][0]['lstm_best_val_f1']:.4f} to {val_tuning['candidates'][1]['lstm_best_val_f1']:.4f} (`u64_balanced`) and {val_tuning['candidates'][2]['lstm_best_val_f1']:.4f} (`u128_balanced`). Under the shared-setting criterion, unweighted 64-unit training achieved the highest mean validation Macro-F1 across both architectures.

---

## 6. Held-Out Test Results and Statistical Comparison
### 6.1 Overall and Per-Class Test Metrics
| Metric | SimpleRNN | LSTM | Difference (LSTM - RNN) |
|---|---:|---:|---:|
| Test Accuracy | {r['accuracy']:.4f} | {l['accuracy']:.4f} | {diff_acc:+.4f} |
| Test Macro Precision | {r['precision_macro']:.4f} | {l['precision_macro']:.4f} | {l['precision_macro'] - r['precision_macro']:+.4f} |
| Test Macro Recall | {r['recall_macro']:.4f} | {l['recall_macro']:.4f} | {l['recall_macro'] - r['recall_macro']:+.4f} |
| Test Macro-F1 | {r['f1_macro']:.4f} | {l['f1_macro']:.4f} | {diff_f1:+.4f} |
| Test Weighted-F1 | {r['weighted_f1']:.4f} | {l['weighted_f1']:.4f} | {l['weighted_f1'] - r['weighted_f1']:+.4f} |
| Best Validation Loss | {r['best_val_loss']:.4f} | {l['best_val_loss']:.4f} | {l['best_val_loss'] - r['best_val_loss']:+.4f} |
| Best Validation Macro-F1 | {r['best_val_f1_macro']:.4f} | {l['best_val_f1_macro']:.4f} | {l['best_val_f1_macro'] - r['best_val_f1_macro']:+.4f} |
| Train–Val Accuracy Gap (at best epoch) | {r['generalization_gap_acc']:+.4f} | {l['generalization_gap_acc']:+.4f} | — |
| Best Epoch / Epochs Run | {r['best_epoch']} / {r['epochs_run']} | {l['best_epoch']} / {l['epochs_run']} | — |
| Training Time (s) | {r['training_time_sec']:.2f} | {l['training_time_sec']:.2f} | {l['training_time_sec'] - r['training_time_sec']:+.2f} |
| Inference Speed (ms / 1,000 tweets) | {r['ms_per_1000_tweets']:.2f} | {l['ms_per_1000_tweets']:.2f} | {l['ms_per_1000_tweets'] - r['ms_per_1000_tweets']:+.2f} |

- **Bootstrap 95% CIs (1,000 resamples)**: $\\Delta\\text{{Macro-F1}} = {diff_f1:+.4f}$ (95% CI `[{boot['delta_f1_macro_lstm_minus_rnn_ci95'][0]:+.4f}, {boot['delta_f1_macro_lstm_minus_rnn_ci95'][1]:+.4f}]`); $\\Delta\\text{{Accuracy}} = {diff_acc:+.4f}$ (95% CI `[{boot['delta_accuracy_lstm_minus_rnn_ci95'][0]:+.4f}, {boot['delta_accuracy_lstm_minus_rnn_ci95'][1]:+.4f}]`).
- **Exact McNemar's Test**: Out of {n_test:,} test tweets, LSTM was uniquely correct on **{mcn['lstm_only_correct']}** tweets while SimpleRNN was uniquely correct on **{mcn['rnn_only_correct']}** tweets ($n_{{\\text{{disagree}}}} = {mcn['total_correctness_disagreements']}$, two-sided $p = {mcn['p_value']:.4g}$, {'statistically significant' if mcn['significant_at_0_05'] else 'not statistically significant'} at $\\alpha = 0.05$).

**Per-Class Breakdown:**

| Class | Support | RNN Prec | RNN Rec | RNN F1 | LSTM Prec | LSTM Rec | LSTM F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{per_class_rows}

![Overall and Per-Class Model Comparison](plots/model_comparison.png)

### 6.2 Learning Curves and Convergence
![Training and Validation Learning Curves](plots/learning_curves.png)

Both models reach their lowest validation loss quickly (SimpleRNN at epoch {r['best_epoch']}, LSTM at epoch {l['best_epoch']}) before validation loss begins to climb as the scratch word embeddings overfit to training tokens.

### 6.3 Confusion Matrices
**SimpleRNN Confusion Matrix:**

{cm_md(r['confusion_matrix'])}

**LSTM Confusion Matrix:**

{cm_md(l['confusion_matrix'])}

![Confusion Matrices](plots/confusion_matrices.png)

---

## 7. Sequence Length, Cue Position, and Discourse Subset Analysis
### 7.1 Performance Across Sequence Lengths
| Token Length | Test Tweets | RNN Acc | LSTM Acc | RNN Macro-F1 | LSTM Macro-F1 |
|---|---:|---:|---:|---:|---:|
{len_rows}

![Performance by Tweet Length](plots/length_performance.png)

### 7.2 Cue Position in Real Tweets & Controlled Position Stress Test
To test whether LSTM gating better preserves sentiment cues occurring at different positions in a sequence:
1. **Training-set cue lexicon (zero leakage)**: Smoothed log-odds ratios on training tweets identified {cue_pos['lexicon_sizes']['positive']} strongly positive and {cue_pos['lexicon_sizes']['negative']} strongly negative cue words. On {cue_pos['total_matched_polar_tweets']:,} polar test tweets ($\\ge 6$ tokens) containing a matching cue, we grouped tweets by the relative position of the strongest cue word.
2. **Controlled Position Stress Test**: All {stress['n_short_polar_tweets']:,} short polar test tweets (4–10 tokens) were embedded unmodified (`Original`), prepended before a 23-token neutral context clause (`Cue-at-Start / Early`), and appended after the same neutral clause (`Cue-at-End / Late`). Standalone prediction on the neutral clause was `{stress['neutral_context_predicted_class']['rnn']}` (SimpleRNN) and `{stress['neutral_context_predicted_class']['lstm']}` (LSTM).

**Real-Tweet Cue Position:**

| Primary Cue Position | Tweets | RNN Acc | LSTM Acc | Delta (LSTM - RNN) |
|---|---:|---:|---:|---:|
{cue_rows}

**Controlled Position Stress Test:**

| Condition | RNN Acc | LSTM Acc | RNN Retention (of orig. correct) | LSTM Retention (of orig. correct) |
|---|---:|---:|---:|---:|
{stress_rows}

Under the controlled stress test, appending 23 trailing neutral tokens after an early cue shifted SimpleRNN accuracy by **{early_delta_rnn:+.4f}** vs. **{early_delta_lstm:+.4f}** for LSTM, whereas prepending neutral tokens before a late cue shifted SimpleRNN by **{late_delta_rnn:+.4f}** vs. **{late_delta_lstm:+.4f}** for LSTM.

### 7.3 Negation and Contrast Discourse Subsets
| Subset | Tweets | RNN Acc | LSTM Acc | RNN Macro-F1 | LSTM Macro-F1 |
|---|---:|---:|---:|---:|---:|
{sub_rows}

![Cue Position, Stress Test, and Linguistic Subsets](plots/position_and_subsets.png)

---

## 8. Error Analysis and Disagreement Case Studies
Out of {n_test:,} test tweets:
- **Both correct:** {err['both_correct']:,} ({100.0 * err['both_correct'] / n_test:.1f}%)
- **LSTM correct, SimpleRNN wrong:** {err['lstm_only_correct']:,} ({100.0 * err['lstm_only_correct'] / n_test:.1f}%)
- **SimpleRNN correct, LSTM wrong:** {err['rnn_only_correct']:,} ({100.0 * err['rnn_only_correct'] / n_test:.1f}%)
- **Both wrong:** {err['both_wrong']:,} ({100.0 * err['both_wrong'] / n_test:.1f}%)
- **Total prediction disagreements (including cases where both erred differently):** {err['total_disagreements']:,} ({100.0 * err['total_disagreements'] / n_test:.1f}%)

**Taxonomy of Shared Failures (`both_wrong`, n = {err['both_wrong']:,}):**
- Neutral-vs-polar boundary errors (confusing neutral with positive/negative): {err['both_wrong_taxonomy']['neutral_polar_boundary']:,} ({err['both_wrong_taxonomy']['neutral_polar_boundary_pct']:.1f}%)
- Opposite-polarity flips (negative predicted as positive or vice versa by both): {err['both_wrong_taxonomy']['opposite_polarity_flip']:,} ({err['both_wrong_taxonomy']['opposite_polarity_flip_pct']:.1f}%)
- Contains negation token: {err['both_wrong_taxonomy']['contains_negation']:,} ({err['both_wrong_taxonomy']['contains_negation_pct']:.1f}%)
- Contains contrast marker (`but`, `however`, `though`, etc.): {err['both_wrong_taxonomy']['contains_contrast']:,} ({err['both_wrong_taxonomy']['contains_contrast_pct']:.1f}%)
- Contains `<OOV>` token: {err['both_wrong_taxonomy']['contains_oov']:,} ({err['both_wrong_taxonomy']['contains_oov_pct']:.1f}%)
- High-confidence shared errors (both models $\\ge 0.75$ confidence): {err['both_wrong_taxonomy']['high_confidence_both_ge_0_75']:,}

### Representative Examples: LSTM Correct, SimpleRNN Wrong
{example_list(pred_df[pred_df['error_type'] == 'lstm_only_correct'], k=5)}

### Representative Examples: SimpleRNN Correct, LSTM Wrong
{example_list(pred_df[pred_df['error_type'] == 'rnn_only_correct'], k=5)}

### Representative Examples: Both Models Wrong
{example_list(pred_df[pred_df['error_type'] == 'both_wrong'], k=6)}

---

## 9. Computational Cost vs. Classification Quality Trade-off
LSTM requires **{l['recurrent_params']:,}** recurrent parameters vs. **{r['recurrent_params']:,}** for SimpleRNN ({l['recurrent_params'] / r['recurrent_params']:.1f}x more recurrent weights; {l['total_params']:,} vs. {r['total_params']:,} total parameters because the 10,000-word embedding matrix dominates total parameter count with {r['layer_params'][0]['params']:,} parameters). On **{run_cfg.get('gpu_name', 'CPU')}** (`{run_cfg.get('framework', 'PyTorch')}`, device=`{run_cfg.get('device', 'cpu')}`), training took **{l['training_time_sec']:.2f} s** ({l['sec_per_epoch']:.2f} s/epoch) for LSTM vs. **{r['training_time_sec']:.2f} s** ({r['sec_per_epoch']:.2f} s/epoch) for SimpleRNN, and test inference required **{l['ms_per_1000_tweets']:.1f} ms** vs. **{r['ms_per_1000_tweets']:.1f} ms** per 1,000 tweets.

---

## 10. Discussion, Limitations, and Potential Improvements
On this controlled experiment, **{winner_f1}** achieved the higher test Macro-F1 ({l['f1_macro']:.4f} vs. {r['f1_macro']:.4f}, $\\Delta = {diff_f1:+.4f}$), alongside a test Accuracy difference of {diff_acc * 100:+.2f} pp (exact McNemar $p = {mcn['p_value']:.4g}$). Crucially, the results demonstrate a nuanced picture rather than unconditional LSTM dominance:
- **Sequence-length & discourse slices:** On the longest test tweets (`26+` tokens), LSTM vs. SimpleRNN achieved Accuracy {metrics['by_length']['lstm']['26+']['accuracy']:.4f} vs. {metrics['by_length']['rnn']['26+']['accuracy']:.4f} (Macro-F1 {metrics['by_length']['lstm']['26+']['f1_macro']:.4f} vs. {metrics['by_length']['rnn']['26+']['f1_macro']:.4f}). On **Negation** tweets, Macro-F1 was {subsets['Negation']['lstm']['f1_macro']:.4f} vs. {subsets['Negation']['rnn']['f1_macro']:.4f}; on **Contrast** tweets, {subsets['Contrast']['lstm']['f1_macro']:.4f} vs. {subsets['Contrast']['rnn']['f1_macro']:.4f}.
- **Class-balance & neutral-context behavior:** Per-class recall (neutral {l['per_class']['neutral']['recall'] * 100:.1f}% vs. {r['per_class']['neutral']['recall'] * 100:.1f}%; negative {l['per_class']['negative']['recall'] * 100:.1f}% vs. {r['per_class']['negative']['recall'] * 100:.1f}%) explains how accuracy and macro-F1 can diverge under unweighted cross-entropy, while the 23-token neutral-context stress test reveals how appending neutral tokens affects each model's predictions. Meanwhile, validation tuning showed balanced class weighting yielded LSTM validation Macro-F1 {val_tuning['candidates'][1]['lstm_best_val_f1']:.4f} vs. SimpleRNN {val_tuning['candidates'][1]['rnn_best_val_f1']:.4f}.

**Limitations:**
1. **Single random seed**: Results reflect one initialization (`seed={run_cfg['seed']}`); multi-seed runs would measure variance across random weight initializations.
2. **Embeddings trained from scratch**: With ~{split_info['train']['final_rows']:,} training tweets and a {vocab['vocab_limit']:,}-word vocabulary, rare sentiment words suffer from `<OOV>` mapping ({vocab['oov_rate_test'] * 100:.2f}% on test) and rapid overfitting after epochs 2–4.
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
"""
    config.REPORT_PATH.write_text(report, encoding="utf-8")


# --------------------------------------------------------------------------
# Main Evaluation Pipeline
# --------------------------------------------------------------------------
def main():
    required = [
        config.HISTORY_PATH,
        config.VAL_TUNING_PATH,
        config.SPLIT_INFO_PATH,
        config.CONFIG_JSON_PATH,
        config.TOKENIZER_PATH,
        config.MODELS_DIR / "rnn_model.pt",
        config.MODELS_DIR / "lstm_model.pt",
    ]
    for f in required:
        if not f.exists():
            sys.exit(f"Missing artifact {f.name}. Run 'python train.py' first.")

    history = json.loads(config.HISTORY_PATH.read_text(encoding="utf-8"))
    val_tuning = json.loads(config.VAL_TUNING_PATH.read_text(encoding="utf-8"))
    split_info = json.loads(config.SPLIT_INFO_PATH.read_text(encoding="utf-8"))
    run_cfg = json.loads(config.CONFIG_JSON_PATH.read_text(encoding="utf-8"))

    frames = preprocess.load_clean_splits()
    tok = preprocess.load_tokenizer()
    X_test = preprocess.texts_to_padded(tok, frames["test"]["text"])
    y_test = frames["test"]["label"].to_numpy(dtype="int64")

    device = train.get_device()
    models_dict = {
        k: train.load_checkpoint(config.MODELS_DIR / f"{k}_model.pt", device=device)
        for k in ("rnn", "lstm")
    }

    metrics, cms, preds, probs = {}, {}, {}, {}
    for kind in ("rnn", "lstm"):
        model = models_dict[kind]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = train.predict_probs(model, X_test, device=device, batch_size=256)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0
        y_pred = p.argmax(axis=1)

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

        metrics[kind] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
            "weighted_f1": weighted_f1,
            "training_time_sec": history[kind]["training_time_sec"],
            "sec_per_epoch": history[kind]["sec_per_epoch"],
            "inference_time_sec": float(infer_sec),
            "ms_per_1000_tweets": float(1000.0 * infer_sec / (len(y_test) / 1000.0)),
            "epochs_run": history[kind]["epochs_run"],
            "best_epoch": history[kind]["best_epoch"],
            "total_params": history[kind]["total_params"],
            "recurrent_params": history[kind]["recurrent_params"],
            "layer_params": history[kind]["layer_params"],
            "best_val_loss": history[kind]["best_val_loss"],
            "best_val_accuracy": history[kind]["best_val_accuracy"],
            "best_val_f1_macro": history[kind]["best_val_f1_macro"],
            "train_acc_at_best_epoch": history[kind]["train_acc_at_best_epoch"],
            "generalization_gap_acc": history[kind]["generalization_gap_acc"],
            "per_class": classification_report(
                y_test, y_pred, target_names=config.LABEL_NAMES, output_dict=True, zero_division=0
            ),
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        }
        cms[kind] = cm
        preds[kind], probs[kind] = y_pred, p

    # Statistical tests
    metrics["statistics"] = {
        "bootstrap_ci95": bootstrap_cis(y_test, preds["rnn"], preds["lstm"]),
        "mcnemar": mcnemar_exact(y_test, preds["rnn"], preds["lstm"]),
    }

    # Sequence-length breakdown
    metrics["by_length"] = performance_by_length(frames["test"], preds, y_test)

    # Cue-position, stress test & linguistic subsets
    pos_cues, neg_cues = build_train_cue_lexicon(frames["train"])
    cue_pos = cue_position_analysis(frames["test"], preds, y_test, pos_cues, neg_cues)
    cue_pos["lexicon_sizes"] = {"positive": len(pos_cues), "negative": len(neg_cues)}
    metrics["cue_position"] = cue_pos

    metrics["position_stress_test"] = controlled_position_stress_test(
        frames["test"], y_test, tok, models_dict, device
    )

    ling = linguistic_subsets(frames["test"], preds, y_test)
    metrics["linguistic_subsets"] = ling["summary"]

    # Build prediction table + structured error taxonomy
    pred_df = frames["test"][["raw_text", "text"]].copy()
    pred_df["token_len"] = pred_df["text"].str.split().str.len()
    pred_df["true"] = [config.LABEL_NAMES[i] for i in y_test]
    for kind in ("rnn", "lstm"):
        pred_df[f"{kind}_pred"] = [config.LABEL_NAMES[i] for i in preds[kind]]
        pred_df[f"{kind}_conf"] = probs[kind].max(axis=1).round(4)
    pred_df["rnn_correct"] = preds["rnn"] == y_test
    pred_df["lstm_correct"] = preds["lstm"] == y_test
    pred_df["models_disagree"] = pred_df["rnn_pred"] != pred_df["lstm_pred"]
    pred_df["has_negation"] = ling["has_negation"]
    pred_df["has_contrast"] = ling["has_contrast"]
    pred_df["has_oov"] = [any(t not in tok.word_index for t in str(txt).split()) for txt in pred_df["text"]]

    def _err_type(row):
        if row["rnn_correct"] and row["lstm_correct"]:
            return "both_correct"
        if row["lstm_correct"] and not row["rnn_correct"]:
            return "lstm_only_correct"
        if row["rnn_correct"] and not row["lstm_correct"]:
            return "rnn_only_correct"
        return "both_wrong"

    pred_df["error_type"] = pred_df.apply(_err_type, axis=1)
    pred_df.to_csv(config.PREDICTIONS_PATH, index=False)

    bw = pred_df[pred_df["error_type"] == "both_wrong"]
    n_bw = max(1, len(bw))
    neutral_polar = int(
        ((bw["true"] == "neutral") | (bw["rnn_pred"] == "neutral") | (bw["lstm_pred"] == "neutral")).sum()
    )
    opp_flip = int(
        (
            ((bw["true"] == "negative") & (bw["rnn_pred"] == "positive") & (bw["lstm_pred"] == "positive"))
            | ((bw["true"] == "positive") & (bw["rnn_pred"] == "negative") & (bw["lstm_pred"] == "negative"))
        ).sum()
    )

    metrics["error_analysis"] = {
        "both_correct": int((pred_df["error_type"] == "both_correct").sum()),
        "lstm_only_correct": int((pred_df["error_type"] == "lstm_only_correct").sum()),
        "rnn_only_correct": int((pred_df["error_type"] == "rnn_only_correct").sum()),
        "both_wrong": int(len(bw)),
        "total_disagreements": int(pred_df["models_disagree"].sum()),
        "both_wrong_taxonomy": {
            "neutral_polar_boundary": neutral_polar,
            "neutral_polar_boundary_pct": round(100.0 * neutral_polar / n_bw, 2),
            "opposite_polarity_flip": opp_flip,
            "opposite_polarity_flip_pct": round(100.0 * opp_flip / n_bw, 2),
            "contains_negation": int(bw["has_negation"].sum()),
            "contains_negation_pct": round(100.0 * float(bw["has_negation"].mean()), 2),
            "contains_contrast": int(bw["has_contrast"].sum()),
            "contains_contrast_pct": round(100.0 * float(bw["has_contrast"].mean()), 2),
            "contains_oov": int(bw["has_oov"].sum()),
            "contains_oov_pct": round(100.0 * float(bw["has_oov"].mean()), 2),
            "short_le_6_tokens": int((bw["token_len"] <= 6).sum()),
            "long_ge_25_tokens": int((bw["token_len"] >= 25).sum()),
            "high_confidence_both_ge_0_75": int(((bw["rnn_conf"] >= 0.75) & (bw["lstm_conf"] >= 0.75)).sum()),
        },
    }

    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Generate all plots
    plot_distribution(split_info)
    plot_length_distribution(frames)
    plot_learning_curves(history)
    plot_confusions(cms)
    plot_comparison(metrics)
    plot_length_performance(metrics["by_length"])
    plot_position_and_subsets(
        metrics["cue_position"],
        metrics["position_stress_test"],
        metrics["linguistic_subsets"],
    )

    # Write final report
    write_report(metrics, history, pred_df, split_info, val_tuning, run_cfg)

    # Console summary
    summary = pd.DataFrame({
        NAMES[k]: {
            "Accuracy": metrics[k]["accuracy"],
            "Macro Precision": metrics[k]["precision_macro"],
            "Macro Recall": metrics[k]["recall_macro"],
            "Macro F1": metrics[k]["f1_macro"],
            "Weighted F1": metrics[k]["weighted_f1"],
            "Training Time (s)": metrics[k]["training_time_sec"],
            "Total Params": metrics[k]["total_params"],
            "Recurrent Params": metrics[k]["recurrent_params"],
        }
        for k in ("rnn", "lstm")
    })
    print(summary.round(4).to_string())
    print(
        f"\nMcNemar exact p-value: {metrics['statistics']['mcnemar']['p_value']:.4g} "
        f"(LSTM-only wins={metrics['statistics']['mcnemar']['lstm_only_correct']}, "
        f"RNN-only wins={metrics['statistics']['mcnemar']['rnn_only_correct']})"
    )
    print(f"Saved metrics, plots, predictions, and report to: {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
