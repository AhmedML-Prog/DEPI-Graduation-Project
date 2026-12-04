"""Interactive Streamlit dashboard for SimpleRNN vs LSTM tweet sentiment analysis.

Run with:  streamlit run app.py
"""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

import config
import preprocess
import train

st.set_page_config(
    page_title="SimpleRNN vs LSTM - Tweet Sentiment Analysis",
    page_icon="💬",
    layout="wide",
)

NAMES = {"rnn": "SimpleRNN", "lstm": "LSTM"}
EMOJI = {"negative": "😠", "neutral": "😐", "positive": "😊"}
COLORS = {"SimpleRNN": "#e4572e", "LSTM": "#2e86ab"}

PRESETS = {
    "Positive": "I love this new phone! The battery lasts forever and the screen is amazing!",
    "Negative": "Worst customer service ever, waited two hours and nothing got fixed.",
    "Negation": "I really did not enjoy the movie at all, not worth the ticket.",
    "Early Cue + Contrast": "Amazing acting and gorgeous visuals, although the ending was slow and disappointing.",
}


@st.cache_resource(show_spinner="Loading PyTorch models and tokenizer...")
def load_everything():
    tok = preprocess.load_tokenizer()
    device = train.get_device()
    models_dict = {
        k: train.load_checkpoint(config.MODELS_DIR / f"{k}_model.pt", device=device)
        for k in ("rnn", "lstm")
    }
    return tok, models_dict, device


def ready() -> bool:
    needed = [
        config.TOKENIZER_PATH,
        config.METRICS_PATH,
        config.HISTORY_PATH,
        config.MODELS_DIR / "rnn_model.pt",
        config.MODELS_DIR / "lstm_model.pt",
    ]
    return all(p.exists() for p in needed)


st.title("💬 SimpleRNN vs LSTM for Tweet Sentiment Analysis")

if not ready():
    st.error("Trained models or evaluation outputs not found. Run these commands first:")
    st.code("python preprocess.py\npython train.py\npython evaluate.py", language="bash")
    st.stop()

metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
history = json.loads(config.HISTORY_PATH.read_text(encoding="utf-8"))
val_tuning = (
    json.loads(config.VAL_TUNING_PATH.read_text(encoding="utf-8"))
    if config.VAL_TUNING_PATH.exists()
    else None
)

tab_over, tab_pred, tab_perf, tab_seq, tab_err = st.tabs(
    [
        "Overview",
        "Live Prediction",
        "Performance & Curves",
        "Sequence & Position Analysis",
        "Error Analysis",
    ]
)

# ---------------- Overview ----------------
with tab_over:
    st.markdown(
        """
**Objective:** Compare a vanilla `SimpleRNN` and an `LSTM` classifier on three-class English
tweet sentiment analysis (*negative / neutral / positive*) using the **TweetEval** corpus.

**Experimental Control:** Global deduplication, stratified 70% / 15% / 15% splits with zero
cross-split overlap, training-only `TweetTokenizer` (preserving `!`, `?`, and contractions),
identical embedding dimension, sequence length, seed, and validation-selected hyperparameters.
        """
    )

    if config.CONFIG_JSON_PATH.exists():
        run_cfg = json.loads(config.CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"Framework: {run_cfg.get('framework', 'PyTorch')} | "
            f"Device: {run_cfg.get('device', 'cpu')} ({run_cfg.get('gpu_name', 'CPU')})"
        )

    mcn = metrics.get("statistics", {}).get("mcnemar", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SimpleRNN Macro-F1", f"{metrics['rnn']['f1_macro']:.4f}")
    c2.metric(
        "LSTM Macro-F1",
        f"{metrics['lstm']['f1_macro']:.4f}",
        delta=f"{metrics['lstm']['f1_macro'] - metrics['rnn']['f1_macro']:+.4f}",
    )
    c3.metric("McNemar p-value", f"{mcn.get('p_value', 1.0):.4g}")
    c4.metric("SimpleRNN Params", f"{metrics['rnn']['total_params']:,}")
    c5.metric("LSTM Params", f"{metrics['lstm']['total_params']:,}")

    if config.SPLIT_INFO_PATH.exists():
        info = json.loads(config.SPLIT_INFO_PATH.read_text(encoding="utf-8"))
        rows = [
            {"split": s.capitalize(), "sentiment": k, "count": v}
            for s in ("train", "val", "test")
            for k, v in info[s]["class_counts"].items()
        ]
        st.plotly_chart(
            px.bar(
                pd.DataFrame(rows),
                x="sentiment",
                y="count",
                color="split",
                barmode="group",
                title="Stratified Sentiment Distribution Across Splits (70 / 15 / 15)",
            ),
            use_container_width=True,
        )

    if val_tuning:
        st.subheader(
            f"Validation-Based Setting Selection (Selected: `{val_tuning['selected_candidate']}`)"
        )
        st.dataframe(pd.DataFrame(val_tuning["candidates"]), use_container_width=True)

# ---------------- Live Prediction ----------------
with tab_pred:
    if "tweet_input" not in st.session_state:
        st.session_state["tweet_input"] = PRESETS["Positive"]

    st.caption("Quick presets:")
    pcols = st.columns(len(PRESETS))
    for col, (pname, ptext) in zip(pcols, PRESETS.items()):
        if col.button(pname, use_container_width=True):
            st.session_state["tweet_input"] = ptext

    text = st.text_area("Enter a tweet", key="tweet_input", height=100)
    if st.button("Predict sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter a tweet first.")
        else:
            tok, models_dict, device = load_everything()
            cleaned = preprocess.clean_text(text)
            if not cleaned:
                st.warning("The tweet is empty after cleaning (only links, mentions, or symbols).")
            else:
                X = preprocess.texts_to_padded(tok, [cleaned])
                cols = st.columns(2)
                probs_all = {}
                for col, kind in zip(cols, ("rnn", "lstm")):
                    p = train.predict_probs(models_dict[kind], X, device=device)[0]
                    probs_all[kind] = p
                    idx = int(p.argmax())
                    label = config.LABEL_NAMES[idx]
                    with col:
                        st.subheader(NAMES[kind])
                        st.markdown(f"### {EMOJI[label]} {label.capitalize()}")
                        st.metric("Confidence", f"{p[idx] * 100:.1f}%")
                        st.progress(float(p[idx]))

                df = pd.DataFrame(
                    [
                        {
                            "model": NAMES[k],
                            "sentiment": config.LABEL_NAMES[i],
                            "probability": float(v),
                        }
                        for k, p in probs_all.items()
                        for i, v in enumerate(p)
                    ]
                )
                st.plotly_chart(
                    px.bar(
                        df,
                        x="sentiment",
                        y="probability",
                        color="model",
                        color_discrete_map=COLORS,
                        barmode="group",
                        range_y=[0, 1],
                        title="Class Probability Comparison",
                    ),
                    use_container_width=True,
                )

                toks = cleaned.split()
                annotated = [
                    f"`{t}`" if t in tok.word_index else f"`{t} (<OOV>)`" for t in toks
                ]
                st.markdown("**Cleaned tokens:** " + " ".join(annotated))

# ---------------- Performance & Curves ----------------
with tab_perf:
    table = pd.DataFrame(
        {
            NAMES[k]: {
                "Accuracy": round(metrics[k]["accuracy"], 4),
                "Macro Precision": round(metrics[k]["precision_macro"], 4),
                "Macro Recall": round(metrics[k]["recall_macro"], 4),
                "Macro F1": round(metrics[k]["f1_macro"], 4),
                "Weighted F1": round(metrics[k]["weighted_f1"], 4),
                "Best Val Loss": round(metrics[k]["best_val_loss"], 4),
                "Best Val Macro-F1": round(metrics[k]["best_val_f1_macro"], 4),
                "Training Time (s)": round(metrics[k]["training_time_sec"], 2),
                "Total Params": metrics[k]["total_params"],
                "Recurrent Params": metrics[k]["recurrent_params"],
            }
            for k in ("rnn", "lstm")
        }
    )
    st.dataframe(table, use_container_width=True)

    c_left, c_right = st.columns(2)
    long_m = pd.DataFrame(
        [
            {"model": NAMES[k], "metric": m, "value": metrics[k][m]}
            for k in ("rnn", "lstm")
            for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
        ]
    )
    c_left.plotly_chart(
        px.bar(
            long_m,
            x="metric",
            y="value",
            color="model",
            color_discrete_map=COLORS,
            barmode="group",
            range_y=[0, 1],
            title="Overall Test Metrics",
        ),
        use_container_width=True,
    )

    per_cls = pd.DataFrame(
        [
            {
                "model": NAMES[k],
                "class": cls,
                "f1": metrics[k]["per_class"][cls]["f1-score"],
            }
            for k in ("rnn", "lstm")
            for cls in config.LABEL_NAMES
        ]
    )
    c_right.plotly_chart(
        px.bar(
            per_cls,
            x="class",
            y="f1",
            color="model",
            color_discrete_map=COLORS,
            barmode="group",
            range_y=[0, 1],
            title="Per-Class Test F1 Score",
        ),
        use_container_width=True,
    )

    curve = st.radio(
        "Learning curve metric",
        ["loss", "accuracy", "val_f1_macro"],
        horizontal=True,
    )
    rows = []
    for k in ("rnn", "lstm"):
        h = history[k]["history"]
        if curve == "val_f1_macro":
            for i, val in enumerate(h["val_f1_macro"], start=1):
                rows.append({"model": NAMES[k], "epoch": i, "set": "validation", "value": val})
        else:
            for i, (a, b) in enumerate(zip(h[curve], h[f"val_{curve}"]), start=1):
                rows.append({"model": NAMES[k], "epoch": i, "set": "train", "value": a})
                rows.append({"model": NAMES[k], "epoch": i, "set": "validation", "value": b})
    df_curve = pd.DataFrame(rows)
    df_curve["series"] = df_curve["model"] + " - " + df_curve["set"]
    st.plotly_chart(
        px.line(
            df_curve,
            x="epoch",
            y="value",
            color="series",
            markers=True,
            title=f"Learning Curves ({curve})",
        ),
        use_container_width=True,
    )

    cm_cols = st.columns(2)
    for col, k in zip(cm_cols, ("rnn", "lstm")):
        cm = pd.DataFrame(
            metrics[k]["confusion_matrix"],
            index=config.LABEL_NAMES,
            columns=config.LABEL_NAMES,
        )
        col.plotly_chart(
            px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={"x": "Predicted", "y": "True"},
                title=f"{NAMES[k]} Confusion Matrix (Counts)",
            ),
            use_container_width=True,
        )

# ---------------- Sequence & Position Analysis ----------------
with tab_seq:
    by_len = metrics.get("by_length", {})
    if by_len:
        len_rows = []
        for bucket, cnt in by_len["counts"].items():
            if cnt == 0:
                continue
            for k in ("rnn", "lstm"):
                len_rows.append(
                    {
                        "bucket": f"{bucket} (n={cnt})",
                        "model": NAMES[k],
                        "accuracy": by_len[k][bucket]["accuracy"],
                        "f1_macro": by_len[k][bucket]["f1_macro"],
                    }
                )
        df_len = pd.DataFrame(len_rows)
        l1, l2 = st.columns(2)
        l1.plotly_chart(
            px.bar(
                df_len, x="bucket", y="accuracy", color="model", color_discrete_map=COLORS,
                barmode="group", range_y=[0, 1], title="Accuracy by Tweet Length"
            ),
            use_container_width=True,
        )
        l2.plotly_chart(
            px.bar(
                df_len, x="bucket", y="f1_macro", color="model", color_discrete_map=COLORS,
                barmode="group", range_y=[0, 1], title="Macro-F1 by Tweet Length"
            ),
            use_container_width=True,
        )

    cue_pos = metrics.get("cue_position", {}).get("buckets", {})
    stress = metrics.get("position_stress_test", {}).get("conditions", {})
    subsets = metrics.get("linguistic_subsets", {})

    p1, p2, p3 = st.columns(3)
    if cue_pos:
        rows_cp = [
            {"position": f"{b.split()[0]} (n={v['count']})", "model": NAMES[k], "accuracy": v[k]["accuracy"]}
            for b, v in cue_pos.items() if v.get("count", 0) > 0
            for k in ("rnn", "lstm")
        ]
        p1.plotly_chart(
            px.bar(
                pd.DataFrame(rows_cp), x="position", y="accuracy", color="model",
                color_discrete_map=COLORS, barmode="group", range_y=[0, 1],
                title="Real-Tweet Cue Position (Accuracy)"
            ),
            use_container_width=True,
        )
    if stress:
        rows_st = [
            {"condition": cond, "model": NAMES[k], "accuracy": vals[k]["accuracy"]}
            for cond, vals in stress.items()
            for k in ("rnn", "lstm")
        ]
        p2.plotly_chart(
            px.bar(
                pd.DataFrame(rows_st), x="condition", y="accuracy", color="model",
                color_discrete_map=COLORS, barmode="group", range_y=[0, 1],
                title="Controlled Position Stress Test"
            ),
            use_container_width=True,
        )
    if subsets:
        rows_sub = [
            {"subset": f"{s} (n={v['count']})", "model": NAMES[k], "f1_macro": v[k]["f1_macro"]}
            for s, v in subsets.items() if v.get("count", 0) > 0
            for k in ("rnn", "lstm")
        ]
        p3.plotly_chart(
            px.bar(
                pd.DataFrame(rows_sub), x="subset", y="f1_macro", color="model",
                color_discrete_map=COLORS, barmode="group", range_y=[0, 1],
                title="Negation & Contrast Subsets (Macro-F1)"
            ),
            use_container_width=True,
        )

# ---------------- Error Analysis ----------------
with tab_err:
    if config.PREDICTIONS_PATH.exists():
        pdf = pd.read_csv(config.PREDICTIONS_PATH, keep_default_na=False)
        err_stats = metrics.get("error_analysis", {})
        ecols = st.columns(4)
        ecols[0].metric("Both Correct", f"{err_stats.get('both_correct', 0):,}")
        ecols[1].metric("LSTM Only Correct", f"{err_stats.get('lstm_only_correct', 0):,}")
        ecols[2].metric("SimpleRNN Only Correct", f"{err_stats.get('rnn_only_correct', 0):,}")
        ecols[3].metric("Both Wrong", f"{err_stats.get('both_wrong', 0):,}")

        flt = st.selectbox(
            "Filter test predictions",
            [
                "Models Disagree",
                "LSTM Right / RNN Wrong",
                "RNN Right / LSTM Wrong",
                "Both Wrong",
                "Negation Tweets",
                "Contrast Tweets",
            ],
        )
        if flt == "Models Disagree":
            view = pdf[pdf["models_disagree"]]
        elif flt == "LSTM Right / RNN Wrong":
            view = pdf[pdf["error_type"] == "lstm_only_correct"]
        elif flt == "RNN Right / LSTM Wrong":
            view = pdf[pdf["error_type"] == "rnn_only_correct"]
        elif flt == "Both Wrong":
            view = pdf[pdf["error_type"] == "both_wrong"]
        elif flt == "Negation Tweets":
            view = pdf[pdf["has_negation"]]
        else:
            view = pdf[pdf["has_contrast"]]

        st.caption(f"Showing up to 150 of {len(view):,} matching test tweets.")
        cols_show = [
            "raw_text", "true", "rnn_pred", "rnn_conf", "lstm_pred", "lstm_conf",
            "token_len", "has_negation", "has_contrast", "error_type",
        ]
        st.dataframe(view[cols_show].head(150), use_container_width=True)
    else:
        st.info("Run `python evaluate.py` to generate test predictions.")
