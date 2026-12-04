"""Data download, cleaning, deduplication, stratified splitting, and tokenization.

Run directly to download raw data, build clean stratified splits, fit the
training-only tokenizer, and print dataset statistics:
    python preprocess.py
"""
from collections import Counter
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

try:
    import requests
except ImportError:  # pragma: no cover
    sys.exit("Missing dependency 'requests'. Run: pip install -r requirements.txt")


# --------------------------------------------------------------------------
# 1. Download & Raw Loading
# --------------------------------------------------------------------------
def _download(filename: str) -> Path:
    """Download one TweetEval file into data/ if not already present."""
    target = config.DATA_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    url = config.BASE_URL + filename
    print(f"Downloading {url}")
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
    except Exception as e:
        sys.exit(
            f"Could not download {url}\n  Reason: {e}\n"
            f"Manual setup: download the files from\n"
            f"  https://github.com/cardiffnlp/tweeteval/tree/main/datasets/sentiment\n"
            f"and put them in: {config.DATA_DIR}"
        )
    target.write_bytes(r.content)
    return target


def load_raw() -> dict:
    """Return {'train': df, 'val': df, 'test': df} with columns text, label."""
    out = {}
    for split, (txt_f, lab_f) in config.SPLIT_FILES.items():
        txt_path, lab_path = _download(txt_f), _download(lab_f)
        texts = txt_path.read_text(encoding="utf-8").split("\n")
        labels = lab_path.read_text(encoding="utf-8").split("\n")
        if texts and texts[-1] == "":
            texts = texts[:-1]
        if labels and labels[-1] == "":
            labels = labels[:-1]
        if len(texts) != len(labels):
            sys.exit(f"{split}: {len(texts)} texts but {len(labels)} labels.")
        out[split] = pd.DataFrame({"text": texts, "label": [int(x) for x in labels]})
    return out


# --------------------------------------------------------------------------
# 2. Text Cleaning
# --------------------------------------------------------------------------
_URL = re.compile(r"http\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_ELONGATED = re.compile(r"([a-z])\1{2,}")
_BANG = re.compile(r"!+")
_QUESTION = re.compile(r"\?+")
_NON_TEXT = re.compile(r"[^a-z0-9'\s!?]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Consistent tweet normalization preserving sentiment punctuation and contractions.

    Rules:
    1. Decode HTML entities (&amp;, &#39;, etc.) and lowercase.
    2. Remove URLs and @mentions; strip '#' while keeping hashtag words.
    3. Collapse 3+ repeated letters down to 2 (e.g., 'sooooo' -> 'soo').
    4. Normalize repeated '!' and '?' to standalone tokens (' ! ', ' ? ').
    5. Remove remaining symbols outside [a-z0-9'\\s!?], strip stray leading/trailing
       apostrophes while keeping internal contractions (don't, i'm, isn't).
    """
    if not isinstance(text, str):
        return ""
    t = html.unescape(text).lower()
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _HASHTAG.sub(r"\1", t)
    t = _ELONGATED.sub(r"\1\1", t)
    t = _BANG.sub(" ! ", t)
    t = _QUESTION.sub(" ? ", t)
    t = _NON_TEXT.sub(" ", t)
    tokens = [tok.strip("'") for tok in _SPACES.sub(" ", t).strip().split()]
    return " ".join(tok for tok in tokens if tok)


# --------------------------------------------------------------------------
# 3. Deterministic Pure-Python Tokenizer (Fit on Train Only)
# --------------------------------------------------------------------------
class TweetTokenizer:
    """Frequency-capped word tokenizer that preserves punctuation tokens like '!' and '?'."""

    PAD_TOKEN = "<PAD>"
    OOV_TOKEN = "<OOV>"

    def __init__(self, num_words: int = config.VOCAB_SIZE):
        self.num_words = int(num_words)
        self.pad_index = 0
        self.oov_index = 1
        self.word_index = {self.PAD_TOKEN: 0, self.OOV_TOKEN: 1}
        self.index_word = {0: self.PAD_TOKEN, 1: self.OOV_TOKEN}
        self.vocab_stats = {}

    def fit(self, train_texts) -> "TweetTokenizer":
        """Build vocabulary strictly from training texts."""
        counts = Counter()
        total_tokens = 0
        for text in train_texts:
            toks = str(text).split()
            total_tokens += len(toks)
            counts.update(toks)

        max_vocab_entries = max(0, self.num_words - 2)
        sorted_tokens = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        kept = sorted_tokens[:max_vocab_entries]

        self.word_index = {self.PAD_TOKEN: 0, self.OOV_TOKEN: 1}
        for idx, (tok, _) in enumerate(kept, start=2):
            self.word_index[tok] = idx
        self.index_word = {idx: tok for tok, idx in self.word_index.items()}

        kept_token_occurrences = sum(c for _, c in kept)
        self.vocab_stats = {
            "vocab_limit": self.num_words,
            "actual_vocab_size": len(self.word_index),
            "total_unique_train_tokens": len(counts),
            "total_train_tokens": total_tokens,
            "kept_train_token_coverage": (
                float(kept_token_occurrences / total_tokens) if total_tokens else 0.0
            ),
        }
        return self

    def texts_to_sequences(self, texts) -> list[list[int]]:
        """Convert whitespace-tokenized cleaned texts to integer sequences."""
        sequences = []
        for text in texts:
            seq = [self.word_index.get(tok, self.oov_index) for tok in str(text).split()]
            if not seq:
                seq = [self.oov_index]
            sequences.append(seq)
        return sequences

    def texts_to_padded(self, texts, max_len: int = config.MAX_LEN) -> np.ndarray:
        """Convert texts to post-padded, post-truncated int32 numpy array."""
        seqs = self.texts_to_sequences(texts)
        arr = np.zeros((len(seqs), max_len), dtype=np.int32)
        for i, seq in enumerate(seqs):
            trunc = seq[:max_len]
            arr[i, : len(trunc)] = trunc
        return arr

    def oov_rate(self, texts) -> float:
        """Compute fraction of tokens mapped to <OOV> on a split."""
        total = 0
        oov = 0
        for text in texts:
            toks = str(text).split()
            total += len(toks)
            oov += sum(1 for tok in toks if tok not in self.word_index)
        return float(oov / total) if total else 0.0

    def to_json(self) -> str:
        payload = {
            "num_words": self.num_words,
            "pad_token": self.PAD_TOKEN,
            "oov_token": self.OOV_TOKEN,
            "word_index": self.word_index,
            "vocab_stats": self.vocab_stats,
        }
        return json.dumps(payload, indent=2)

    def save(self, path: Path = config.TOKENIZER_PATH) -> Path:
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = config.TOKENIZER_PATH) -> "TweetTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(num_words=payload["num_words"])
        tok.word_index = {k: int(v) for k, v in payload["word_index"].items()}
        tok.index_word = {v: k for k, v in tok.word_index.items()}
        tok.vocab_stats = payload.get("vocab_stats", {})
        return tok


def fit_tokenizer(train_texts) -> TweetTokenizer:
    tok = TweetTokenizer(num_words=config.VOCAB_SIZE).fit(train_texts)
    tok.save(config.TOKENIZER_PATH)
    return tok


def load_tokenizer() -> TweetTokenizer:
    return TweetTokenizer.load(config.TOKENIZER_PATH)


def texts_to_padded(tok: TweetTokenizer, texts, max_len: int = config.MAX_LEN) -> np.ndarray:
    return tok.texts_to_padded(texts, max_len=max_len)


# --------------------------------------------------------------------------
# 4. Global Deduplication & Stratified Splitting (70 / 15 / 15)
# --------------------------------------------------------------------------
def _length_stats(texts: pd.Series) -> dict:
    lengths = texts.str.split().str.len().to_numpy(dtype=np.float64)
    if len(lengths) == 0:
        return {}
    return {
        "mean": round(float(np.mean(lengths)), 2),
        "median": round(float(np.median(lengths)), 2),
        "std": round(float(np.std(lengths)), 2),
        "p90": round(float(np.percentile(lengths, 90)), 1),
        "p95": round(float(np.percentile(lengths, 95)), 1),
        "p99": round(float(np.percentile(lengths, 99)), 1),
        "max": int(np.max(lengths)),
        "pct_truncated_at_max_len": round(float(np.mean(lengths > config.MAX_LEN) * 100.0), 2),
    }


def _split_summary(df: pd.DataFrame) -> dict:
    counts = df["label"].value_counts().sort_index()
    class_counts = {config.LABEL_NAMES[i]: int(counts.get(i, 0)) for i in range(len(config.LABEL_NAMES))}
    n = len(df)
    class_pcts = {k: round(100.0 * v / n, 2) if n else 0.0 for k, v in class_counts.items()}
    vals = [v for v in class_counts.values() if v > 0]
    imbalance = round(float(max(vals) / min(vals)), 2) if vals else 0.0
    return {
        "final_rows": n,
        "class_counts": class_counts,
        "class_percentages": class_pcts,
        "imbalance_ratio_max_min": imbalance,
        "length_stats": _length_stats(df["text"]),
    }


def inspect_and_split(raw: dict) -> dict:
    """Pool TweetEval splits, clean, globally deduplicate, and create stratified 70/15/15 splits."""
    raw_stats = {}
    frames = []
    for split, df in raw.items():
        missing = int(df["text"].isna().sum() + (df["text"].astype(str).str.strip() == "").sum())
        dups = int(df.duplicated(subset="text").sum())
        raw_stats[split] = {
            "original_rows": int(len(df)),
            "missing_or_empty": missing,
            "exact_duplicates_within_file": dups,
        }
        tmp = df.copy()
        tmp["source_split"] = split
        frames.append(tmp)

    pooled = pd.concat(frames, ignore_index=True)
    total_raw_rows = int(len(pooled))
    raw_exact_duplicates = int(pooled.duplicated(subset="text").sum())

    pooled["raw_text"] = pooled["text"].astype(str)
    pooled["text"] = pooled["raw_text"].map(clean_text)
    empty_after_clean = int((pooled["text"].str.len() == 0).sum())
    pooled = pooled[pooled["text"].str.len() > 0].copy()

    # Check for texts that map to conflicting labels after cleaning
    label_nunique = pooled.groupby("text")["label"].nunique()
    conflicting_texts = set(label_nunique[label_nunique > 1].index)
    conflicting_rows = int(pooled["text"].isin(conflicting_texts).sum())
    if conflicting_texts:
        pooled = pooled[~pooled["text"].isin(conflicting_texts)].copy()

    before_dedup = len(pooled)
    pooled = pooled.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    cleaned_duplicates_removed = int(before_dedup - len(pooled))

    # Stratified 70% train / 15% val / 15% test split
    train_df, temp_df = train_test_split(
        pooled[["raw_text", "text", "label"]],
        test_size=(config.VAL_RATIO + config.TEST_RATIO),
        stratify=pooled["label"],
        random_state=config.SEED,
    )
    val_fraction_of_temp = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_fraction_of_temp),
        stratify=temp_df["label"],
        random_state=config.SEED,
    )

    clean = {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }

    # Strict zero-overlap leakage assertion
    train_set = set(clean["train"]["text"])
    val_set = set(clean["val"]["text"])
    test_set = set(clean["test"]["text"])
    overlap_tv = len(train_set & val_set)
    overlap_tt = len(train_set & test_set)
    overlap_vt = len(val_set & test_set)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, "Split leakage detected!"

    # Save frozen CSV splits
    clean["train"].to_csv(config.TRAIN_CSV, index=False)
    clean["val"].to_csv(config.VAL_CSV, index=False)
    clean["test"].to_csv(config.TEST_CSV, index=False)

    report = {
        "split_strategy": "pooled_global_dedup_stratified_70_15_15",
        "seed": config.SEED,
        "max_len": config.MAX_LEN,
        "raw_files": raw_stats,
        "pooling_and_deduplication": {
            "total_raw_rows": total_raw_rows,
            "raw_exact_duplicates_across_all": raw_exact_duplicates,
            "empty_after_cleaning": empty_after_clean,
            "conflicting_label_unique_texts": len(conflicting_texts),
            "conflicting_label_rows_removed": conflicting_rows,
            "cleaned_duplicates_removed": cleaned_duplicates_removed,
            "total_unique_clean_rows": int(len(pooled)),
        },
        "overlap_verification": {
            "train_val_overlap": overlap_tv,
            "train_test_overlap": overlap_tt,
            "val_test_overlap": overlap_vt,
        },
        "train": _split_summary(clean["train"]),
        "val": _split_summary(clean["val"]),
        "test": _split_summary(clean["test"]),
    }
    config.SPLIT_INFO_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return clean


def load_clean_splits() -> dict:
    """Load frozen stratified train/val/test clean DataFrames from disk."""
    paths = {"train": config.TRAIN_CSV, "val": config.VAL_CSV, "test": config.TEST_CSV}
    if not all(p.exists() for p in paths.values()):
        raw = load_raw()
        return inspect_and_split(raw)
    return {split: pd.read_csv(path, keep_default_na=False) for split, path in paths.items()}


def prepare_data(force_rebuild: bool = False) -> dict:
    """Build or load clean stratified splits, fit train-only tokenizer, and return padded arrays."""
    if force_rebuild or not all(
        p.exists() for p in (config.TRAIN_CSV, config.VAL_CSV, config.TEST_CSV, config.SPLIT_INFO_PATH)
    ):
        raw = load_raw()
        clean = inspect_and_split(raw)
    else:
        clean = load_clean_splits()

    tok = fit_tokenizer(clean["train"]["text"])

    # Update split_info.json with tokenizer & OOV statistics
    info = json.loads(config.SPLIT_INFO_PATH.read_text(encoding="utf-8"))
    info["vocab_stats"] = {
        **tok.vocab_stats,
        "oov_rate_train": round(tok.oov_rate(clean["train"]["text"]), 4),
        "oov_rate_val": round(tok.oov_rate(clean["val"]["text"]), 4),
        "oov_rate_test": round(tok.oov_rate(clean["test"]["text"]), 4),
    }
    config.SPLIT_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    data = {"tokenizer": tok, "frames": clean}
    for split, df in clean.items():
        data[f"X_{split}"] = texts_to_padded(tok, df["text"])
        data[f"y_{split}"] = df["label"].to_numpy(dtype="int64")
    return data


if __name__ == "__main__":
    d = prepare_data(force_rebuild=True)
    print(config.SPLIT_INFO_PATH.read_text(encoding="utf-8"))
    print("Shapes:", {k: v.shape for k, v in d.items() if k.startswith(("X_", "y_"))})
    print("Tokenizer saved to:", config.TOKENIZER_PATH)
