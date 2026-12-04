"""Central configuration: paths, split settings, hyperparameters, and validation candidates.

Both SimpleRNN and LSTM share identical data partitions, vocabulary, embedding
dimension, sequence length, seed, and optimizer settings so the comparison
isolates the recurrent layer.
"""
from pathlib import Path

# ---------- Portable paths (relative to this file) ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
for _d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- Dataset: TweetEval (sentiment), English ----------
BASE_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/"
SPLIT_FILES = {
    "train": ("train_text.txt", "train_labels.txt"),
    "val": ("val_text.txt", "val_labels.txt"),
    "test": ("test_text.txt", "test_labels.txt"),
}
LABEL_NAMES = ["negative", "neutral", "positive"]

# ---------- Frozen clean stratified splits ----------
TRAIN_CSV = DATA_DIR / "train_clean.csv"
VAL_CSV = DATA_DIR / "val_clean.csv"
TEST_CSV = DATA_DIR / "test_clean.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------- Reproducibility ----------
SEED = 42

# ---------- Shared hyperparameters (identical for both models) ----------
VOCAB_SIZE = 10000      # top tokens kept (tokenizer fitted on train only)
MAX_LEN = 48            # accommodates ! / ? tokens and covers >99% of tweets
EMBED_DIM = 64
RNN_UNITS = 64          # default hidden size; final choice selected on validation
DENSE_UNITS = 32
DROPOUT = 0.4
BATCH_SIZE = 128
EPOCHS = 15             # EarlyStopping typically stops earlier
LEARNING_RATE = 1e-3
GRAD_CLIPNORM = 1.0
PATIENCE = 3            # early stopping on validation loss

# ---------- Controlled validation selection candidates ----------
VALIDATION_CANDIDATES = [
    {
        "name": "u64_unweighted",
        "rnn_units": 64,
        "dropout": 0.4,
        "learning_rate": 1e-3,
        "use_class_weight": False,
    },
    {
        "name": "u64_balanced",
        "rnn_units": 64,
        "dropout": 0.4,
        "learning_rate": 1e-3,
        "use_class_weight": True,
    },
    {
        "name": "u128_balanced",
        "rnn_units": 128,
        "dropout": 0.4,
        "learning_rate": 1e-3,
        "use_class_weight": True,
    },
]

# ---------- Output & artifact paths ----------
TOKENIZER_PATH = MODELS_DIR / "tokenizer.json"
CONFIG_JSON_PATH = MODELS_DIR / "run_config.json"
VAL_TUNING_PATH = OUTPUTS_DIR / "val_tuning.json"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
HISTORY_PATH = OUTPUTS_DIR / "history.json"
SPLIT_INFO_PATH = OUTPUTS_DIR / "split_info.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
REPORT_PATH = OUTPUTS_DIR / "report.md"
