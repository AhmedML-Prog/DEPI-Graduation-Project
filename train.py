"""Train SimpleRNN and LSTM in PyTorch (CUDA GPU when available) with validation selection.

Usage:  python train.py
"""
import copy
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

import config
import preprocess

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    sys.exit("PyTorch is missing. Run: pip install -r requirements.txt")


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_info(device: torch.device | None = None) -> dict:
    """Return structured compute device metadata."""
    dev = device or get_device()
    is_cuda = dev.type == "cuda"
    return {
        "framework": "PyTorch",
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "CPU",
        "cuda_version": torch.version.cuda if is_cuda else None,
        "pytorch_version": torch.__version__,
    }


def set_seed(seed: int = config.SEED):
    """Set Python, NumPy, and PyTorch (CPU & CUDA) random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SentimentClassifier(nn.Module):
    """Controlled sequence classifier differing only in the recurrent layer."""

    def __init__(
        self,
        kind: str,
        vocab_size: int = config.VOCAB_SIZE,
        embed_dim: int = config.EMBED_DIM,
        rnn_units: int = config.RNN_UNITS,
        dense_units: int = config.DENSE_UNITS,
        dropout: float = config.DROPOUT,
        num_classes: int = len(config.LABEL_NAMES),
    ):
        super().__init__()
        if kind not in ("rnn", "lstm"):
            raise ValueError("kind must be 'rnn' or 'lstm'")

        self.kind = kind
        self.arch_kwargs = {
            "vocab_size": int(vocab_size),
            "embed_dim": int(embed_dim),
            "rnn_units": int(rnn_units),
            "dense_units": int(dense_units),
            "dropout": float(dropout),
            "num_classes": int(num_classes),
        }

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if kind == "rnn":
            self.recurrent = nn.RNN(embed_dim, rnn_units, batch_first=True)
        else:
            self.recurrent = nn.LSTM(embed_dim, rnn_units, batch_first=True)
        self.dropout_1 = nn.Dropout(dropout)
        self.dense_hidden = nn.Linear(rnn_units, dense_units)
        self.relu = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout)
        self.output = nn.Linear(dense_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False
        )
        if self.kind == "lstm":
            _, (h_n, _) = self.recurrent(packed)
        else:
            _, h_n = self.recurrent(packed)
        h = h_n[-1]
        h = self.dropout_1(h)
        h = self.relu(self.dense_hidden(h))
        h = self.dropout_2(h)
        return self.output(h)


def build_model(
    kind: str,
    rnn_units: int = config.RNN_UNITS,
    dropout: float = config.DROPOUT,
    learning_rate: float = config.LEARNING_RATE,  # accepted for shared config calls
) -> SentimentClassifier:
    """Build identical PyTorch classifier architectures differing only in the recurrent layer."""
    del learning_rate
    return SentimentClassifier(
        kind=kind,
        vocab_size=config.VOCAB_SIZE,
        embed_dim=config.EMBED_DIM,
        rnn_units=rnn_units,
        dense_units=config.DENSE_UNITS,
        dropout=dropout,
        num_classes=len(config.LABEL_NAMES),
    )


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def layer_param_breakdown(model: SentimentClassifier) -> list[dict]:
    """Extract per-layer parameter counts and output shapes."""
    kw = model.arch_kwargs
    rec_name = "simple_rnn" if model.kind == "rnn" else "lstm"
    rec_type = "RNN" if model.kind == "rnn" else "LSTM"
    return [
        {
            "name": "embedding",
            "type": "Embedding",
            "output_shape": f"(None, {config.MAX_LEN}, {kw['embed_dim']})",
            "params": count_params(model.embedding),
        },
        {
            "name": rec_name,
            "type": rec_type,
            "output_shape": f"(None, {kw['rnn_units']})",
            "params": count_params(model.recurrent),
        },
        {
            "name": "dropout_1",
            "type": "Dropout",
            "output_shape": f"(None, {kw['rnn_units']})",
            "params": 0,
        },
        {
            "name": "dense_hidden",
            "type": "Linear",
            "output_shape": f"(None, {kw['dense_units']})",
            "params": count_params(model.dense_hidden),
        },
        {
            "name": "dropout_2",
            "type": "Dropout",
            "output_shape": f"(None, {kw['dense_units']})",
            "params": 0,
        },
        {
            "name": "output",
            "type": "Linear",
            "output_shape": f"(None, {kw['num_classes']})",
            "params": count_params(model.output),
        },
    ]


def model_summary_str(model: SentimentClassifier) -> str:
    """Return a readable layer-by-layer architecture and parameter summary."""
    rows = layer_param_breakdown(model)
    lines = [
        f"Model: '{model.kind}' (PyTorch)",
        f"{'Layer (Type)':<26} {'Output Shape':<18} {'Param #':>10}",
        "-" * 56,
    ]
    for r in rows:
        label = f"{r['name']} ({r['type']})"
        lines.append(f"{label:<26} {r['output_shape']:<18} {r['params']:>10,}")
    lines.append("-" * 56)
    lines.append(f"Total trainable params: {count_params(model):,}")
    return "\n".join(lines)


def save_checkpoint(model: SentimentClassifier, path: Path, meta: dict | None = None):
    torch.save(
        {
            "kind": model.kind,
            "arch_kwargs": model.arch_kwargs,
            "state_dict": model.state_dict(),
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device | None = None) -> SentimentClassifier:
    dev = device or get_device()
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    model = SentimentClassifier(kind=ckpt["kind"], **ckpt["arch_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model


@torch.no_grad()
def predict_probs(
    model: SentimentClassifier,
    X_np: np.ndarray,
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference on CPU or CUDA GPU and return softmax probabilities."""
    dev = device or next(model.parameters()).device
    model.eval()
    X_tensor = torch.as_tensor(X_np, dtype=torch.long)
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=False)
    chunks = []
    for (xb,) in loader:
        xb = xb.to(dev, non_blocking=(dev.type == "cuda"))
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        chunks.append(probs)
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, len(config.LABEL_NAMES)))


def compute_balanced_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute inverse-frequency balanced class weights strictly from training labels."""
    classes = np.array(list(range(len(config.LABEL_NAMES))), dtype="int64")
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


@torch.no_grad()
def _evaluate_loader(
    model: SentimentClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_preds, all_targets = [], []
    use_non_blocking = device.type == "cuda"

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=use_non_blocking)
        yb = yb.to(device, non_blocking=use_non_blocking)
        logits = model(xb)
        loss = criterion(logits, yb)
        bs = yb.size(0)
        total_loss += float(loss.item()) * bs
        total_count += bs
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(yb.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    avg_loss = total_loss / max(1, total_count)
    acc = float(np.mean(y_pred == y_true))
    return avg_loss, acc, y_true, y_pred


def train_one(
    kind: str,
    data: dict,
    candidate: dict | None = None,
    save_path: Path | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """Train a single PyTorch model under a fixed seed on CUDA GPU (or CPU) and return history."""
    if candidate is None:
        candidate = {
            "name": "default",
            "rnn_units": config.RNN_UNITS,
            "dropout": config.DROPOUT,
            "learning_rate": config.LEARNING_RATE,
            "use_class_weight": False,
        }

    dev = device or get_device()
    set_seed(config.SEED)

    model = build_model(
        kind=kind,
        rnn_units=candidate["rnn_units"],
        dropout=candidate["dropout"],
        learning_rate=candidate["learning_rate"],
    ).to(dev)

    if verbose:
        print(model_summary_str(model))

    class_weight = (
        compute_balanced_class_weights(data["y_train"])
        if candidate.get("use_class_weight", False)
        else None
    )
    if class_weight is not None:
        w_tensor = torch.tensor(
            [class_weight[i] for i in range(len(config.LABEL_NAMES))],
            dtype=torch.float32,
            device=dev,
        )
        criterion = nn.CrossEntropyLoss(weight=w_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=candidate["learning_rate"])

    pin = dev.type == "cuda"
    train_ds = TensorDataset(
        torch.as_tensor(data["X_train"], dtype=torch.long),
        torch.as_tensor(data["y_train"], dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.as_tensor(data["X_val"], dtype=torch.long),
        torch.as_tensor(data["y_val"], dtype=torch.long),
    )
    gen = torch.Generator().manual_seed(config.SEED)
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True, generator=gen, pin_memory=pin
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, pin_memory=pin)

    history = {
        "loss": [],
        "accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision_macro": [],
        "val_recall_macro": [],
        "val_f1_macro": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    total_t0 = time.perf_counter()

    for epoch in range(1, config.EPOCHS + 1):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_t0 = time.perf_counter()

        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb = xb.to(dev, non_blocking=pin)
            yb = yb.to(dev, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIPNORM)
            optimizer.step()

            bs = yb.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += bs

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        val_loss, val_acc, y_val_true, y_val_pred = _evaluate_loader(
            model, val_loader, criterion, dev
        )
        val_prec, val_rec, val_f1, _ = precision_recall_fscore_support(
            y_val_true, y_val_pred, average="macro", zero_division=0
        )

        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - ep_t0

        history["loss"].append(float(tr_loss))
        history["accuracy"].append(float(tr_acc))
        history["val_loss"].append(float(val_loss))
        history["val_accuracy"].append(float(val_acc))
        history["val_precision_macro"].append(float(val_prec))
        history["val_recall_macro"].append(float(val_rec))
        history["val_f1_macro"].append(float(val_f1))
        history["epoch_time_sec"].append(float(ep_sec))

        if verbose:
            print(
                f"Epoch {epoch:2d}/{config.EPOCHS} - {ep_sec:.2f}s - "
                f"loss: {tr_loss:.4f} - acc: {tr_acc:.4f} - "
                f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - "
                f"val_f1_macro: {val_f1:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (restoring best weights).")
                break

    if dev.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - total_t0

    model.load_state_dict(best_state)
    if save_path is not None:
        save_checkpoint(model, save_path, meta={"candidate": candidate["name"]})

    best_idx = int(np.argmin(history["val_loss"]))
    epochs_run = len(history["loss"])

    return {
        "candidate": candidate["name"],
        "device": str(dev),
        "history": history,
        "training_time_sec": float(seconds),
        "sec_per_epoch": float(seconds / epochs_run) if epochs_run else 0.0,
        "epochs_run": epochs_run,
        "best_epoch": best_idx + 1,
        "best_val_loss": float(history["val_loss"][best_idx]),
        "best_val_accuracy": float(history["val_accuracy"][best_idx]),
        "best_val_f1_macro": float(history["val_f1_macro"][best_idx]),
        "max_val_f1_macro": float(max(history["val_f1_macro"])),
        "train_acc_at_best_epoch": float(history["accuracy"][best_idx]),
        "generalization_gap_acc": float(
            history["accuracy"][best_idx] - history["val_accuracy"][best_idx]
        ),
        "total_params": count_params(model),
        "recurrent_params": count_params(model.recurrent),
        "layer_params": layer_param_breakdown(model),
        "class_weight": class_weight,
    }


def main():
    dev = get_device()
    dev_meta = device_info(dev)
    print(
        f"Using device: {dev_meta['device']} ({dev_meta['gpu_name']}, "
        f"PyTorch {dev_meta['pytorch_version']}, CUDA {dev_meta['cuda_version']})"
    )

    set_seed(config.SEED)
    data = preprocess.prepare_data()
    print("Dataset shapes:", {k: v.shape for k, v in data.items() if k.startswith(("X_", "y_"))})

    tuning_records = []
    temp_paths = []
    candidate_results = {}

    for cand in config.VALIDATION_CANDIDATES:
        print(f"\n================ Validation Candidate: {cand['name']} ================")
        cand_res = {}
        for kind in ("rnn", "lstm"):
            print(f"\n--- Training {kind.upper()} ({cand['name']}) ---")
            tmp_path = config.MODELS_DIR / f"_cand_{cand['name']}_{kind}.pt"
            temp_paths.append(tmp_path)
            cand_res[kind] = train_one(
                kind, data, candidate=cand, save_path=tmp_path, device=dev, verbose=True
            )

        mean_val_f1 = 0.5 * (
            cand_res["rnn"]["best_val_f1_macro"] + cand_res["lstm"]["best_val_f1_macro"]
        )
        mean_val_acc = 0.5 * (
            cand_res["rnn"]["best_val_accuracy"] + cand_res["lstm"]["best_val_accuracy"]
        )
        tuning_records.append(
            {
                "name": cand["name"],
                "rnn_units": cand["rnn_units"],
                "dropout": cand["dropout"],
                "learning_rate": cand["learning_rate"],
                "use_class_weight": cand["use_class_weight"],
                "rnn_best_val_loss": round(cand_res["rnn"]["best_val_loss"], 4),
                "rnn_best_val_acc": round(cand_res["rnn"]["best_val_accuracy"], 4),
                "rnn_best_val_f1": round(cand_res["rnn"]["best_val_f1_macro"], 4),
                "rnn_epochs": cand_res["rnn"]["epochs_run"],
                "lstm_best_val_loss": round(cand_res["lstm"]["best_val_loss"], 4),
                "lstm_best_val_acc": round(cand_res["lstm"]["best_val_accuracy"], 4),
                "lstm_best_val_f1": round(cand_res["lstm"]["best_val_f1_macro"], 4),
                "lstm_epochs": cand_res["lstm"]["epochs_run"],
                "mean_val_f1_macro": round(mean_val_f1, 4),
                "mean_val_accuracy": round(mean_val_acc, 4),
            }
        )
        candidate_results[cand["name"]] = cand_res

    best_record = max(tuning_records, key=lambda r: (r["mean_val_f1_macro"], r["mean_val_accuracy"]))
    winner_name = best_record["name"]
    winner_cand = next(c for c in config.VALIDATION_CANDIDATES if c["name"] == winner_name)
    print(
        f"\n>>> Selected shared configuration on validation: {winner_name} "
        f"(mean val macro-F1 = {best_record['mean_val_f1_macro']:.4f})"
    )

    for kind in ("rnn", "lstm"):
        src = config.MODELS_DIR / f"_cand_{winner_name}_{kind}.pt"
        dst = config.MODELS_DIR / f"{kind}_model.pt"
        shutil.copy2(src, dst)
        legacy_keras = config.MODELS_DIR / f"{kind}_model.keras"
        if legacy_keras.exists():
            legacy_keras.unlink()
    for p in temp_paths:
        if p.exists():
            p.unlink()

    config.VAL_TUNING_PATH.write_text(
        json.dumps(
            {
                "selection_criterion": "mean_val_f1_macro_across_rnn_and_lstm",
                "selected_candidate": winner_name,
                "candidates": tuning_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    config.CONFIG_JSON_PATH.write_text(
        json.dumps(
            {
                **dev_meta,
                "seed": config.SEED,
                "split_strategy": "pooled_global_dedup_stratified_70_15_15",
                "vocab_size": config.VOCAB_SIZE,
                "max_len": config.MAX_LEN,
                "embed_dim": config.EMBED_DIM,
                "rnn_units": winner_cand["rnn_units"],
                "dense_units": config.DENSE_UNITS,
                "dropout": winner_cand["dropout"],
                "batch_size": config.BATCH_SIZE,
                "epochs": config.EPOCHS,
                "learning_rate": winner_cand["learning_rate"],
                "grad_clipnorm": config.GRAD_CLIPNORM,
                "patience": config.PATIENCE,
                "use_class_weight": winner_cand["use_class_weight"],
                "selected_candidate": winner_name,
                "labels": config.LABEL_NAMES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    config.HISTORY_PATH.write_text(
        json.dumps(candidate_results[winner_name], indent=2),
        encoding="utf-8",
    )
    print("\nTraining complete. Next run: python evaluate.py")


if __name__ == "__main__":
    main()
