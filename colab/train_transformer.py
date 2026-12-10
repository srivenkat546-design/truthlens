"""Fine-tune a transformer (DistilBERT by default) as the headline / short-claim classifier.

Run this on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU):

    !pip install -q transformers safetensors
    !python colab/train_transformer.py

It uses exactly the same data and the same held-out test set as
train_headline_model.py, so the result can be compared directly with the
existing TF-IDF + SVM headline model.

What it writes (default: model/transformer_headline/):
    config.json, model.safetensors, tokenizer files   the fine-tuned model
    training_config.json     settings, library versions, hardware, calibration temperature
    evaluation_report.json   measured metrics, baseline comparison, LIAR external check
and model/transformer_headline.zip, ready to download and unzip into model/ on your laptop.

Nothing here invents numbers: every metric in evaluation_report.json is computed
from predictions on the held-out data during this run.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from train_headline_model import load_multi_domain_short_claims
from utils.constants import DATA_PATH, HEADLINE_PIPELINE_PATH, LABEL_FAKE, LABEL_REAL, MODEL_DIR
from utils.preprocessing import clean_text

DEFAULT_OUTPUT_DIR = MODEL_DIR / "transformer_headline"
LIAR_COLUMNS = 14
# LIAR "strict" view: only the clear ends of PolitiFact's six-point scale.
LIAR_STRICT = {"pants-fire": LABEL_FAKE, "false": LABEL_FAKE, "mostly-true": LABEL_REAL, "true": LABEL_REAL}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="distilbert-base-uncased", help="Hugging Face model name or local folder")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--max-length", type=int, default=64, help="tokens per headline/claim")
    ap.add_argument("--val-fraction", type=float, default=0.1, help="share of the training split used for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=DATA_PATH.parent)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--max-train-samples", type=int, default=0, help="use only N training rows (quick trial run)")
    ap.add_argument("--max-test-samples", type=int, default=0, help="use only N test rows (quick trial run)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-zip", action="store_true", help="do not create the downloadable zip")
    return ap.parse_args(argv)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str):
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no GPU is available. In Colab: Runtime > Change runtime type > GPU.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def hardware_summary(device) -> dict:
    import torch

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    return info


def load_splits(data_dir: Path, val_fraction: float, seed: int):
    """Same dataset and same first StratifiedGroupKFold fold as train_headline_model.py."""
    df = load_multi_domain_short_claims(Path(data_dir))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(df["text"], df["label"], groups=df["text"]))
    train_df, test_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    # Texts are unique after deduplication, so a plain stratified split cannot leak.
    train_df, val_df = train_test_split(
        train_df, test_size=val_fraction, stratify=train_df["label"], random_state=seed
    )
    return df, train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df


def load_liar_strict(data_dir: Path):
    """LIAR test split, clear-true vs clear-false statements only. Returns None if the files are absent."""
    path = Path(data_dir) / "liar" / "test.tsv"
    if not path.exists():
        return None
    import csv

    raw = pd.read_csv(path, sep="\t", header=None, quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    if raw.shape[1] != LIAR_COLUMNS:
        return None
    out = pd.DataFrame({"text": raw[2].map(clean_text), "label": raw[1].map(LIAR_STRICT)})
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.split().str.len() >= 4]
    out["label"] = out["label"].astype(int)
    return out.reset_index(drop=True)


def make_batches(texts, labels, tokenizer, max_length: int, batch_size: int, shuffle: bool, seed: int):
    """Yield tokenised batches. Sorting by length inside chunks keeps padding small."""
    order = np.arange(len(texts))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer(
            [texts[i] for i in idx], truncation=True, max_length=max_length, padding=True, return_tensors="pt"
        )
        yield enc, (None if labels is None else [labels[i] for i in idx]), idx


def predict_logits(model, tokenizer, texts, max_length: int, batch_size: int, device) -> np.ndarray:
    import torch

    model.eval()
    out = np.zeros((len(texts), 2), dtype=np.float32)
    with torch.no_grad():
        for enc, _, idx in make_batches(texts, None, tokenizer, max_length, batch_size, False, 0):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(**enc).logits
            out[idx] = logits.float().cpu().numpy()
    return out


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Temperature scaling: one number, fitted on validation data, that makes probabilities better calibrated."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 5.0, 91):
        p = softmax(val_logits, t)[np.arange(len(val_labels)), val_labels]
        nll = float(-np.log(np.clip(p, 1e-12, 1.0)).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 3)


def binary_metrics(y_true, prob_fake) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob_fake) >= 0.5).astype(int)
    metrics = {
        "count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "brier_score": float(brier_score_loss(y_true, prob_fake)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).tolist(),
    }
    metrics["roc_auc"] = float(roc_auc_score(y_true, prob_fake)) if len(set(y_true.tolist())) == 2 else None
    return metrics


def baseline_prob_fake(texts):
    """Scores from the existing TF-IDF + SVM headline model, if its file is present."""
    if not Path(HEADLINE_PIPELINE_PATH).exists():
        return None
    import joblib

    try:
        pipeline = joblib.load(HEADLINE_PIPELINE_PATH)
        probs = pipeline.predict_proba(list(texts))
        return probs[:, list(pipeline.classes_).index(LABEL_FAKE)]
    except Exception as exc:  # usually a scikit-learn version different from the one that saved the file
        print(f"NOTE: could not score the existing TF-IDF model here ({type(exc).__name__}: {exc}). "
              "The comparison is left empty; the transformer results are unaffected.", flush=True)
        return None


def train(args) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = pick_device(args.device)
    hardware = hardware_summary(device)
    print("Hardware:", json.dumps(hardware), flush=True)
    if device.type != "cuda":
        print("WARNING: no GPU in use. Training on CPU is very slow; use --max-train-samples for a trial run.", flush=True)

    df, train_df, val_df, test_df = load_splits(args.data_dir, args.val_fraction, args.seed)
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=args.seed)
        val_df = val_df.sample(n=min(max(200, args.max_train_samples // 5), len(val_df)), random_state=args.seed)
    if args.max_test_samples:
        test_df = test_df.sample(n=min(args.max_test_samples, len(test_df)), random_state=args.seed)
    train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
    print(f"Rows -> train {len(train_df):,} | validation {len(val_df):,} | test {len(test_df):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={LABEL_REAL: "real", LABEL_FAKE: "fake"},
        label2id={"real": LABEL_REAL, "fake": LABEL_FAKE},
    ).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr)
    steps_per_epoch = math.ceil(len(train_df) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    train_texts, train_labels = train_df["text"].tolist(), train_df["label"].tolist()
    val_texts, val_labels = val_df["text"].tolist(), val_df["label"].to_numpy()
    history, best_val_acc, best_state = [], -1.0, None
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for step, (enc, labels, _) in enumerate(
            make_batches(train_texts, train_labels, tokenizer, args.max_length, args.batch_size, True, args.seed + epoch), 1
        ):
            enc = {k: v.to(device) for k, v in enc.items()}
            target = torch.tensor(labels, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = model(**enc, labels=target).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(labels)
            seen += len(labels)
            if step % 200 == 0 or step == steps_per_epoch:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} train loss {running / seen:.4f}", flush=True)

        val_logits = predict_logits(model, tokenizer, val_texts, args.max_length, args.batch_size * 2, device)
        val_acc = float(accuracy_score(val_labels, val_logits.argmax(axis=1)))
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), "validation_accuracy": val_acc})
        print(f"Epoch {epoch}: train loss {running / max(seen, 1):.4f} | validation accuracy {val_acc:.4f}", flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    train_seconds = round(time.time() - started, 1)

    # Calibration temperature from validation data only, then one final pass on the untouched test set.
    val_logits = predict_logits(model, tokenizer, val_texts, args.max_length, args.batch_size * 2, device)
    temperature = fit_temperature(val_logits, val_labels)
    test_texts, test_labels = test_df["text"].tolist(), test_df["label"].to_numpy()
    test_prob_fake = softmax(
        predict_logits(model, tokenizer, test_texts, args.max_length, args.batch_size * 2, device), temperature
    )[:, LABEL_FAKE]
    test_metrics = binary_metrics(test_labels, test_prob_fake)
    print("TEST (held-out):", json.dumps({k: v for k, v in test_metrics.items() if k != "confusion_matrix"}), flush=True)

    per_source = {}
    pred = (test_prob_fake >= 0.5).astype(int)
    for src in test_df["source"].unique():
        mask = (test_df["source"] == src).to_numpy()
        per_source[src] = {"count": int(mask.sum()), "accuracy": float(accuracy_score(test_labels[mask], pred[mask]))}

    baseline = None
    base_prob = baseline_prob_fake(test_texts)
    if base_prob is not None:
        baseline = binary_metrics(test_labels, base_prob)
        print(f"Existing TF-IDF + SVM model on the same test rows: accuracy {baseline['accuracy']:.4f}", flush=True)

    liar_block = None
    liar = load_liar_strict(args.data_dir)
    if liar is not None and len(liar):
        liar_texts, liar_labels = liar["text"].tolist(), liar["label"].to_numpy()
        liar_prob = softmax(
            predict_logits(model, tokenizer, liar_texts, args.max_length, args.batch_size * 2, device), temperature
        )[:, LABEL_FAKE]
        liar_block = {
            "description": "LIAR test split, clear-true vs clear-false PolitiFact statements. Never used for training.",
            "transformer": binary_metrics(liar_labels, liar_prob),
        }
        liar_base = baseline_prob_fake(liar_texts)
        if liar_base is not None:
            liar_block["existing_tfidf_svm"] = binary_metrics(liar_labels, liar_base)
        print(f"LIAR external check (not trained on): accuracy {liar_block['transformer']['accuracy']:.4f}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    training_config = {
        "base_model": str(args.model),
        "task": "headline_and_short_claim",
        "label_mapping": {str(LABEL_REAL): "Real News", str(LABEL_FAKE): "Fake News"},
        "input_preprocessing": "utils.preprocessing.clean_text (same as the TF-IDF models)",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "seed": args.seed,
        "calibration_temperature": temperature,
        "max_train_samples": args.max_train_samples or None,
        "max_test_samples": args.max_test_samples or None,
        "training_seconds": train_seconds,
        "hardware": hardware,
        "library_versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "history": history,
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": f"Fine-tuned {args.model}",
        "trial_run": bool(args.max_train_samples or args.max_test_samples),
        "total_records": int(len(df)),
        "train_records": int(len(train_df)),
        "validation_records": int(len(val_df)),
        "test_records": int(len(test_df)),
        "sources": df["source"].value_counts().to_dict(),
        "best_validation_accuracy": best_val_acc,
        **{k: test_metrics[k] for k in ("accuracy", "macro_f1", "roc_auc", "brier_score", "confusion_matrix")},
        "per_source_holdout": per_source,
        "existing_tfidf_svm_same_test_rows": baseline,
        "external_liar_check": liar_block,
        "hardware": hardware,
        "training_seconds": train_seconds,
    }
    (out_dir / "training_config.json").write_text(json.dumps(training_config, indent=2), encoding="utf-8")
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model and reports to {out_dir}", flush=True)

    if not args.no_zip:
        archive = shutil.make_archive(str(out_dir), "zip", root_dir=out_dir.parent, base_dir=out_dir.name)
        print(f"Download this file and unzip it into your project's model/ folder: {archive}", flush=True)
    return report


if __name__ == "__main__":
    train(parse_args())
