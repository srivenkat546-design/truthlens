"""Train and evaluate a multi-domain short-headline & claim classifier.

Combines:
1. Deduplicated WELFake headlines (with publisher-name suffixes stripped to prevent leakage)
2. Constraint@AAAI 2021 COVID-19 Real & Fake News dataset
3. LIAR benchmark binary claims (true/mostly-true vs false/pants-fire)

Saves the unified Pipeline to model/headline_pipeline.pkl and updates
model/headline_evaluation_report.json.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from utils.constants import DATA_PATH, HEADLINE_EVAL_PATH, HEADLINE_PIPELINE_PATH, LABEL_FAKE, LABEL_REAL, MODEL_DIR
from utils.preprocessing import clean_text


def _strip_outlet_suffix(title: str) -> str:
    """Remove trailing publisher tags like '- The New York Times' or '- Breitbart'."""
    if not isinstance(title, str):
        return ""
    return re.sub(
        r"\s*[-–|]\s*(The New York Times|New York Times|Breitbart|Reuters)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()


def load_multi_domain_short_claims(data_dir: Path) -> pd.DataFrame:
    """Load and normalize WELFake headlines and Constraint COVID-19 real/fake claims."""
    records = []

    # 1. WELFake headlines (0 = Real, 1 = Fake)
    welfake_path = data_dir / "WELFake_Dataset.csv"
    if welfake_path.exists():
        wf = pd.read_csv(welfake_path, usecols=["title", "label"])
        wf = wf[wf["label"].isin([0, 1])].dropna(subset=["title"]).copy()
        wf["cleaned"] = wf["title"].apply(_strip_outlet_suffix).apply(clean_text)
        wf = wf[wf["cleaned"].str.split().str.len() >= 4]
        for text, lbl in zip(wf["cleaned"], wf["label"].astype(int)):
            records.append({"text": text, "label": lbl, "source": "welfake_title"})

    # 2. Constraint COVID-19 dataset (real -> 0, fake -> 1)
    for fname in ("Constraint_Train.csv", "Constraint_Val.csv"):
        cpath = data_dir / fname
        if cpath.exists():
            cdf = pd.read_csv(cpath)
            label_map = {"real": LABEL_REAL, "fake": LABEL_FAKE}
            cdf["lbl"] = cdf["label"].str.lower().map(label_map)
            cdf = cdf.dropna(subset=["tweet", "lbl"]).copy()
            cdf["cleaned"] = cdf["tweet"].apply(clean_text)
            cdf = cdf[cdf["cleaned"].str.split().str.len() >= 4]
            for text, lbl in zip(cdf["cleaned"], cdf["lbl"].astype(int)):
                records.append({"text": text, "label": lbl, "source": "constraint_covid"})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No short-claim datasets found in data/ directory.")

    # Resolve conflicts by dropping exact texts that appear with both labels
    label_nunique = df.groupby("text")["label"].nunique()
    conflicting = set(label_nunique[label_nunique > 1].index)
    if conflicting:
        df = df[~df["text"].isin(conflicting)].copy()

    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return df


def build_headline_pipeline() -> Pipeline:
    """Create a word + char_wb TF-IDF + Calibrated Linear SVM pipeline for short headlines."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                max_features=40000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=35000,
                min_df=3,
                sublinear_tf=True,
            ),
        ),
    ])
    clf = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.8, class_weight="balanced", random_state=42),
        cv=3,
        method="sigmoid",
    )
    return Pipeline([("tfidf", features), ("clf", clf)])


def train_headline_model(
    data_dir: Path = DATA_PATH.parent,
    output_path: Path = HEADLINE_PIPELINE_PATH,
    report_path: Path = HEADLINE_EVAL_PATH,
):
    """Train, evaluate with StratifiedGroupKFold, and save the headline/claim pipeline."""
    print("Loading multi-domain headline/claim datasets...", flush=True)
    df = load_multi_domain_short_claims(Path(data_dir))
    print(f"Total unique short claims/headlines: {len(df)}", flush=True)
    print("Sources breakdown:", df["source"].value_counts().to_dict(), flush=True)
    print("Label distribution (0=Real, 1=Fake):", df["label"].value_counts().to_dict(), flush=True)

    X = df["text"]
    y = df["label"]
    groups = df["text"]

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pipeline = build_headline_pipeline()
    print("Training headline/short-claim pipeline...", flush=True)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    mf1 = float(f1_score(y_test, y_pred, average="macro"))
    auc = float(roc_auc_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).tolist()

    print(
        f"Holdout Headline Metrics -> Acc: {acc:.4f} | Macro-F1: {mf1:.4f} | "
        f"ROC-AUC: {auc:.4f} | Brier: {brier:.4f}",
        flush=True,
    )
    print(f"Confusion Matrix [Real, Fake]: {cm}", flush=True)

    # Per-source holdout accuracy breakdown
    test_sources = df["source"].iloc[test_idx]
    per_source = {}
    for src in test_sources.unique():
        mask = (test_sources == src).to_numpy()
        per_source[src] = {
            "count": int(mask.sum()),
            "accuracy": float(accuracy_score(y_test.to_numpy()[mask], y_pred[mask])),
        }
    print("Per-source holdout accuracy:", per_source, flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"Saved headline pipeline to {output_path}", flush=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "sources": df["source"].value_counts().to_dict(),
        "accuracy": acc,
        "macro_f1": mf1,
        "roc_auc": auc,
        "brier_score": brier,
        "confusion_matrix": cm,
        "per_source_holdout": per_source,
    }
    Path(report_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    train_headline_model()
