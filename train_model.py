"""Reproducible ML training, evaluation, and model comparison script for TruthLens.

Evaluates Logistic Regression, Multinomial Naive Bayes, and Calibrated Linear SVM
using near-duplicate-aware StratifiedGroupKFold on the WELFake dataset.
Saves the selected unified Scikit-learn Pipeline to model/fake_news_pipeline.pkl
and evaluation metrics to model/evaluation_report.json.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from utils.constants import (
    DATA_PATH,
    EVALUATION_REPORT_PATH,
    LABEL_FAKE,
    LABEL_NAMES,
    LABEL_REAL,
    MODEL_DIR,
    PIPELINE_PATH,
)
from utils.preprocessing import preprocess_data


def build_tfidf_vectorizer():
    """Create the TF-IDF vectorizer configuration."""
    return TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def build_candidate_classifiers():
    """Return candidate classifiers to pair with TF-IDF inside a Pipeline."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(random_state=42),
            cv=3,
            method="sigmoid",
        ),
    }


def compute_split_metrics(name, y_true, y_pred, y_prob_fake):
    """Compute comprehensive classification and calibration metrics on a split."""
    cm = confusion_matrix(y_true, y_pred, labels=[LABEL_REAL, LABEL_FAKE])
    report = classification_report(
        y_true,
        y_pred,
        labels=[LABEL_REAL, LABEL_FAKE],
        target_names=[LABEL_NAMES[LABEL_REAL], LABEL_NAMES[LABEL_FAKE]],
        output_dict=True,
    )

    return {
        "model_name": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro")),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "fake_precision": float(report[LABEL_NAMES[LABEL_FAKE]]["precision"]),
        "fake_recall": float(report[LABEL_NAMES[LABEL_FAKE]]["recall"]),
        "fake_f1": float(report[LABEL_NAMES[LABEL_FAKE]]["f1-score"]),
        "real_precision": float(report[LABEL_NAMES[LABEL_REAL]]["precision"]),
        "real_recall": float(report[LABEL_NAMES[LABEL_REAL]]["recall"]),
        "real_f1": float(report[LABEL_NAMES[LABEL_REAL]]["f1-score"]),
        "roc_auc": float(roc_auc_score(y_true, y_prob_fake)),
        "brier_score": float(brier_score_loss(y_true, y_prob_fake)),
        "confusion_matrix": cm.tolist(),
    }


def collect_misclassified_examples(X_test, y_test, y_pred, y_prob_fake, limit=8):
    """Collect highest-confidence misclassified examples for error analysis."""
    errors = []
    for idx, (text, true_lbl, pred_lbl, prob_fake) in enumerate(
        zip(X_test, y_test, y_pred, y_prob_fake)
    ):
        if true_lbl != pred_lbl:
            confidence = float(prob_fake if pred_lbl == LABEL_FAKE else 1.0 - prob_fake)
            errors.append(
                {
                    "test_position": idx,
                    "true_label": int(true_lbl),
                    "true_name": LABEL_NAMES[int(true_lbl)],
                    "predicted_label": int(pred_lbl),
                    "predicted_name": LABEL_NAMES[int(pred_lbl)],
                    "confidence": confidence,
                    "word_count": len(text.split()),
                    "text_preview": text[:220],
                }
            )
    errors.sort(key=lambda item: item["confidence"], reverse=True)
    return errors[:limit]


def select_best_model(comparison_results):
    """Select the final model balancing Macro-F1, CV Macro-F1, and Brier calibration."""
    def selection_score(entry):
        return (
            0.5 * entry["macro_f1"]
            + 0.4 * entry["cv_macro_f1_mean"]
            - 0.1 * entry["brier_score"]
        )

    return max(comparison_results, key=selection_score)


def train_and_evaluate(
    data_path=DATA_PATH,
    pipeline_path=PIPELINE_PATH,
    report_path=EVALUATION_REPORT_PATH,
):
    """Execute preprocessing, group-aware 5-fold CV + holdout evaluation, and saving."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    print(f"Loading and preprocessing dataset from {data_path}...", flush=True)
    df = preprocess_data(data_path, include_groups=True)

    X = df["news"]
    y = df["label"]
    groups = df["group_id"]

    print(f"Deduplicated records: {len(df)}", flush=True)
    print(f"Near-duplicate groups: {groups.nunique()}", flush=True)
    print(f"Label distribution (0 = Real News, 1 = Fake News): {y.value_counts().to_dict()}", flush=True)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(X, y, groups=groups))

    holdout_train_idx, holdout_test_idx = splits[0]
    X_train_holdout = X.iloc[holdout_train_idx]
    X_test_holdout = X.iloc[holdout_test_idx]
    y_train_holdout = y.iloc[holdout_train_idx]
    y_test_holdout = y.iloc[holdout_test_idx]

    exact_overlap = len(set(X_train_holdout) & set(X_test_holdout))
    group_overlap = len(
        set(groups.iloc[holdout_train_idx]) & set(groups.iloc[holdout_test_idx])
    )
    print(
        f"Holdout Split -> Train: {len(X_train_holdout)} | Test: {len(X_test_holdout)} | "
        f"Exact overlap: {exact_overlap} | Group overlap: {group_overlap}",
        flush=True,
    )

    candidate_defs = build_candidate_classifiers()
    cv_acc = {name: [] for name in candidate_defs}
    cv_f1 = {name: [] for name in candidate_defs}
    holdout_metrics = {}
    holdout_preds = {}
    holdout_pipelines = {}

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        print(f"\n--- Running Fold {fold_idx + 1}/5 (Train={len(tr_idx)}, Val={len(val_idx)}) ---", flush=True)
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        # Fit TF-IDF strictly on this fold's training split
        tfidf = build_tfidf_vectorizer()
        X_tr_vec = tfidf.fit_transform(X_tr)
        X_val_vec = tfidf.transform(X_val)

        for name, base_clf in candidate_defs.items():
            clf = clone(base_clf)
            clf.fit(X_tr_vec, y_tr)
            y_pred = clf.predict(X_val_vec)
            y_prob_fake = clf.predict_proba(X_val_vec)[:, 1]

            acc = accuracy_score(y_val, y_pred)
            mf1 = f1_score(y_val, y_pred, average="macro")
            cv_acc[name].append(float(acc))
            cv_f1[name].append(float(mf1))
            print(f"  {name}: Fold {fold_idx + 1} Acc={acc:.4f}, Macro-F1={mf1:.4f}", flush=True)

            # Save detailed holdout metrics and unified Pipeline on Fold 0
            if fold_idx == 0:
                holdout_metrics[name] = compute_split_metrics(name, y_val, y_pred, y_prob_fake)
                holdout_preds[name] = (y_pred, y_prob_fake)
                holdout_pipelines[name] = Pipeline([("tfidf", tfidf), ("clf", clf)])

    comparison_results = []
    for name in candidate_defs:
        combined = {
            **holdout_metrics[name],
            "cv_folds": 5,
            "cv_accuracy_mean": float(np.mean(cv_acc[name])),
            "cv_accuracy_std": float(np.std(cv_acc[name])),
            "cv_macro_f1_mean": float(np.mean(cv_f1[name])),
            "cv_macro_f1_std": float(np.std(cv_f1[name])),
        }
        comparison_results.append(combined)

    print("\n=== Model Comparison Summary ===", flush=True)
    for m in comparison_results:
        print(
            f"{m['model_name']}: Holdout Acc={m['accuracy']:.4f}, Macro-F1={m['macro_f1']:.4f}, "
            f"ROC-AUC={m['roc_auc']:.4f}, Brier={m['brier_score']:.4f}, "
            f"5-Fold CV Acc={m['cv_accuracy_mean']:.4f}+/-{m['cv_accuracy_std']:.4f}",
            flush=True,
        )

    best_result = select_best_model(comparison_results)
    best_name = best_result["model_name"]
    best_pipeline = holdout_pipelines[best_name]
    best_y_pred, best_y_prob = holdout_preds[best_name]

    misclassified = collect_misclassified_examples(
        X_test_holdout.tolist(),
        y_test_holdout.tolist(),
        best_y_pred.tolist(),
        best_y_prob.tolist(),
        limit=8,
    )

    print(f"\nSelected Final Model: {best_name}", flush=True)
    print(f"Confusion Matrix [Real, Fake]: {best_result['confusion_matrix']}", flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, pipeline_path)
    print(f"Saved unified pipeline to {pipeline_path}", flush=True)

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": str(data_path.name),
            "deduplicated_records": int(len(df)),
            "near_duplicate_groups": int(groups.nunique()),
            "train_records": int(len(X_train_holdout)),
            "test_records": int(len(X_test_holdout)),
            "exact_text_overlap": int(exact_overlap),
            "near_duplicate_group_overlap": int(group_overlap),
            "label_mapping": {str(k): v for k, v in LABEL_NAMES.items()},
            "label_distribution": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        },
        "selected_model": best_name,
        "selection_criterion": "0.5 * holdout_macro_f1 + 0.4 * cv_macro_f1_mean - 0.1 * brier_score",
        "model_comparisons": comparison_results,
        "sample_misclassifications": misclassified,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    print(f"Saved evaluation report to {report_path}", flush=True)

    return report_payload


if __name__ == "__main__":
    train_and_evaluate()
