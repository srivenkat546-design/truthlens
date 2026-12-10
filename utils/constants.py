"""Shared constants for TruthLens."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "WELFake_Dataset.csv"
MODEL_DIR = PROJECT_ROOT / "model"

PIPELINE_PATH = MODEL_DIR / "fake_news_pipeline.pkl"
EVALUATION_REPORT_PATH = MODEL_DIR / "evaluation_report.json"
HEADLINE_PIPELINE_PATH = MODEL_DIR / "headline_pipeline.pkl"
HEADLINE_EVAL_PATH = MODEL_DIR / "headline_evaluation_report.json"

# Legacy model paths (kept for backwards compatibility / fallback)
LEGACY_MODEL_PATH = MODEL_DIR / "news_model.pkl"
LEGACY_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

# Verified empirically against WELFake_Dataset.csv:
# Label 0 -> Real News (e.g., 21,266 Reuters articles, 6,257 NYT headlines)
# Label 1 -> Fake News (e.g., 5,215 [VIDEO] clickbait titles, 0 in label 0)
LABEL_REAL = 0
LABEL_FAKE = 1

LABEL_NAMES = {
    LABEL_REAL: "Real News",
    LABEL_FAKE: "Fake News",
}

STYLE_LABELS = {
    LABEL_REAL: "Real-like",
    LABEL_FAKE: "Fake-like",
}

MIN_WORD_COUNT = 5
UNCERTAIN_PROBABILITY_THRESHOLD = 0.65
