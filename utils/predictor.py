"""Reusable ML prediction engine for TruthLens.

Handles input validation, text preprocessing, safe model loading,
probability estimation, uncertainty detection, and linguistic explanation
without mixing ML classification with external factual verification.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib

from utils.constants import (
    HEADLINE_PIPELINE_PATH,
    LABEL_FAKE,
    LABEL_NAMES,
    LABEL_REAL,
    LEGACY_MODEL_PATH,
    LEGACY_VECTORIZER_PATH,
    MIN_WORD_COUNT,
    PIPELINE_PATH,
    STYLE_LABELS,
    UNCERTAIN_PROBABILITY_THRESHOLD,
)
from utils.preprocessing import clean_text


@dataclass
class ValidationResult:
    is_valid: bool
    cleaned_text: str = ""
    word_count: int = 0
    error_message: str = ""
    warning_message: str = ""


@dataclass
class PredictionResult:
    success: bool
    predicted_label: Optional[int] = None
    predicted_class_name: str = ""
    style_classification: str = ""
    confidence: float = 0.0
    prob_real: float = 0.0
    prob_fake: float = 0.0
    is_uncertain: bool = False
    input_mode: str = "Article"
    word_count: int = 0
    cleaned_text: str = ""
    explanation: str = ""
    limitations: str = ""
    top_indicators: List[Dict[str, str]] = field(default_factory=list)
    error_message: str = ""
    model_source: str = ""


class ModelLoadError(RuntimeError):
    """Raised when the ML pipeline cannot be loaded or is corrupted."""


def validate_news_input(raw_text: Optional[str], input_mode: str = "Article") -> ValidationResult:
    """Validate and clean user-submitted headline or article text."""
    if raw_text is None or not isinstance(raw_text, str):
        return ValidationResult(
            is_valid=False,
            error_message="Invalid input type. Please provide text as a headline or news article.",
        )

    stripped = raw_text.strip()
    if not stripped:
        return ValidationResult(
            is_valid=False,
            error_message="Please enter a news headline or article before running verification.",
        )

    if len(stripped) == 1:
        return ValidationResult(
            is_valid=False,
            error_message="Single-character input cannot be analyzed. Please enter a complete headline or article.",
        )

    cleaned = clean_text(stripped)
    if not cleaned:
        return ValidationResult(
            is_valid=False,
            error_message=(
                "No recognizable alphabetic text remained after removing URLs, HTML tags, "
                "numbers, and special characters."
            ),
        )

    words = cleaned.split()
    word_count = len(words)

    # Reject gibberish made solely of 1-letter tokens or repeated identical characters
    meaningful_words = [w for w in words if len(w) >= 2 and len(set(w)) > 1]
    if word_count < MIN_WORD_COUNT or len(meaningful_words) < 3:
        return ValidationResult(
            is_valid=False,
            cleaned_text=cleaned,
            word_count=word_count,
            error_message=(
                f"Input is too short or unsuitable for reliable analysis ({word_count} valid words). "
                f"Please enter at least {MIN_WORD_COUNT} meaningful words forming a headline or claim."
            ),
        )

    # Warn (but allow) if article mode has very short headline-length input
    warning = ""
    if input_mode == "Article" and word_count < 15:
        warning = (
            "Short text detected in Article mode. ML confidence may be less stable on brief headlines "
            "compared to full articles."
        )

    return ValidationResult(
        is_valid=True,
        cleaned_text=cleaned,
        word_count=word_count,
        warning_message=warning,
    )


def load_ml_pipeline(
    pipeline_path: Path = PIPELINE_PATH,
    legacy_model_path: Optional[Path] = None,
    legacy_vectorizer_path: Optional[Path] = None,
):
    """Load the unified Scikit-learn pipeline, or fall back to legacy model+vectorizer when using default path."""
    pipeline_path = Path(pipeline_path)

    if pipeline_path.exists():
        try:
            pipeline = joblib.load(pipeline_path)
            if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
                raise ModelLoadError(
                    f"Loaded object from '{pipeline_path}' does not support predict/predict_proba."
                )
            return pipeline, str(pipeline_path)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load ML pipeline from '{pipeline_path}': {exc}"
            ) from exc

    # Only fall back to legacy files when using the default PIPELINE_PATH (or explicit legacy paths)
    use_default_legacy = (
        pipeline_path == Path(PIPELINE_PATH)
        and legacy_model_path is None
        and legacy_vectorizer_path is None
    )
    resolved_legacy_model = Path(legacy_model_path) if legacy_model_path else (LEGACY_MODEL_PATH if use_default_legacy else None)
    resolved_legacy_vec = Path(legacy_vectorizer_path) if legacy_vectorizer_path else (LEGACY_VECTORIZER_PATH if use_default_legacy else None)

    if (
        resolved_legacy_model is not None
        and resolved_legacy_vec is not None
        and resolved_legacy_model.exists()
        and resolved_legacy_vec.exists()
    ):
        try:
            from sklearn.pipeline import Pipeline

            clf = joblib.load(resolved_legacy_model)
            tfidf = joblib.load(resolved_legacy_vec)
            pipeline = Pipeline([("tfidf", tfidf), ("clf", clf)])
            return pipeline, f"{resolved_legacy_model} + {resolved_legacy_vec}"
        except Exception as exc:
            raise ModelLoadError(f"Failed to load legacy ML artifacts: {exc}") from exc

    raise ModelLoadError(
        f"ML model file not found at '{pipeline_path}'. Run 'python train_model.py' to train and save it."
    )


# Feature names and coefficients never change for a loaded pipeline, but building the
# feature-name array is the slowest part of a prediction. Keep them per pipeline object.
_INDICATOR_CACHE_MAX = 8
_INDICATOR_CACHE: List[tuple] = []  # (pipeline, word_vectorizer, feature_names, coefficients) or (pipeline, None, None, None)


def _indicator_model_parts(pipeline):
    """Return (word_vectorizer, feature_names, coefficients) for a pipeline, or (None, None, None)."""
    for cached_pipeline, vectorizer, names, coef in _INDICATOR_CACHE:
        if cached_pipeline is pipeline:
            return vectorizer, names, coef

    parts = (None, None, None)
    tfidf_step = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf_step is not None and clf is not None:
        # Support direct linear models or CalibratedClassifierCV wrapping LinearSVC
        coef = None
        if hasattr(clf, "coef_"):
            coef = clf.coef_[0]
        elif hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
            base = getattr(clf.calibrated_classifiers_[0], "estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coef = base.coef_[0]

        if coef is not None:
            # Either a single TfidfVectorizer or a FeatureUnion whose first transformer is word_tfidf
            if hasattr(tfidf_step, "transformer_list"):
                word_vec = dict(tfidf_step.transformer_list).get("word_tfidf")
                if word_vec is not None:
                    names = word_vec.get_feature_names_out()
                    parts = (word_vec, names, coef[: len(names)])
            else:
                parts = (tfidf_step, tfidf_step.get_feature_names_out(), coef)

    _INDICATOR_CACHE.append((pipeline, *parts))
    del _INDICATOR_CACHE[:-_INDICATOR_CACHE_MAX]
    return parts


def _extract_top_linguistic_indicators(pipeline, cleaned_text: str, top_k: int = 5) -> List[Dict[str, str]]:
    """Extract top weighted word n-grams present in the input text if exposed by the classifier."""
    try:
        vectorizer, feature_names, coef_slice = _indicator_model_parts(pipeline)
        if vectorizer is None:
            return []

        vec = vectorizer.transform([cleaned_text])
        indices = vec.nonzero()[1]
        if len(indices) == 0:
            return []

        contributions = []
        for idx in indices:
            if idx < len(coef_slice):
                score = float(vec[0, idx] * coef_slice[idx])
                contributions.append((feature_names[idx], score))

        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        indicators = []
        for term, score in contributions[:top_k]:
            direction = "Fake-like pattern" if score > 0 else "Real-like pattern"
            indicators.append({"term": str(term), "direction": direction, "weight": f"{score:+.4f}"})
        return indicators
    except Exception:
        return []


def predict_news(
    raw_text: Optional[str],
    input_mode: str = "Article",
    pipeline=None,
    pipeline_path: Path = PIPELINE_PATH,
    headline_pipeline=None,
    headline_pipeline_path: Path = HEADLINE_PIPELINE_PATH,
) -> PredictionResult:
    """Validate input, preprocess text, and run ML classification with probability estimates."""
    validation = validate_news_input(raw_text, input_mode=input_mode)
    if not validation.is_valid:
        return PredictionResult(
            success=False,
            input_mode=input_mode,
            word_count=validation.word_count,
            cleaned_text=validation.cleaned_text,
            error_message=validation.error_message,
        )

    use_headline_model = (input_mode == "Headline" or validation.word_count < 30)
    model_source = "in-memory pipeline"
    active_pipeline = pipeline

    try:
        if use_headline_model and pipeline is None:
            if headline_pipeline is not None:
                active_pipeline = headline_pipeline
                model_source = "in-memory headline pipeline"
            elif Path(headline_pipeline_path).exists() and Path(pipeline_path) == Path(PIPELINE_PATH):
                active_pipeline, model_source = load_ml_pipeline(pipeline_path=headline_pipeline_path)

        if active_pipeline is None:
            active_pipeline, model_source = load_ml_pipeline(pipeline_path=pipeline_path)
    except ModelLoadError as exc:
        return PredictionResult(
            success=False,
            input_mode=input_mode,
            word_count=validation.word_count,
            cleaned_text=validation.cleaned_text,
            error_message=str(exc),
        )

    try:
        probs = active_pipeline.predict_proba([validation.cleaned_text])[0]
        classes = list(active_pipeline.classes_)
        if LABEL_REAL not in classes or LABEL_FAKE not in classes:
            return PredictionResult(
                success=False,
                error_message=f"Unexpected model class labels: {classes}. Expected [0, 1].",
            )

        prob_real = float(probs[classes.index(LABEL_REAL)])
        prob_fake = float(probs[classes.index(LABEL_FAKE)])
        predicted_label = LABEL_FAKE if prob_fake >= prob_real else LABEL_REAL
        confidence = max(prob_real, prob_fake)
        is_uncertain = confidence < UNCERTAIN_PROBABILITY_THRESHOLD

        class_name = LABEL_NAMES[predicted_label]
        style_label = STYLE_LABELS[predicted_label]
        if is_uncertain:
            style_label = f"Uncertain (leans {style_label})"

        indicators = _extract_top_linguistic_indicators(active_pipeline, validation.cleaned_text)

        explanation = (
            f"Based on linguistic patterns learned from historical real and fake news datasets, "
            f"this text aligns more closely with '{LABEL_NAMES[predicted_label]}' style "
            f"(estimated probability: {confidence * 100:.1f}%)."
        )
        if is_uncertain:
            explanation += (
                " Because confidence is below 65%, the linguistic signal is borderline and "
                "should be verified using external sources."
            )

        limitations = (
            "ML probabilities reflect statistical text similarity to training corpora, NOT factual truth. "
            "Combine this result with live external source verification."
        )

        return PredictionResult(
            success=True,
            predicted_label=predicted_label,
            predicted_class_name=class_name,
            style_classification=style_label,
            confidence=confidence,
            prob_real=prob_real,
            prob_fake=prob_fake,
            is_uncertain=is_uncertain,
            input_mode=input_mode,
            word_count=validation.word_count,
            cleaned_text=validation.cleaned_text,
            explanation=explanation,
            limitations=limitations,
            top_indicators=indicators,
            model_source=model_source,
        )
    except Exception as exc:
        return PredictionResult(
            success=False,
            input_mode=input_mode,
            word_count=validation.word_count,
            cleaned_text=validation.cleaned_text,
            error_message=f"Prediction failed due to an unexpected model error: {exc}",
        )
