"""Tests for the reusable ML prediction engine and TF-IDF pipeline."""

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from utils.constants import LABEL_FAKE, LABEL_REAL, PIPELINE_PATH
from utils.predictor import ModelLoadError, load_ml_pipeline, predict_news, validate_news_input


@pytest.fixture
def mini_pipeline():
    texts = [
        "washington reuters senate passed bipartisan budget bill on tuesday after debate",
        "new york times federal reserve officials signaled steady interest rates this quarter",
        "geneva reuters united nations agencies requested humanitarian aid access today",
        "london reuters central bank released quarterly inflation report on wednesday",
        "unbelievable secret alien base discovered under white house video must watch",
        "shocking hoax alert miracle pill cures all diseases overnight doctors furious",
        "breaking fake scandal exposed lizard people control global banking video",
        "exposed secret conspiracy elite plot uncovered before deleted share now",
    ]
    labels = [
        LABEL_REAL, LABEL_REAL, LABEL_REAL, LABEL_REAL,
        LABEL_FAKE, LABEL_FAKE, LABEL_FAKE, LABEL_FAKE,
    ]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(texts, labels)
    return pipe


def test_validate_rejects_empty_single_char_and_short_inputs():
    assert not validate_news_input("").is_valid
    assert not validate_news_input("   \n\t  ").is_valid
    assert not validate_news_input(None).is_valid
    assert not validate_news_input("a").is_valid
    assert not validate_news_input("12345 !!! ???").is_valid
    assert not validate_news_input("Too short").is_valid
    assert not validate_news_input("a b c d e").is_valid


def test_validate_accepts_normal_headline_and_article():
    res = validate_news_input(
        "WASHINGTON (Reuters) - The U.S. Senate approved a bipartisan infrastructure bill.",
        input_mode="Headline",
    )
    assert res.is_valid
    assert res.word_count >= 5


def test_tfidf_transformation_and_prediction_output(mini_pipeline):
    real_text = "WASHINGTON (Reuters) - Senate passed bipartisan budget bill after debate."
    vec = mini_pipeline.named_steps["tfidf"].transform([real_text.lower()])
    assert vec.shape[0] == 1
    assert vec.nnz > 0

    result = predict_news(real_text, input_mode="Headline", pipeline=mini_pipeline)
    assert result.success
    assert result.predicted_label == LABEL_REAL
    assert abs((result.prob_real + result.prob_fake) - 1.0) < 1e-6
    assert "NOT factual truth" in result.limitations
    assert len(result.top_indicators) > 0


def test_predict_news_handles_missing_and_corrupted_model_paths(tmp_path):
    missing_path = tmp_path / "does_not_exist.pkl"
    with pytest.raises(ModelLoadError):
        load_ml_pipeline(
            pipeline_path=missing_path,
            legacy_model_path=tmp_path / "m.pkl",
            legacy_vectorizer_path=tmp_path / "v.pkl",
        )

    res_missing = predict_news(
        "Reuters reports new economic policy update announced by central bank today.",
        pipeline_path=missing_path,
    )
    assert not res_missing.success
    assert "not found" in res_missing.error_message.lower()

    corrupted_path = tmp_path / "corrupted.pkl"
    corrupted_path.write_text("not a valid pickle", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_ml_pipeline(
            pipeline_path=corrupted_path,
            legacy_model_path=tmp_path / "m.pkl",
            legacy_vectorizer_path=tmp_path / "v.pkl",
        )


def test_saved_production_pipeline_if_present(tmp_path, mini_pipeline):
    # Also verify saving & reloading unified pipeline via joblib
    saved_path = tmp_path / "pipe.pkl"
    joblib.dump(mini_pipeline, saved_path)
    loaded, source = load_ml_pipeline(pipeline_path=saved_path)
    assert "pipe.pkl" in source
    pred = predict_news(
        "Shocking hoax alert miracle pill cures all diseases overnight.",
        pipeline=loaded,
    )
    assert pred.success
    assert pred.predicted_label == LABEL_FAKE

    if PIPELINE_PATH.exists():
        prod_pipe, _ = load_ml_pipeline(pipeline_path=PIPELINE_PATH)
        prod_pred = predict_news(
            "WASHINGTON (Reuters) - The Federal Reserve kept interest rates unchanged on Wednesday.",
            pipeline=prod_pipe,
        )
        assert prod_pred.success
        assert prod_pred.predicted_label == LABEL_REAL
