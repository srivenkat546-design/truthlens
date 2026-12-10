"""Scenario-based and final report tests covering genuine, fake, satire, misleading, historical, and unsupported claims."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from utils.constants import LABEL_FAKE, LABEL_REAL
from utils.predictor import predict_news
from utils.report import build_final_report, report_to_markdown
from utils.verification import (
    OUTCOME_CONTRADICTED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_SUPPORTED,
    verify_claim,
)
from tests.test_verification import DummyResponse


def _build_scenario_pipeline():
    samples = [
        ("washington reuters federal reserve kept benchmark interest rates steady on wednesday", LABEL_REAL),
        ("geneva reuters united nations agencies issued joint climate assessment report", LABEL_REAL),
        ("london bbc parliamentary committee reviewed proposed energy legislation on monday", LABEL_REAL),
        ("new york times supreme court declined appeal in voting district dispute", LABEL_REAL),
        ("shocking hoax exposed secret moon base hidden by nasa video must watch", LABEL_FAKE),
        ("unbelievable miracle cure doctors hate this secret pill before deleted", LABEL_FAKE),
        ("breaking fake election conspiracy shocking video viral expose", LABEL_FAKE),
        ("aliens signed secret treaty with underground bunker leaders share now", LABEL_FAKE),
    ]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit([s[0] for s in samples], [s[1] for s in samples])
    return pipe


def test_scenario_genuine_news(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    pipe = _build_scenario_pipeline()
    text = "WASHINGTON (Reuters) - The Federal Reserve kept benchmark interest rates steady on Wednesday."

    ml_res = predict_news(text, input_mode="Headline", pipeline=pipe)
    ver_res = verify_claim(
        text,
        http_get=lambda url, **kw: DummyResponse(
            200,
            {
                "articles": [
                    {
                        "url": "https://www.reuters.com/markets/fed-rates",
                        "title": "Federal Reserve keeps benchmark interest rates steady",
                        "seendate": "20261202T180000Z",
                        "domain": "reuters.com",
                    },
                    {
                        "url": "https://apnews.com/article/fed-rates",
                        "title": "Federal Reserve keeps benchmark interest rates steady on Wednesday",
                        "seendate": "20261202T190000Z",
                        "domain": "apnews.com",
                    },
                ]
            }
            if "gdeltproject.org" in url
            else {"query": {"search": []}},
        ),
        env_path=tmp_path / "no.env",
    )
    report = build_final_report(ml_res, ver_res)
    assert ml_res.predicted_label == LABEL_REAL
    assert report.evidence_outcome == OUTCOME_SUPPORTED
    assert "Both signals align" in report.combined_interpretation
    md = report_to_markdown(report)
    assert "TruthLens" in md
    assert "reuters.com" in md or "Federal Reserve" in md


def test_scenario_fake_news(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "k")
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    pipe = _build_scenario_pipeline()
    text = "SHOCKING HOAX: Secret moon base hidden by NASA exposed in viral video!"

    ml_res = predict_news(text, input_mode="Headline", pipeline=pipe)
    ver_res = verify_claim(
        text,
        http_get=lambda url, **kw: DummyResponse(
            200,
            {
                "claims": [
                    {
                        "text": "NASA is hiding a secret moon base",
                        "claimReview": [
                            {
                                "publisher": {"name": "Snopes", "site": "snopes.com"},
                                "url": "https://www.snopes.com/fact-check/nasa-secret-moon-base/",
                                "title": "No, NASA Is Not Hiding a Secret Moon Base",
                                "reviewDate": "2024-06-10T00:00:00Z",
                                "textualRating": "False",
                            }
                        ],
                    }
                ]
            }
            if "factchecktools" in url
            else {"articles": [], "query": {"search": []}},
        ),
        env_path=tmp_path / "no.env",
    )
    report = build_final_report(ml_res, ver_res)
    assert ml_res.predicted_label == LABEL_FAKE
    assert report.evidence_outcome == OUTCOME_CONTRADICTED
    assert len(report.contradicting_sources) == 1


def test_scenario_political_satire_and_misleading_headline(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "k")
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    pipe = _build_scenario_pipeline()

    # Misleading formal-sounding headline (ML leans Real-like, Fact Check contradicts!)
    misleading = "WASHINGTON (Reuters) - Parliamentary committee approved secret tax exemption for federal officials."
    ml_res = predict_news(misleading, input_mode="Headline", pipeline=pipe)
    ver_res = verify_claim(
        misleading,
        http_get=lambda url, **kw: DummyResponse(
            200,
            {
                "claims": [
                    {
                        "text": "Committee approved secret tax exemption for federal officials",
                        "claimReview": [
                            {
                                "publisher": {"name": "PolitiFact", "site": "politifact.com"},
                                "url": "https://www.politifact.com/factchecks/example",
                                "title": "Satire post mistaken for real tax exemption bill",
                                "reviewDate": "2025-03-01T00:00:00Z",
                                "textualRating": "Satire / False",
                            }
                        ],
                    }
                ]
            }
            if "factchecktools" in url
            else {"articles": [], "query": {"search": []}},
        ),
        env_path=tmp_path / "no.env",
    )
    report = build_final_report(ml_res, ver_res)
    assert report.evidence_outcome == OUTCOME_CONTRADICTED
    # Even if ML says Real-like, final report warns not to trust writing style over fact-checks
    if ml_res.predicted_label == LABEL_REAL:
        assert "Critical signal divergence" in report.combined_interpretation


def test_scenario_historical_and_unsupported_claims(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    pipe = _build_scenario_pipeline()

    # Historical claim -> Wikipedia returns contextual reference, outcome remains Insufficient without news/fact-check confirmation
    hist_text = "The Apollo 11 spacecraft landed on the Moon in July 1969."
    ml_hist = predict_news(hist_text, input_mode="Headline", pipeline=pipe)
    ver_hist = verify_claim(
        hist_text,
        http_get=lambda url, **kw: DummyResponse(
            200,
            {
                "query": {
                    "search": [
                        {
                            "pageid": 1234,
                            "title": "Apollo 11",
                            "snippet": "Apollo 11 was the American spaceflight that landed the first humans on the Moon in July 1969.",
                            "timestamp": "2026-10-01T00:00:00Z",
                        }
                    ]
                }
            }
            if "wikipedia.org" in url
            else {"articles": []},
        ),
        env_path=tmp_path / "no.env",
    )
    rep_hist = build_final_report(ml_hist, ver_hist)
    assert len(rep_hist.contextual_sources) == 1
    assert rep_hist.evidence_outcome == OUTCOME_INSUFFICIENT

    # Unsupported claim -> no sources at all
    unsupported = "Local municipal council secretly replaced all streetlamps with solar lasers yesterday."
    ml_unsup = predict_news(unsupported, input_mode="Headline", pipeline=pipe)
    ver_unsup = verify_claim(
        unsupported,
        http_get=lambda url, **kw: DummyResponse(200, {"articles": [], "query": {"search": []}}),
        env_path=tmp_path / "no.env",
    )
    rep_unsup = build_final_report(ml_unsup, ver_unsup)
    assert rep_unsup.evidence_outcome == OUTCOME_INSUFFICIENT
    assert "insufficient" in rep_unsup.combined_interpretation.lower()


def test_final_report_when_ml_fails_but_verification_succeeds(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    failed_ml = predict_news(
        "Reuters reports new trade tariff agreement reached by ministers.",
        pipeline_path=tmp_path / "missing_model.pkl",
    )
    assert not failed_ml.success

    ver_res = verify_claim(
        "Reuters reports new trade tariff agreement reached by ministers.",
        http_get=lambda url, **kw: DummyResponse(
            200,
            {
                "articles": [
                    {
                        "url": "https://www.reuters.com/world/trade-tariff-agreement",
                        "title": "Ministers reach new trade tariff agreement",
                        "seendate": "20261201T090000Z",
                        "domain": "reuters.com",
                    },
                    {
                        "url": "https://apnews.com/article/trade-tariff-agreement",
                        "title": "Ministers reach new trade tariff agreement, Reuters reports",
                        "seendate": "20261201T100000Z",
                        "domain": "apnews.com",
                    },
                ]
            }
            if "gdeltproject.org" in url
            else {"query": {"search": []}},
        ),
        env_path=tmp_path / "no.env",
    )
    report = build_final_report(failed_ml, ver_res)
    assert not report.ml_available
    assert report.verification_available
    assert report.evidence_outcome == OUTCOME_SUPPORTED
