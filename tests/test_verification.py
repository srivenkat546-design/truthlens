"""Tests for external fact verification and API error handling."""

import requests

from utils.verification import (
    OUTCOME_CONTRADICTED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MIXED,
    OUTCOME_SUPPORTED,
    build_search_queries,
    extract_main_claim,
    verify_claim,
)


class DummyResponse:
    def __init__(self, status_code=200, json_data=None, raise_json=False):
        self.status_code = status_code
        self._json_data = json_data or {}
        self._raise_json = raise_json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._raise_json:
            raise ValueError("Invalid JSON")
        return self._json_data


def test_claim_extraction_and_query_building():
    article = (
        "https://example.com/news <p>World Health Organization published updated global air quality "
        "guidelines in Geneva on Wednesday.</p> More details follow later."
    )
    claim = extract_main_claim(article)
    assert "World Health Organization" in claim
    assert "http" not in claim
    queries = build_search_queries(article)
    assert len(queries) >= 1
    assert "World" in queries[0]


def test_verify_claim_handles_api_failures_gracefully(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    def failing_get(url, **kwargs):
        if "gdeltproject.org" in url:
            raise requests.Timeout("timed out")
        raise requests.ConnectionError("network unreachable")

    res = verify_claim(
        "Scientists confirm new battery breakthrough increases electric vehicle range.",
        http_get=failing_get,
        env_path=tmp_path / "no.env",
    )
    assert not res.success
    assert res.assessment_outcome == OUTCOME_INSUFFICIENT
    assert res.supporting_evidence == []
    assert res.contradicting_evidence == []
    assert len(res.warnings) >= 2


def test_verify_claim_handles_rate_limit_and_bad_json(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "dummy-key")
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    def mock_get(url, **kwargs):
        if "factchecktools.googleapis.com" in url:
            return DummyResponse(status_code=429)
        if "gdeltproject.org" in url:
            return DummyResponse(status_code=200, raise_json=True)
        return DummyResponse(status_code=200, json_data={"query": {"search": []}})

    res = verify_claim(
        "Global temperatures reached record levels according to climate agencies.",
        http_get=mock_get,
        env_path=tmp_path / "no.env",
    )
    assert res.assessment_outcome == OUTCOME_INSUFFICIENT
    statuses = {s.provider: s.status for s in res.provider_statuses}
    assert statuses["Google Fact Check API"] == "rate_limited"
    assert statuses["GDELT News Archive"] == "error"
    assert statuses["Wikipedia Reference API"] == "no_results"


def test_verify_claim_contradicted_by_fact_check_api(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "test-fc-key")
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    def mock_get(url, **kwargs):
        if "factchecktools.googleapis.com" in url:
            return DummyResponse(
                status_code=200,
                json_data={
                    "claims": [
                        {
                            "text": "Drinking lemon juice cures COVID-19 overnight",
                            "claimant": "Social media post",
                            "claimReview": [
                                {
                                    "publisher": {"name": "AFP Fact Check", "site": "factcheck.afp.com"},
                                    "url": "https://factcheck.afp.com/lemon-covid-hoax",
                                    "title": "Fact Check: Lemon juice does not cure COVID-19",
                                    "reviewDate": "2023-02-14T00:00:00Z",
                                    "textualRating": "False",
                                }
                            ],
                        }
                    ]
                },
            )
        if "gdeltproject.org" in url:
            return DummyResponse(status_code=200, json_data={"articles": []})
        return DummyResponse(status_code=200, json_data={"query": {"search": []}})

    res = verify_claim(
        "Drinking lemon juice cures COVID-19 overnight.",
        http_get=mock_get,
        env_path=tmp_path / "no.env",
    )
    assert res.success
    assert res.assessment_outcome == OUTCOME_CONTRADICTED
    assert len(res.contradicting_evidence) == 1
    ev = res.contradicting_evidence[0]
    assert ev.source_name == "AFP Fact Check"
    assert ev.published_date == "2023-02-14"
    assert ev.factual_rating == "False"


def test_verify_claim_supported_and_mixed_evidence(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    def mock_supported(url, **kwargs):
        if "gdeltproject.org" in url:
            return DummyResponse(
                status_code=200,
                json_data={
                    "articles": [
                        {
                            "url": "https://www.reuters.com/world/europe/example-1",
                            "title": "European Central Bank holds interest rates steady in Frankfurt",
                            "seendate": "20261201T101500Z",
                            "domain": "reuters.com",
                            "sourcecountry": "United Kingdom",
                        },
                        {
                            "url": "https://www.bbc.com/news/example-1b",
                            "title": "European Central Bank holds interest rates steady in Frankfurt",
                            "seendate": "20261201T111500Z",
                            "domain": "bbc.com",
                        },
                    ]
                },
            )
        return DummyResponse(status_code=200, json_data={"query": {"search": []}})

    sup_res = verify_claim(
        "European Central Bank holds interest rates steady in Frankfurt.",
        http_get=mock_supported,
        env_path=tmp_path / "no.env",
    )
    assert sup_res.assessment_outcome == OUTCOME_SUPPORTED
    # Two independent publishers are required before a claim counts as supported.
    assert len(sup_res.supporting_evidence) == 2
    assert sup_res.supporting_evidence[0].published_date == "2026-12-01"

    def mock_mixed(url, **kwargs):
        if "gdeltproject.org" in url:
            return DummyResponse(
                status_code=200,
                json_data={
                    "articles": [
                        {
                            "url": "https://www.bbc.com/news/example-2",
                            "title": "European Central Bank holds interest rates steady in Frankfurt",
                            "seendate": "20261201T101500Z",
                            "domain": "bbc.com",
                        },
                        {
                            "url": "https://www.reuters.com/fact-check/example-3",
                            "title": "Fact check: Misleading claim on European Central Bank interest rates",
                            "seendate": "20261202T120000Z",
                            "domain": "reuters.com",
                        },
                    ]
                },
            )
        return DummyResponse(status_code=200, json_data={"query": {"search": []}})

    mix_res = verify_claim(
        "European Central Bank holds interest rates steady in Frankfurt.",
        http_get=mock_mixed,
        env_path=tmp_path / "no.env",
    )
    assert mix_res.assessment_outcome == OUTCOME_MIXED
