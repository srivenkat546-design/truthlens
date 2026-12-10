"""Tests for the backend rewrite: parallel verification, caching, and the fixes made with it."""

import threading
import time

import requests

from tests.test_verification import DummyResponse
from utils import predictor, verification
from utils.constants import LABEL_FAKE, LABEL_REAL
from utils.predictor import PredictionResult
from utils.report import compute_verdict
from utils.verification import ProviderStatus, VerificationResult, classify_source_category, verify_claim

CLAIM = "NASA confirms discovery of water ice on the sunlit surface of the Moon"


def _rss(entries):
    body = "".join(
        f"<item><title>{t} - {s}</title><link>https://example.org/{i}</link>"
        f'<pubDate>Tue, 01 Dec 2026 16:00:00 GMT</pubDate><source url="https://{d}">{s}</source></item>'
        for i, (t, s, d) in enumerate(entries)
    )
    resp = DummyResponse(200, {})
    resp.content = f"<rss><channel>{body}</channel></rss>".encode()
    return resp


TWO_REPORTS = [
    ("NASA confirms water ice discovery on sunlit surface of the Moon", "Reuters", "reuters.com"),
    ("NASA confirms discovery of water on sunlit Moon surface", "BBC", "bbc.com"),
]


def _keys(monkeypatch, on):
    for key in ("GOOGLE_FACT_CHECK_API_KEY", "GNEWS_API_KEY"):
        monkeypatch.setenv(key, "k") if on else monkeypatch.delenv(key, raising=False)


def test_providers_run_in_parallel_and_statuses_keep_a_fixed_order(monkeypatch, tmp_path):
    _keys(monkeypatch, on=True)
    threads, delays = set(), {"factchecktools": 0.30, "gnews.io": 0.20, "news.google": 0.10, "wikipedia": 0.0}

    def slow_get(url, **kwargs):
        threads.add(threading.current_thread().name)
        time.sleep(next(d for frag, d in delays.items() if frag in url) + 0.3)
        return _rss(TWO_REPORTS) if "news.google" in url else DummyResponse(200, {})

    start = time.perf_counter()
    result = verify_claim(CLAIM, http_get=slow_get, env_path=tmp_path / ".env")
    elapsed = time.perf_counter() - start

    assert len(threads) == 4  # four providers, four worker threads
    assert elapsed < 1.0  # sequential would take 0.6 + 0.5 + 0.4 + 0.3 = 1.8s
    # Wikipedia answered first and fact-check last, yet the reported order is fixed.
    assert [s.provider for s in result.provider_statuses] == [
        "Google Fact Check API", "GNews API", "Google News RSS", "Wikipedia Reference API",
    ]
    assert len(result.supporting_evidence) == 2


def test_gdelt_is_only_queried_when_google_news_finds_fewer_than_two(monkeypatch, tmp_path):
    _keys(monkeypatch, on=False)
    seen = []

    def make(entries):
        def get(url, **kwargs):
            seen.append(url)
            return _rss(entries) if "news.google" in url else DummyResponse(200, {})
        return get

    verify_claim(CLAIM, http_get=make(TWO_REPORTS), env_path=tmp_path / ".env")
    assert not any("gdelt" in u for u in seen)
    seen.clear()
    result = verify_claim(CLAIM, http_get=make(TWO_REPORTS[:1]), env_path=tmp_path / ".env")
    assert sum("gdelt" in u for u in seen) == 1
    assert [s.provider for s in result.provider_statuses][2:4] == ["Google News RSS", "GDELT News Archive"]


def test_one_provider_returning_an_unexpected_shape_does_not_break_the_others(monkeypatch, tmp_path):
    _keys(monkeypatch, on=False)

    class ListPayload(DummyResponse):
        def json(self):
            return ["not", "a", "dict"]  # valid JSON, wrong shape -> AttributeError inside the provider

    def get(url, **kwargs):
        if "wikipedia" in url:
            return ListPayload(200)
        return _rss(TWO_REPORTS) if "news.google" in url else DummyResponse(200, {})

    result = verify_claim(CLAIM, http_get=get, env_path=tmp_path / ".env")
    wiki = next(s for s in result.provider_statuses if s.provider == "Wikipedia Reference API")
    assert wiki.status == "error" and "Unexpected response" in wiki.message
    assert result.success and len(result.supporting_evidence) == 2
    assert any("Wikipedia" in w for w in result.warnings)


def test_default_requester_is_looked_up_at_call_time(monkeypatch, tmp_path):
    _keys(monkeypatch, on=False)
    monkeypatch.setattr(requests, "get", lambda url, **kw: (_ for _ in ()).throw(requests.ConnectionError("down")))
    result = verify_claim(CLAIM, env_path=tmp_path / ".env")
    assert result.success is False and len(result.warnings) >= 3


def test_domains_starting_with_w_are_classified_correctly():
    # str.lstrip("www.") used to turn wsj.com into sj.com and miss the outlet list.
    assert classify_source_category("wsj.com") == "Established News Organization"
    assert classify_source_category("washingtonpost.com") == "Established News Organization"
    assert classify_source_category("www.bbc.com") == "Established News Organization"
    assert classify_source_category("who.int") == "Government / Official Institution"
    assert classify_source_category("wordpress.example") == "General Web / News Source"


def test_env_file_is_reparsed_only_when_it_changes(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("CP_TEST_KEY=first\n", encoding="utf-8")
    monkeypatch.delenv("CP_TEST_KEY", raising=False)
    reads = []
    original = verification._read_env_pairs
    monkeypatch.setattr(verification, "_read_env_pairs", lambda t: reads.append(1) or original(t))
    verification.load_env_file(env)
    verification.load_env_file(env)
    assert len(reads) == 1
    import os

    assert os.environ["CP_TEST_KEY"] == "first"
    monkeypatch.setenv("CP_TEST_KEY", "kept")  # existing variables are never overwritten
    verification.load_env_file(env)
    assert os.environ["CP_TEST_KEY"] == "kept"
    time.sleep(0.01)
    env.write_text("CP_TEST_KEY=second\nCP_OTHER=x\n", encoding="utf-8")
    os.utime(env, (time.time() + 5, time.time() + 5))
    monkeypatch.delenv("CP_OTHER", raising=False)
    verification.load_env_file(env)
    assert len(reads) == 2 and os.environ["CP_OTHER"] == "x"
    monkeypatch.delenv("CP_OTHER", raising=False)


def test_indicator_parts_are_built_once_per_pipeline_and_results_match():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts = ["officials said the council approved the budget"] * 5 + ["shocking secret they do not want you to know"] * 5
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]).fit(texts, [0] * 5 + [1] * 5)
    calls = []
    real = pipe.named_steps["tfidf"].get_feature_names_out
    pipe.named_steps["tfidf"].get_feature_names_out = lambda *a, **k: calls.append(1) or real(*a, **k)

    first = predictor._extract_top_linguistic_indicators(pipe, "shocking secret officials said")
    second = predictor._extract_top_linguistic_indicators(pipe, "shocking secret officials said")
    assert first == second and len(first) == 4 and len(calls) == 1
    assert {i["direction"] for i in first} == {"Fake-like pattern", "Real-like pattern"}
    assert len(predictor._INDICATOR_CACHE) <= predictor._INDICATOR_CACHE_MAX


def _ml(label, p_fake):
    return PredictionResult(success=True, predicted_label=label, prob_fake=p_fake, prob_real=1 - p_fake)


def test_verdict_reason_does_not_claim_a_source_search_that_failed():
    failed = VerificationResult(success=False, extracted_claim="x",
                                provider_statuses=[ProviderStatus("Google News RSS", "error", "down")])
    searched = VerificationResult(success=True, extracted_claim="x")
    for ml, category in ((_ml(LABEL_FAKE, 0.9), "FAKE"), (_ml(LABEL_REAL, 0.1), "REAL")):
        cat_f, _, reason_f = compute_verdict(ml, failed)
        cat_n, _, reason_n = compute_verdict(ml, None)
        assert cat_f == cat_n == category
        assert "not checked" in reason_f and "not checked" in reason_n
    # When sources were searched: fake-like keeps its verdict, real-like becomes Uncertain.
    cat_s, _, reason_s = compute_verdict(_ml(LABEL_FAKE, 0.9), searched)
    assert cat_s == "FAKE" and "not checked" not in reason_s
    assert compute_verdict(_ml(LABEL_REAL, 0.1), searched)[0] == "UNCERTAIN"
    assert compute_verdict(_ml(LABEL_FAKE, 0.6), failed)[0] == "UNCERTAIN"
