"""Tests for the stricter rules that decide when a source counts as supporting a claim."""

from tests.test_verification import DummyResponse
from utils import verification as v
from utils.verification import (
    OUTCOME_CONTRADICTED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_SUPPORTED,
    verify_claim,
)

MODI_CLAIM = "prime minister modi is quitting the prime minister role"
NEWS = "Established News Organization"


def _rss(entries):
    """entries: (title, publisher, domain, RFC-822 date)"""
    body = "".join(
        f"<item><title>{t} - {s}</title><link>https://example.org/{i}</link>"
        f'<pubDate>{date}</pubDate><source url="https://{d}">{s}</source></item>'
        for i, (t, s, d, date) in enumerate(entries)
    )
    resp = DummyResponse(200, {})
    resp.content = f"<rss><channel>{body}</channel></rss>".encode()
    return resp


def _verify(claim, entries, monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    def get(url, **kwargs):
        return _rss(entries) if "news.google" in url else DummyResponse(200, {})

    return verify_claim(claim, http_get=get, env_path=tmp_path / ".env")


RECENT, OLD = "Tue, 01 Dec 2026 10:00:00 GMT", "Wed, 05 Jun 2024 10:00:00 GMT"


def test_keywords_match_whole_words_not_fragments():
    assert v._compute_relevance(["ice"], "Police arrive at the scene", "") == 0.0
    assert v._compute_relevance(["ice"], "Water ice found on the Moon", "") == 1.0
    assert v._compute_relevance(["Modi"], "Budget modified by parliament", "") == 0.0
    assert v._compute_relevance(["resigns"], "Minister announces resignation", "") == 1.0


def test_action_synonyms_are_treated_as_the_same_event():
    kw = v._extract_keywords(MODI_CLAIM)
    assert v._claim_action_terms(kw) == ["quitting"]
    for headline in ("Modi resigns as Prime Minister", "Modi steps down from Prime Minister role", "Modi quits"):
        assert "quitting" in v._matched_keywords(kw, headline, ""), headline
    assert "quitting" not in v._matched_keywords(kw, "Prime Minister Modi praises role of teachers", "")


def test_headline_sharing_names_but_not_the_action_is_only_background(monkeypatch, tmp_path):
    """The case reported by the user: a headline about the PM that never mentions quitting."""
    result = _verify(
        MODI_CLAIM,
        [
            ("Prime Minister Modi praises role of teachers", "The Hindu", "thehindu.com", RECENT),
            ("Prime Minister Modi outlines new role for states", "NDTV", "ndtv.com", RECENT),
        ],
        monkeypatch,
        tmp_path,
    )
    assert result.supporting_evidence == []
    assert result.assessment_outcome == OUTCOME_INSUFFICIENT
    assert len(result.contextual_evidence) == 2
    assert "does not mention the claimed action (quitting)" in result.contextual_evidence[0].relevance_reason


def test_old_coverage_of_an_earlier_event_does_not_support_a_current_claim(monkeypatch, tmp_path):
    result = _verify(
        MODI_CLAIM,
        [
            ("PM Modi resigns, to continue as Prime Minister till new government takes charge", "The Hindu", "thehindu.com", OLD),
            ("Modi resigns as Prime Minister ahead of third term", "NDTV", "ndtv.com", OLD),
        ],
        monkeypatch,
        tmp_path,
    )
    assert result.supporting_evidence == []
    assert result.assessment_outcome == OUTCOME_INSUFFICIENT
    assert "published more than 365 days ago" in result.contextual_evidence[0].relevance_reason


def test_one_publisher_is_not_enough_but_two_are(monkeypatch, tmp_path):
    one = _verify(
        MODI_CLAIM,
        [
            ("Modi resigns as Prime Minister", "The Hindu", "thehindu.com", RECENT),
            ("Prime Minister Modi quits role, sources say", "The Hindu", "thehindu.com", RECENT),
        ],
        monkeypatch,
        tmp_path,
    )
    assert len(one.supporting_evidence) == 2  # two articles, one publisher
    assert one.assessment_outcome == OUTCOME_INSUFFICIENT
    assert "Only one publisher matched" in one.assessment_summary

    two = _verify(
        MODI_CLAIM,
        [
            ("Modi resigns as Prime Minister", "The Hindu", "thehindu.com", RECENT),
            ("Prime Minister Modi quits role", "Reuters", "reuters.com", RECENT),
        ],
        monkeypatch,
        tmp_path,
    )
    assert two.assessment_outcome == OUTCOME_SUPPORTED


def test_headline_denying_the_action_counts_as_contradicting(monkeypatch, tmp_path):
    result = _verify(
        MODI_CLAIM,
        [
            ("Prime Minister Modi rules out stepping down from role", "Reuters", "reuters.com", RECENT),
            ("Modi not quitting as Prime Minister, says party", "BBC News", "bbc.com", RECENT),
        ],
        monkeypatch,
        tmp_path,
    )
    assert result.supporting_evidence == [] and len(result.contradicting_evidence) == 2
    assert result.assessment_outcome == OUTCOME_CONTRADICTED


def test_claims_without_a_listed_action_still_need_overlap_recency_and_two_publishers():
    kw = v._extract_keywords("European Central Bank holds interest rates steady in Frankfurt")
    assert v._claim_action_terms(kw) == []
    stance = lambda rel, date: v._classify_article_stance("t", "", NEWS, rel, kw, date)[0]
    assert stance(0.59, "2026-12-01") == "Contextual"
    assert stance(0.60, "2026-12-01") == "Supporting"
    assert stance(0.90, "2025-01-01") == "Contextual"
    assert stance(0.90, "Date unavailable") == "Supporting"  # unknown dates are not penalised
    assert v._classify_article_stance("t", "", "General Web / News Source", 1.0, kw, "2026-12-01")[0] == "Contextual"


def test_a_single_rated_fact_check_is_enough():
    item = v.EvidenceItem("t", "u", "PolitiFact", "politifact.com", "Recognized Fact-Checker", "p", "2026-12-01",
                          "", "Supporting", 0.9, "r", factual_rating="True")
    assert v._determine_evidence_outcome([item], [], [])[0] == OUTCOME_SUPPORTED
    item.factual_rating = ""
    assert v._determine_evidence_outcome([item], [], [])[0] == OUTCOME_INSUFFICIENT


def test_real_like_style_never_gives_a_real_verdict_when_sources_found_no_confirmation(monkeypatch, tmp_path):
    from utils.constants import LABEL_FAKE, LABEL_REAL
    from utils.predictor import PredictionResult
    from utils.report import compute_verdict

    searched = _verify(
        MODI_CLAIM,
        [("Prime Minister Modi praises role of teachers", "The Hindu", "thehindu.com", RECENT)],
        monkeypatch,
        tmp_path,
    )
    assert searched.success and searched.assessment_outcome == OUTCOME_INSUFFICIENT
    real_like = PredictionResult(success=True, predicted_label=LABEL_REAL, prob_real=0.826, prob_fake=0.174)
    category, title, reason = compute_verdict(real_like, searched)
    assert category == "UNCERTAIN" and "Unconfirmed" in title and "found no reliable" in reason

    # With the live check off, the style-only fallback still applies and says so.
    category_off, _, reason_off = compute_verdict(real_like, None)
    assert category_off == "REAL" and "not checked" in reason_off
    # The fake-like fallback is unchanged.
    fake_like = PredictionResult(success=True, predicted_label=LABEL_FAKE, prob_real=0.1, prob_fake=0.9)
    assert compute_verdict(fake_like, searched)[0] == "FAKE"
