"""End-to-end UI tests: drive the real Streamlit app with AppTest.

The real saved models are used. Only the outbound HTTP call is replaced, so the
tests are deterministic and never touch the network.
"""

import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from tests.test_verification import DummyResponse
from utils.constants import EVALUATION_REPORT_PATH, HEADLINE_EVAL_PATH, PIPELINE_PATH

APP = str(Path(__file__).resolve().parents[1] / "app.py")
HEADLINE = "NASA confirms discovery of water ice on the sunlit surface of the Moon"
ARTICLE = " ".join(
    ["The city council voted on Tuesday to approve funding for a new metro line to the airport, officials said."] * 4
)

pytestmark = pytest.mark.skipif(not Path(PIPELINE_PATH).exists(), reason="trained model files not present")


def _rss(entries):
    items = "".join(
        f"<item><title>{t} - {s}</title><link>https://example.org/{i}</link>"
        f'<pubDate>Tue, 01 Dec 2026 16:00:00 GMT</pubDate><source url="https://{d}">{s}</source></item>'
        for i, (t, s, d) in enumerate(entries)
    )
    return f"<rss><channel>{items}</channel></rss>".encode()


SUPPORT = [
    ("NASA confirms water ice discovery on sunlit surface of the Moon", "Reuters", "reuters.com"),
    ("NASA confirms discovery of water ice on sunlit Moon surface", "BBC News", "bbc.com"),
]
DEBUNK = [("Fact check: NASA Moon water ice discovery claim is a hoax", "Snopes", "snopes.com")]


def _http(rss_entries=None, fail=False):
    def fake_get(url, params=None, headers=None, timeout=None, **kwargs):
        if fail:
            raise requests.ConnectionError("offline")
        if "news.google.com" in url:
            resp = DummyResponse(200, {})
            resp.content = _rss(rss_entries or [])
            return resp
        if "wikipedia.org" in url:
            return DummyResponse(200, {"query": {"search": []}})
        return DummyResponse(200, {"articles": []})

    return fake_get


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    monkeypatch.setattr("utils.verification.load_env_file", lambda env_path=None: None)

    def start(http=None):
        monkeypatch.setattr(requests, "get", http or _http(fail=True))
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        assert not at.exception
        return at

    return start


def _page_text(at):
    # Skip the injected stylesheet so class names in CSS do not count as page content.
    return "\n".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def _analyze(at, text, live=True):
    at.text_area(key="cp_text_input").set_value(text)
    at.toggle(key="cp_run_external").set_value(live)
    at.button(key="cp_analyze_text").click().run()
    assert not at.exception
    return at


def test_home_shows_workspace_and_no_fake_results(app):
    at = app()
    text = _page_text(at)
    assert "Know what&#x27;s real" in text or "Know what's real" in text
    assert "cp-verdict" not in text and "cp_report" not in at.session_state
    assert at.button(key="cp_analyze_text") is not None
    assert "How verification works" in text


def test_empty_and_too_short_input_show_validation_not_a_verdict(app):
    at = app()
    at.button(key="cp_analyze_text").click().run()
    assert any("enter a news headline" in w.value.lower() for w in at.warning)
    _analyze(at, "too short")
    assert any("too short" in w.value.lower() for w in at.warning)
    assert "cp_report" not in at.session_state


def test_example_button_fills_the_editor_without_running_analysis(app):
    at = app()
    first_example = next(b for b in at.button if str(b.key).startswith("cp_ex_"))
    first_example.click().run()
    assert at.text_area(key="cp_text_input").value
    assert "cp_report" not in at.session_state


def test_headline_with_live_check_off_uses_headline_model_and_says_so(app):
    at = _analyze(app(), HEADLINE, live=False)
    text = _page_text(at)
    assert at.session_state["cp_ver"] is None
    assert "Headline and short-claim model" in text
    assert "Live source check was turned off" in text
    assert "writing-style model only" in text
    assert "Evidence explorer" not in text
    ml = at.session_state["cp_ml"]
    assert f"{ml.prob_real * 100:.1f}%" in text and f"{ml.prob_fake * 100:.1f}%" in text


def test_long_article_routes_to_full_article_model(app):
    at = _analyze(app(), ARTICLE, live=False)
    assert at.session_state["cp_ml"].word_count >= 30
    assert "Full-article model" in _page_text(at)


def test_supported_claim_gives_real_verdict_with_linked_evidence(app):
    at = _analyze(app(_http(SUPPORT)), HEADLINE)
    text = _page_text(at)
    assert at.session_state["cp_report"].verdict_category == "REAL"
    assert "cp-verdict-real" in text and "Real / Good news" in text
    assert "Based on <strong>live sources</strong>" in text
    assert 'href="https://example.org/0"' in text and "Reuters" in text
    assert "No contradicting evidence found." in text


def test_debunked_claim_gives_fake_verdict(app):
    at = _analyze(app(_http(DEBUNK)), HEADLINE)
    text = _page_text(at)
    assert at.session_state["cp_report"].verdict_category == "FAKE"
    assert "cp-verdict-fake" in text and "Fake / Misleading news" in text
    assert "No supporting evidence found." in text and "not proof that a claim is false" in text


def test_mixed_evidence_gives_uncertain_as_a_normal_result(app):
    at = _analyze(app(_http(SUPPORT + DEBUNK)), HEADLINE)
    text = _page_text(at)
    assert at.session_state["cp_report"].verdict_category == "UNCERTAIN"
    assert "cp-verdict-uncertain" in text and "Uncertain - verify carefully" in text
    assert not at.error


def test_source_failure_is_reported_and_not_presented_as_evidence(app):
    at = _analyze(app(_http(fail=True)), HEADLINE)
    text = _page_text(at)
    assert at.session_state["cp_ver"].success is False
    assert "Live source verification was unavailable." in text
    assert "This verdict rests on writing style alone." in text
    assert "cp-tally" not in text  # no zero counts that could read as "nothing found"


def test_report_download_summary_and_reset(app):
    at = _analyze(app(_http(SUPPORT)), HEADLINE)
    from utils.report import report_to_markdown

    md = report_to_markdown(at.session_state["cp_report"])
    assert md.startswith("# TruthLens") and "https://example.org/0" in md
    assert any(at.session_state["cp_report"].verdict_title in c.value for c in at.code)
    at.button(key="cp_reset").click().run()
    assert "cp_report" not in at.session_state and at.text_area(key="cp_text_input").value == ""
    assert "cp-verdict" not in _page_text(at)


def _run_page(func_name):
    def script(name):
        import app as app_module
        from ui.theme import inject_theme

        inject_theme()
        getattr(app_module, name)()

    at = AppTest.from_function(script, args=(func_name,), default_timeout=60)
    at.run()
    assert not at.exception
    return _page_text(at)


def test_model_insights_shows_only_numbers_from_the_evaluation_reports():
    text = _run_page("render_about_page")
    article = json.loads(Path(EVALUATION_REPORT_PATH).read_text(encoding="utf-8"))
    headline = json.loads(Path(HEADLINE_EVAL_PATH).read_text(encoding="utf-8"))
    chosen = next(m for m in article["model_comparisons"] if m["model_name"] == article["selected_model"])
    for expected in (
        f"{chosen['accuracy'] * 100:.2f}%",
        f"{chosen['macro_f1']:.4f}",
        f"{chosen['cv_accuracy_mean'] * 100:.2f}%",
        f"{article['dataset']['deduplicated_records']:,}",
        f"{headline['accuracy'] * 100:.2f}%",
        f"{headline['roc_auc']:.4f}",
        f"{headline['total_records']:,}",
    ):
        assert expected in text, expected
    assert "is not accuracy on every news claim" in text


def test_about_page_renders():
    text = _run_page("render_product_page")
    assert "How a verdict is decided" in text and "No stored history" in text
