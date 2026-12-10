"""Tests for the pure HTML components in ui/components.py."""

from types import SimpleNamespace

from ui import components as ui
from utils.verification import EvidenceItem, ProviderStatus


def _item(**overrides):
    base = dict(
        title="Council approves metro line",
        url="https://example.org/a",
        source_name="Example Times",
        source_domain="example.org",
        source_category="Established News Organization",
        provider="Google News RSS",
        published_date="2024-05-01",
        snippet="",
        stance="Supporting",
        relevance_score=0.8,
        relevance_reason="matched keywords: metro, council.",
    )
    base.update(overrides)
    return EvidenceItem(**base)


def test_verdict_panel_has_text_label_and_icon_for_every_state():
    for category, label in (
        ("REAL", "Real / Good news"),
        ("FAKE", "Fake / Misleading news"),
        ("UNCERTAIN", "Uncertain - verify carefully"),
    ):
        out = ui.verdict_panel_html(category, "Title", "Reason", "2024-01-01 00:00:00 UTC", "live sources")
        assert label in out and "<svg" in out and "2024-01-01" in out and "live sources" in out
    # three different icon shapes, so state never relies on colour alone
    icons = {ui.VERDICT_STATES[c][1] for c in ui.VERDICT_STATES}
    assert len(icons) == 3


def test_unknown_verdict_category_falls_back_to_uncertain():
    assert "cp-verdict-uncertain" in ui.verdict_panel_html("???", "t", "r", "now", "b")


def test_evidence_card_escapes_external_text_and_blocks_non_http_links():
    hostile = _item(title='<script>alert(1)</script>', source_name='<img src=x onerror=1>', url="javascript:alert(1)")
    out = ui.evidence_card_html(hostile, "evidence-contradicting")
    assert "<script>" not in out and "<img" not in out and "javascript:" not in out
    assert "&lt;script&gt;" in out
    assert "Open original source" not in out  # no link is offered for an unsafe URL


def test_evidence_card_shows_all_source_metadata_and_safe_link():
    out = ui.evidence_card_html(_item(factual_rating="False"), "evidence-supporting")
    for expected in (
        "Council approves metro line", "Example Times", "2024-05-01",
        "Established News Organization", "Supporting", "Fact-check rating: False",
        'href="https://example.org/a"', 'rel="noopener noreferrer"', "Why it was matched",
    ):
        assert expected in out


def test_score_bar_clamps_and_labels_scores():
    out = ui.score_bar_html(0.147, 0.853)
    assert "14.7%" in out and "85.3%" in out and "Real-like score" in out and "Fake-like score" in out
    assert "width:100.00%" in ui.score_bar_html(7, -3)


def test_provider_status_rows_reflect_real_statuses():
    out = ui.provider_status_html(
        [
            ProviderStatus("Google News RSS", "ok", "Retrieved 2 news article(s).", 2),
            ProviderStatus("GDELT News Archive", "error", "Request timed out."),
            ProviderStatus("GNews API", "skipped_no_key", "Skipped."),
        ]
    )
    assert "Responded" in out and "Unavailable" in out and "Not set up (optional)" in out
    assert "Request timed out." in out
    assert ui.provider_status_html([]) == ""


def test_confusion_matrix_and_comparison_table_use_given_numbers_only():
    cm = ui.confusion_matrix_html([[10, 2], [3, 15]])
    assert all(n in cm for n in (">10<", ">2<", ">3<", ">15<"))
    assert ui.confusion_matrix_html(None) == "" and ui.confusion_matrix_html([[1]]) == ""
    table = ui.comparison_table_html(
        [{"model_name": "A", "accuracy": 0.9}, {"model_name": "B", "accuracy": 0.8, "roc_auc": 0.91}], "B"
    )
    assert "90.00%" in table and "80.00%" in table and "0.9100" in table and "In use" in table
    assert table.count("In use") == 1


def test_indicator_chips_and_empty_states():
    chips = ui.indicator_chips_html(
        [{"term": "breaking", "direction": "Fake-like pattern"}, {"term": "said", "direction": "Real-like pattern"}]
    )
    assert "breaking" in chips and "fake-like" in chips and "real-like" in chips
    assert ui.indicator_chips_html([]) == ""
    assert "Nothing here" in ui.empty_state_html("Nothing here", "body")
    assert "0" in ui.source_tally_html(0, 0, 0)
    obj = SimpleNamespace(title="t")  # objects missing fields must not crash a card
    assert "Unknown publisher" in ui.evidence_card_html(obj, "evidence-contextual")
