"""Tests for image OCR extraction, Google News RSS, headline routing, and verdict logic."""

from io import BytesIO

from PIL import Image, ImageDraw

from utils.constants import HEADLINE_PIPELINE_PATH, LABEL_FAKE, LABEL_REAL
from utils.ocr import extract_text_from_image
from utils.predictor import load_ml_pipeline, predict_news
from utils.report import build_final_report
from utils.verification import verify_claim
from tests.test_verification import DummyResponse


def test_ocr_extracts_text_from_news_image():
    img = Image.new("RGB", (920, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 70), "Federal Reserve holds interest rates steady", fill="black")
    buf = BytesIO()
    img.save(buf, format="PNG")

    res = extract_text_from_image(buf.getvalue())
    assert res.success
    assert "federal" in res.extracted_text.lower() or "reserve" in res.extracted_text.lower()
    assert res.line_count >= 1


def test_ocr_rejects_empty_tiny_and_corrupted_images():
    assert not extract_text_from_image(b"").success
    assert not extract_text_from_image(b"not-an-image").success

    tiny = Image.new("RGB", (10, 10), "white")
    buf = BytesIO()
    tiny.save(buf, format="PNG")
    tiny_res = extract_text_from_image(buf.getvalue())
    assert not tiny_res.success
    assert "too small" in tiny_res.error_message.lower()


def test_google_news_rss_parsing_and_real_verdict(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>NASA water ice discovery on sunlit Moon surface confirmed - NASA</title>
          <link>https://news.google.com/rss/articles/example123</link>
          <pubDate>Tue, 24 Mar 2026 07:00:00 GMT</pubDate>
          <source url="https://www.nasa.gov">NASA</source>
        </item>
        <item>
          <title>NASA confirms water ice discovery on sunlit surface of the Moon - Reuters</title>
          <link>https://news.google.com/rss/articles/example456</link>
          <pubDate>Tue, 24 Mar 2026 09:00:00 GMT</pubDate>
          <source url="https://www.reuters.com">Reuters</source>
        </item>
      </channel>
    </rss>"""

    class XmlResp(DummyResponse):
        def __init__(self, content):
            super().__init__(200)
            self.content = content

    def mock_get(url, **kw):
        if "news.google.com/rss" in url:
            return XmlResp(rss_xml)
        if "gdeltproject.org" in url:
            return DummyResponse(200, {"articles": []})
        return DummyResponse(200, {"query": {"search": []}})

    ver = verify_claim(
        "NASA confirms discovery of water ice on the sunlit surface of the Moon.",
        http_get=mock_get,
        env_path=tmp_path / "no.env",
    )
    assert ver.success
    # Two independent publishers are required before a claim counts as supported.
    assert len(ver.supporting_evidence) == 2
    assert ver.supporting_evidence[0].source_category == "Government / Official Institution"
    assert ver.supporting_evidence[0].published_date == "2026-03-24"

    # Even if a headline ML model leans fake on short text, corroborated evidence produces REAL verdict
    fake_ml = predict_news(
        "NASA confirms discovery of water ice on the sunlit surface of the Moon.",
        input_mode="Headline",
        headline_pipeline=load_ml_pipeline(pipeline_path=HEADLINE_PIPELINE_PATH)[0]
        if HEADLINE_PIPELINE_PATH.exists()
        else None,
    )
    report = build_final_report(fake_ml, ver)
    assert report.verdict_category == "REAL"


def test_headline_model_distinguishes_sample_real_and_fake():
    if not HEADLINE_PIPELINE_PATH.exists():
        return
    hp, _ = load_ml_pipeline(pipeline_path=HEADLINE_PIPELINE_PATH)
    real_res = predict_news(
        "Supreme Court rejects emergency appeal over state voting rules.",
        input_mode="Headline",
        headline_pipeline=hp,
    )
    fake_res = predict_news(
        "SHOCKING: Alien spaceship discovered buried under Antarctica ice sheet [VIDEO]",
        input_mode="Headline",
        headline_pipeline=hp,
    )
    assert real_res.success and real_res.predicted_label == LABEL_REAL
    assert fake_res.success and fake_res.predicted_label == LABEL_FAKE
