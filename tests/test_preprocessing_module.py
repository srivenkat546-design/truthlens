"""Unit tests for text preprocessing and dataset preparation."""

import pandas as pd
import pytest

from utils.preprocessing import clean_text, preprocess_data


def test_clean_text_normalizes_urls_html_numbers_and_whitespace():
    raw = "  <p>BREAKING: Check https://example.com/news?id=123 & www.test.org!! 2026 Report.</p>  "
    cleaned = clean_text(raw)
    assert cleaned == "breaking check report"


def test_clean_text_handles_missing_and_non_string_values():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text(12345) == ""
    assert clean_text("   !!! 12345   ") == ""


def test_preprocess_data_handles_missing_values_duplicates_and_groups(tmp_path):
    csv_path = tmp_path / "sample_welfake.csv"
    df = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4],
            "title": [
                "Reuters reports Senate passes bill",
                None,
                "Reuters reports Senate passes bill",
                "SHOCKING HOAX ALERT",
                "   ",
            ],
            "text": [
                "WASHINGTON (Reuters) - The Senate voted Tuesday on the infrastructure package.",
                "Some standalone body text about election policy.",
                "WASHINGTON (Reuters) - The Senate voted Tuesday on the infrastructure package.",
                None,
                "",
            ],
            "label": [0, 1, 0, 1, 0],
        }
    )
    df.to_csv(csv_path, index=False)

    processed = preprocess_data(csv_path, include_groups=False)
    assert list(processed.columns) == ["news", "label"]
    # Row 2 is exact duplicate of Row 0; Row 4 is empty after cleaning -> 3 rows remain
    assert len(processed) == 3

    grouped = preprocess_data(csv_path, include_groups=True)
    assert list(grouped.columns) == ["news", "label", "group_id"]
    assert len(grouped) == 3
    assert grouped["group_id"].nunique() == 3


def test_preprocess_data_raises_on_missing_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"headline": ["hello"], "label": [0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        preprocess_data(bad_csv)
