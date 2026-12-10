"""Shared test setup."""

from datetime import datetime, timezone

import pytest

from utils import verification


@pytest.fixture(autouse=True)
def pinned_today(monkeypatch):
    """Pin "today" for the source-recency rule so fixtures with fixed dates never go stale."""
    monkeypatch.setattr(verification, "_today", lambda: datetime(2026, 12, 7, tzinfo=timezone.utc))


@pytest.fixture(autouse=True)
def no_installed_stance_model(monkeypatch):
    """Tests use the keyword rules unless they pass their own stance model explicitly."""
    monkeypatch.setattr(verification, "get_stance_model", lambda *a, **k: (None, "disabled in tests"))
