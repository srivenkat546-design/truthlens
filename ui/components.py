"""Reusable UI components for TruthLens.

Every function here is pure: it takes plain values and returns an HTML string
built from the ``cp-`` classes in ``ui/theme.py``. Nothing in this module calls
the ML or verification code, and nothing invents data - a component only shows
what it is handed. All dynamic text is HTML-escaped because evidence titles and
publisher names come from external websites.
"""

from html import escape
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- icons
_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{}</svg>'
)
ICONS = {
    # Each verdict state has its own shape, so state never depends on colour alone.
    "check": _SVG.format('<circle cx="12" cy="12" r="9.5"/><path d="M7.5 12.5l3 3 6-6.5"/>'),
    "cross": _SVG.format('<path d="M8 2.5h8l5.5 5.5v8L16 21.5H8L2.5 16V8z"/><path d="M9 9l6 6M15 9l-6 6"/>'),
    "question": _SVG.format(
        '<path d="M12 3L2.5 20h19z"/><path d="M10.4 11.2a1.7 1.7 0 113 1.2c-.6.6-1.3 1-1.3 2"/>'
        '<path d="M12.05 17.2h.01"/>'
    ),
    "info": _SVG.format('<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5.5M12 7.6h.01"/>'),
    "warn": _SVG.format('<path d="M12 3L2.5 20h19z"/><path d="M12 10v4.5M12 17.3h.01"/>'),
    "open": _SVG.format('<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v5a1 1 0 01-1 1H5a1 1 0 01-1-1V7a1 1 0 011-1h5"/>'),
    "book": _SVG.format('<path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2z"/><path d="M4 19V5M9 8h6"/>'),
    "minus": _SVG.format('<circle cx="12" cy="12" r="9.5"/><path d="M8 12h8"/>'),
}

_LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" role="img" '
    'aria-label="TruthLens logo"><defs><linearGradient id="tlg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#1B2B4B"/><stop offset="1" stop-color="#0E1B33"/></linearGradient></defs>'
    '<rect width="40" height="40" rx="12" fill="url(#tlg)"/>'
    '<circle cx="18" cy="18" r="9" fill="rgba(140,155,255,0.22)" stroke="#FFFFFF" stroke-width="2.4"/>'
    '<path d="M24.8 24.8L31 31" stroke="#8C9BFF" stroke-width="3.2" stroke-linecap="round"/>'
    '<path d="M14.2 18.3l2.7 2.7 5-5.6" fill="none" stroke="#FFFFFF" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def intro_html(name: str = "TruthLens", tagline: str = "Know what's real.") -> str:
    """Opening animation: a magnifying lens sweeps across the blurred name and brings it into focus.

    Pure CSS (see the "Intro" section of ui/theme.py). It plays once, then hides itself and
    stops receiving clicks. People who ask their device for reduced motion do not see it.
    """
    safe = escape(name)
    return (
        '<div class="tl-intro" aria-hidden="true"><div class="tl-intro-stage">'
        f'<div class="tl-word tl-word-blur">{safe}</div>'
        f'<div class="tl-word tl-word-sharp">{safe}</div>'
        '<div class="tl-lens"><span class="tl-lens-glass"></span><span class="tl-lens-handle"></span></div>'
        f'</div><div class="tl-tag">{escape(tagline)}</div></div>'
    )


def _safe_url(url: Any) -> str:
    """Only http(s) links are rendered as links; anything else becomes '#'."""
    text = str(url or "").strip()
    return escape(text, quote=True) if text.lower().startswith(("http://", "https://")) else "#"


def _pct(value: float) -> float:
    return max(0.0, min(1.0, float(value))) * 100.0


# --------------------------------------------------------------------------- brand / headings
def brand_html() -> str:
    return (
        f'<div class="cp-brand">{_LOGO}<div><div class="cp-brand-name">TruthLens</div>'
        '<div class="cp-brand-tag">News analysis and fact verification</div></div></div>'
    )


def hero_html(headline: str, description: str) -> str:
    return f'<div class="cp-hero"><h1>{escape(headline)}</h1><p>{escape(description)}</p></div>'


def page_title_html(title: str, description: str) -> str:
    return f'<div class="cp-page-title"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>'


def section_heading_html(title: str, sub: str = "") -> str:
    sub_html = f'<p class="cp-h2-sub">{escape(sub)}</p>' if sub else ""
    return f'<h2 class="cp-h2">{escape(title)}</h2>{sub_html}'


def notice_html(kind: str, title: str, body: str = "") -> str:
    """kind: info | warn | error | ok."""
    icon = {"info": "info", "warn": "warn", "error": "cross", "ok": "check"}.get(kind, "info")
    role = "alert" if kind == "error" else "status"
    body_html = escape(body) if body else ""
    return (
        f'<div class="cp-notice cp-notice-{escape(kind)}" role="{role}">{ICONS[icon]}'
        f"<div><b>{escape(title)}</b>{body_html}</div></div>"
    )


def empty_state_html(title: str, body: str) -> str:
    return f'<div class="cp-empty"><b>{escape(title)}</b>{escape(body)}</div>'


# --------------------------------------------------------------------------- verdict
VERDICT_STATES = {
    "REAL": ("real", "check", "Real / Good news"),
    "FAKE": ("fake", "cross", "Fake / Misleading news"),
    "UNCERTAIN": ("uncertain", "question", "Uncertain - verify carefully"),
}


def verdict_panel_html(category: str, title: str, reason: str, timestamp: str, basis: str) -> str:
    """Main verdict. Uncertain is a full result state, not an error."""
    css, icon, label = VERDICT_STATES.get(category, VERDICT_STATES["UNCERTAIN"])
    return (
        f'<section class="cp-verdict cp-verdict-{css}" aria-label="Verdict: {escape(label)}">'
        f'<div class="cp-verdict-icon">{ICONS[icon]}</div><div>'
        f'<p class="cp-verdict-label">{escape(label)}</p>'
        f'<h2 class="cp-verdict-title">{escape(title)}</h2>'
        f'<p class="cp-verdict-reason">{escape(reason)}</p>'
        f'<div class="cp-verdict-meta"><span>Based on <strong>{escape(basis)}</strong></span>'
        f"<span>Analyzed <strong>{escape(timestamp)}</strong></span></div>"
        "</div></section>"
    )


# --------------------------------------------------------------------------- language model panel
def score_bar_html(prob_real: float, prob_fake: float) -> str:
    real, fake = _pct(prob_real), _pct(prob_fake)
    return (
        '<div class="cp-score-row">'
        f'<div class="cp-score-side"><span class="cp-score-num cp-real-ink">{real:.1f}%</span>'
        f'<span class="cp-score-name cp-real-ink">{ICONS["check"]}Real-like score</span></div>'
        f'<div class="cp-score-side right"><span class="cp-score-num cp-fake-ink">{fake:.1f}%</span>'
        f'<span class="cp-score-name cp-fake-ink">Fake-like score{ICONS["cross"]}</span></div></div>'
        f'<div class="cp-bar" role="img" aria-label="Real-like {real:.1f} percent, fake-like {fake:.1f} percent">'
        f'<div class="cp-bar-real" style="width:{real:.2f}%"></div>'
        f'<div class="cp-bar-fake" style="width:{fake:.2f}%"></div></div>'
        '<div class="cp-bar-mid"></div>'
    )


def indicator_chips_html(indicators: Iterable[Dict[str, str]]) -> str:
    """Terms the classifier weighted most for this text (from the existing pipeline)."""
    chips = []
    for ind in indicators:
        fake_like = str(ind.get("direction", "")).lower().startswith("fake")
        css, icon, word = ("fake", "cross", "fake-like") if fake_like else ("real", "check", "real-like")
        chips.append(
            f'<span class="cp-chip cp-chip-{css}">{ICONS[icon]}{escape(str(ind.get("term", "")))}'
            f'<span class="cp-off" style="font-weight:500">{word}</span></span>'
        )
    return f'<div class="cp-chips">{"".join(chips)}</div>' if chips else ""


def panel_open_html(title: str, kicker: str, tag: str = "") -> str:
    tag_html = f'<span class="cp-tag">{escape(tag)}</span>' if tag else ""
    return (
        f'<div class="cp-panel-head"><div><h3 class="cp-h3">{escape(title)}</h3>'
        f'<p class="cp-panel-kicker">{escape(kicker)}</p></div>{tag_html}</div>'
    )


# --------------------------------------------------------------------------- live sources panel
def source_tally_html(n_supporting: int, n_contradicting: int, n_background: int) -> str:
    cells = [
        (n_supporting, "cp-real-ink", "check", "Supporting"),
        (n_contradicting, "cp-fake-ink", "cross", "Contradicting"),
        (n_background, "cp-context-ink", "book", "Background"),
    ]
    inner = "".join(
        f'<div class="cp-tally-cell"><div class="cp-tally-num">{int(n)}</div>'
        f'<div class="cp-tally-name {ink}">{ICONS[icon]}{name}</div></div>'
        for n, ink, icon, name in cells
    )
    return f'<div class="cp-tally">{inner}</div>'


def outcome_html(outcome: str, summary: str) -> str:
    return (
        f'<div class="cp-outcome"><span class="cp-off">Assessment</span><b>{escape(outcome)}</b></div>'
        f'<p class="cp-prose" style="margin-top:0.35rem">{escape(summary)}</p>'
    )


PROVIDER_STATES = {
    "ok": ("cp-ok", "check", "Responded"),
    "no_results": ("cp-off", "minus", "No matches"),
    "skipped_no_key": ("cp-off", "minus", "Not set up (optional)"),
    "error": ("cp-bad", "cross", "Unavailable"),
    "rate_limited": ("cp-warn", "warn", "Rate limited"),
}


def provider_status_html(statuses: Sequence[Any]) -> str:
    """One row per external source that was contacted, with its real status."""
    rows = []
    for s in statuses:
        css, icon, label = PROVIDER_STATES.get(getattr(s, "status", ""), ("cp-off", "minus", "Unknown"))
        rows.append(
            f"<li><span>{escape(str(getattr(s, 'provider', '')))}</span>"
            f'<span class="cp-prov-state {css}">{ICONS[icon]}{label}</span>'
            f'<span class="cp-prov-msg">{escape(str(getattr(s, "message", "")))}</span></li>'
        )
    return f'<ul class="cp-providers">{"".join(rows)}</ul>' if rows else ""


# --------------------------------------------------------------------------- evidence
STANCE_STYLES = {
    "evidence-supporting": ("supporting", "check"),
    "evidence-contradicting": ("contradicting", "cross"),
    "evidence-contextual": ("contextual", "book"),
}


def evidence_column_head_html(variant: str, title: str, count: int) -> str:
    css, icon = STANCE_STYLES.get(variant, STANCE_STYLES["evidence-contextual"])
    return (
        f'<div class="cp-ev-colhead {css}">{ICONS[icon]}<span>{escape(title)}</span>'
        f'<span class="cp-count">{int(count)}</span></div>'
    )


def evidence_card_html(item: Any, variant: str) -> str:
    """Source card. `item` is a utils.verification.EvidenceItem (or any object with its fields)."""
    css, icon = STANCE_STYLES.get(variant, STANCE_STYLES["evidence-contextual"])
    url = _safe_url(getattr(item, "url", ""))
    rating = str(getattr(item, "factual_rating", "") or "").strip()
    rating_html = (
        f'<span class="cp-stance cp-rating">Fact-check rating: {escape(rating)}</span>' if rating else ""
    )
    why = str(getattr(item, "relevance_reason", "") or "").strip()
    why_html = f'<p class="cp-ev-why">Why it was matched: {escape(why)}</p>' if why else ""
    title = escape(str(getattr(item, "title", "") or "Untitled source"))
    if url == "#":
        title_html, open_html = title, ""
    else:
        link = f'href="{url}" target="_blank" rel="noopener noreferrer"'
        title_html = f"<a {link}>{title}</a>"
        open_html = f'<a class="cp-ev-open" {link}>Open original source{ICONS["open"]}</a>'
    return (
        f'<article class="cp-ev"><div class="cp-ev-top">'
        f'<span class="cp-stance {css}">{ICONS[icon]}{escape(str(getattr(item, "stance", "")))}</span>'
        f'<span class="cp-tag">{escape(str(getattr(item, "source_category", "")))}</span>{rating_html}</div>'
        f'<h4 class="cp-ev-title">{title_html}</h4>'
        f'<div class="cp-ev-meta"><span><b>{escape(str(getattr(item, "source_name", "") or "Unknown publisher"))}</b></span>'
        f'<span>{escape(str(getattr(item, "published_date", "") or "Date unavailable"))}</span></div>'
        f"{why_html}{open_html}</article>"
    )


# --------------------------------------------------------------------------- explainer blocks
def steps_html(steps: Sequence[Tuple[str, str]]) -> str:
    """A real sequence, so it is numbered."""
    inner = "".join(
        f'<div class="cp-step"><div class="cp-step-n">{i}</div><h3>{escape(t)}</h3><p>{escape(b)}</p></div>'
        for i, (t, b) in enumerate(steps, 1)
    )
    return f'<div class="cp-steps">{inner}</div>'


def facts_html(facts: Sequence[Tuple[str, Sequence[str]]]) -> str:
    blocks = []
    for title, lines in facts:
        if len(lines) == 1:
            body = f"<p>{escape(lines[0])}</p>"
        else:
            body = "<ul>" + "".join(f"<li>{escape(x)}</li>" for x in lines) + "</ul>"
        blocks.append(f'<div class="cp-fact"><h3>{escape(title)}</h3>{body}</div>')
    return f'<div class="cp-facts">{"".join(blocks)}</div>'


# --------------------------------------------------------------------------- model insights
def kpi_tiles_html(tiles: Sequence[Tuple[str, str, str]]) -> str:
    inner = "".join(
        f'<div class="cp-kpi"><div class="cp-kpi-label">{escape(label)}</div>'
        f'<div class="cp-kpi-value">{escape(value)}</div>'
        + (f'<div class="cp-kpi-note">{escape(note)}</div>' if note else "")
        + "</div>"
        for label, value, note in tiles
    )
    return f'<div class="cp-kpis">{inner}</div>'


def _meter(value: float, dim: bool) -> str:
    pct = _pct(value)
    return (
        f'<div class="cp-meter{" dim" if dim else ""}"><span>{pct:.2f}%</span>'
        f'<i style="--w:{pct:.2f}%"></i></div>'
    )


def comparison_table_html(models: Sequence[Dict[str, Any]], selected: str = "") -> str:
    """Model comparison straight from evaluation_report.json. Missing fields show as a dash."""
    head = (
        "<tr><th>Model</th><th>Holdout accuracy</th><th>Macro F1</th>"
        '<th>5-fold CV accuracy</th><th class="num">ROC-AUC</th></tr>'
    )
    rows = []
    for m in models:
        name = str(m.get("model_name", "Unnamed model"))
        is_sel = bool(selected) and name == selected
        tag = ' <span class="cp-tag">In use</span>' if is_sel else ""

        def cell(key: str) -> str:
            val = m.get(key)
            return _meter(val, not is_sel) if isinstance(val, (int, float)) else "-"

        auc = m.get("roc_auc")
        auc_txt = f"{auc:.4f}" if isinstance(auc, (int, float)) else "-"
        rows.append(
            f'<tr><td class="name">{escape(name)}{tag}</td>'
            f'<td data-label="Holdout accuracy">{cell("accuracy")}</td>'
            f'<td data-label="Macro F1">{cell("macro_f1")}</td>'
            f'<td data-label="5-fold CV accuracy">{cell("cv_accuracy_mean")}</td>'
            f'<td class="num" data-label="ROC-AUC">{auc_txt}</td></tr>'
        )
    return f'<div class="cp-table-wrap"><table class="cp-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def confusion_matrix_html(matrix: Optional[List[List[int]]]) -> str:
    """2x2 holdout confusion matrix. Rows = actual, columns = predicted; index 0 = real, 1 = fake."""
    try:
        (tn, fp), (fn, tp) = matrix  # type: ignore[misc]
        tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    except (TypeError, ValueError):
        return ""

    def c(n: int, label: str, hit: bool) -> str:
        return f'<div class="cp-cm-c {"hit" if hit else "miss"}"><b>{n:,}</b><span>{label}</span></div>'

    return (
        '<div class="cp-cm" role="img" aria-label="Confusion matrix on the holdout set">'
        '<div></div><div class="cp-cm-h top">Predicted real</div><div class="cp-cm-h top">Predicted fake</div>'
        f'<div class="cp-cm-h">Actually real</div>{c(tn, "correct", True)}{c(fp, "real marked fake", False)}'
        f'<div class="cp-cm-h">Actually fake</div>{c(fn, "fake marked real", False)}{c(tp, "correct", True)}'
        "</div>"
    )


def definition_list_html(pairs: Sequence[Tuple[str, str]]) -> str:
    inner = "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in pairs)
    return f'<dl class="cp-dl">{inner}</dl>'


def panel_html(inner: str) -> str:
    return f'<div class="cp-panel">{inner}</div>'


def footer_html(text: str) -> str:
    return f'<div class="cp-footer">{escape(text)}</div>'
