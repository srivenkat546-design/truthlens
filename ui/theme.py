"""Design tokens and global stylesheet for TruthLens.

One place for colour, type, spacing and radius. Components in
``ui/components.py`` only use the ``cp-`` classes defined here, so the look of
the whole app can be changed from this file.
"""

import streamlit as st

# Tokens are also exposed to Python so charts/tests can reference them.
TOKENS = {
    "ink": "#0E1B33",        # deep navy: headings, verdict panel
    "ink_2": "#1B2B4B",
    "paper": "#F6F7F9",      # page background
    "surface": "#FFFFFF",    # panels
    "line": "#DDE2EA",       # borders
    "line_strong": "#C3CAD6",
    "text": "#18233A",
    "muted": "#566176",
    "accent": "#3447C9",     # restrained indigo: actions, links
    "accent_dark": "#27369E",
    "accent_tint": "#ECEEFB",
    "real": "#17794C",
    "real_tint": "#E7F4ED",
    "fake": "#B42B2B",
    "fake_tint": "#FBECEB",
    "uncertain": "#8F5500",
    "uncertain_tint": "#FBF1DC",
    "context": "#3B5B8C",
    "context_tint": "#EAF0F8",
}

_FONT_FACES = """
@font-face {
  font-family: "Manrope";
  src: url("app/static/fonts/manrope-latin-wght-normal.woff2") format("woff2");
  font-weight: 200 800; font-style: normal; font-display: swap;
}
@font-face {
  font-family: "Inter";
  src: url("app/static/fonts/inter-latin-wght-normal.woff2") format("woff2");
  font-weight: 100 900; font-style: normal; font-display: swap;
}
"""

_CSS = """
:root {
  --cp-ink: #0E1B33; --cp-ink-2: #1B2B4B; --cp-paper: #F6F7F9; --cp-surface: #FFFFFF;
  --cp-line: #DDE2EA; --cp-line-strong: #C3CAD6; --cp-text: #18233A; --cp-muted: #566176;
  --cp-accent: #3447C9; --cp-accent-dark: #27369E; --cp-accent-tint: #ECEEFB;
  --cp-real: #17794C; --cp-real-tint: #E7F4ED;
  --cp-fake: #B42B2B; --cp-fake-tint: #FBECEB;
  --cp-uncertain: #8F5500; --cp-uncertain-tint: #FBF1DC;
  --cp-context: #3B5B8C; --cp-context-tint: #EAF0F8;
  --cp-display: "Manrope", "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
  --cp-body: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --cp-r-panel: 12px; --cp-r-control: 8px; --cp-r-chip: 6px;
}

/* ---------- Page frame ---------- */
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {
  font-family: var(--cp-body);
}
.stApp { background: var(--cp-paper); color: var(--cp-text); }
[data-testid="stMainBlockContainer"] {
  max-width: 1120px; padding: 4.75rem 1.5rem 4rem;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: var(--cp-display); color: var(--cp-ink); letter-spacing: -0.015em;
}
.stApp a { color: var(--cp-accent); }
[data-testid="stHeader"] {
  background: rgba(246, 247, 249, 0.94); border-bottom: 1px solid var(--cp-line);
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stApp small { color: var(--cp-muted); opacity: 1; }

/* ---------- Top navigation ---------- */
[data-testid="stHeader"] [data-testid="stTopNavLink"],
[data-testid="stHeader"] a[href] {
  font-family: var(--cp-body); font-weight: 550; font-size: 0.92rem;
}

/* ---------- Brand + hero ---------- */
.cp-brand { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 1.9rem; }
.cp-brand-name { font-family: var(--cp-display); font-weight: 750; font-size: 1.05rem; color: var(--cp-ink); line-height: 1.15; }
.cp-brand-tag { font-size: 0.8rem; color: var(--cp-muted); }
.stApp .cp-hero h1 {
  font-family: var(--cp-display); font-weight: 750; color: var(--cp-ink);
  font-size: clamp(2rem, 4.6vw, 3.25rem); line-height: 1.06; letter-spacing: -0.03em;
  margin: 0 0 0.9rem; padding: 0; max-width: 17ch;
}
.cp-hero p { font-size: 1.06rem; line-height: 1.55; color: var(--cp-muted); max-width: 58ch; margin: 0 0 1.6rem; }
.stApp .cp-page-title h1 { font-family: var(--cp-display); font-weight: 750; font-size: clamp(1.7rem, 3.4vw, 2.3rem); letter-spacing: -0.025em; margin: 0 0 0.5rem; padding: 0; color: var(--cp-ink); }
.cp-page-title p { color: var(--cp-muted); max-width: 68ch; line-height: 1.55; margin: 0 0 1.5rem; }
.stApp h2.cp-h2 { padding: 0; font-family: var(--cp-display); font-weight: 700; font-size: 1.28rem; color: var(--cp-ink); letter-spacing: -0.015em; margin: 2.2rem 0 0.3rem; }
.cp-h2-sub { color: var(--cp-muted); font-size: 0.93rem; margin: 0 0 1rem; max-width: 70ch; line-height: 1.5; }
.stApp h3.cp-h3 { padding: 0; font-family: var(--cp-display); font-weight: 700; font-size: 1.02rem; color: var(--cp-ink); margin: 0 0 0.2rem; }

/* ---------- Workspace (the focal panel) ---------- */
.st-key-cp_workspace {
  background: var(--cp-surface); border: 1px solid var(--cp-line-strong);
  border-radius: var(--cp-r-panel); padding: 1.1rem 1.25rem 1.25rem;
}
.stTabs [role="tablist"] {
  gap: 0.25rem; background: var(--cp-paper); padding: 0.25rem; border-radius: 10px;
  border: 1px solid var(--cp-line); width: fit-content; max-width: 100%; margin-bottom: 0.35rem;
}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none; }
.stTabs [data-testid="stTab"] {
  height: auto; padding: 0.5rem 0.95rem; border-radius: 7px; color: var(--cp-muted);
  background: transparent; border: none; margin: 0; cursor: pointer;
}
.stTabs [data-testid="stTab"] p { font-size: 0.93rem; font-weight: 600; }
.stTabs [data-testid="stTab"]:hover { color: var(--cp-ink); }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: var(--cp-surface); color: var(--cp-ink); box-shadow: 0 0 0 1px var(--cp-line-strong); }
.stTabs .react-aria-SelectionIndicator { display: none; }
.stTabs [data-testid="stTab"]:focus-visible { outline: 2px solid var(--cp-accent); outline-offset: 2px; }

.stTextArea textarea {
  font-size: 1rem; line-height: 1.55; border-radius: var(--cp-r-control);
  background: var(--cp-surface); color: var(--cp-text);
}
.stTextArea [data-testid="stTextAreaRootElement"], .stTextArea [data-baseweb="base-input"] {
  background: var(--cp-surface); border-radius: var(--cp-r-control);
}
.stTextArea [data-testid="stTextAreaRootElement"] { border: 1px solid var(--cp-line-strong); }
.stTextArea [data-testid="stTextAreaRootElement"]:focus-within { border-color: var(--cp-accent); box-shadow: 0 0 0 3px var(--cp-accent-tint); }
.stTextArea label p, .stFileUploader label p { font-weight: 600; color: var(--cp-ink); font-size: 0.93rem; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--cp-paper); border: 1.5px dashed var(--cp-line-strong);
  border-radius: var(--cp-r-panel); padding: 1.5rem 1.25rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cp-accent); background: var(--cp-accent-tint); }

.st-key-cp_examples { align-items: center; margin-top: -0.35rem; }
.st-key-cp_examples > div { width: auto !important; flex: 0 0 auto !important; }
.st-key-cp_live_row { border-top: 1px solid var(--cp-line); padding-top: 0.85rem; margin-top: 0.35rem; }
[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] { background: var(--cp-accent-tint); color: var(--cp-accent-dark); }

/* ---------- Buttons ---------- */
.stButton button, .stDownloadButton button {
  border-radius: var(--cp-r-control); font-weight: 600; border: 1px solid var(--cp-line-strong);
  background: var(--cp-surface); color: var(--cp-ink); padding: 0.5rem 1rem;
  transition: background-color 120ms ease, border-color 120ms ease;
}
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--cp-accent); color: var(--cp-accent-dark); background: var(--cp-accent-tint); }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
  background: var(--cp-accent); border-color: var(--cp-accent); color: #FFFFFF; padding: 0.6rem 1.35rem;
}
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover { background: var(--cp-accent-dark); border-color: var(--cp-accent-dark); color: #FFFFFF; }
.stButton button:focus-visible, .stDownloadButton button:focus-visible { outline: 2px solid var(--cp-accent); outline-offset: 2px; box-shadow: none; }
.stButton button[kind="tertiary"] { border: none; background: transparent; padding: 0.15rem 0; color: var(--cp-accent); text-align: left; }
.stButton button[kind="tertiary"]:hover { background: transparent; text-decoration: underline; }

/* ---------- Generic panel ---------- */
.cp-panel { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); padding: 1.15rem 1.25rem; height: 100%; }
.cp-panel-head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 0.4rem 0.75rem; margin-bottom: 0.9rem; }
.cp-panel-kicker { font-size: 0.82rem; color: var(--cp-muted); margin: 0.1rem 0 0; line-height: 1.4; }
.cp-tag { display: inline-flex; align-items: center; gap: 0.3rem; font-size: 0.76rem; font-weight: 600; padding: 0.16rem 0.5rem; border-radius: var(--cp-r-chip); background: var(--cp-paper); color: var(--cp-muted); border: 1px solid var(--cp-line); white-space: nowrap; }

[class*="st-key-cp_panel_"] { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); padding: 1.15rem 1.25rem 1.2rem; height: 100%; }
.st-key-cp_actions { align-items: center; }

/* ---------- Verdict panel (the one bold element) ---------- */
.cp-verdict { background: var(--cp-ink); color: #FFFFFF; border-radius: 14px; padding: 1.6rem 1.75rem 1.5rem; display: grid; grid-template-columns: auto 1fr; gap: 1.25rem; align-items: start; border-top: 6px solid var(--cp-v); }
.cp-verdict-real { --cp-v: #38B37A; }
.cp-verdict-fake { --cp-v: #E5605C; }
.cp-verdict-uncertain { --cp-v: #E6A93A; }
.cp-verdict-icon { width: 60px; height: 60px; border-radius: 14px; background: var(--cp-v); color: var(--cp-ink); display: flex; align-items: center; justify-content: center; }
.cp-verdict-icon svg { width: 34px; height: 34px; }
.cp-verdict-label { font-family: var(--cp-display); font-weight: 750; font-size: 0.95rem; color: var(--cp-v); margin: 0 0 0.25rem; }
.stApp h2.cp-verdict-title { padding: 0; font-family: var(--cp-display); font-weight: 750; font-size: clamp(1.45rem, 3.2vw, 2.1rem); line-height: 1.12; letter-spacing: -0.02em; margin: 0 0 0.55rem; color: #FFFFFF; }
.cp-verdict-reason { font-size: 1.02rem; line-height: 1.55; color: #D5DBE8; margin: 0; max-width: 66ch; }
.cp-verdict-meta { display: flex; flex-wrap: wrap; gap: 0.5rem 1.5rem; margin-top: 1.1rem; padding-top: 0.95rem; border-top: 1px solid rgba(255,255,255,0.16); font-size: 0.86rem; color: #B9C2D4; }
.cp-verdict-meta strong { color: #FFFFFF; font-weight: 600; }

/* ---------- Language score ---------- */
.cp-score-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; margin-bottom: 0.5rem; }
.cp-score-side { display: flex; flex-direction: column; }
.cp-score-side.right { text-align: right; align-items: flex-end; }
.cp-score-num { font-family: var(--cp-display); font-weight: 750; font-size: 1.85rem; line-height: 1; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.cp-score-name { font-size: 0.84rem; font-weight: 600; margin-top: 0.3rem; display: inline-flex; align-items: center; gap: 0.3rem; }
.cp-real-ink { color: var(--cp-real); } .cp-fake-ink { color: var(--cp-fake); }
.cp-score-name svg { width: 14px; height: 14px; }
.cp-bar { display: flex; height: 12px; border-radius: 6px; overflow: hidden; background: var(--cp-line); gap: 2px; }
.cp-bar-real { background: var(--cp-real); } .cp-bar-fake { background: var(--cp-fake); }
.cp-bar-mid { position: relative; height: 0; }
.cp-bar-mid::before { content: ""; position: absolute; left: 50%; top: -15px; width: 2px; height: 18px; background: var(--cp-ink); opacity: 0.55; }
.cp-prose { font-size: 0.92rem; line-height: 1.55; color: var(--cp-text); margin: 0.6rem 0 0; }
.cp-fineprint { font-size: 0.83rem; line-height: 1.5; color: var(--cp-muted); margin: 0.6rem 0 0; }
.cp-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.5rem; }
.cp-chip { display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.82rem; padding: 0.22rem 0.55rem; border-radius: var(--cp-r-chip); border: 1px solid; font-weight: 550; }
.cp-chip svg { width: 13px; height: 13px; }
.cp-chip-real { background: var(--cp-real-tint); color: var(--cp-real); border-color: #BFE0CF; }
.cp-chip-fake { background: var(--cp-fake-tint); color: var(--cp-fake); border-color: #F0C5C2; }

/* ---------- Source tally ---------- */
.cp-tally { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.6rem; }
.cp-tally-cell { min-width: 0; border: 1px solid var(--cp-line); border-radius: 10px; padding: 0.7rem 0.8rem; background: var(--cp-paper); }
.cp-tally-num { font-family: var(--cp-display); font-weight: 750; font-size: 1.6rem; line-height: 1; font-variant-numeric: tabular-nums; color: var(--cp-ink); }
.cp-tally-name { font-size: 0.78rem; font-weight: 600; margin-top: 0.35rem; display: flex; align-items: center; gap: 0.25rem; overflow-wrap: anywhere; }
.cp-tally-name svg { width: 14px; height: 14px; flex: none; }
.cp-context-ink { color: var(--cp-context); }
.cp-outcome { display: flex; gap: 0.5rem; align-items: baseline; flex-wrap: wrap; margin-top: 0.95rem; font-size: 0.95rem; }
.cp-outcome b { font-family: var(--cp-display); font-weight: 700; color: var(--cp-ink); }
.cp-providers { list-style: none; margin: 0.4rem 0 0; padding: 0; display: grid; gap: 0.35rem; }
.cp-providers li { display: grid; grid-template-columns: 1fr auto; gap: 0.75rem; font-size: 0.86rem; padding: 0.4rem 0; border-bottom: 1px solid var(--cp-line); margin: 0; }
.cp-providers li:last-child { border-bottom: none; }
.cp-prov-state { font-weight: 600; display: inline-flex; align-items: center; gap: 0.3rem; white-space: nowrap; }
.cp-prov-state svg { width: 14px; height: 14px; }
.cp-prov-msg { grid-column: 1 / -1; color: var(--cp-muted); font-size: 0.8rem; }
.cp-ok { color: var(--cp-real); } .cp-bad { color: var(--cp-fake); } .cp-warn { color: var(--cp-uncertain); } .cp-off { color: var(--cp-muted); }

/* ---------- Notices ---------- */
.cp-notice { display: grid; grid-template-columns: auto 1fr; gap: 0.7rem; padding: 0.8rem 0.95rem; border-radius: 10px; border: 1px solid; font-size: 0.92rem; line-height: 1.5; margin: 0 0 0.9rem; }
.cp-notice svg { width: 20px; height: 20px; margin-top: 0.1rem; }
.cp-notice b { display: block; font-weight: 650; }
.cp-notice-info { background: var(--cp-context-tint); border-color: #C9D6E8; color: #243B5E; }
.cp-notice-warn { background: var(--cp-uncertain-tint); border-color: #EBD3A0; color: #5F3A00; }
.cp-notice-error { background: var(--cp-fake-tint); border-color: #F0C5C2; color: #7E1E1E; }
.cp-notice-ok { background: var(--cp-real-tint); border-color: #BFE0CF; color: #0F5535; }

/* ---------- Evidence ---------- */
.cp-ev-colhead { display: flex; align-items: center; gap: 0.45rem; font-family: var(--cp-display); font-weight: 700; font-size: 1rem; padding-bottom: 0.55rem; margin-bottom: 0.75rem; border-bottom: 2px solid; }
.cp-ev-colhead svg { width: 18px; height: 18px; }
.cp-ev-colhead .cp-count { margin-left: auto; font-variant-numeric: tabular-nums; font-size: 0.9rem; }
.cp-ev-colhead.supporting { color: var(--cp-real); border-color: var(--cp-real); }
.cp-ev-colhead.contradicting { color: var(--cp-fake); border-color: var(--cp-fake); }
.cp-ev-colhead.contextual { color: var(--cp-context); border-color: var(--cp-context); }
.cp-ev { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: 10px; padding: 0.85rem 0.95rem 0.8rem; margin-bottom: 0.65rem; }
.cp-ev:hover { border-color: var(--cp-line-strong); }
.cp-ev-top { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.5rem; }
.cp-stance { display: inline-flex; align-items: center; gap: 0.3rem; font-size: 0.78rem; font-weight: 650; padding: 0.16rem 0.5rem; border-radius: var(--cp-r-chip); }
.cp-stance svg { width: 13px; height: 13px; }
.cp-stance.supporting { background: var(--cp-real-tint); color: var(--cp-real); }
.cp-stance.contradicting { background: var(--cp-fake-tint); color: var(--cp-fake); }
.cp-stance.contextual { background: var(--cp-context-tint); color: var(--cp-context); }
.cp-rating { background: var(--cp-uncertain-tint); color: var(--cp-uncertain); }
.stApp h4.cp-ev-title { padding: 0; font-family: var(--cp-display); font-weight: 650; font-size: 0.99rem; line-height: 1.35; margin: 0 0 0.4rem; }
.cp-ev-title a { color: var(--cp-ink); text-decoration: none; }
.cp-ev-title a:hover { color: var(--cp-accent); text-decoration: underline; }
.cp-ev-title a:focus-visible { outline: 2px solid var(--cp-accent); outline-offset: 2px; border-radius: 3px; }
.cp-ev-meta { display: flex; flex-wrap: wrap; gap: 0.15rem 0.9rem; font-size: 0.83rem; color: var(--cp-muted); }
.cp-ev-meta b { color: var(--cp-text); font-weight: 600; }
.cp-ev-why { font-size: 0.82rem; color: var(--cp-muted); margin: 0.5rem 0 0; padding-top: 0.5rem; border-top: 1px solid var(--cp-line); line-height: 1.45; }
.cp-ev-open { display: inline-flex; align-items: center; gap: 0.25rem; font-size: 0.83rem; font-weight: 600; margin-top: 0.45rem; }
.cp-ev-open svg { width: 13px; height: 13px; }
.cp-empty { border: 1px dashed var(--cp-line-strong); border-radius: 10px; padding: 1rem 1.05rem; color: var(--cp-muted); font-size: 0.9rem; line-height: 1.5; background: transparent; }
.cp-empty b { display: block; color: var(--cp-text); font-weight: 600; margin-bottom: 0.15rem; }

/* ---------- How it works + info rows ---------- */
.cp-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); background: var(--cp-surface); overflow: hidden; }
.cp-step { padding: 1.1rem 1.2rem; border-right: 1px solid var(--cp-line); }
.cp-step:last-child { border-right: none; }
.cp-step-n { font-family: var(--cp-display); font-weight: 750; font-size: 0.95rem; width: 1.7rem; height: 1.7rem; border-radius: 50%; background: var(--cp-ink); color: #FFFFFF; display: flex; align-items: center; justify-content: center; margin-bottom: 0.7rem; }
.stApp .cp-step h3 { font-family: var(--cp-display); font-size: 1rem; font-weight: 700; margin: 0 0 0.3rem; padding: 0; color: var(--cp-ink); }
.cp-step p { font-size: 0.9rem; line-height: 1.5; color: var(--cp-muted); margin: 0; }
.cp-facts { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.75rem; }
.cp-fact { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); padding: 1rem 1.15rem; }
.stApp .cp-fact h3 { font-family: var(--cp-display); font-size: 0.98rem; font-weight: 700; margin: 0 0 0.3rem; padding: 0; color: var(--cp-ink); }
.cp-fact p, .cp-fact li { font-size: 0.9rem; line-height: 1.5; color: var(--cp-muted); margin: 0; }
.cp-fact ul { margin: 0.2rem 0 0; padding-left: 1.1rem; }

/* ---------- Model insights ---------- */
.cp-kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; }
.cp-kpi { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); padding: 0.95rem 1.05rem; }
.cp-kpi-label { font-size: 0.82rem; color: var(--cp-muted); font-weight: 550; }
.cp-kpi-value { font-family: var(--cp-display); font-weight: 750; font-size: 1.75rem; color: var(--cp-ink); line-height: 1.15; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; margin-top: 0.2rem; }
.cp-kpi-note { font-size: 0.78rem; color: var(--cp-muted); margin-top: 0.25rem; line-height: 1.4; }
.cp-table-wrap { background: var(--cp-surface); border: 1px solid var(--cp-line); border-radius: var(--cp-r-panel); overflow-x: auto; }
table.cp-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin: 0; }
table.cp-table th, table.cp-table td { padding: 0.7rem 0.95rem; text-align: left; border: none; border-bottom: 1px solid var(--cp-line); }
table.cp-table tr:last-child td { border-bottom: none; }
table.cp-table th { font-size: 0.8rem; color: var(--cp-muted); font-weight: 600; background: var(--cp-paper); }
table.cp-table td.num, table.cp-table th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.cp-table td.name { font-weight: 600; color: var(--cp-ink); }
.cp-meter { display: grid; grid-template-columns: 4.2rem 1fr; gap: 0.6rem; align-items: center; min-width: 9rem; }
.cp-meter span { font-variant-numeric: tabular-nums; text-align: right; }
.cp-meter i { display: block; height: 8px; border-radius: 4px; background: var(--cp-line); position: relative; overflow: hidden; }
.cp-meter i::after { content: ""; position: absolute; inset: 0 auto 0 0; width: var(--w); background: var(--cp-accent); border-radius: 4px; }
.cp-meter.dim i::after { background: #9AA5BA; }
.cp-cm { display: grid; grid-template-columns: auto 1fr 1fr; gap: 4px; font-size: 0.86rem; }
.cp-cm-h { color: var(--cp-muted); font-weight: 600; padding: 0.3rem 0.5rem; font-size: 0.8rem; display: flex; align-items: center; }
.cp-cm-h.top { justify-content: center; }
.cp-cm-c { border-radius: 8px; padding: 0.7rem 0.6rem; text-align: center; border: 1px solid var(--cp-line); }
.cp-cm-c b { display: block; font-family: var(--cp-display); font-size: 1.2rem; font-variant-numeric: tabular-nums; color: var(--cp-ink); }
.cp-cm-c span { font-size: 0.76rem; color: var(--cp-muted); }
.cp-cm-c.hit { background: var(--cp-accent-tint); border-color: #CDD2F3; }
.cp-cm-c.miss { background: var(--cp-paper); }
.cp-dl { display: grid; grid-template-columns: auto 1fr; gap: 0.35rem 1.25rem; font-size: 0.9rem; margin: 0; }
.cp-dl dt { color: var(--cp-muted); } .cp-dl dd { margin: 0; color: var(--cp-text); font-weight: 550; font-variant-numeric: tabular-nums; }

/* ---------- Native widgets, quieter ---------- */
[data-testid="stExpander"] details { border: 1px solid var(--cp-line); border-radius: 10px; background: var(--cp-surface); }
[data-testid="stExpander"] summary { font-weight: 600; color: var(--cp-ink); }
[data-testid="stExpander"] summary:focus-visible { outline: 2px solid var(--cp-accent); outline-offset: 2px; }
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--cp-line); }
hr { border-color: var(--cp-line) !important; }
.cp-footer { margin-top: 3rem; padding-top: 1.1rem; border-top: 1px solid var(--cp-line); font-size: 0.83rem; color: var(--cp-muted); line-height: 1.5; max-width: 80ch; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .cp-kpis { grid-template-columns: repeat(2, 1fr); }
  .cp-tally { gap: 0.4rem; } .cp-tally-cell { padding: 0.6rem 0.5rem; } .cp-tally-name svg { display: none; }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 4.25rem 1rem 3rem; }
  .cp-verdict { grid-template-columns: 1fr; gap: 0.9rem; padding: 1.25rem 1.15rem; }
  .cp-verdict-icon { width: 48px; height: 48px; border-radius: 12px; }
  .cp-verdict-icon svg { width: 28px; height: 28px; }
  .cp-steps { grid-template-columns: 1fr; }
  .cp-step { border-right: none; border-bottom: 1px solid var(--cp-line); }
  .cp-step:last-child { border-bottom: none; }
  .cp-facts { grid-template-columns: 1fr; }
  .cp-tally { gap: 0.4rem; }
  .cp-tally-cell { padding: 0.6rem 0.55rem; }
  .cp-tally-name { font-size: 0.74rem; }
  .cp-score-num { font-size: 1.55rem; }
  .st-key-cp_workspace { padding: 0.85rem 0.85rem 1rem; }
  .st-key-cp_workspace .stButton button[kind="primary"], .st-key-cp_actions .stDownloadButton button, .st-key-cp_actions .stButton button { width: 100%; }
  .stTabs [role="tablist"] { width: 100%; }
  .stTabs [data-testid="stTab"] { flex: 1; justify-content: center; text-align: center; padding: 0.55rem 0.3rem; }
  .stTabs [data-testid="stTab"] p { font-size: 0.8rem; }
  table.cp-table thead { display: none; }
  table.cp-table, table.cp-table tbody, table.cp-table tr, table.cp-table td { display: block; width: 100%; }
  table.cp-table tr { padding: 0.75rem 0.9rem; border-bottom: 1px solid var(--cp-line); }
  table.cp-table tr:last-child { border-bottom: none; }
  table.cp-table td, table.cp-table td.num { padding: 0.2rem 0; border: none; text-align: left; }
  table.cp-table td[data-label] { display: grid; grid-template-columns: 8.5rem 1fr; align-items: center; gap: 0.5rem; font-size: 0.86rem; }
  table.cp-table td[data-label]::before { content: attr(data-label); color: var(--cp-muted); font-size: 0.8rem; }
  .cp-meter { min-width: 0; }
  .cp-dl { grid-template-columns: 1fr; gap: 0; } .cp-dl dd { margin-bottom: 0.5rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}


/* =====================================================================================
   LIQUID GLASS LAYER
   Translucent surfaces that blur and brighten what is behind them, lit from above, over a
   slowly drifting colour field. Everything that can be pressed answers the press.
   ===================================================================================== */
:root {
  --tl-glass: linear-gradient(180deg, rgba(255,255,255,0.74) 0%, rgba(255,255,255,0.50) 100%);
  --tl-glass-strong: linear-gradient(180deg, rgba(255,255,255,0.78) 0%, rgba(255,255,255,0.54) 100%);
  --tl-edge: 1px solid rgba(255,255,255,0.78);
  --tl-blur: blur(22px) saturate(175%);
  --tl-lit: inset 0 1px 0 rgba(255,255,255,0.95), inset 0 -1px 0 rgba(255,255,255,0.28);
  --tl-shadow: 0 1px 2px rgba(20,30,60,0.05), 0 18px 44px -20px rgba(24,36,84,0.30);
  --tl-shadow-lift: 0 2px 4px rgba(20,30,60,0.06), 0 28px 60px -22px rgba(24,36,84,0.40);
  --tl-ease: cubic-bezier(0.22, 0.9, 0.24, 1);      /* settles softly */
  --tl-spring: cubic-bezier(0.34, 1.45, 0.5, 1);    /* slight overshoot, for presses */
  --tl-r: 22px;
}

/* ---------- The colour field behind the glass ---------- */
.stApp { background: #EDF0F7; }
.stApp::before {
  content: ""; position: fixed; inset: -18%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(36% 32% at 16% 20%, rgba(98,116,255,0.40), transparent 72%),
    radial-gradient(32% 30% at 84% 14%, rgba(54,188,204,0.30), transparent 72%),
    radial-gradient(40% 34% at 74% 84%, rgba(255,146,170,0.26), transparent 72%),
    radial-gradient(34% 30% at 20% 88%, rgba(255,204,122,0.24), transparent 72%);
  animation: tl-drift 38s ease-in-out infinite alternate; will-change: transform;
}
@keyframes tl-drift {
  0% { transform: translate3d(0,0,0) rotate(0deg) scale(1); }
  100% { transform: translate3d(3%, -2.5%, 0) rotate(5deg) scale(1.07); }
}
/* Positioned without a z-index, so they paint above the colour field but do not trap the intro below the header. */
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
  background: transparent; position: relative;
}
[data-testid="stHeader"] {
  background: rgba(244,246,251,0.58); border-bottom: 1px solid rgba(255,255,255,0.7);
  -webkit-backdrop-filter: var(--tl-blur); backdrop-filter: var(--tl-blur);
  box-shadow: 0 1px 0 rgba(20,30,60,0.05);
}
[data-testid="stHeader"] [data-testid="stTopNavLink"] { border-radius: 999px; transition: background-color 220ms var(--tl-ease), transform 180ms var(--tl-spring); }
[data-testid="stHeader"] [data-testid="stTopNavLink"]:active { transform: scale(0.96); }
[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] {
  background: rgba(255,255,255,0.8); color: var(--cp-accent-dark); box-shadow: var(--tl-lit), 0 4px 14px -6px rgba(24,36,84,0.3);
}

/* ---------- Glass surfaces ---------- */
.st-key-cp_workspace, [class*="st-key-cp_panel_"], .cp-panel, .cp-kpi, .cp-steps, .cp-fact, .cp-table-wrap,
[data-testid="stExpander"] details {
  background: var(--tl-glass); border: var(--tl-edge); border-radius: var(--tl-r);
  -webkit-backdrop-filter: var(--tl-blur); backdrop-filter: var(--tl-blur);
  box-shadow: var(--tl-lit), var(--tl-shadow);
}
.st-key-cp_workspace { background: var(--tl-glass-strong); border-radius: 26px; padding: 1.25rem 1.4rem 1.35rem; }
[data-testid="stExpander"] details { border-radius: 16px; }
.cp-step { border-right-color: rgba(255,255,255,0.7); }
.cp-kpi, .cp-fact { transition: transform 320ms var(--tl-ease), box-shadow 320ms var(--tl-ease); }
.cp-kpi:hover, .cp-fact:hover { transform: translateY(-3px); box-shadow: var(--tl-lit), var(--tl-shadow-lift); }
table.cp-table th { background: rgba(255,255,255,0.45); }
table.cp-table th, table.cp-table td { border-bottom-color: rgba(120,135,170,0.18); }
.cp-tag { background: rgba(255,255,255,0.6); border-color: rgba(255,255,255,0.85); box-shadow: inset 0 1px 0 rgba(255,255,255,0.9); border-radius: 999px; padding: 0.18rem 0.6rem; }
.cp-tally-cell, .cp-cm-c { background: rgba(255,255,255,0.5); border-color: rgba(255,255,255,0.8); box-shadow: inset 0 1px 0 rgba(255,255,255,0.9); border-radius: 14px; }
.cp-cm-c.hit { background: rgba(214,220,255,0.6); border-color: rgba(255,255,255,0.85); }
.cp-empty { background: rgba(255,255,255,0.3); border-color: rgba(120,135,170,0.35); border-radius: 16px; }
.cp-notice { border-radius: 16px; -webkit-backdrop-filter: blur(14px) saturate(160%); backdrop-filter: blur(14px) saturate(160%); box-shadow: inset 0 1px 0 rgba(255,255,255,0.7); }
.cp-notice-info { background: rgba(226,236,250,0.72); } .cp-notice-warn { background: rgba(252,240,214,0.78); }
.cp-notice-error { background: rgba(252,232,230,0.78); } .cp-notice-ok { background: rgba(226,245,235,0.78); }

/* The page header stays out of the way until the intro has finished. */
.stApp:has(.tl-intro) [data-testid="stHeader"] { animation: tl-header-in 3600ms ease both; }
@keyframes tl-header-in { 0%, 84% { opacity: 0; } 100% { opacity: 1; } }

/* ---------- Segmented tabs: a glass track with a raised pill ---------- */
.stTabs [role="tablist"] {
  background: rgba(255,255,255,0.42); border: var(--tl-edge); border-radius: 999px; padding: 0.3rem;
  box-shadow: inset 0 1px 3px rgba(20,30,60,0.10), inset 0 -1px 0 rgba(255,255,255,0.6);
}
.stTabs [data-testid="stTab"] { border-radius: 999px; padding: 0.5rem 1.1rem; transition: background-color 260ms var(--tl-ease), color 200ms ease, transform 180ms var(--tl-spring), box-shadow 260ms var(--tl-ease); }
.stTabs [data-testid="stTab"]:active { transform: scale(0.96); }
.stTabs [data-testid="stTab"][aria-selected="true"] {
  background: linear-gradient(180deg, #FFFFFF, rgba(255,255,255,0.82));
  box-shadow: inset 0 1px 0 #FFFFFF, 0 1px 2px rgba(20,30,60,0.10), 0 8px 18px -8px rgba(24,36,84,0.35);
}
[data-testid="stTabPanel"] { animation: tl-fade 320ms var(--tl-ease) both; }

/* ---------- Inputs: glass you can type into ---------- */
.stTextArea [data-testid="stTextAreaRootElement"] {
  background: rgba(255,255,255,0.66) !important; border: 1px solid rgba(255,255,255,0.95); border-radius: 18px;
  box-shadow: inset 0 2px 6px rgba(20,30,60,0.08), 0 1px 0 rgba(255,255,255,0.8);
  transition: box-shadow 260ms var(--tl-ease), background-color 260ms var(--tl-ease), border-color 260ms var(--tl-ease);
}
.stTextArea [data-baseweb="base-input"], .stTextArea textarea { background: transparent !important; border-radius: 18px; }
.stTextArea [data-testid="stTextAreaRootElement"]:focus-within {
  background: rgba(255,255,255,0.86); border-color: rgba(120,136,255,0.9);
  box-shadow: inset 0 1px 3px rgba(20,30,60,0.05), 0 0 0 4px rgba(98,116,255,0.20), 0 14px 30px -16px rgba(52,71,201,0.45);
}
[data-testid="stFileUploaderDropzone"] {
  background: rgba(255,255,255,0.42); border: 1.5px dashed rgba(110,125,170,0.5); border-radius: 20px;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.8);
  transition: background-color 260ms var(--tl-ease), border-color 260ms var(--tl-ease), transform 260ms var(--tl-ease);
}
[data-testid="stFileUploaderDropzone"]:hover { background: rgba(236,238,251,0.75); transform: scale(1.005); }
[data-testid="stImage"] img { border-radius: 18px; border: var(--tl-edge); box-shadow: var(--tl-shadow); }

/* ---------- Buttons: lift on hover, sink on press ---------- */
.stButton button, .stDownloadButton button {
  border-radius: 999px; background: var(--tl-glass-strong); border: var(--tl-edge); color: var(--cp-ink);
  -webkit-backdrop-filter: blur(14px) saturate(170%); backdrop-filter: blur(14px) saturate(170%);
  box-shadow: var(--tl-lit), 0 1px 2px rgba(20,30,60,0.08), 0 10px 22px -14px rgba(24,36,84,0.45);
  transition: transform 200ms var(--tl-spring), box-shadow 260ms var(--tl-ease), background-color 220ms ease, filter 220ms ease;
  -webkit-tap-highlight-color: transparent;
}
.stButton button:hover, .stDownloadButton button:hover {
  background: var(--tl-glass-strong); border: var(--tl-edge); color: var(--cp-accent-dark);
  transform: translateY(-2px); box-shadow: var(--tl-lit), 0 2px 4px rgba(20,30,60,0.08), 0 18px 30px -16px rgba(24,36,84,0.5);
}
.stButton button:active, .stDownloadButton button:active { transform: translateY(0) scale(0.965); transition-duration: 90ms; box-shadow: inset 0 2px 6px rgba(20,30,60,0.18); }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
  background: linear-gradient(180deg, #5A6CF0 0%, #3447C9 55%, #2B3BB0 100%); border: 1px solid rgba(255,255,255,0.35); color: #FFFFFF;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.55), inset 0 -8px 14px -8px rgba(10,20,90,0.5), 0 2px 4px rgba(30,45,150,0.25), 0 16px 30px -14px rgba(52,71,201,0.75);
  padding: 0.65rem 1.5rem;
}
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover {
  background: linear-gradient(180deg, #6577F4 0%, #3B4FD4 55%, #2F40BC 100%); border: 1px solid rgba(255,255,255,0.4); color: #FFFFFF; filter: saturate(1.08);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.6), inset 0 -8px 14px -8px rgba(10,20,90,0.5), 0 4px 8px rgba(30,45,150,0.25), 0 24px 38px -16px rgba(52,71,201,0.8);
}
.stButton button[kind="primary"]:active, .stDownloadButton button[kind="primary"]:active { box-shadow: inset 0 3px 8px rgba(10,20,90,0.55); }
.stButton button[kind="tertiary"], .stButton button[kind="tertiary"]:hover {
  background: transparent; border: none; box-shadow: none; -webkit-backdrop-filter: none; backdrop-filter: none; transform: none; border-radius: 6px;
}

/* ---------- Verdict: dark glass, lit by its own state colour ---------- */
.cp-verdict {
  position: relative; overflow: hidden; border-radius: 28px; border: 1px solid rgba(255,255,255,0.16); border-top: 1px solid rgba(255,255,255,0.3);
  background: linear-gradient(140deg, rgba(14,27,51,0.93) 0%, rgba(24,40,74,0.86) 60%, rgba(14,27,51,0.92) 100%);
  -webkit-backdrop-filter: blur(26px) saturate(160%); backdrop-filter: blur(26px) saturate(160%);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), inset 0 -30px 60px -40px var(--cp-v), 0 30px 70px -34px var(--cp-v), 0 24px 50px -28px rgba(10,18,40,0.7);
  padding: 1.8rem 1.9rem 1.6rem; animation: tl-rise 620ms var(--tl-ease) both;
}
.cp-verdict::before {   /* state colour as a soft glow in the corner, not a hard stripe */
  content: ""; position: absolute; left: -10%; top: -60%; width: 60%; height: 150%; pointer-events: none;
  background: radial-gradient(closest-side, var(--cp-v), transparent 72%); opacity: 0.30;
}
.cp-verdict::after {    /* one pass of light across the glass when the verdict appears */
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(105deg, transparent 38%, rgba(255,255,255,0.20) 50%, transparent 62%);
  transform: translateX(-120%); animation: tl-sheen 1500ms 380ms var(--tl-ease) both;
}
.cp-verdict > * { position: relative; z-index: 1; }
.cp-verdict-icon {
  border-radius: 20px; background: linear-gradient(160deg, color-mix(in srgb, var(--cp-v) 78%, #FFFFFF) 0%, var(--cp-v) 60%);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.65), inset 0 -8px 14px -8px rgba(0,0,0,0.35), 0 14px 30px -12px var(--cp-v);
  animation: tl-pop 620ms 160ms var(--tl-spring) both;
}

/* ---------- Scores and evidence ---------- */
.cp-bar { height: 14px; border-radius: 999px; background: rgba(120,135,170,0.20); box-shadow: inset 0 1px 3px rgba(20,30,60,0.22); gap: 2px; }
.cp-bar-real, .cp-bar-fake { box-shadow: inset 0 1px 0 rgba(255,255,255,0.5), inset 0 -3px 6px -3px rgba(0,0,0,0.3); animation: tl-grow 950ms 240ms var(--tl-ease) both; }
.cp-bar-real { background: linear-gradient(180deg, #2FA06B, var(--cp-real)); transform-origin: left center; }
.cp-bar-fake { background: linear-gradient(180deg, #D4504C, var(--cp-fake)); transform-origin: right center; }
.cp-score-num { animation: tl-rise 620ms 180ms var(--tl-ease) both; }
.cp-ev {
  background: rgba(255,255,255,0.62); border: var(--tl-edge); border-radius: 18px;
  box-shadow: var(--tl-lit), 0 10px 26px -18px rgba(24,36,84,0.35);
  transition: transform 320ms var(--tl-ease), box-shadow 320ms var(--tl-ease), background-color 320ms var(--tl-ease);
}
.cp-ev:hover { transform: translateY(-3px); background: rgba(255,255,255,0.82); border: var(--tl-edge); box-shadow: var(--tl-lit), var(--tl-shadow-lift); }
.cp-ev:active { transform: translateY(-1px) scale(0.995); transition-duration: 120ms; }
.cp-stance, .cp-chip { border-radius: 999px; }
.cp-step-n { box-shadow: inset 0 1px 0 rgba(255,255,255,0.35), 0 8px 16px -8px rgba(14,27,51,0.6); background: linear-gradient(160deg, #24365E, var(--cp-ink)); }
.cp-brand svg { border-radius: 12px; box-shadow: 0 10px 22px -10px rgba(14,27,51,0.7); transition: transform 420ms var(--tl-spring); }
.cp-brand:hover svg { transform: rotate(-8deg) scale(1.06); }
.cp-hero h1 { animation: tl-rise 700ms 60ms var(--tl-ease) both; }
.cp-hero p { animation: tl-rise 700ms 160ms var(--tl-ease) both; }
.cp-footer { border-top-color: rgba(120,135,170,0.25); }

/* ---------- Motion ---------- */
@keyframes tl-rise { from { opacity: 0; transform: translateY(14px) scale(0.985); } to { opacity: 1; transform: none; } }
@keyframes tl-fade { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes tl-pop { from { opacity: 0; transform: scale(0.6) rotate(-10deg); } to { opacity: 1; transform: none; } }
@keyframes tl-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes tl-sheen { to { transform: translateX(120%); } }
/* Cards settle into place as they scroll into view (browsers that support scroll-driven animation). */
@supports (animation-timeline: view()) {
  .cp-ev, .cp-kpi, .cp-fact, .cp-table-wrap, .cp-panel {
    animation: tl-rise linear both; animation-timeline: view(); animation-range: entry 0% entry 55%;
  }
}
html { scroll-behavior: smooth; }

/* Without backdrop blur, fall back to nearly solid surfaces so text stays readable. */
@supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
  .st-key-cp_workspace, [class*="st-key-cp_panel_"], .cp-panel, .cp-kpi, .cp-steps, .cp-fact, .cp-table-wrap,
  [data-testid="stExpander"] details, [data-testid="stHeader"] { background: rgba(255,255,255,0.94); }
  .cp-verdict { background: #0E1B33; }
}
@media (max-width: 640px) {
  :root { --tl-blur: blur(14px) saturate(165%); --tl-r: 18px; }
  .st-key-cp_workspace { border-radius: 22px; padding: 0.95rem 0.95rem 1.1rem; }
  .cp-verdict { border-radius: 22px; padding: 1.3rem 1.2rem; }
  .stTabs [data-testid="stTab"] { padding: 0.5rem 0.45rem; }
  .stButton button:hover, .stDownloadButton button:hover, .cp-ev:hover, .cp-kpi:hover, .cp-fact:hover { transform: none; }
}

/* =====================================================================================
   INTRO: a magnifying lens crosses the blurred name and brings it into focus
   ===================================================================================== */
.tl-intro {
  position: fixed; inset: 0; z-index: 1000000; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 1.6rem;
  background:
    radial-gradient(40% 36% at 22% 24%, rgba(98,116,255,0.42), transparent 72%),
    radial-gradient(36% 32% at 80% 76%, rgba(54,188,204,0.28), transparent 72%),
    linear-gradient(150deg, #0A1428 0%, #121F3D 55%, #0A1428 100%);
  animation: tl-intro-out 3600ms var(--tl-ease) forwards;
}
.tl-intro-stage { position: relative; padding: 2.2rem 0; }  /* exactly as wide as the name, so lens and focus circle share one scale */
.tl-word {
  font-family: var(--cp-display); font-weight: 800; letter-spacing: -0.04em; line-height: 1; white-space: nowrap;
  font-size: clamp(3rem, 13vw, 8rem); color: #FFFFFF; user-select: none;
}
.tl-word-blur { filter: blur(9px); opacity: 0.30; animation: tl-word-focus 3600ms ease forwards; }
.tl-word-sharp {
  position: absolute; left: 0; top: 2.2rem; text-shadow: 0 0 34px rgba(140,155,255,0.55);
  clip-path: circle(0 at 0% 50%); animation: tl-lens-clip 3600ms cubic-bezier(0.45, 0.05, 0.25, 1) forwards;
}
.tl-lens {
  position: absolute; top: 50%; left: 0; width: var(--tl-lens-d); height: var(--tl-lens-d); --tl-lens-d: clamp(5.4rem, 20vw, 11rem);
  margin: calc(var(--tl-lens-d) / -2) 0 0 calc(var(--tl-lens-d) / -2); pointer-events: none;
  animation: tl-lens-move 3600ms cubic-bezier(0.45, 0.05, 0.25, 1) forwards;
}
.tl-lens-glass {
  position: absolute; inset: 0; border-radius: 50%;
  border: clamp(4px, 0.9vw, 8px) solid rgba(255,255,255,0.92);
  background:
    radial-gradient(60% 50% at 30% 24%, rgba(255,255,255,0.42), transparent 60%),
    radial-gradient(90% 90% at 70% 80%, rgba(140,155,255,0.20), transparent 70%);
  box-shadow: inset 0 0 26px rgba(255,255,255,0.28), inset 0 -10px 24px -8px rgba(140,155,255,0.5), 0 20px 50px -14px rgba(0,0,0,0.7), 0 0 0 1px rgba(255,255,255,0.25);
}
.tl-lens-handle {
  position: absolute; left: 82%; top: 82%; width: 46%; height: clamp(8px, 1.9vw, 16px); border-radius: 999px; transform-origin: left center; transform: rotate(45deg);
  background: linear-gradient(180deg, #C9D1FF, #7C8BF2 55%, #4A59C9); box-shadow: inset 0 1px 0 rgba(255,255,255,0.7), 0 10px 22px -8px rgba(0,0,0,0.7);
}
.tl-tag { font-family: var(--cp-body); font-size: clamp(0.95rem, 2.4vw, 1.25rem); color: #C5CEE6; letter-spacing: 0.01em; opacity: 0; animation: tl-tag-in 3600ms ease forwards; }

/* 0-8% lens arrives | 8-58% it crosses the name | 58-76% the whole name snaps into focus | 86-100% curtain lifts */
@keyframes tl-lens-move {
  0% { left: -12%; opacity: 0; transform: scale(0.7) rotate(-14deg); }
  8% { left: 2%; opacity: 1; transform: scale(1) rotate(-6deg); }
  58% { left: 98%; opacity: 1; transform: scale(1) rotate(6deg); }
  68%, 100% { left: 106%; opacity: 0; transform: scale(1.35) rotate(10deg); }
}
@keyframes tl-lens-clip {
  0% { clip-path: circle(0rem at -12% 50%); }
  8% { clip-path: circle(calc(var(--tl-lens-r)) at 2% 50%); }
  58% { clip-path: circle(calc(var(--tl-lens-r)) at 98% 50%); }
  76%, 100% { clip-path: circle(160% at 50% 50%); }
}
.tl-word-sharp { --tl-lens-r: clamp(2.45rem, 9.2vw, 5.1rem); }
@keyframes tl-word-focus { 0%, 58% { filter: blur(9px); opacity: 0.30; } 76%, 100% { filter: blur(0); opacity: 0; } }
@keyframes tl-tag-in { 0%, 62% { opacity: 0; transform: translateY(8px); } 80%, 100% { opacity: 1; transform: none; } }
@keyframes tl-intro-out {
  0%, 86% { opacity: 1; visibility: visible; transform: scale(1); }
  100% { opacity: 0; visibility: hidden; transform: scale(1.04); }
}

@media (prefers-reduced-motion: reduce) {
  .tl-intro { display: none !important; }
  .stApp::before { animation: none !important; }
  * { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
"""


def inject_theme() -> None:
    """Inject fonts and the global stylesheet. Call once per run, near the top."""
    st.markdown(f"<style>{_FONT_FACES}{_CSS}</style>", unsafe_allow_html=True)
