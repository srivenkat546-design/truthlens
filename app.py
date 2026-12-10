"""TruthLens - Streamlit application.

Analyzes news text (headlines or full articles) and news screenshots (via OCR)
with two independent signals: a writing-style ML classifier and live source
verification. This file only handles layout and interaction; all analysis
lives in ``utils/`` and all visual components in ``ui/``.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from ui import components as ui
from ui.theme import inject_theme
from utils.constants import (
    EVALUATION_REPORT_PATH,
    HEADLINE_EVAL_PATH,
    HEADLINE_PIPELINE_PATH,
    PIPELINE_PATH,
)
from utils.ocr import extract_text_from_image
from utils.predictor import ModelLoadError, load_ml_pipeline, predict_news, validate_news_input
from utils.report import FinalReport, build_final_report, report_to_markdown
from utils.transformer_predictor import TRANSFORMER_HEADLINE_REPORT, load_transformer_headline
from utils.verification import (
    OUTCOME_CONTRADICTED,
    OUTCOME_MIXED,
    OUTCOME_SUPPORTED,
    EvidenceItem,
    VerificationResult,
    verify_claim,
)

st.set_page_config(
    page_title="TruthLens | News analysis and fact verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inputs at or above this many cleaned words go to the full-article model
# (mirrors the routing rule in utils.predictor.predict_news).
ARTICLE_WORD_THRESHOLD = 30

EXAMPLE_INPUTS = {
    "A science headline": "NASA confirms discovery of water ice on the sunlit surface of the Moon",
    "A forwarded message": (
        "BREAKING!!! Government will give a free laptop and Rs 50,000 to every citizen "
        "who forwards this message to 10 people before midnight today"
    ),
}

FOOTER_TEXT = (
    "TruthLens gives a starting point, not a final ruling. Machine-learning scores describe "
    "writing patterns, and source stance labels are automated. Open the linked sources before you "
    "share or act on a claim."
)


def html(markup: str) -> None:
    """Render a trusted, pre-escaped HTML fragment built by ui.components."""
    st.markdown(markup, unsafe_allow_html=True)


# --------------------------------------------------------------------------- data loading
@st.cache_resource(show_spinner="Loading the language models...")
def get_cached_pipelines():
    """Load and cache both article and headline ML pipelines.

    If a fine-tuned transformer has been placed in model/transformer_headline/ (and PyTorch
    is installed), it is used for headlines. Otherwise the TF-IDF + SVM headline model is used.
    """
    article_pipe, _ = load_ml_pipeline(pipeline_path=PIPELINE_PATH)
    headline_pipe, _reason = load_transformer_headline()
    if headline_pipe is None and Path(HEADLINE_PIPELINE_PATH).exists():
        headline_pipe, _ = load_ml_pipeline(pipeline_path=HEADLINE_PIPELINE_PATH)
    return article_pipe, headline_pipe


def load_json_report(path: Path) -> Optional[Dict[str, Any]]:
    """Safely load an evaluation report JSON file if it exists."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# --------------------------------------------------------------------------- small helpers
def _model_name_for(word_count: int) -> str:
    return "full-article" if word_count >= ARTICLE_WORD_THRESHOLD else "headline and short-claim"


def _headline_engine() -> str:
    """'fine-tuned transformer' when that model is loaded, otherwise an empty string."""
    try:
        return getattr(get_cached_pipelines()[1], "display_name", "")
    except ModelLoadError:
        return ""


def _verdict_basis(ver_result: Optional[VerificationResult], report: FinalReport) -> str:
    """Say which signal the existing verdict logic relied on (see utils.report.compute_verdict)."""
    if ver_result is not None and report.evidence_outcome in (
        OUTCOME_SUPPORTED,
        OUTCOME_CONTRADICTED,
        OUTCOME_MIXED,
    ):
        return "live sources"
    if report.ml_available:
        if ver_result is not None and ver_result.success:
            return "writing style, after the source search found nothing decisive"
        return "writing-style model only"
    return "no usable signal"


def _fact_check_items(ver_result: VerificationResult) -> List[EvidenceItem]:
    everything = (
        ver_result.contradicting_evidence + ver_result.supporting_evidence + ver_result.contextual_evidence
    )
    return [e for e in everything if e.factual_rating or e.source_category == "Recognized Fact-Checker"]


def _variant_for(item: EvidenceItem) -> str:
    return {
        "Supporting": "evidence-supporting",
        "Contradicting": "evidence-contradicting",
    }.get(item.stance, "evidence-contextual")


def _result_summary(report: FinalReport) -> str:
    """Plain-text summary assembled only from fields of the finished report."""
    lines = [f"TruthLens result: {report.verdict_title}", report.verdict_reason]
    if report.extracted_claim:
        lines.append(f"Claim checked: {report.extracted_claim}")
    if report.ml_available:
        lines.append(
            f"Writing-style scores: real-like {report.ml_prob_real * 100:.1f}%, "
            f"fake-like {report.ml_prob_fake * 100:.1f}% (language patterns, not proof)."
        )
    lines.append(
        f"Live sources: {report.evidence_outcome} "
        f"({len(report.supporting_sources)} supporting, {len(report.contradicting_sources)} contradicting)."
    )
    lines.append(f"Analyzed {report.timestamp_utc}. Check the original sources before sharing.")
    return "\n".join(lines)


def _reset_analysis() -> None:
    """Callback for 'Analyze another claim': clear results and inputs."""
    for key in ("cp_ml", "cp_ver", "cp_report", "cp_ocr_sig", "cp_ocr_res", "cp_ocr_text"):
        st.session_state.pop(key, None)
    st.session_state["cp_text_input"] = ""
    st.session_state["ocr_editor"] = ""
    st.session_state["cp_uploader_n"] = st.session_state.get("cp_uploader_n", 0) + 1


def _use_example(text: str) -> None:
    st.session_state["cp_text_input"] = text


# --------------------------------------------------------------------------- results
def render_evidence_card(item: EvidenceItem, variant: str, pill_cls: str = "") -> None:
    """Render a clean, scannable source card.

    ``variant`` is one of evidence-supporting / evidence-contradicting /
    evidence-contextual. ``pill_cls`` is accepted for backwards compatibility.
    """
    html(ui.evidence_card_html(item, variant))


def _render_language_panel(ml_result) -> None:
    with st.container(key="cp_panel_ml"):
        if not ml_result.success:
            html(ui.panel_open_html("Writing-style analysis", "Machine-learning read of the language used"))
            html(ui.notice_html("error", "The language model could not score this text.", ml_result.error_message))
            return
        html(
            ui.panel_open_html(
                "Writing-style analysis",
                "Machine-learning read of the language used. Not a check of the facts.",
                tag=f"{_model_name_for(ml_result.word_count).capitalize()} model"
                + (
                    f" ({_headline_engine()})"
                    if ml_result.word_count < ARTICLE_WORD_THRESHOLD and _headline_engine()
                    else ""
                ),
            )
        )
        html(ui.score_bar_html(ml_result.prob_real, ml_result.prob_fake))
        html(f'<p class="cp-prose">{ui.escape(ml_result.explanation)}</p>')
        html(f'<p class="cp-fineprint">{ui.escape(ml_result.limitations)}</p>')
        if ml_result.top_indicators:
            with st.expander("Words that moved the score most"):
                html(ui.indicator_chips_html(ml_result.top_indicators))
                st.caption(
                    "These are the terms in your text that the model weighted most heavily. "
                    "They show what the model reacted to, not which statements are true."
                )


def _render_sources_panel(ver_result: Optional[VerificationResult]) -> None:
    with st.container(key="cp_panel_src"):
        html(
            ui.panel_open_html(
                "Live source verification",
                "Search of news, reference and fact-check sources for this claim.",
                tag=""
                if ver_result is None
                else ("Headlines read by model" if ver_result.stance_method != "keyword rules" else "Keyword matching"),
            )
        )
        if ver_result is None:
            html(
                ui.notice_html(
                    "info",
                    "Live source check was turned off for this analysis.",
                    "Only the writing-style model was used. Turn the live check on and analyze again to see sources.",
                )
            )
            return

        failed = [s for s in ver_result.provider_statuses if s.status in ("error", "rate_limited")]
        if not ver_result.success:
            html(
                ui.notice_html(
                    "error",
                    "Live source verification was unavailable.",
                    "None of the sources could be reached, so no evidence was checked. "
                    "This says nothing about whether the claim is true or false.",
                )
            )
        elif failed:
            names = ", ".join(s.provider for s in failed)
            html(
                ui.notice_html(
                    "warn",
                    "Partial verification.",
                    f"Some sources did not respond ({names}). Results below come from the sources that did.",
                )
            )

        if ver_result.success:
            html(
                ui.source_tally_html(
                    len(ver_result.supporting_evidence),
                    len(ver_result.contradicting_evidence),
                    len(ver_result.contextual_evidence),
                )
            )
            html(ui.outcome_html(ver_result.assessment_outcome, ver_result.assessment_summary))
            html(
                '<p class="cp-fineprint">Counts show what the search returned. A count alone does not '
                "establish that a claim is true or false.</p>"
            )
        if ver_result.provider_statuses:
            with st.expander("Which sources were searched"):
                html(ui.provider_status_html(ver_result.provider_statuses))
                if ver_result.stance_method != "keyword rules":
                    st.caption(
                        "Supporting and contradicting labels were assigned by a pretrained model that compares "
                        "each headline with your claim. It reads headlines only, not full articles."
                    )
                else:
                    st.caption(
                        "Supporting and contradicting labels were assigned by keyword rules. "
                        + (ver_result.stance_note or "")
                    )


def _render_evidence_column(items: List[EvidenceItem], variant: str, title: str, empty_title: str, empty_body: str) -> None:
    html(ui.evidence_column_head_html(variant, title, len(items)))
    if items:
        for item in items:
            render_evidence_card(item, variant)
    else:
        html(ui.empty_state_html(empty_title, empty_body))


def _render_evidence_explorer(ver_result: VerificationResult) -> None:
    sup, con, ctx = (
        ver_result.supporting_evidence,
        ver_result.contradicting_evidence,
        ver_result.contextual_evidence,
    )
    fact_checks = _fact_check_items(ver_result)
    html(
        ui.section_heading_html(
            "Evidence explorer",
            "Every source below is a real search result with a link to the original. Stance labels are "
            "assigned automatically, so read the source before relying on it.",
        )
    )
    if not ver_result.success:
        html(
            ui.empty_state_html(
                "No evidence to show.",
                "Live sources could not be reached for this analysis. Check your internet connection and analyze again.",
            )
        )
        return

    tab_compare, tab_fc, tab_ctx = st.tabs(
        [
            f"Sources ({len(sup) + len(con)})",
            f"Fact-checks ({len(fact_checks)})",
            f"Context ({len(ctx)})",
        ]
    )
    with tab_compare:
        col_sup, col_con = st.columns(2, gap="medium")
        with col_sup:
            _render_evidence_column(
                sup,
                "evidence-supporting",
                "Supporting evidence",
                "No supporting evidence found.",
                "The search returned no credible reports that match this claim. "
                "Missing evidence is not proof that a claim is false.",
            )
        with col_con:
            _render_evidence_column(
                con,
                "evidence-contradicting",
                "Contradicting evidence",
                "No contradicting evidence found.",
                "The search returned no fact-checks or reports that dispute this claim. "
                "That does not confirm the claim is true.",
            )
    with tab_fc:
        if fact_checks:
            for item in fact_checks:
                render_evidence_card(item, _variant_for(item))
        else:
            fc_skipped = any(
                s.provider == "Google Fact Check API" and s.status == "skipped_no_key"
                for s in ver_result.provider_statuses
            )
            body = (
                "The optional Google Fact Check source is not set up. Add GOOGLE_FACT_CHECK_API_KEY "
                "to the .env file to include published fact-checks."
                if fc_skipped
                else "No published fact-check matched this claim. Many claims are never reviewed by a fact-checker."
            )
            html(ui.empty_state_html("No fact-checks found.", body))
    with tab_ctx:
        if ctx:
            st.caption("Related coverage and reference pages. These give context and do not confirm or refute the claim.")
            for item in ctx:
                render_evidence_card(item, "evidence-contextual")
        else:
            html(ui.empty_state_html("No background sources found.", "The search returned no related reference pages."))


def render_verdict_and_results(
    ml_result,
    ver_result: Optional[VerificationResult],
    report: FinalReport,
) -> None:
    """Render the verdict panel, the two independent analyses, evidence and report actions."""
    html(
        ui.verdict_panel_html(
            report.verdict_category,
            report.verdict_title,
            report.verdict_reason,
            report.timestamp_utc,
            _verdict_basis(ver_result, report),
        )
    )

    # When the live check was requested but failed, the verdict text must not read as if
    # sources were searched and found nothing.
    if ver_result is not None and not ver_result.success:
        html('<div style="height:0.35rem"></div>')
        html(
            ui.notice_html(
                "warn",
                "This verdict rests on writing style alone.",
                "Live sources could not be reached, so no external evidence was checked. "
                "Treat the result as provisional.",
            )
        )
    if report.extracted_claim:
        html(f'<p class="cp-fineprint" style="margin:0.9rem 0 0">Claim checked: <b style="color:var(--cp-text)">{ui.escape(report.extracted_claim)}</b></p>')

    html('<div style="height:1.1rem"></div>')
    col_ml, col_src = st.columns(2, gap="medium")
    with col_ml:
        _render_language_panel(ml_result)
    with col_src:
        _render_sources_panel(ver_result)

    if report.combined_interpretation:
        html(ui.section_heading_html("How the two signals compare"))
        html(f'<p class="cp-prose" style="margin-top:0;max-width:78ch">{ui.escape(report.combined_interpretation)}</p>')

    if ver_result is not None:
        _render_evidence_explorer(ver_result)

    html(ui.section_heading_html("Report"))
    with st.container(key="cp_actions", horizontal=True, gap="small"):
        st.download_button(
            label="Download report",
            data=report_to_markdown(report),
            file_name="truthlens_report.md",
            mime="text/markdown",
            type="primary",
            help="Markdown file with the scores, sources and limitations of this analysis.",
        )
        st.button("Analyze another claim", on_click=_reset_analysis, key="cp_reset")
    with st.expander("Copy a short summary"):
        st.caption("Use the copy icon at the top right of the box.")
        st.code(_result_summary(report), language=None, wrap_lines=True)
    with st.expander("Limits of this analysis"):
        for limitation in report.limitations:
            st.markdown(f"- {limitation}")


# --------------------------------------------------------------------------- analysis
def run_analysis_pipeline(
    text_to_check: str,
    article_pipe,
    headline_pipe,
    article_ready: bool,
    run_external: bool = True,
) -> None:
    """Validate text, execute ML + verification, and store results in session state."""
    validation = validate_news_input(text_to_check, input_mode="Auto")
    if not validation.is_valid:
        st.warning(validation.error_message)
        return

    # Each line below is written when that step actually starts. No invented percentages.
    with st.status("Analyzing your text...", expanded=True) as status:
        st.write(f"Scoring writing patterns with the {_model_name_for(validation.word_count)} model")
        ml_result = predict_news(
            text_to_check,
            input_mode="Auto",
            pipeline=article_pipe if (article_ready and validation.word_count >= 30) else None,
            headline_pipeline=headline_pipe if (article_ready and validation.word_count < 30) else None,
        )
        if run_external:
            st.write("Searching live news, reference and fact-check sources")
            ver_result = verify_claim(text_to_check)
        else:
            ver_result = None
        st.write("Combining both signals into a report")
        report = build_final_report(ml_result, ver_result)

        st.session_state["cp_ml"] = ml_result
        st.session_state["cp_ver"] = ver_result
        st.session_state["cp_report"] = report
        status.update(label="Analysis complete", state="complete", expanded=False)


# --------------------------------------------------------------------------- pages
def _render_workspace(article_pipe, headline_pipe, article_ready: bool) -> None:
    with st.container(key="cp_workspace"):
        tab_text, tab_image = st.tabs(["Text", "Image or screenshot"])

        with tab_text:
            news_input = st.text_area(
                "Paste a headline or a full news article",
                height=190,
                key="cp_text_input",
                placeholder="Example: NASA confirms discovery of water ice on the sunlit surface of the Moon",
            )
            typed = (news_input or "").strip()
            if typed:
                check = validate_news_input(typed, input_mode="Auto")
                if check.is_valid:
                    st.caption(
                        f"{check.word_count} words, {len(typed):,} characters. "
                        f"This will be scored by the {_model_name_for(check.word_count)} model."
                    )
                else:
                    st.caption(f"{len(typed):,} characters. Enter at least 5 meaningful words to analyze.")
            else:
                with st.container(horizontal=True, gap="small", vertical_alignment="center", key="cp_examples"):
                    st.caption("Try an example:")
                    for label, sample in EXAMPLE_INPUTS.items():
                        st.button(label, on_click=_use_example, args=(sample,), type="tertiary", key=f"cp_ex_{label}")
            analyze_text = st.button("Analyze text", type="primary", key="cp_analyze_text")

        with tab_image:
            uploaded_file = st.file_uploader(
                "Upload a screenshot of a news post, forwarded message or article clipping",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"cp_uploader_{st.session_state.get('cp_uploader_n', 0)}",
                help="PNG, JPG, JPEG or WEBP. The image is read on this machine to extract its text.",
            )
            analyze_image = False
            edited_ocr_text = ""
            if uploaded_file is None:
                st.caption(
                    "Text is extracted from the image first. You can correct it before it is analyzed."
                )
            else:
                file_bytes = uploaded_file.getvalue()
                file_sig = f"{uploaded_file.name}:{len(file_bytes)}"

                if st.session_state.get("cp_ocr_sig") != file_sig:
                    with st.spinner("Reading text from the image..."):
                        ocr_res = extract_text_from_image(file_bytes)
                    st.session_state["cp_ocr_sig"] = file_sig
                    st.session_state["cp_ocr_res"] = ocr_res
                    st.session_state["cp_ocr_text"] = ocr_res.extracted_text if ocr_res.success else ""
                    # Push the fresh text into the editor so a new upload replaces the old text.
                    st.session_state["ocr_editor"] = st.session_state["cp_ocr_text"]

                ocr_res = st.session_state["cp_ocr_res"]
                img_col, txt_col = st.columns([1, 1.4], gap="medium")
                with img_col:
                    st.image(file_bytes, caption="Uploaded image", width="stretch")
                with txt_col:
                    if ocr_res.success:
                        html(
                            ui.notice_html(
                                "ok",
                                f"Text extracted: {ocr_res.line_count} line(s) read with {ocr_res.engine_used}.",
                                "Check it against the image and fix any mistakes before analyzing.",
                            )
                        )
                    else:
                        html(
                            ui.notice_html(
                                "warn",
                                "No text could be read from this image.",
                                f"{ocr_res.error_message} You can type the text in the box below instead.",
                            )
                        )
                    if "ocr_editor" not in st.session_state:
                        st.session_state["ocr_editor"] = st.session_state.get("cp_ocr_text", "")
                    edited_ocr_text = st.text_area(
                        "Extracted text (edit before analyzing)",
                        height=190,
                        key="ocr_editor",
                    )
                    analyze_image = st.button("Analyze extracted text", type="primary", key="cp_analyze_image")

        with st.container(key="cp_live_row"):
            run_external = st.toggle(
                "Check live news and fact-check sources",
                value=True,
                key="cp_run_external",
                help=(
                    "On: key terms from your text are sent as search queries to Google News, Wikipedia and "
                    "GDELT (plus Google Fact Check and GNews if you have set up keys). Off: only the "
                    "writing-style model runs, on this machine."
                ),
            )

        if analyze_text or analyze_image:
            previous_report = st.session_state.get("cp_report")
            run_analysis_pipeline(
                news_input if analyze_text else edited_ocr_text,
                article_pipe,
                headline_pipe,
                article_ready,
                run_external,
            )
            if st.session_state.get("cp_report") is not previous_report:
                # A new report was produced: redraw so the page opens on the report layout.
                st.rerun()


def render_checker_page(article_pipe, headline_pipe, article_ready: bool, load_error: str = "") -> None:
    html(ui.brand_html())
    # The hero steps aside once there is a report, so the verdict sits near the top.
    if "cp_report" not in st.session_state:
        html(
            ui.hero_html(
                "Know what's real. Verify before you believe.",
                "Analyze news, investigate claims and explore evidence using machine learning "
                "and live source verification.",
            )
        )
    if not article_ready:
        html(
            ui.notice_html(
                "error",
                "The language model is unavailable.",
                f"{load_error} Live source verification still works, but there will be no writing-style score.",
            )
        )

    _render_workspace(article_pipe, headline_pipe, article_ready)

    if "cp_report" in st.session_state:
        html(ui.section_heading_html("Analysis report"))
        render_verdict_and_results(
            st.session_state["cp_ml"],
            st.session_state["cp_ver"],
            st.session_state["cp_report"],
        )
    else:
        html(ui.section_heading_html("How verification works", "Two independent checks, then one combined result."))
        html(
            ui.steps_html(
                [
                    (
                        "Read the language",
                        "A classifier trained on labelled real and fake news scores how the text is written. "
                        "Short claims and full articles each have their own model.",
                    ),
                    (
                        "Search live sources",
                        "Key terms from the claim are searched in news coverage, reference pages and published "
                        "fact-checks. Each result is labelled supporting, contradicting or background.",
                    ),
                    (
                        "Combine and explain",
                        "Source evidence outranks writing style. If sources disagree or none confirm the claim, "
                        "the result is Uncertain. Writing style alone never makes a claim Real when sources were searched.",
                    ),
                ]
            )
        )
        html('<div style="height:0.75rem"></div>')
        html(
            ui.facts_html(
                [
                    (
                        "What happens to your text",
                        [
                            "Scoring and image text extraction run on the machine hosting this app.",
                            "With the live check on, only search terms taken from your claim are sent to the source providers.",
                            "Nothing is saved after you close the page. There is no stored history.",
                        ],
                    ),
                    (
                        "What the result can and cannot tell you",
                        [
                            "A writing-style score reflects language patterns. It does not establish whether a statement is true.",
                            "Finding no evidence is not proof that a claim is false.",
                            "For anything important, read the original sources linked in the report.",
                        ],
                    ),
                ]
            )
        )
    html(ui.footer_html(FOOTER_TEXT))


def _fmt_pct(value: Any, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) else "Not reported"


def _fmt_num(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "Not reported"


def _fmt_int(value: Any) -> str:
    return f"{value:,}" if isinstance(value, int) else "Not reported"


def _render_article_model(report: Dict[str, Any]) -> None:
    dataset = report.get("dataset", {})
    models = report.get("model_comparisons", [])
    selected_name = report.get("selected_model", "")
    selected = next((m for m in models if m.get("model_name") == selected_name), models[0] if models else {})

    html(
        ui.section_heading_html(
            "Full-article classifier",
            f"{selected.get('model_name', 'Model')} on TF-IDF features. Used for inputs of "
            f"{ARTICLE_WORD_THRESHOLD} words or more.",
        )
    )
    cv_std = selected.get("cv_accuracy_std")
    cv_note = f"5 folds, +/- {cv_std * 100:.2f} points" if isinstance(cv_std, (int, float)) else ""
    html(
        ui.kpi_tiles_html(
            [
                ("Holdout accuracy", _fmt_pct(selected.get("accuracy")), f"{_fmt_int(dataset.get('test_records'))} held-out articles"),
                ("Macro F1", _fmt_num(selected.get("macro_f1")), "Average of real and fake F1"),
                ("Cross-validation accuracy", _fmt_pct(selected.get("cv_accuracy_mean")), cv_note),
                ("ROC-AUC", _fmt_num(selected.get("roc_auc")), f"Brier score {_fmt_num(selected.get('brier_score'))}"),
            ]
        )
    )
    html('<div style="height:0.75rem"></div>')
    col_data, col_cm = st.columns([1, 1], gap="medium")
    with col_data:
        dist = dataset.get("label_distribution", {})
        html(
            ui.panel_html(
                '<h3 class="cp-h3" style="margin-bottom:0.7rem">Training data</h3>'
                + ui.definition_list_html(
                    [
                        ("Source", str(dataset.get("source", "Not reported"))),
                        ("Articles after deduplication", _fmt_int(dataset.get("deduplicated_records"))),
                        ("Real / fake articles", f"{_fmt_int(dist.get('0'))} / {_fmt_int(dist.get('1'))}"),
                        ("Train / test split", f"{_fmt_int(dataset.get('train_records'))} / {_fmt_int(dataset.get('test_records'))}"),
                        ("Near-duplicate groups shared by train and test", _fmt_int(dataset.get("near_duplicate_group_overlap"))),
                    ]
                )
            )
        )
    with col_cm:
        html(
            ui.panel_html(
                '<h3 class="cp-h3" style="margin-bottom:0.7rem">Holdout results by class</h3>'
                + ui.confusion_matrix_html(selected.get("confusion_matrix"))
            )
        )

    if len(models) > 1:
        html('<h3 class="cp-h3" style="margin:1.5rem 0 0.6rem">Models compared during training</h3>')
        html(ui.comparison_table_html(models, selected_name))
        if report.get("selection_criterion"):
            st.caption(f"Selection rule: {report['selection_criterion']}")

    misses = report.get("sample_misclassifications") or []
    if misses:
        with st.expander(f"Examples the model got wrong ({len(misses)} samples from the holdout set)"):
            st.caption("The model can be confidently wrong. These are real holdout articles it misclassified.")
            for miss in misses:
                st.markdown(
                    f"**Actually {miss.get('true_name', '?')}, predicted {miss.get('predicted_name', '?')}** "
                    f"at {_fmt_pct(miss.get('confidence'), 1)} confidence, {miss.get('word_count', '?')} words"
                )
                st.caption(str(miss.get("text_preview", ""))[:260] + "...")


def _render_headline_model(report: Dict[str, Any]) -> None:
    html(
        ui.section_heading_html(
            "Headline and short-claim classifier",
            f"Calibrated Linear SVM on word and character TF-IDF features. Used for inputs under "
            f"{ARTICLE_WORD_THRESHOLD} words. Short text carries less signal, so this model is less accurate.",
        )
    )
    html(
        ui.kpi_tiles_html(
            [
                ("Headlines and claims", _fmt_int(report.get("total_records")), f"{_fmt_int(report.get('test_records'))} held out for testing"),
                ("Holdout accuracy", _fmt_pct(report.get("accuracy")), ""),
                ("ROC-AUC", _fmt_num(report.get("roc_auc")), f"Brier score {_fmt_num(report.get('brier_score'))}"),
                ("Macro F1", _fmt_num(report.get("macro_f1")), "Average of real and fake F1"),
            ]
        )
    )
    html('<div style="height:0.75rem"></div>')
    col_data, col_cm = st.columns([1, 1], gap="medium")
    with col_data:
        source_names = {"welfake_title": "WELFake article titles", "constraint_covid": "Constraint COVID-19 claims"}
        sources = report.get("sources", {})
        per_source = report.get("per_source_holdout", {})
        pairs = []
        for key, count in sources.items():
            acc = per_source.get(key, {}).get("accuracy")
            pairs.append(
                (source_names.get(key, key), f"{_fmt_int(count)} records, holdout accuracy {_fmt_pct(acc)}")
            )
        pairs.append(("Train / test split", f"{_fmt_int(report.get('train_records'))} / {_fmt_int(report.get('test_records'))}"))
        html(
            ui.panel_html(
                '<h3 class="cp-h3" style="margin-bottom:0.7rem">Training data</h3>' + ui.definition_list_html(pairs)
            )
        )
    with col_cm:
        html(
            ui.panel_html(
                '<h3 class="cp-h3" style="margin-bottom:0.7rem">Holdout results by class</h3>'
                + ui.confusion_matrix_html(report.get("confusion_matrix"))
            )
        )


def _render_transformer_model(report: Dict[str, Any]) -> None:
    html(
        ui.section_heading_html(
            "Fine-tuned transformer for headlines",
            f"{report.get('model_name', 'Transformer')}, trained on Colab. Tested on the same held-out rows as the "
            "TF-IDF headline model, so the two can be compared directly.",
        )
    )
    if report.get("trial_run"):
        html(
            ui.notice_html(
                "warn",
                "These numbers come from a trial run on a sample.",
                "The model was trained or tested on a reduced number of rows. Run the full training for real figures.",
            )
        )
    baseline = report.get("existing_tfidf_svm_same_test_rows") or {}
    html(
        ui.kpi_tiles_html(
            [
                ("Holdout accuracy", _fmt_pct(report.get("accuracy")), f"{_fmt_int(report.get('test_records'))} held-out rows"),
                ("TF-IDF model, same rows", _fmt_pct(baseline.get("accuracy")), "The model this one replaces"),
                ("ROC-AUC", _fmt_num(report.get("roc_auc")), f"Brier score {_fmt_num(report.get('brier_score'))}"),
                ("Macro F1", _fmt_num(report.get("macro_f1")), "Average of real and fake F1"),
            ]
        )
    )
    liar = report.get("external_liar_check") or {}
    if liar.get("transformer"):
        html('<div style="height:0.75rem"></div>')
        other = liar.get("existing_tfidf_svm") or {}
        html(
            ui.notice_html(
                "info",
                "Check on data from a different source (LIAR, PolitiFact statements, never trained on): "
                f"transformer {_fmt_pct(liar['transformer'].get('accuracy'))}, "
                f"TF-IDF model {_fmt_pct(other.get('accuracy'))}, on {_fmt_int(liar['transformer'].get('count'))} statements.",
                "These statements are labelled by whether they are true, not by how they are written. A low score "
                "here shows the limit of judging truth from wording alone.",
            )
        )


def render_about_page() -> None:
    """Render model performance and dataset transparency from the saved evaluation reports."""
    html(ui.brand_html())
    html(
        ui.page_title_html(
            "Model insights",
            "How the two writing-style classifiers performed when tested on data they had not seen. "
            "Every number on this page is read from the evaluation reports saved at training time.",
        )
    )
    html(
        ui.notice_html(
            "info",
            "Accuracy on a held-out dataset is not accuracy on every news claim.",
            "The test articles come from the same collections as the training data. Performance on today's "
            "news, other regions or other writing styles has not been measured and may be lower. "
            "That is why every result also searches live sources.",
        )
    )

    article_eval = load_json_report(EVALUATION_REPORT_PATH)
    headline_eval = load_json_report(HEADLINE_EVAL_PATH)

    if article_eval:
        _render_article_model(article_eval)
    else:
        html(ui.section_heading_html("Full-article classifier"))
        html(
            ui.empty_state_html(
                "No evaluation report found.",
                "model/evaluation_report.json is missing or unreadable. Run train_model.py to create it.",
            )
        )

    transformer_eval = load_json_report(TRANSFORMER_HEADLINE_REPORT)
    if transformer_eval:
        _render_transformer_model(transformer_eval)

    if headline_eval:
        _render_headline_model(headline_eval)
    else:
        html(ui.section_heading_html("Headline and short-claim classifier"))
        html(
            ui.empty_state_html(
                "No evaluation report found.",
                "model/headline_evaluation_report.json is missing or unreadable. "
                "Run train_headline_model.py to create it.",
            )
        )
    html(ui.footer_html(FOOTER_TEXT))


def render_product_page() -> None:
    html(ui.brand_html())
    html(
        ui.page_title_html(
            "About TruthLens",
            "A tool for checking news before you believe or share it. It pairs a machine-learning read "
            "of how a text is written with a live search for what credible sources say.",
        )
    )
    html(ui.section_heading_html("How a verdict is decided", "Source evidence comes first. Writing style is the fallback."))
    html(
        ui.facts_html(
            [
                (
                    "When live sources are decisive",
                    [
                        "Sources contradict the claim and none support it: Fake / Misleading.",
                        "Two independent sources support the claim and none contradict it: Real / Good news.",
                        "Sources both support and contradict it: Uncertain.",
                    ],
                ),
                (
                    "When the source search finds nothing decisive",
                    [
                        "Fake-like score of 70% or more: Fake, marked as suspicious patterns.",
                        "Anything else: Uncertain. A real-like writing style is never enough to call a claim Real "
                        "when the sources did not confirm it.",
                        "If the live check is off or unreachable, a real-like score of 65% or more gives Real, "
                        "clearly marked as a writing-style match only.",
                    ],
                ),
            ]
        )
    )
    html(ui.section_heading_html("Sources searched"))
    html(
        ui.facts_html(
            [
                (
                    "Always on, no key needed",
                    [
                        "Google News RSS for current news coverage.",
                        "Wikipedia for background reference pages.",
                        "GDELT news archive, used when Google News returns fewer than two matches.",
                    ],
                ),
                (
                    "Optional, with your own API key",
                    [
                        "Google Fact Check Tools for published fact-check ratings.",
                        "GNews for additional news coverage.",
                        "Keys go in the .env file on the server and are never shown in the browser.",
                    ],
                ),
            ]
        )
    )
    html(ui.section_heading_html("Known limits"))
    html(
        ui.facts_html(
            [
                (
                    "Stance labels are automated",
                    [
                        "A source is labelled supporting only when a recognised news, official or academic outlet's "
                        "headline shares at least 60% of the claim's key terms, names the same action (for example "
                        "quitting or resigns), and is less than a year old. A claim counts as supported only when two "
                        "different publishers pass that test, or a fact-checker rates it true. A headline with "
                        "fact-check wording, or one that denies the action, is labelled contradicting. These are "
                        "keyword rules: the article itself is not read or understood."
                    ],
                ),
                (
                    "The models learn style, not facts",
                    [
                        "The classifiers were trained on English-language news collected in earlier years. A false "
                        "claim written in a sober style can score real-like, and a true but sensational headline "
                        "can score fake-like."
                    ],
                ),
                (
                    "No stored history",
                    ["Results live only in your current browser session. There is no account, log or saved history."],
                ),
                (
                    "Images",
                    [
                        "Screenshots are read with RapidOCR, with Windows OCR as a fallback on Windows. "
                        "Low-resolution or stylised images may be misread, so check the extracted text."
                    ],
                ),
            ]
        )
    )
    html(ui.footer_html(FOOTER_TEXT))


# --------------------------------------------------------------------------- entry point
def main() -> None:
    inject_theme()

    # Opening animation, shown once per browser session.
    if not st.session_state.get("tl_intro_shown"):
        st.session_state["tl_intro_shown"] = True
        html(ui.intro_html())

    # Keep the typed text alive when the user visits another page and comes back.
    if "cp_text_input" in st.session_state:
        st.session_state["cp_text_input"] = st.session_state["cp_text_input"]

    load_error = ""
    try:
        article_pipe, headline_pipe = get_cached_pipelines()
        article_ready = True
    except ModelLoadError as exc:
        article_pipe, headline_pipe = None, None
        article_ready = False
        load_error = str(exc)

    def checker_page() -> None:
        render_checker_page(article_pipe, headline_pipe, article_ready, load_error)

    navigation = st.navigation(
        [
            st.Page(checker_page, title="News checker", url_path="check", default=True),
            st.Page(render_about_page, title="Model insights", url_path="model-insights"),
            st.Page(render_product_page, title="About", url_path="about"),
        ],
        position="top",
    )
    navigation.run()


if __name__ == "__main__":
    main()
