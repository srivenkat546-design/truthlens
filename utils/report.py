"""Transparent final report builder combining ML classification and external verification."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from utils.constants import LABEL_FAKE, LABEL_REAL
from utils.predictor import PredictionResult
from utils.verification import (
    EvidenceItem,
    OUTCOME_CONTRADICTED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MIXED,
    OUTCOME_SUPPORTED,
    VerificationResult,
)


@dataclass
class FinalReport:
    timestamp_utc: str
    input_mode: str
    word_count: int
    ml_available: bool
    ml_style_label: str
    ml_predicted_class: str
    ml_confidence: float
    ml_prob_real: float
    ml_prob_fake: float
    ml_is_uncertain: bool
    ml_error: str
    verification_available: bool
    extracted_claim: str
    evidence_outcome: str
    evidence_summary: str
    supporting_sources: List[Dict[str, str]] = field(default_factory=list)
    contradicting_sources: List[Dict[str, str]] = field(default_factory=list)
    contextual_sources: List[Dict[str, str]] = field(default_factory=list)
    verdict_category: str = "UNCERTAIN"  # "REAL", "FAKE", or "UNCERTAIN"
    verdict_title: str = "Uncertain — Needs Verification"
    verdict_reason: str = ""
    combined_interpretation: str = ""
    limitations: List[str] = field(default_factory=list)


def _format_evidence_list(items: List[EvidenceItem]) -> List[Dict[str, str]]:
    return [
        {
            "title": item.title,
            "source_name": item.source_name,
            "source_category": item.source_category,
            "published_date": item.published_date,
            "url": item.url,
            "provider": item.provider,
            "relevance_reason": item.relevance_reason,
            "factual_rating": item.factual_rating,
        }
        for item in items
    ]


def compute_verdict(
    ml_result: Optional[PredictionResult],
    verification_result: Optional[VerificationResult],
) -> tuple[str, str, str]:
    """Produce a clear, user-friendly REAL / FAKE / UNCERTAIN verdict."""
    ml_ok = bool(ml_result and ml_result.success)
    ver_ran = verification_result is not None
    outcome = verification_result.assessment_outcome if ver_ran else OUTCOME_INSUFFICIENT

    if ver_ran and outcome == OUTCOME_CONTRADICTED:
        return (
            "FAKE",
            "Likely Fake / Misleading News",
            "External fact-checks or credible news reports contradict or debunk this claim.",
        )

    if ver_ran and outcome == OUTCOME_SUPPORTED:
        if ml_ok and ml_result.predicted_label == LABEL_FAKE and ml_result.prob_fake >= 0.70:
            return (
                "REAL",
                "Likely Real / Verified News",
                "Credible external news sources corroborate this claim, even though the short headline phrasing triggered a stylistic caution.",
            )
        return (
            "REAL",
            "Likely Real / Good News",
            "Credible external news or institutional sources support this claim.",
        )

    if ver_ran and outcome == OUTCOME_MIXED:
        return (
            "UNCERTAIN",
            "Mixed Evidence — Verify Sources",
            "Both supporting and contradicting external sources were found. Review the linked sources below.",
        )

    # Insufficient external evidence (or verification disabled/offline) -> lean cautiously on ML.
    # The category and title follow the same thresholds in every case. Only the explanation
    # differs: it must not describe a source search that never happened.
    sources_searched = ver_ran and bool(verification_result.success)
    if ml_ok and ml_result is not None:
        if ml_result.predicted_label == LABEL_REAL and ml_result.prob_real >= 0.65:
            if sources_searched:
                # Sources were searched and nothing reliable confirmed the claim. A calm writing
                # style is not evidence that a statement is true, so this is never called Real.
                return (
                    "UNCERTAIN",
                    "Unconfirmed - No Reliable Source Found",
                    "The text reads like ordinary news writing, but the source search found no reliable, "
                    "independent report confirming it. Writing style alone cannot show that a claim is true.",
                )
            return (
                "REAL",
                "Likely Real News (Writing-Style Match)",
                "The text matches credible journalistic writing style. External sources were not checked, "
                "so this rests on writing style alone.",
            )
        if ml_result.predicted_label == LABEL_FAKE and ml_result.prob_fake >= 0.70:
            return (
                "FAKE",
                "Likely Fake News (Suspicious Patterns)",
                "The text exhibits strong fake-news/sensationalist language patterns and lacks credible external corroboration."
                if sources_searched
                else "The text exhibits strong fake-news/sensationalist language patterns. External sources were "
                "not checked, so this rests on writing style alone.",
            )
        return (
            "UNCERTAIN",
            "Uncertain — Needs Manual Check",
            "Confidence is borderline and external evidence is currently insufficient to confirm or refute.",
        )

    return (
        "UNCERTAIN",
        "Unable to Determine",
        "Neither ML analysis nor external verification could confirm this input.",
    )


def _synthesize_interpretation(
    ml_result: Optional[PredictionResult],
    verification_result: Optional[VerificationResult],
) -> str:
    """Explain the relationship between ML style analysis and external evidence."""
    ml_ok = ml_result is not None and ml_result.success
    ver_ok = verification_result is not None

    if not ml_ok and not ver_ok:
        return "Neither ML classification nor external verification could be completed."

    if ml_ok and not ver_ok:
        return (
            f"ML classification indicates '{ml_result.style_classification}' "
            f"({ml_result.confidence * 100:.1f}% estimated probability), while external verification was not run. "
            "ML classification alone does not establish factual truth."
        )

    outcome = verification_result.assessment_outcome
    if not ml_ok and ver_ok:
        return (
            f"External evidence assessment: '{outcome}'. ML classification was unavailable for this run."
        )

    assert ml_result is not None and verification_result is not None
    ml_cls = ml_result.predicted_class_name

    if outcome == OUTCOME_SUPPORTED:
        if ml_cls == "Real News":
            return (
                "Both signals align: the text exhibits Real-like linguistic patterns and external sources "
                "provide supporting coverage. Users should still review the linked primary sources directly."
            )
        return (
            "Signal divergence: the writing style resembles Fake-like patterns (e.g., sensational phrasing or "
            "short headline structure), yet credible external sources support elements of the claim. "
            "External evidence takes precedence over stylistic ML signals."
        )

    if outcome == OUTCOME_CONTRADICTED:
        if ml_cls == "Fake News":
            return (
                "Both signals indicate caution: the text exhibits Fake-like linguistic patterns and external "
                "sources/fact-checks contradict or debunk key elements of the claim."
            )
        return (
            "Critical signal divergence: the text is written in a formal, Real-like journalistic style, "
            "but external fact-checking or credible reporting contradicts the claim. Never rely solely on "
            "writing style to judge factual accuracy."
        )

    if outcome == OUTCOME_MIXED:
        return (
            f"ML linguistic classification leans '{ml_result.style_classification}', while external sources "
            "contain both supporting and contradicting evidence. Inspect both sets of sources carefully."
        )

    return (
        f"ML linguistic classification leans '{ml_result.style_classification}' "
        f"({ml_result.confidence * 100:.1f}% estimated probability), but external evidence is currently "
        "insufficient to confirm or refute the factual claim. Do not treat the ML label as factual proof."
    )


def build_final_report(
    ml_result: Optional[PredictionResult],
    verification_result: Optional[VerificationResult],
) -> FinalReport:
    """Create a structured transparent final report from independent ML and verification results."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    ml_ok = bool(ml_result and ml_result.success)
    ver_ok = bool(verification_result and verification_result.success)

    supporting = (
        _format_evidence_list(verification_result.supporting_evidence)
        if verification_result
        else []
    )
    contradicting = (
        _format_evidence_list(verification_result.contradicting_evidence)
        if verification_result
        else []
    )
    contextual = (
        _format_evidence_list(verification_result.contextual_evidence)
        if verification_result
        else []
    )

    limitations = [
        "ML classification reflects statistical TF-IDF n-gram patterns from the WELFake dataset (2015–2018), not real-world factual truth.",
        "Probability estimates indicate model confidence on training distributions, not factual certainty.",
        "External evidence retrieval depends on keyword matching, API availability, and source indexing; absence of evidence is not proof of falsity.",
        "Automated supporting/contradicting stance labels are heuristic aids and must be confirmed by reading the linked original sources.",
    ]

    verdict_category, verdict_title, verdict_reason = compute_verdict(ml_result, verification_result)

    return FinalReport(
        timestamp_utc=now_utc,
        input_mode=ml_result.input_mode if ml_result else "Article",
        word_count=ml_result.word_count if ml_result else 0,
        ml_available=ml_ok,
        ml_style_label=ml_result.style_classification if ml_ok and ml_result else "Unavailable",
        ml_predicted_class=ml_result.predicted_class_name if ml_ok and ml_result else "Unavailable",
        ml_confidence=ml_result.confidence if ml_ok and ml_result else 0.0,
        ml_prob_real=ml_result.prob_real if ml_ok and ml_result else 0.0,
        ml_prob_fake=ml_result.prob_fake if ml_ok and ml_result else 0.0,
        ml_is_uncertain=ml_result.is_uncertain if ml_ok and ml_result else False,
        ml_error=ml_result.error_message if (ml_result and not ml_ok) else "",
        verification_available=ver_ok,
        extracted_claim=verification_result.extracted_claim if verification_result else "",
        evidence_outcome=(
            verification_result.assessment_outcome
            if verification_result
            else OUTCOME_INSUFFICIENT
        ),
        evidence_summary=(
            verification_result.assessment_summary
            if verification_result
            else "External fact verification was not performed."
        ),
        supporting_sources=supporting,
        contradicting_sources=contradicting,
        contextual_sources=contextual,
        verdict_category=verdict_category,
        verdict_title=verdict_title,
        verdict_reason=verdict_reason,
        combined_interpretation=_synthesize_interpretation(ml_result, verification_result),
        limitations=limitations,
    )


def report_to_markdown(report: FinalReport) -> str:
    """Serialize a FinalReport to clean Markdown for download/export."""
    lines = [
        "# TruthLens — News Analysis & Fact Verification Report",
        f"- **Analysis Timestamp:** {report.timestamp_utc}",
        f"- **Input Mode:** {report.input_mode} ({report.word_count} cleaned words)",
        "",
        "## 1. Machine Learning Linguistic Analysis",
    ]
    if report.ml_available:
        lines.extend(
            [
                f"- **Classification:** {report.ml_style_label} ({report.ml_predicted_class})",
                f"- **Estimated Probabilities:** Real-like `{report.ml_prob_real * 100:.1f}%` | Fake-like `{report.ml_prob_fake * 100:.1f}%`",
            ]
        )
    else:
        lines.append(f"- **Status:** Unavailable ({report.ml_error})")

    lines.extend(
        [
            "",
            "## 2. External Fact Verification",
            f"- **Extracted Claim:** {report.extracted_claim or 'N/A'}",
            f"- **Evidence Assessment:** {report.evidence_outcome}",
            f"- **Summary:** {report.evidence_summary}",
            "",
            f"### Supporting Sources ({len(report.supporting_sources)})",
        ]
    )
    if report.supporting_sources:
        for s in report.supporting_sources:
            lines.append(
                f"- [{s['title']}]({s['url']}) — *{s['source_name']}* ({s['published_date']}) | {s['relevance_reason']}"
            )
    else:
        lines.append("- None retrieved.")

    lines.append(f"\n### Contradicting Sources ({len(report.contradicting_sources)})")
    if report.contradicting_sources:
        for s in report.contradicting_sources:
            lines.append(
                f"- [{s['title']}]({s['url']}) — *{s['source_name']}* ({s['published_date']}) | {s['relevance_reason']}"
            )
    else:
        lines.append("- None retrieved.")

    lines.extend(
        [
            "",
            "## 3. Combined Interpretation",
            report.combined_interpretation,
            "",
            "## 4. Important Limitations",
        ]
    )
    for lim in report.limitations:
        lines.append(f"- {lim}")

    return "\n".join(lines)
