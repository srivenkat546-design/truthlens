"""External fact verification and evidence retrieval module for TruthLens.

Independently investigates claims using:
1. Google Fact Check Tools API (optional, via GOOGLE_FACT_CHECK_API_KEY)
2. GNews API (optional, via GNEWS_API_KEY)
3. GDELT 2.0 Doc API (public news archive API, no key required)
4. Wikipedia MediaWiki Search API (public reference API, no key required)
5. Google News RSS (public feed, no key required)

Strictly separates automated evidence interpretation from source facts,
never invents citations or URLs, and handles API/network failures gracefully.

Independent providers are queried at the same time, so a check takes about as
long as the slowest provider instead of the sum of all of them. Results are
always assembled in a fixed provider order, so output does not depend on which
request finishes first.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import os
from pathlib import Path
import re
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

import requests

from utils.constants import PROJECT_ROOT
from utils.stance import CONTRADICTION_THRESHOLD, ENTAILMENT_THRESHOLD, get_stance_model

REQUEST_TIMEOUT_SECONDS = 12
GDELT_TIMEOUT_SECONDS = 20
MAX_PARALLEL_PROVIDERS = 4

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9'-]+")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")

# --- Rules for calling a source "Supporting" (keyword matching cannot read an article,
# so these rules are deliberately strict; anything that fails them is shown as background).
SUPPORT_MIN_KEYWORD_OVERLAP = 0.6       # share of the claim's key terms found in the headline/snippet
SUPPORT_MAX_AGE_DAYS = 365              # older coverage may describe an earlier event
MIN_INDEPENDENT_SUPPORTING_SOURCES = 2  # distinct publishers needed before a claim counts as supported

# Words that describe the event in a claim. Terms in one group are treated as the same action,
# so "quitting" in a claim matches "resigns" or "steps down" in a headline.
ACTION_GROUPS = (
    ("quit", "quits", "quitting", "resign", "resigns", "resigned", "resigning", "resignation",
     "step down", "steps down", "stepping down", "stepped down", "stand down", "stands down"),
    ("die", "dies", "died", "dead", "death", "passes away", "passed away", "demise"),
    ("kill", "kills", "killed", "killing", "murder", "murdered", "assassinated", "shot dead"),
    ("arrest", "arrests", "arrested", "detained", "detains", "taken into custody", "jailed"),
    ("ban", "bans", "banned", "banning", "prohibits", "prohibited", "outlaws", "outlawed"),
    ("win", "wins", "won", "winning", "victory", "elected", "re-elected"),
    ("lose", "loses", "lost", "losing", "defeated"),
    ("launch", "launches", "launched", "launching", "unveils", "unveiled", "rolls out", "rolled out"),
    ("approve", "approves", "approved", "approval", "clears", "cleared", "passes", "passed", "sanctions"),
    ("cancel", "cancels", "cancelled", "canceled", "scraps", "scrapped", "called off", "calls off"),
    ("hike", "hikes", "hiked", "raise", "raises", "raised", "increase", "increases", "increased"),
    ("cut", "cuts", "slash", "slashes", "slashed", "reduce", "reduces", "reduced"),
    ("attack", "attacks", "attacked", "strike", "strikes", "struck", "bombed", "bombs"),
    ("marry", "marries", "married", "wedding", "weds"),
    ("divorce", "divorces", "divorced", "split", "splits"),
)

# A headline that pairs the claimed action with one of these is disputing it, not reporting it.
NEGATION_CUES = (
    "not", "no", "never", "denies", "denied", "deny", "denying", "refutes", "refuted", "rejects",
    "rejected", "rules out", "ruled out", "dismisses", "dismissed", "quashes", "rubbishes",
    "rumour", "rumours", "rumor", "rumors", "won't", "wont", "isn't", "isnt", "false",
)

_STEM_SUFFIXES = (("ations", ""), ("ation", ""), ("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""))


# .env is parsed once per file version (path + modification time), not on every check.
_ENV_FILE_CACHE: Dict[str, Tuple[float, Dict[str, str]]] = {}
USER_AGENT = "TruthLens/1.0 (Academic Fact Verification Project; contact=local)"

OUTCOME_SUPPORTED = "Supported by available evidence"
OUTCOME_CONTRADICTED = "Contradicted by available evidence"
OUTCOME_MIXED = "Mixed evidence"
OUTCOME_INSUFFICIENT = "Insufficient evidence"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "may", "might", "more", "most", "must", "new", "no", "not",
    "now", "of", "on", "or", "other", "our", "out", "over", "said", "say",
    "says", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "under", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "you", "your",
}

FACT_CHECK_DOMAINS = {
    "snopes.com", "politifact.com", "factcheck.org", "fullfact.org",
    "altnews.in", "boomlive.in", "leadstories.com", "logicallyfacts.com",
    "factcheck.afp.com", "checkyourfact.com", "vishvasnews.com", "factly.in",
    "newschecker.in", "africacheck.org", "maldita.es",
}

ESTABLISHED_NEWS_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com",
    "washingtonpost.com", "theguardian.com", "npr.org", "pbs.org",
    "thehindu.com", "indianexpress.com", "economist.com", "ft.com",
    "bloomberg.com", "aljazeera.com", "cbc.ca", "abcnews.go.com",
    "cbsnews.com", "nbcnews.com", "wsj.com", "usatoday.com", "time.com",
    "dw.com", "france24.com", "ndtv.com", "livemint.com", "hindustantimes.com",
    "scientificamerican.com", "theconversation.com", "space.com", "cnn.com",
    "forbes.com", "houstonchronicle.com", "ptinews.com", "aninews.in",
}

INSTITUTIONAL_DOMAINS = {
    "who.int", "un.org", "nasa.gov", "cdc.gov", "nih.gov", "europa.eu",
    "pib.gov.in", "rbi.org.in", "isro.gov.in", "nature.com", "science.org",
    "thelancet.com", "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "esa.int",
}

FALSE_RATING_PATTERNS = (
    "false", "pants on fire", "fabricated", "fake", "hoax", "incorrect",
    "misleading", "altered", "doctored", "satire", "unfounded", "baseless",
    "scam", "debunked", "no evidence", "misattributed", "out of context",
)

TRUE_RATING_PATTERNS = (
    "true", "correct", "accurate", "verified", "authentic", "confirmed",
)

MIXED_RATING_PATTERNS = (
    "mixture", "mixed", "half true", "partly", "partially", "unproven",
    "missing context", "needs context", "disputed",
)

DEBUNK_TEXT_CUES = (
    "fact check", "fact-check", "debunk", "hoax", "false claim", "fake news",
    "misleading claim", "no evidence", "baseless", "fabricated", "satire",
    "not true", "did not happen", "falsely claims", "rumor", "scam alert",
)


@dataclass
class EvidenceItem:
    title: str
    url: str
    source_name: str
    source_domain: str
    source_category: str
    provider: str
    published_date: str
    snippet: str
    stance: str  # "Supporting", "Contradicting", or "Contextual"
    relevance_score: float
    relevance_reason: str
    factual_rating: str = ""
    interpretation_note: str = (
        "Automated relevance/stance classification; open the source URL to verify full context."
    )


@dataclass
class ProviderStatus:
    provider: str
    status: str  # "ok", "skipped_no_key", "error", "rate_limited", "no_results"
    message: str
    items_returned: int = 0


@dataclass
class VerificationResult:
    success: bool
    extracted_claim: str
    search_queries: List[str] = field(default_factory=list)
    assessment_outcome: str = OUTCOME_INSUFFICIENT
    assessment_summary: str = ""
    supporting_evidence: List[EvidenceItem] = field(default_factory=list)
    contradicting_evidence: List[EvidenceItem] = field(default_factory=list)
    contextual_evidence: List[EvidenceItem] = field(default_factory=list)
    provider_statuses: List[ProviderStatus] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checked_at_utc: str = ""
    stance_method: str = "keyword rules"  # or "headline-reading model"
    stance_note: str = ""  # why the headline-reading model was not used, if it was not


def _read_env_pairs(target: Path) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        key = key.strip()
        if key and key not in pairs:
            pairs[key] = val.strip().strip('"').strip("'")
    return pairs


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    target = Path(env_path) if env_path else (PROJECT_ROOT / ".env")
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return
    cached = _ENV_FILE_CACHE.get(str(target))
    if cached is None or cached[0] != mtime:
        try:
            cached = (mtime, _read_env_pairs(target))
        except OSError:
            return
        _ENV_FILE_CACHE[str(target)] = cached
    for key, val in cached[1].items():
        if key not in os.environ:
            os.environ[key] = val


def extract_domain(url: str) -> str:
    """Extract normalized root/host domain from a URL."""
    if not url:
        return ""
    try:
        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def classify_source_category(domain: str, url: str = "") -> str:
    """Classify a source domain into transparent institutional tiers."""
    d = (domain or "").lower().removeprefix("www.")
    u = (url or "").lower()

    if d in FACT_CHECK_DOMAINS or "/fact-check" in u or "/factcheck" in u:
        return "Recognized Fact-Checker"
    if (
        d in INSTITUTIONAL_DOMAINS
        or d.endswith(".gov")
        or ".gov." in d
        or d.endswith(".nic.in")
        or d.endswith(".int")
    ):
        return "Government / Official Institution"
    if d.endswith(".edu") or ".ac." in d or d in {"nature.com", "science.org", "thelancet.com", "arxiv.org"}:
        return "Academic / Research Institution"
    if d in ESTABLISHED_NEWS_DOMAINS:
        return "Established News Organization"
    if d.endswith("wikipedia.org"):
        return "Reference Encyclopedia"
    return "General Web / News Source"


def _source_priority_rank(category: str) -> int:
    """Lower rank means higher priority in evidence ordering."""
    ranks = {
        "Recognized Fact-Checker": 0,
        "Government / Official Institution": 1,
        "Academic / Research Institution": 2,
        "Established News Organization": 3,
        "Reference Encyclopedia": 4,
        "General Web / News Source": 5,
    }
    return ranks.get(category, 6)


def extract_main_claim(raw_text: str) -> str:
    """Extract the most informative headline or lead factual claim from input text."""
    if not raw_text or not isinstance(raw_text, str):
        return ""

    # Strip HTML tags and URLs while preserving punctuation/capitalization for readability
    cleaned = _HTML_TAG_RE.sub(" ", raw_text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    # Split into sentences/lines and pick the best candidate
    candidates = [
        seg.strip()
        for seg in _SENTENCE_SPLIT_RE.split(cleaned)
        if len(seg.strip().split()) >= 4
    ]
    if not candidates:
        return cleaned[:240]

    def score_sentence(sentence: str) -> float:
        words = sentence.split()
        # Prefer concise headline/lead claims (6-30 words) containing numbers or capitalized entities
        length_bonus = 2.0 if 6 <= len(words) <= 32 else 0.5
        entity_count = sum(1 for w in words[1:] if w[:1].isupper())
        digit_bonus = 1.5 if any(ch.isdigit() for ch in sentence) else 0.0
        return length_bonus + min(entity_count, 5) * 0.6 + digit_bonus

    # Give slight boost to the first line/sentence since news headlines/leads appear first
    best = max(
        enumerate(candidates[:5]),
        key=lambda item: score_sentence(item[1]) + (1.0 if item[0] == 0 else 0.0),
    )[1]
    return best[:280]


def _extract_keywords(text: str, max_terms: int = 8) -> List[str]:
    """Extract ordered, deduplicated salient keywords from a claim."""
    tokens = _TOKEN_RE.findall(text)
    keywords = []
    seen = set()
    for tok in tokens:
        low = tok.lower().strip("'-")
        if len(low) < 3 or low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        keywords.append(tok.strip("'-"))
        if len(keywords) >= max_terms:
            break
    return keywords


def build_search_queries(raw_text: str) -> List[str]:
    """Generate clean search queries from the extracted claim."""
    claim = extract_main_claim(raw_text)
    if not claim:
        return []

    keywords = _extract_keywords(claim, max_terms=8)
    queries = []
    if keywords:
        primary = " ".join(keywords[:6])
        queries.append(primary)
        if len(keywords) > 4:
            focused = " ".join(keywords[:4])
            if focused != primary:
                queries.append(focused)
    else:
        queries.append(" ".join(claim.split()[:6]))
    return queries


def _format_date(raw_date: str) -> str:
    """Format ISO, GDELT, or RFC-2822 timestamps cleanly into YYYY-MM-DD when possible."""
    if not raw_date:
        return "Date unavailable"
    raw = str(raw_date).strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw[:20], fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    # Handle fractional seconds / timezone offsets like 2024-01-02T00:00:00Z
    match = _ISO_DATE_PREFIX_RE.match(raw)
    if match:
        return match.group(1)
    try:
        dt = parsedate_to_datetime(raw)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return raw


def _stem(word: str) -> str:
    """Very light stemmer so 'resigns', 'resigned' and 'resignation' compare equal."""
    w = word.lower().strip("'-")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, replacement in _STEM_SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not (suffix == "s" and w.endswith("ss")):
            w = w[: len(w) - len(suffix)] + replacement
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls":
        w = w[:-1]  # quitt -> quit
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _text_stems(text: str) -> set:
    return {_stem(tok) for tok in _TOKEN_RE.findall(text or "")}


def _phrase_in_text(phrase: str, lowered_text: str, stems: set) -> bool:
    """Whole-word match: single words compare by stem, multi-word phrases must appear as written."""
    if " " in phrase or "'" in phrase or "-" in phrase:
        return re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", lowered_text) is not None
    return _stem(phrase) in stems


def _action_group_for(keyword: str) -> Optional[Tuple[str, ...]]:
    stem = _stem(keyword)
    for group in ACTION_GROUPS:
        if any(" " not in term and _stem(term) == stem for term in group):
            return group
    return None


def _claim_action_terms(claim_keywords: List[str]) -> List[str]:
    """Claim keywords that name the event (quit, arrested, banned...), in claim order."""
    return [kw for kw in claim_keywords if _action_group_for(kw) is not None]


def _keyword_matches(keyword: str, lowered_text: str, stems: set) -> bool:
    """A claim keyword matches as a whole word (by stem) or through its action synonyms."""
    if _stem(keyword) in stems:
        return True
    group = _action_group_for(keyword)
    return bool(group) and any(_phrase_in_text(term, lowered_text, stems) for term in group)


def _matched_keywords(claim_keywords: List[str], title: str, snippet: str) -> List[str]:
    lowered = f"{title} {snippet}".lower()
    stems = _text_stems(lowered)
    return [kw for kw in claim_keywords if _keyword_matches(kw, lowered, stems)]


def _compute_relevance(claim_keywords: List[str], title: str, snippet: str) -> float:
    """Share of the claim's key terms found (as whole words) in the source title/snippet."""
    if not claim_keywords:
        return 0.0
    return len(_matched_keywords(claim_keywords, title, snippet)) / len(claim_keywords)


def _today() -> datetime:
    """Current UTC time. Kept as a function so tests can pin the date."""
    return datetime.now(timezone.utc)


def _age_in_days(published_date: str) -> Optional[int]:
    """Days since a YYYY-MM-DD date, or None when the date is missing or unreadable."""
    try:
        published = datetime.strptime((published_date or "")[:10], "%Y-%m-%d")
    except ValueError:
        return None
    return (_today().replace(tzinfo=None) - published).days


def _classify_fact_check_rating(textual_rating: str) -> str:
    """Map Fact Check textualRating into Supporting, Contradicting, or Contextual."""
    rating = (textual_rating or "").strip().lower()
    if not rating:
        return "Contextual"
    if any(pat in rating for pat in MIXED_RATING_PATTERNS):
        return "Contextual"
    if any(pat in rating for pat in FALSE_RATING_PATTERNS):
        return "Contradicting"
    if any(pat in rating for pat in TRUE_RATING_PATTERNS):
        return "Supporting"
    return "Contextual"


def _classify_article_stance(
    title: str,
    snippet: str,
    source_category: str,
    relevance: float,
    claim_keywords: Optional[List[str]] = None,
    published_date: str = "",
) -> Tuple[str, str]:
    """Conservatively classify news/reference evidence. Returns (stance, note).

    A source is "Supporting" only if ALL of these hold:
      1. it comes from an established news, official or academic source;
      2. it shares at least SUPPORT_MIN_KEYWORD_OVERLAP of the claim's key terms;
      3. if the claim names an action (quitting, arrested, banned...), the headline names it too;
      4. it was published within SUPPORT_MAX_AGE_DAYS (unknown dates are allowed).
    A headline that negates the claimed action, or uses fact-check wording, is "Contradicting".
    Everything else is "Contextual", with a note saying which rule it failed.
    """
    combined = f"{title} {snippet}".lower()
    if any(cue in combined for cue in DEBUNK_TEXT_CUES):
        return "Contradicting", ""

    stems = _text_stems(combined)
    action_terms = _claim_action_terms(claim_keywords or [])
    action_found = [kw for kw in action_terms if _keyword_matches(kw, combined, stems)]
    if action_found and any(_phrase_in_text(cue, combined, stems) for cue in NEGATION_CUES):
        return "Contradicting", "The headline pairs the claimed action with a denial or negation."

    credible_reporting_categories = {
        "Established News Organization",
        "Government / Official Institution",
        "Academic / Research Institution",
    }
    if source_category not in credible_reporting_categories or relevance < SUPPORT_MIN_KEYWORD_OVERLAP:
        return "Contextual", ""
    if action_terms and not action_found:
        return (
            "Contextual",
            f"Shown as background: the headline does not mention the claimed action ({', '.join(action_terms)}).",
        )
    age = _age_in_days(published_date)
    if age is not None and age > SUPPORT_MAX_AGE_DAYS:
        return (
            "Contextual",
            f"Shown as background: published more than {SUPPORT_MAX_AGE_DAYS} days ago, "
            "so it may describe an earlier event.",
        )
    return "Supporting", ""


def _relevance_reason(category: str, domain: str, matched_terms: List[str], note: str, label: str = "matched keywords") -> str:
    reason = f"{category} ({domain}) {label}: {', '.join(matched_terms[:5])}."
    return f"{reason} {note}" if note else reason


def _query_google_fact_check(
    query: str,
    claim_keywords: List[str],
    api_key: str,
    http_get: Callable[..., requests.Response],
) -> tuple[List[EvidenceItem], ProviderStatus]:
    """Query Google Fact Check Tools API."""
    endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    try:
        resp = http_get(
            endpoint,
            params={"query": query, "languageCode": "en", "pageSize": 5, "key": api_key},
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if resp.status_code == 429:
            return [], ProviderStatus(
                "Google Fact Check API", "rate_limited", "Rate limit exceeded (HTTP 429)."
            )
        if resp.status_code in (401, 403):
            return [], ProviderStatus(
                "Google Fact Check API",
                "error",
                f"Authentication/permission failed (HTTP {resp.status_code}). Check GOOGLE_FACT_CHECK_API_KEY.",
            )
        resp.raise_for_status()
        payload = resp.json()
    except requests.Timeout:
        return [], ProviderStatus("Google Fact Check API", "error", "Request timed out.")
    except requests.RequestException as exc:
        return [], ProviderStatus("Google Fact Check API", "error", f"Network/API error: {exc}")
    except ValueError:
        return [], ProviderStatus("Google Fact Check API", "error", "Malformed JSON response.")

    claims = payload.get("claims") or []
    items: List[EvidenceItem] = []
    for claim_obj in claims:
        claim_text = claim_obj.get("text", "")
        claimant = claim_obj.get("claimant", "")
        for review in claim_obj.get("claimReview") or []:
            url = review.get("url", "")
            if not url:
                continue
            publisher = review.get("publisher") or {}
            pub_name = publisher.get("name") or publisher.get("site") or extract_domain(url)
            domain = publisher.get("site") or extract_domain(url)
            title = review.get("title") or claim_text or "Fact-check review"
            rating = review.get("textualRating", "")
            review_date = _format_date(review.get("reviewDate") or claim_obj.get("claimDate", ""))
            relevance = max(
                _compute_relevance(claim_keywords, title, claim_text),
                0.5,
            )
            stance = _classify_fact_check_rating(rating)
            snippet_parts = []
            if claim_text:
                snippet_parts.append(f"Reviewed claim: {claim_text}")
            if claimant:
                snippet_parts.append(f"Claimant: {claimant}")
            if rating:
                snippet_parts.append(f"Publisher verdict: {rating}")
            items.append(
                EvidenceItem(
                    title=title,
                    url=url,
                    source_name=pub_name,
                    source_domain=domain,
                    source_category="Recognized Fact-Checker",
                    provider="Google Fact Check API",
                    published_date=review_date,
                    snippet=" | ".join(snippet_parts) if snippet_parts else title,
                    stance=stance,
                    relevance_score=relevance,
                    relevance_reason=(
                        f"Published fact-check by {pub_name} with rating '{rating or 'Unspecified'}'."
                    ),
                    factual_rating=rating,
                )
            )

    status_code = "ok" if items else "no_results"
    msg = f"Retrieved {len(items)} fact-check review(s)." if items else "No matching fact-check reviews found."
    return items, ProviderStatus("Google Fact Check API", status_code, msg, len(items))


def _query_gnews(
    query: str,
    claim_keywords: List[str],
    api_key: str,
    http_get: Callable[..., requests.Response],
) -> tuple[List[EvidenceItem], ProviderStatus]:
    """Query GNews API when GNEWS_API_KEY is configured."""
    endpoint = "https://gnews.io/api/v4/search"
    try:
        resp = http_get(
            endpoint,
            params={"q": query, "lang": "en", "max": 6, "apikey": api_key},
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if resp.status_code == 429:
            return [], ProviderStatus("GNews API", "rate_limited", "Rate limit exceeded (HTTP 429).")
        if resp.status_code in (401, 403):
            return [], ProviderStatus(
                "GNews API", "error", f"Authentication failed (HTTP {resp.status_code}). Check GNEWS_API_KEY."
            )
        resp.raise_for_status()
        payload = resp.json()
    except requests.Timeout:
        return [], ProviderStatus("GNews API", "error", "Request timed out.")
    except requests.RequestException as exc:
        return [], ProviderStatus("GNews API", "error", f"Network/API error: {exc}")
    except ValueError:
        return [], ProviderStatus("GNews API", "error", "Malformed JSON response.")

    articles = payload.get("articles") or []
    items: List[EvidenceItem] = []
    for art in articles:
        url = art.get("url", "")
        title = art.get("title", "")
        desc = art.get("description", "")
        if not url or not title:
            continue
        domain = extract_domain(url)
        source_obj = art.get("source") or {}
        source_name = source_obj.get("name") or domain
        category = classify_source_category(domain, url)
        relevance = _compute_relevance(claim_keywords, title, desc)
        if relevance < 0.25:
            continue
        published = _format_date(art.get("publishedAt", ""))
        stance, note = _classify_article_stance(title, desc, category, relevance, claim_keywords, published)
        matched_terms = _matched_keywords(claim_keywords, title, desc)
        items.append(
            EvidenceItem(
                title=title,
                url=url,
                source_name=source_name,
                source_domain=domain,
                source_category=category,
                provider="GNews API",
                published_date=published,
                snippet=desc[:260] if desc else title,
                stance=stance,
                relevance_score=relevance,
                relevance_reason=_relevance_reason(category, domain, matched_terms, note),
            )
        )

    status_code = "ok" if items else "no_results"
    msg = f"Retrieved {len(items)} relevant news article(s)." if items else "No relevant articles returned."
    return items, ProviderStatus("GNews API", status_code, msg, len(items))


def _query_gdelt(
    query: str,
    claim_keywords: List[str],
    http_get: Callable[..., requests.Response],
) -> tuple[List[EvidenceItem], ProviderStatus]:
    """Query the public GDELT 2.0 Doc API (no API key required)."""
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"
    # GDELT works reliably with space-separated alphanumeric terms in English
    gdelt_terms = [_NON_ALNUM_RE.sub("", kw) for kw in claim_keywords[:5]]
    gdelt_terms = [t for t in gdelt_terms if len(t) >= 3]
    gdelt_query = " ".join(gdelt_terms) if gdelt_terms else query
    if len(gdelt_terms) >= 2:
        gdelt_query = f"({gdelt_query}) sourcelang:english"

    try:
        resp = http_get(
            endpoint,
            params={
                "query": gdelt_query,
                "mode": "ArtList",
                "format": "json",
                "maxrecords": 10,
                "timespan": "3m",
                "sort": "HybridRel",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=GDELT_TIMEOUT_SECONDS,
        )
        if resp.status_code == 429:
            return [], ProviderStatus("GDELT News Archive", "rate_limited", "Rate limit exceeded (HTTP 429).")
        resp.raise_for_status()
        payload = resp.json()
    except requests.Timeout:
        return [], ProviderStatus("GDELT News Archive", "error", "Request timed out.")
    except requests.RequestException as exc:
        return [], ProviderStatus("GDELT News Archive", "error", f"Network/API error: {exc}")
    except ValueError:
        return [], ProviderStatus("GDELT News Archive", "error", "Non-JSON response from GDELT.")

    articles = payload.get("articles") or []
    items: List[EvidenceItem] = []
    for art in articles:
        url = art.get("url", "")
        title = (art.get("title") or "").strip()
        if not url or not title:
            continue
        domain = (art.get("domain") or extract_domain(url)).lower()
        category = classify_source_category(domain, url)
        relevance = _compute_relevance(claim_keywords, title, "")
        if relevance < 0.30:
            continue
        published = _format_date(art.get("seendate", ""))
        stance, note = _classify_article_stance(title, "", category, relevance, claim_keywords, published)
        matched_terms = _matched_keywords(claim_keywords, title, "")
        country = art.get("sourcecountry", "")
        snippet = f"Indexed headline from {domain}" + (f" ({country})." if country else ".")
        items.append(
            EvidenceItem(
                title=title,
                url=url,
                source_name=domain or "News Source",
                source_domain=domain,
                source_category=category,
                provider="GDELT News Archive",
                published_date=published,
                snippet=snippet,
                stance=stance,
                relevance_score=relevance,
                relevance_reason=_relevance_reason(category, domain, matched_terms, note, "headline matched terms"),
            )
        )

    status_code = "ok" if items else "no_results"
    msg = f"Retrieved {len(items)} relevant article(s)." if items else "No relevant articles found in GDELT."
    return items, ProviderStatus("GDELT News Archive", status_code, msg, len(items))


def _query_wikipedia(
    query: str,
    claim_keywords: List[str],
    http_get: Callable[..., requests.Response],
) -> tuple[List[EvidenceItem], ProviderStatus]:
    """Query the public Wikipedia MediaWiki Action API for reference context."""
    endpoint = "https://en.wikipedia.org/w/api.php"
    try:
        resp = http_get(
            endpoint,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 4,
                "srprop": "snippet|timestamp",
                "format": "json",
                "utf8": 1,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if resp.status_code == 429:
            return [], ProviderStatus("Wikipedia Reference API", "rate_limited", "Rate limit exceeded (HTTP 429).")
        resp.raise_for_status()
        payload = resp.json()
    except requests.Timeout:
        return [], ProviderStatus("Wikipedia Reference API", "error", "Request timed out.")
    except requests.RequestException as exc:
        return [], ProviderStatus("Wikipedia Reference API", "error", f"Network/API error: {exc}")
    except ValueError:
        return [], ProviderStatus("Wikipedia Reference API", "error", "Malformed JSON response.")

    search_hits = (payload.get("query") or {}).get("search") or []
    items: List[EvidenceItem] = []
    for hit in search_hits:
        page_id = hit.get("pageid")
        title = hit.get("title", "")
        raw_snippet = hit.get("snippet", "")
        clean_snippet = html.unescape(_HTML_TAG_RE.sub("", raw_snippet)).strip()
        if not page_id or not title:
            continue
        url = f"https://en.wikipedia.org/?curid={page_id}"
        relevance = _compute_relevance(claim_keywords, title, clean_snippet)
        if relevance < 0.30:
            continue
        matched_terms = _matched_keywords(claim_keywords, title, clean_snippet)
        items.append(
            EvidenceItem(
                title=title,
                url=url,
                source_name="Wikipedia",
                source_domain="en.wikipedia.org",
                source_category="Reference Encyclopedia",
                provider="Wikipedia Reference API",
                published_date=_format_date(hit.get("timestamp", "")),
                snippet=clean_snippet[:260] if clean_snippet else title,
                stance="Contextual",
                relevance_score=relevance,
                relevance_reason=(
                    f"Reference article matching keywords: {', '.join(matched_terms[:5])}. "
                    "Provided as background context, not primary news verification."
                ),
            )
        )

    status_code = "ok" if items else "no_results"
    msg = f"Retrieved {len(items)} reference article(s)." if items else "No relevant Wikipedia entries found."
    return items, ProviderStatus("Wikipedia Reference API", status_code, msg, len(items))


def _query_google_news_rss(
    query: str,
    claim_keywords: List[str],
    http_get: Callable[..., requests.Response],
) -> tuple[List[EvidenceItem], ProviderStatus]:
    """Query public Google News RSS search feed for live news corroboration/fact-checks."""
    endpoint = "https://news.google.com/rss/search"
    try:
        resp = http_get(
            endpoint,
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if resp.status_code == 429:
            return [], ProviderStatus("Google News RSS", "rate_limited", "Rate limit exceeded (HTTP 429).")
        resp.raise_for_status()
        content = getattr(resp, "content", None)
        if not content:
            return [], ProviderStatus("Google News RSS", "no_results", "Empty RSS feed response.")
        root = ET.fromstring(content)
    except requests.Timeout:
        return [], ProviderStatus("Google News RSS", "error", "Request timed out.")
    except requests.RequestException as exc:
        return [], ProviderStatus("Google News RSS", "error", f"Network/RSS error: {exc}")
    except ET.ParseError:
        return [], ProviderStatus("Google News RSS", "no_results", "No parseable RSS XML returned.")

    items: List[EvidenceItem] = []
    for rss_item in root.findall(".//item")[:10]:
        raw_title = (rss_item.findtext("title") or "").strip()
        link = (rss_item.findtext("link") or "").strip()
        pub_date = _format_date(rss_item.findtext("pubDate") or "")
        source_el = rss_item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        source_url = source_el.attrib.get("url", "") if source_el is not None else ""

        if not raw_title or not link:
            continue

        # Google News RSS appends " - Publisher Name" to titles
        clean_title = raw_title
        if source_name and raw_title.endswith(f" - {source_name}"):
            clean_title = raw_title[: -(len(source_name) + 3)].strip()

        domain = extract_domain(source_url) or extract_domain(link)
        source_name = source_name or domain or "News Publisher"
        category = classify_source_category(domain, link)
        relevance = _compute_relevance(claim_keywords, clean_title, "")
        if relevance < 0.30:
            continue

        stance, note = _classify_article_stance(clean_title, "", category, relevance, claim_keywords, pub_date)
        matched_terms = _matched_keywords(claim_keywords, clean_title, "")
        items.append(
            EvidenceItem(
                title=clean_title,
                url=link,
                source_name=source_name,
                source_domain=domain,
                source_category=category,
                provider="Google News RSS",
                published_date=pub_date,
                snippet=f"Published by {source_name} ({domain}).",
                stance=stance,
                relevance_score=relevance,
                relevance_reason=_relevance_reason(category, domain, matched_terms, note),
            )
        )

    status_code = "ok" if items else "no_results"
    msg = f"Retrieved {len(items)} news article(s)." if items else "No relevant articles found in Google News RSS."
    return items, ProviderStatus("Google News RSS", status_code, msg, len(items))


def _deduplicate_and_rank_evidence(items: List[EvidenceItem]) -> List[EvidenceItem]:
    """Deduplicate evidence items by URL and sort by credibility tier then relevance."""
    seen_urls = set()
    unique: List[EvidenceItem] = []
    for item in items:
        norm_url = item.url.strip().rstrip("/")
        if norm_url in seen_urls:
            continue
        seen_urls.add(norm_url)
        unique.append(item)

    unique.sort(
        key=lambda e: (_source_priority_rank(e.source_category), -e.relevance_score)
    )
    return unique


def _determine_evidence_outcome(
    supporting: List[EvidenceItem],
    contradicting: List[EvidenceItem],
    contextual: List[EvidenceItem],
) -> tuple[str, str]:
    """Determine overall evidence assessment outcome strictly from retrieved evidence."""
    if supporting and contradicting:
        return (
            OUTCOME_MIXED,
            f"Retrieved {len(supporting)} supporting and {len(contradicting)} contradicting source(s). "
            "Review both perspectives directly before drawing conclusions.",
        )
    if contradicting and not supporting:
        return (
            OUTCOME_CONTRADICTED,
            f"Retrieved {len(contradicting)} source(s) contradicting or debunking key elements of the claim "
            "and no corroborating credible reports.",
        )
    if supporting and not contradicting:
        publishers = {(e.source_domain or e.source_name).lower() for e in supporting}
        rated_fact_check = any(e.factual_rating for e in supporting)
        if rated_fact_check or len(publishers) >= MIN_INDEPENDENT_SUPPORTING_SOURCES:
            return (
                OUTCOME_SUPPORTED,
                f"Retrieved {len(supporting)} credible news/institutional or fact-check source(s) aligning with "
                "key entities and details in the claim.",
            )
        return (
            OUTCOME_INSUFFICIENT,
            f"Only one publisher matched this claim. At least {MIN_INDEPENDENT_SUPPORTING_SOURCES} independent "
            "sources (or a published fact-check) are needed before it is treated as supported. "
            "Open the source and read what it actually says.",
        )
    if contextual:
        return (
            OUTCOME_INSUFFICIENT,
            f"Found {len(contextual)} contextual reference(s), but none directly confirm or refute the claim.",
        )
    return (
        OUTCOME_INSUFFICIENT,
        "No sufficiently relevant external evidence was found from configured verification sources.",
    )


def _get_secret_or_env(key: str) -> str:
    """Read credential from environment variables first, falling back to Streamlit secrets if available."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


ProviderOutput = Tuple[List[EvidenceItem], ProviderStatus]

_CREDIBLE_FOR_STANCE = {
    "Established News Organization",
    "Government / Official Institution",
    "Academic / Research Institution",
    "Recognized Fact-Checker",
}


def _apply_stance_model(claim: str, items: List[EvidenceItem], stance_model) -> None:
    """Re-label news items using the headline-reading model. Edits the items in place.

    Items that carry a fact-checker's own rating, and encyclopedia pages, keep their labels.
    The source-quality and recency rules still apply: only recognised sources can support
    or contradict, and coverage older than SUPPORT_MAX_AGE_DAYS cannot support.
    """
    targets = [e for e in items if not e.factual_rating and e.source_category != "Reference Encyclopedia"]
    if not targets:
        return
    scores = stance_model.score(claim, [e.title for e in targets])
    for item, score in zip(targets, scores):
        recognised = item.source_category in _CREDIBLE_FOR_STANCE
        age = _age_in_days(item.published_date)
        recent = age is None or age <= SUPPORT_MAX_AGE_DAYS
        note = ""
        if score["contradiction"] >= CONTRADICTION_THRESHOLD and recognised:
            stance = "Contradicting"
        elif score["entailment"] >= ENTAILMENT_THRESHOLD and recognised and recent:
            stance = "Supporting"
        elif score["entailment"] >= ENTAILMENT_THRESHOLD and recognised:
            stance = "Contextual"
            note = (
                f" Shown as background: published more than {SUPPORT_MAX_AGE_DAYS} days ago, "
                "so it may describe an earlier event."
            )
        elif any(cue in item.title.lower() for cue in DEBUNK_TEXT_CUES):
            stance = "Contradicting"  # explicit fact-check / debunk wording still counts
        else:
            stance = "Contextual"
        item.stance = stance
        base_reason = item.relevance_reason.split(" Shown as background:")[0]
        item.relevance_reason = (
            f"{base_reason} Headline-reading model: supports {score['entailment']:.2f}, "
            f"disputes {score['contradiction']:.2f}.{note}"
        )


def _run_provider(name: str, query_fn: Callable[..., ProviderOutput], *args) -> ProviderOutput:
    """Run one provider. An unexpected response shape becomes an error status, never a crash."""
    try:
        return query_fn(*args)
    except Exception as exc:  # provider functions already handle network, HTTP and parse errors
        return [], ProviderStatus(name, "error", f"Unexpected response: {type(exc).__name__}.")


def _news_search_chain(
    queries: List[str],
    primary_query: str,
    claim_keywords: List[str],
    requester: Callable[..., requests.Response],
) -> List[ProviderOutput]:
    """Google News RSS first (with the shorter fallback query), then GDELT only if RSS found < 2 items."""
    rss_items, rss_status = _run_provider(
        "Google News RSS", _query_google_news_rss, primary_query, claim_keywords, requester
    )
    if not rss_items and len(queries) > 1:
        rss_items, rss_status = _run_provider(
            "Google News RSS", _query_google_news_rss, queries[1], claim_keywords, requester
        )
    outputs: List[ProviderOutput] = [(rss_items, rss_status)]
    if len(rss_items) < 2:
        outputs.append(
            _run_provider("GDELT News Archive", _query_gdelt, primary_query, claim_keywords, requester)
        )
    return outputs


def verify_claim(
    raw_text: str,
    http_get: Optional[Callable[..., requests.Response]] = None,
    env_path: Optional[Path] = None,
    stance_model=None,
) -> VerificationResult:
    """Investigate a news headline or article using external fact-checking and news APIs.

    ``stance_model`` is normally left as None: the installed headline-reading model is used
    if there is one, otherwise the keyword rules. Tests pass their own object here.
    """
    load_env_file(env_path=env_path)
    requester = http_get or requests.get
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    extracted_claim = extract_main_claim(raw_text)
    if not extracted_claim:
        return VerificationResult(
            success=False,
            extracted_claim="",
            assessment_outcome=OUTCOME_INSUFFICIENT,
            assessment_summary="Could not extract a verifiable claim from the submitted text.",
            warnings=["Empty or unparseable claim input."],
            checked_at_utc=checked_at,
        )

    queries = build_search_queries(raw_text)
    primary_query = queries[0] if queries else extracted_claim
    claim_keywords = _extract_keywords(extracted_claim, max_terms=8)

    # Credentials are read here, on the calling thread (Streamlit secrets are not thread-safe).
    google_fc_key = _get_secret_or_env("GOOGLE_FACT_CHECK_API_KEY")
    gnews_key = _get_secret_or_env("GNEWS_API_KEY")

    # Independent providers run side by side. Each slot below is filled in a fixed order
    # (fact-check, GNews, news search chain, Wikipedia) regardless of which finishes first.
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_PROVIDERS, thread_name_prefix="cp-verify") as pool:
        fc_future = (
            pool.submit(
                _run_provider, "Google Fact Check API", _query_google_fact_check,
                primary_query, claim_keywords, google_fc_key, requester,
            )
            if google_fc_key
            else None
        )
        gnews_future = (
            pool.submit(_run_provider, "GNews API", _query_gnews, primary_query, claim_keywords, gnews_key, requester)
            if gnews_key
            else None
        )
        news_future = pool.submit(_news_search_chain, queries, primary_query, claim_keywords, requester)
        wiki_future = pool.submit(
            _run_provider, "Wikipedia Reference API", _query_wikipedia, primary_query, claim_keywords, requester
        )

        outputs: List[ProviderOutput] = []
        outputs.append(
            fc_future.result()
            if fc_future
            else ([], ProviderStatus(
                "Google Fact Check API",
                "skipped_no_key",
                "Skipped: GOOGLE_FACT_CHECK_API_KEY is not configured in environment/.env.",
            ))
        )
        outputs.append(
            gnews_future.result()
            if gnews_future
            else ([], ProviderStatus(
                "GNews API",
                "skipped_no_key",
                "Skipped: GNEWS_API_KEY is not configured in environment/.env.",
            ))
        )
        outputs.extend(news_future.result())
        outputs.append(wiki_future.result())

    all_items: List[EvidenceItem] = []
    statuses: List[ProviderStatus] = []
    for items, status in outputs:
        all_items.extend(items)
        statuses.append(status)

    warnings: List[str] = [
        f"{status.provider}: {status.message}" for status in statuses if status.status in ("error", "rate_limited")
    ]

    ranked_items = _deduplicate_and_rank_evidence(all_items)

    stance_method, stance_note = "keyword rules", ""
    if stance_model is None:
        stance_model, stance_note = get_stance_model()
    if stance_model is not None:
        try:
            _apply_stance_model(extracted_claim, ranked_items, stance_model)
            stance_method, stance_note = "headline-reading model", ""
        except Exception as exc:  # fall back to the keyword labels already on the items
            stance_note = f"Headline-reading model failed ({type(exc).__name__}); keyword rules were used."

    supporting = [e for e in ranked_items if e.stance == "Supporting"]
    contradicting = [e for e in ranked_items if e.stance == "Contradicting"]
    contextual = [e for e in ranked_items if e.stance == "Contextual"]

    outcome, summary = _determine_evidence_outcome(supporting, contradicting, contextual)

    active_ok = any(status.status in ("ok", "no_results") for status in statuses)
    if not active_ok:
        warnings.append(
            "All external verification requests failed or were skipped. Check network connectivity or API keys."
        )

    return VerificationResult(
        success=active_ok,
        extracted_claim=extracted_claim,
        search_queries=queries,
        assessment_outcome=outcome,
        assessment_summary=summary,
        supporting_evidence=supporting[:8],
        contradicting_evidence=contradicting[:8],
        contextual_evidence=contextual[:6],
        provider_statuses=statuses,
        warnings=warnings,
        checked_at_utc=checked_at,
        stance_method=stance_method,
        stance_note=stance_note,
    )
