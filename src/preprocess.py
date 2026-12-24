"""Email text preprocessing and domain-aware normalization.

Replaces high-cardinality literals (URLs, email addresses, money amounts,
phone/long numbers) with compact semantic tokens so Naive Bayes and linear
models generalize instead of memorizing one-off tracking URLs or dollar sums.
"""

from __future__ import annotations

import re

# Precompiled regexes ordered from most specific to most general.
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')\]}]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b",
)
_MONEY_RE = re.compile(
    r"(?:\$|£|€|₹|usd\s*)\s?\d[\d,]*(?:\.\d{1,2})?(?:\s*(?:k|m|b|million|billion))?\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"\b\d{1,3}(?:\.\d+)?%")
_LONG_NUM_RE = re.compile(r"\b\d[\d,\-./]{3,}\b")
_HTML_ENTITY_RE = re.compile(r"&[a-z]{2,8};", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")
_REPEATED_PUNCT_RE = re.compile(r"([!?$])\1{1,}")


def normalize_email_text(text: str | None) -> str:
    """Normalize an email subject or body while preserving spam/ham signals.

    We intentionally keep:
    - Case information is lowercased *after* standardizing tokens, while
      ``char_wb`` n-grams still see punctuation bursts (e.g. ``!!``).
    - Distinct markers ``__url__``, ``__email__``, ``__money__``, ``__pct__``,
      ``__num__`` (word-safe underscores so sklearn's default token_pattern
      treats them as first-class tokens).
    """
    if not text:
        return ""
    out = str(text)
    out = _URL_RE.sub(" __url__ ", out)
    out = _EMAIL_RE.sub(" __email__ ", out)
    out = _MONEY_RE.sub(" __money__ ", out)
    out = _PERCENT_RE.sub(" __pct__ ", out)
    out = _LONG_NUM_RE.sub(" __num__ ", out)
    out = _HTML_ENTITY_RE.sub(" ", out)
    # Normalize extreme punctuation runs while keeping emphatic signal.
    out = _REPEATED_PUNCT_RE.sub(lambda m: f" {m.group(1)*2} ", out)
    out = out.lower()
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def format_subject_body(subject: str | None, body: str | None) -> str:
    """Combine subject and body into a single structured text field.

    Used mainly for display/hashing; feature extractors operate on separate
    ``subject`` and ``body`` columns so subject terms retain distinct weights
    and explainability highlights both fields independently.
    """
    s = (subject or "").strip()
    b = (body or "").strip()
    if s and b:
        return f"Subject: {s}\n\n{b}"
    return s or b


def extract_display_signals(subject: str | None, body: str | None) -> dict[str, int | float]:
    """Compute lightweight structural metadata for display in the Streamlit UI."""
    s = subject or ""
    b = body or ""
    combined = f"{s}\n{b}"
    alpha_chars = [c for c in s if c.isalpha()]
    subj_upper_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) if alpha_chars else 0.0
    )
    return {
        "urls": len(_URL_RE.findall(combined)),
        "emails": len(_EMAIL_RE.findall(combined)),
        "money_mentions": len(_MONEY_RE.findall(combined)),
        "exclamations": combined.count("!"),
        "subject_caps_pct": round(subj_upper_ratio * 100, 1),
        "word_count": len(combined.split()),
    }
