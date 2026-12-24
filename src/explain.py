"""Exact token- and term-level explainability for Naive Bayes and linear classifiers.

Computes mathematically exact per-feature contributions toward the binary log-odds
or linear decision margin (positive => Spam, negative => Ham), then projects:
1. Ranked ``top_spam`` and ``top_ham`` contributing features (with field & n-gram type).
2. Per-token signed heat scores directly aligned onto the original Subject and Body text.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_email_text

_DISPLAY_TOKEN_MAP = {
    "__url__": "[URL]",
    "__email__": "[EMAIL]",
    "__money__": "[MONEY]",
    "__pct__": "[PERCENT]",
    "__num__": "[NUMBER]",
}

_FIELD_PREFIX_MAP = {
    "subj_word": ("subject", "word"),
    "body_word": ("body", "word"),
    "subj_char": ("subject", "char"),
    "body_char": ("body", "char"),
}

_WORD_SPLIT_RE = re.compile(r"(\s+)")


def _humanize_term(term: str) -> str:
    out = term
    for raw, pretty in _DISPLAY_TOKEN_MAP.items():
        out = out.replace(raw, pretty)
    return out


def _get_linear_weights(clf: Any) -> tuple[np.ndarray, float, str]:
    """Extract binary ``(weights, bias, formula_name)`` for spam vs. ham margin."""
    if isinstance(clf, MultinomialNB):
        delta = np.asarray(clf.feature_log_prob_[1] - clf.feature_log_prob_[0], dtype=float)
        bias = float(clf.class_log_prior_[1] - clf.class_log_prior_[0])
        return delta, bias, "log_odds"

    if isinstance(clf, ComplementNB):
        # In sklearn ComplementNB, score_c = X @ feature_log_prob_[c] (no prior added).
        delta = np.asarray(clf.feature_log_prob_[1] - clf.feature_log_prob_[0], dtype=float)
        return delta, 0.0, "complement_margin"

    if isinstance(clf, BernoulliNB):
        eps = 1e-12
        p0 = np.clip(np.exp(clf.feature_log_prob_[0]), eps, 1.0 - eps)
        p1 = np.clip(np.exp(clf.feature_log_prob_[1]), eps, 1.0 - eps)
        delta = np.log(p1 / p0) - np.log((1.0 - p1) / (1.0 - p0))
        bias = float(
            (clf.class_log_prior_[1] - clf.class_log_prior_[0])
            + np.sum(np.log((1.0 - p1) / (1.0 - p0)))
        )
        return np.asarray(delta, dtype=float), bias, "bernoulli_log_odds"

    if isinstance(clf, CalibratedClassifierCV):
        coefs = []
        intercepts = []
        for cal in clf.calibrated_classifiers_:
            est = cal.estimator
            if hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_[0], dtype=float))
                intercepts.append(float(est.intercept_[0]))
        if not coefs:
            raise TypeError("Calibrated estimator does not expose linear coef_.")
        return np.mean(coefs, axis=0), float(np.mean(intercepts)), "linear_margin"

    if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
        return np.asarray(clf.coef_[0], dtype=float), float(clf.intercept_[0]), "linear_margin"

    raise TypeError(f"Unsupported classifier type for explanation: {type(clf).__name__}")


def _extract_feature_name_parts(full_name: str) -> tuple[str, str, str]:
    """Split ColumnTransformer feature name like ``body_word__free money``."""
    if "__" not in full_name:
        return "body", "word", full_name
    prefix, term = full_name.split("__", 1)
    field, kind = _FIELD_PREFIX_MAP.get(prefix, ("body", "word"))
    return field, kind, term


def _project_scores_to_tokens(
    raw_text: str,
    word_contribs: dict[str, float],
    char_contribs: dict[str, float],
) -> list[dict[str, Any]]:
    """Map exact word/bigram and char n-gram contributions onto display tokens."""
    if not raw_text:
        return []

    parts = _WORD_SPLIT_RE.split(raw_text)
    norm_tokens: list[str] = []
    part_to_norm_idx: list[int | None] = []

    for part in parts:
        if not part or part.isspace():
            part_to_norm_idx.append(None)
            continue
        norm = normalize_email_text(part)
        # Extract the primary word-like token inside this whitespace segment.
        cleaned = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]+", norm)
        norm_key = cleaned[0] if cleaned else norm
        norm_tokens.append(norm_key)
        part_to_norm_idx.append(len(norm_tokens) - 1)

    token_scores = [0.0] * len(norm_tokens)
    token_reasons: list[list[tuple[str, float]]] = [[] for _ in norm_tokens]

    def add_score(idx: int, score: float, label: str) -> None:
        token_scores[idx] += score
        token_reasons[idx].append((label, score))

    # 1. Word unigrams & bigrams
    for i, tok in enumerate(norm_tokens):
        if tok in word_contribs:
            add_score(i, word_contribs[tok], _humanize_term(tok))
        if i + 1 < len(norm_tokens):
            bigram = f"{tok} {norm_tokens[i + 1]}"
            if bigram in word_contribs:
                half = word_contribs[bigram] / 2.0
                label = _humanize_term(bigram)
                add_score(i, half, label)
                add_score(i + 1, half, label)

    # 2. Char n-grams (matched inside each normalized token padded with spaces, matching char_wb)
    if char_contribs:
        padded_tokens = [f" {t} " for t in norm_tokens]
        for ngram, score in char_contribs.items():
            hits = [i for i, pt in enumerate(padded_tokens) if ngram in pt]
            if not hits:
                continue
            share = score / len(hits)
            label = f"chars:{repr(ngram)}"
            for idx in hits:
                add_score(idx, share, label)

    result: list[dict[str, Any]] = []
    for part, norm_idx in zip(parts, part_to_norm_idx):
        if norm_idx is None:
            result.append({"text": part, "is_space": True, "score": 0.0, "reasons": []})
        else:
            top_reasons = sorted(
                token_reasons[norm_idx], key=lambda item: abs(item[1]), reverse=True
            )[:4]
            result.append(
                {
                    "text": part,
                    "is_space": False,
                    "score": float(token_scores[norm_idx]),
                    "reasons": [{"term": t, "weight": round(float(w), 4)} for t, w in top_reasons],
                }
            )
    return result


def explain_prediction(
    pipeline: Pipeline,
    subject: str,
    body: str,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute exact feature contributions and per-token highlights for one email."""
    features = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]

    df = pd.DataFrame([{"subject": subject or "", "body": body or ""}])
    x_sparse = features.transform(df)
    x_row = x_sparse.tocsr()

    weights, bias, formula = _get_linear_weights(clf)

    # BernoulliNB binarizes nonzero entries; others multiply by exact TF-IDF value.
    indices = x_row.indices
    data = x_row.data
    if isinstance(clf, BernoulliNB):
        binarize = 0.0 if clf.binarize is None else float(clf.binarize)
        values = (data > binarize).astype(float)
    else:
        values = data

    active_contribs = values * weights[indices]
    raw_score = float(bias + np.sum(active_contribs))

    feature_names = features.get_feature_names_out()

    items: list[dict[str, Any]] = []
    subj_word: dict[str, float] = {}
    subj_char: dict[str, float] = {}
    body_word: dict[str, float] = {}
    body_char: dict[str, float] = {}

    for col_idx, contrib_val, feat_val in zip(indices, active_contribs, values):
        contrib = float(contrib_val)
        if abs(contrib) < 1e-9:
            continue
        full_name = str(feature_names[col_idx])
        field, kind, term = _extract_feature_name_parts(full_name)

        if field == "subject" and kind == "word":
            subj_word[term] = subj_word.get(term, 0.0) + contrib
        elif field == "subject" and kind == "char":
            subj_char[term] = subj_char.get(term, 0.0) + contrib
        elif field == "body" and kind == "word":
            body_word[term] = body_word.get(term, 0.0) + contrib
        else:
            body_char[term] = body_char.get(term, 0.0) + contrib

        items.append(
            {
                "term": _humanize_term(term),
                "raw_term": term,
                "field": field,
                "kind": kind,
                "tfidf": round(float(feat_val), 4),
                "contribution": round(contrib, 5),
                "direction": "spam" if contrib > 0 else "ham",
            }
        )

    spam_items = sorted(
        (it for it in items if it["contribution"] > 0),
        key=lambda it: it["contribution"],
        reverse=True,
    )[:top_k]
    ham_items = sorted(
        (it for it in items if it["contribution"] < 0),
        key=lambda it: it["contribution"],
    )[:top_k]

    subject_tokens = _project_scores_to_tokens(subject or "", subj_word, subj_char)
    body_tokens = _project_scores_to_tokens(body or "", body_word, body_char)

    # Calculate max absolute token score for consistent heatmap scaling across both fields.
    all_token_scores = [
        abs(tok["score"])
        for tok in (*subject_tokens, *body_tokens)
        if not tok["is_space"] and abs(tok["score"]) > 0
    ]
    max_token_abs = max(all_token_scores) if all_token_scores else 1.0

    # Breakdown share between word vs. char features (useful resume insight).
    word_abs = sum(abs(it["contribution"]) for it in items if it["kind"] == "word")
    char_abs = sum(abs(it["contribution"]) for it in items if it["kind"] == "char")
    total_abs = word_abs + char_abs

    return {
        "formula": formula,
        "bias": round(bias, 4),
        "raw_score": round(raw_score, 4),
        "active_features": len(items),
        "top_spam": spam_items,
        "top_ham": ham_items,
        "subject_tokens": subject_tokens,
        "body_tokens": body_tokens,
        "max_token_abs": round(max_token_abs, 5),
        "word_signal_share": round((word_abs / total_abs) if total_abs > 0 else 1.0, 4),
        "char_signal_share": round((char_abs / total_abs) if total_abs > 0 else 0.0, 4),
    }
