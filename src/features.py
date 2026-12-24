"""Feature extraction builders for the email spam benchmark.

Uses a flat ``ColumnTransformer`` with separate ``subject`` and ``body`` branches
so both fields retain independent vocabularies and the explainer can attribute
scores directly back to the Subject line vs. Email Body.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocess import normalize_email_text

WORD_TOKEN_PATTERN = r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]+\b"

FEATURE_SET_LABELS = {
    "word": "Word TF-IDF (1-2)",
    "char": "Char TF-IDF (3-5)",
    "word_char": "Word (1-2) + Char (3-5)",
}


def _word_vectorizer(max_features: int, use_preprocessor: bool = True) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=normalize_email_text if use_preprocessor else None,
        lowercase=False,
        token_pattern=WORD_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=max_features,
        sublinear_tf=True,
    )


def _char_vectorizer(max_features: int, use_preprocessor: bool = True) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=normalize_email_text if use_preprocessor else None,
        lowercase=False,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.98,
        max_features=max_features,
        sublinear_tf=True,
    )


def build_feature_extractor(
    feature_set: str,
    use_preprocessor: bool = True,
) -> ColumnTransformer:
    """Create a scikit-learn ``ColumnTransformer`` for the chosen feature set.

    Set ``use_preprocessor=False`` only when inputs have already been passed
    through ``normalize_email_text`` (e.g. during fast CV benchmarking).
    """
    transformers = []

    if feature_set in {"word", "word_char"}:
        transformers.extend(
            [
                ("subj_word", _word_vectorizer(20_000, use_preprocessor), "subject"),
                ("body_word", _word_vectorizer(50_000, use_preprocessor), "body"),
            ]
        )

    if feature_set in {"char", "word_char"}:
        transformers.extend(
            [
                ("subj_char", _char_vectorizer(25_000, use_preprocessor), "subject"),
                ("body_char", _char_vectorizer(60_000, use_preprocessor), "body"),
            ]
        )

    if not transformers:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}. Expected one of {list(FEATURE_SET_LABELS)}."
        )

    return ColumnTransformer(
        transformers=transformers,
        sparse_threshold=1.0,
        n_jobs=1,
    )
