"""Reproducible training, 15-pipeline NLP benchmark, threshold tuning, and artifact export.

Anti-leakage protocol:
- Stratified train/test split (80/20) on the ``subset`` column so ``hard_ham``,
  ``easy_ham``, ``easy_ham_2``, ``spam``, and ``spam_2`` are proportionally represented.
- All vectorizers are fit strictly inside scikit-learn ``Pipeline`` objects.
- Model selection uses 5-fold cross-validation F1 on the training split only.
- Decision thresholds (Balanced, Protect Inbox, Strict Filter) are chosen from
  out-of-fold probabilities on the training split only — never tuned on test data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import PROCESSED_PATH, build_dataset
from src.explain import _get_linear_weights, _humanize_term
from src.features import FEATURE_SET_LABELS, build_feature_extractor
from src.preprocess import normalize_email_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

RANDOM_STATE = 42

MODEL_SPECS: list[tuple[str, str, Any]] = [
    (
        "multinomial_nb",
        "Multinomial NB",
        lambda: MultinomialNB(alpha=0.15),
    ),
    (
        "complement_nb",
        "Complement NB",
        lambda: ComplementNB(alpha=0.2),
    ),
    (
        "bernoulli_nb",
        "Bernoulli NB",
        lambda: BernoulliNB(alpha=0.1),
    ),
    (
        "logistic_regression",
        "Logistic Regression",
        lambda: LogisticRegression(C=3.0, max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
    ),
    (
        "linear_svc",
        "Linear SVC (Calibrated)",
        lambda: CalibratedClassifierCV(
            LinearSVC(C=0.5, max_iter=5000, random_state=RANDOM_STATE),
            cv=5,
            method="sigmoid",
        ),
    ),
]


def _make_pipeline(feature_set: str, model_factory: Any) -> Pipeline:
    return Pipeline(
        [
            ("features", build_feature_extractor(feature_set)),
            ("clf", model_factory()),
        ]
    )


def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subset_test: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    hard_mask = subset_test == "hard_ham"
    hard_total = int(hard_mask.sum())
    hard_fp = int(((y_pred == 1) & hard_mask).sum())
    hard_fpr = (hard_fp / hard_total) if hard_total else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "fnr": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
        "hard_ham_fp": hard_fp,
        "hard_ham_total": hard_total,
        "hard_ham_fpr": round(float(hard_fpr), 4),
    }


def _select_thresholds_oof(y_train: np.ndarray, oof_prob: np.ndarray) -> dict[str, float]:
    """Choose 3 operating thresholds solely from training OOF probabilities."""
    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_prob)
    # Align arrays (precision_recall_curve appends sentinel point at the end).
    p = precisions[:-1]
    r = recalls[:-1]
    t = thresholds

    f1s = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best_f1_idx = int(np.argmax(f1s))
    balanced = float(t[best_f1_idx])

    # Protect Inbox: lowest threshold achieving >= 99.0% precision (minimizes false positives).
    hp_idxs = np.where(p >= 0.99)[0]
    if len(hp_idxs) > 0:
        # Pick the one with highest recall among >=99% precision thresholds.
        best_hp = hp_idxs[int(np.argmax(r[hp_idxs]))]
        high_precision = float(t[best_hp])
    else:
        high_precision = float(min(0.95, max(balanced, 0.85)))

    # Strict Filter: highest threshold achieving >= 98.5% recall (catches nearly all spam).
    hr_idxs = np.where(r >= 0.985)[0]
    if len(hr_idxs) > 0:
        best_hr = hr_idxs[int(np.argmax(p[hr_idxs]))]
        high_recall = float(t[best_hr])
    else:
        high_recall = float(max(0.10, min(balanced, 0.25)))

    # Keep thresholds sensibly ordered and bounded for UI usability.
    high_recall = float(np.clip(min(high_recall, balanced), 0.05, 0.90))
    balanced = float(np.clip(balanced, 0.10, 0.90))
    high_precision = float(np.clip(max(high_precision, balanced), 0.15, 0.98))

    return {
        "balanced": round(balanced, 4),
        "high_precision": round(high_precision, 4),
        "high_recall": round(high_recall, 4),
    }


def _extract_global_top_features(pipeline: Pipeline, top_n: int = 18) -> dict[str, list[dict]]:
    features = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    weights, _, _ = _get_linear_weights(clf)
    names = features.get_feature_names_out()

    # Prefer readable word features for the global summary chart.
    word_indices = [i for i, n in enumerate(names) if "_word__" in str(n)]
    pool = word_indices if word_indices else list(range(len(names)))

    order_spam = sorted(pool, key=lambda i: weights[i], reverse=True)[:top_n]
    order_ham = sorted(pool, key=lambda i: weights[i])[:top_n]

    def fmt(idxs: list[int]) -> list[dict]:
        out = []
        for idx in idxs:
            prefix, term = str(names[idx]).split("__", 1)
            field = "subject" if prefix.startswith("subj") else "body"
            out.append(
                {
                    "term": _humanize_term(term),
                    "field": field,
                    "weight": round(float(weights[idx]), 4),
                }
            )
        return out

    return {"spam": fmt(order_spam), "ham": fmt(order_ham)}


def _collect_error_examples(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    subset_test: np.ndarray,
    threshold: float,
    limit: int = 6,
) -> dict[str, list[dict]]:
    y_pred = (y_prob >= threshold).astype(int)
    fps = []
    fns = []
    for idx in range(len(X_test)):
        yt = int(y_test[idx])
        yp = int(y_pred[idx])
        prob = float(y_prob[idx])
        if yt == 0 and yp == 1:
            fps.append(
                {
                    "subject": str(X_test.iloc[idx]["subject"])[:140],
                    "snippet": str(X_test.iloc[idx]["body"])[:260].replace("\n", " "),
                    "subset": str(subset_test[idx]),
                    "spam_probability": round(prob, 4),
                }
            )
        elif yt == 1 and yp == 0:
            fns.append(
                {
                    "subject": str(X_test.iloc[idx]["subject"])[:140],
                    "snippet": str(X_test.iloc[idx]["body"])[:260].replace("\n", " "),
                    "subset": str(subset_test[idx]),
                    "spam_probability": round(prob, 4),
                }
            )
    fps.sort(key=lambda r: r["spam_probability"], reverse=True)
    fns.sort(key=lambda r: r["spam_probability"])
    return {"false_positives": fps[:limit], "false_negatives": fns[:limit]}


def _save_plots(
    results: list[dict[str, Any]],
    best_result: dict[str, Any],
    y_test: np.ndarray,
    best_prob: np.ndarray,
    thresholds: dict[str, float],
    global_features: dict[str, list[dict]],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#D6D9DF",
            "axes.linewidth": 0.8,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    # 1. Model comparison: CV F1 & Hard Ham FPR
    df_res = pd.DataFrame(results).sort_values("cv_f1_mean", ascending=True)
    labels = [f"{r['model_name']} | {r['feature_set']}" for r in df_res.to_dict("records")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True)
    y_pos = np.arange(len(labels))

    colors_f1 = [
        "#0F766E"
        if (r["model_key"] == best_result["model_key"] and r["feature_key"] == best_result["feature_key"])
        else "#64748B"
        for r in df_res.to_dict("records")
    ]
    ax1.barh(y_pos, df_res["cv_f1_mean"], xerr=df_res["cv_f1_std"], color=colors_f1, height=0.66, capsize=2.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(max(0.88, float((df_res["cv_f1_mean"] - df_res["cv_f1_std"]).min()) - 0.01), 1.012)
    ax1.set_xlabel("5-Fold CV F1 Score")
    ax1.set_title("Cross-Validation F1 (Mean ± SD)", fontsize=11, fontweight="bold", loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (v, sd) in enumerate(zip(df_res["cv_f1_mean"], df_res["cv_f1_std"])):
        ax1.text(v + sd + 0.0025, i, f"{v:.4f}", va="center", fontsize=7.5, color="#1E293B")

    colors_hh = [
        "#B91C1C" if v >= 0.10 else ("#D97706" if v >= 0.04 else "#0F766E")
        for v in df_res["hard_ham_fpr"]
    ]
    ax2.barh(y_pos, df_res["hard_ham_fpr"] * 100.0, color=colors_hh, height=0.66)
    ax2.set_xlabel("Hard Ham False-Positive Rate (%)")
    ax2.set_title("Legitimate Newsletters Flagged as Spam", fontsize=11, fontweight="bold", loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    max_hh = max(12.0, float((df_res["hard_ham_fpr"] * 100.0).max()) + 4.0)
    ax2.set_xlim(0, max_hh)
    for i, v in enumerate(df_res["hard_ham_fpr"] * 100.0):
        ax2.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=7.5, color="#1E293B")

    fig.suptitle(
        "Email Spam Classifier Benchmark: 5 Models × 3 Feature Representations",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. ROC & Precision-Recall curves with operating points
    fpr, tpr, _ = roc_curve(y_test, best_prob)
    roc_auc = roc_auc_score(y_test, best_prob)
    prec, rec, _ = precision_recall_curve(y_test, best_prob)
    pr_auc = average_precision_score(y_test, best_prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    ax1.plot(fpr, tpr, color="#0F766E", lw=2.2, label=f"ROC AUC = {roc_auc:.4f}")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1)
    ax1.set_title("ROC Curve (Held-Out Test)", fontweight="bold", loc="left")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="lower right", frameon=True)

    ax2.plot(rec, prec, color="#0F766E", lw=2.2, label=f"PR AUC = {pr_auc:.4f}")
    mode_styles = [
        ("high_recall", "Strict Filter", "#2563EB", "^"),
        ("balanced", "Balanced", "#0F766E", "o"),
        ("high_precision", "Protect Inbox", "#B91C1C", "s"),
    ]
    for mode_key, mode_name, color, marker in mode_styles:
        thr = thresholds[mode_key]
        pred = (best_prob >= thr).astype(int)
        mp = precision_score(y_test, pred, zero_division=0)
        mr = recall_score(y_test, pred, zero_division=0)
        ax2.scatter([mr], [mp], color=color, marker=marker, s=80, zorder=5, label=f"{mode_name} (t={thr:.2f})")
    ax2.set_title("Precision-Recall Curve & Thresholds", fontweight="bold", loc="left")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0.7, 1.01)
    ax2.set_ylim(0.85, 1.01)
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Best Model: {best_result['model_name']} + {best_result['feature_set']}",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "roc_pr_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix (Balanced threshold)
    bal_thr = thresholds["balanced"]
    cm = confusion_matrix(y_test, (best_prob >= bal_thr).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Ham", "Predicted Spam"], fontsize=9.5)
    ax.set_yticklabels(["Actual Ham", "Actual Spam"], fontsize=9.5)
    vmax = cm.max()
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / cm[i].sum() * 100.0
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if val > vmax * 0.5 else "#0F172A",
            )
    ax.set_title(
        f"Test Confusion Matrix (t = {bal_thr:.2f})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Top global word signals
    spam_top = list(reversed(global_features["spam"][:12]))
    ham_top = list(reversed(global_features["ham"][:12]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))
    ax1.barh(
        [f"{d['term']} ({d['field'][0]})" for d in ham_top],
        [abs(d["weight"]) for d in ham_top],
        color="#0F766E",
        height=0.68,
    )
    ax1.set_title("Strongest Ham Signals", fontweight="bold", loc="left", color="#0F766E")
    ax1.set_xlabel("|Weight / Log-Odds|")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    ax2.barh(
        [f"{d['term']} ({d['field'][0]})" for d in spam_top],
        [d["weight"] for d in spam_top],
        color="#B91C1C",
        height=0.68,
    )
    ax2.set_title("Strongest Spam Signals", fontweight="bold", loc="left", color="#B91C1C")
    ax2.set_xlabel("Weight / Log-Odds")
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle(
        "Global Top Word Features — (s) = Subject, (b) = Body",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "top_features.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_benchmark() -> dict[str, Any]:
    if PROCESSED_PATH.exists():
        df = pd.read_csv(PROCESSED_PATH)
        df["subject"] = df["subject"].fillna("").astype(str)
        df["body"] = df["body"].fillna("").astype(str)
    else:
        df = build_dataset()

    print(f"Loaded {len(df)} unique emails ({int(df['label'].sum())} spam, {int((df['label']==0).sum())} ham)", flush=True)

    X = df[["subject", "body"]].copy()
    y = df["label"].to_numpy(dtype=int)
    subsets = df["subset"].to_numpy(dtype=str)

    # Stateless per-row normalization computed once for fast CV benchmarking (zero leakage).
    t_norm = time.perf_counter()
    X_norm = pd.DataFrame(
        {
            "subject": X["subject"].map(normalize_email_text),
            "body": X["body"].map(normalize_email_text),
        },
        index=X.index,
    )
    print(f"Normalized subject & body text in {time.perf_counter() - t_norm:.2f}s", flush=True)

    X_train, X_test, X_train_norm, X_test_norm, y_train, y_test, subset_train, subset_test = train_test_split(
        X,
        X_norm,
        y,
        subsets,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=subsets,
    )
    print(
        f"Split: train={len(X_train)} (spam={int(y_train.sum())}, hard_ham={int((subset_train=='hard_ham').sum())}), "
        f"test={len(X_test)} (spam={int(y_test.sum())}, hard_ham={int((subset_test=='hard_ham').sum())})\n",
        flush=True,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_train_norm, y_train))

    results: list[dict[str, Any]] = []
    oof_probs_by_key: dict[tuple[str, str], np.ndarray] = {}

    for feature_key, feature_label in FEATURE_SET_LABELS.items():
        print(f"--- Feature set: {feature_label} ---", flush=True)
        # Fit each vectorizer ONCE per fold (exact same result, 5x faster than naive cross_validate).
        t_feat = time.perf_counter()
        fold_matrices = []
        for tr_idx, va_idx in splits:
            vec = build_feature_extractor(feature_key, use_preprocessor=False)
            X_tr_mat = vec.fit_transform(X_train_norm.iloc[tr_idx])
            X_va_mat = vec.transform(X_train_norm.iloc[va_idx])
            fold_matrices.append((tr_idx, va_idx, X_tr_mat, X_va_mat))

        full_vec = build_feature_extractor(feature_key, use_preprocessor=False)
        X_full_train = full_vec.fit_transform(X_train_norm)
        X_full_test = full_vec.transform(X_test_norm)
        vec_secs = time.perf_counter() - t_feat
        print(f"  Vectorized 5 folds + full train/test ({X_full_train.shape[1]:,} features) in {vec_secs:.2f}s", flush=True)

        for model_key, model_name, model_factory in MODEL_SPECS:
            t_cv = time.perf_counter()
            oof_prob = np.zeros(len(y_train), dtype=float)
            fold_f1, fold_prec, fold_rec, fold_pr_auc = [], [], [], []
            for tr_idx, va_idx, X_tr_mat, X_va_mat in fold_matrices:
                clf_fold = model_factory()
                clf_fold.fit(X_tr_mat, y_train[tr_idx])
                va_prob = clf_fold.predict_proba(X_va_mat)[:, 1]
                va_pred = (va_prob >= 0.50).astype(int)
                oof_prob[va_idx] = va_prob
                fold_f1.append(f1_score(y_train[va_idx], va_pred, zero_division=0))
                fold_prec.append(precision_score(y_train[va_idx], va_pred, zero_division=0))
                fold_rec.append(recall_score(y_train[va_idx], va_pred, zero_division=0))
                fold_pr_auc.append(average_precision_score(y_train[va_idx], va_prob))
            cv_secs = time.perf_counter() - t_cv

            t_fit = time.perf_counter()
            clf_full = model_factory()
            clf_full.fit(X_full_train, y_train)
            fit_secs = time.perf_counter() - t_fit

            t_pred = time.perf_counter()
            y_prob = clf_full.predict_proba(X_full_test)[:, 1]
            pred_ms = ((time.perf_counter() - t_pred) / len(X_test)) * 1000.0

            test_metrics = _compute_metrics(y_test, y_prob, subset_test, threshold=0.50)

            row = {
                "feature_key": feature_key,
                "feature_set": feature_label,
                "model_key": model_key,
                "model_name": model_name,
                "cv_f1_mean": round(float(np.mean(fold_f1)), 4),
                "cv_f1_std": round(float(np.std(fold_f1)), 4),
                "cv_precision_mean": round(float(np.mean(fold_prec)), 4),
                "cv_recall_mean": round(float(np.mean(fold_rec)), 4),
                "cv_pr_auc_mean": round(float(np.mean(fold_pr_auc)), 4),
                "fit_seconds": round(float(fit_secs), 2),
                "cv_seconds": round(float(cv_secs), 2),
                "ms_per_email": round(float(pred_ms), 3),
                **test_metrics,
            }
            results.append(row)
            oof_probs_by_key[(feature_key, model_key)] = oof_prob
            print(
                f"  {model_name:24s} | "
                f"CV F1={row['cv_f1_mean']:.4f} ± {row['cv_f1_std']:.4f} | "
                f"Test P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} | "
                f"HardHam FPR={row['hard_ham_fpr']*100:4.1f}% ({row['hard_ham_fp']}/{row['hard_ham_total']})",
                flush=True,
            )

    # Select winner strictly on training CV F1 (tie-break: CV PR-AUC, then lower CV std).
    best_row = max(results, key=lambda r: (r["cv_f1_mean"], r["cv_pr_auc_mean"], -r["cv_f1_std"]))
    best_key = (best_row["feature_key"], best_row["model_key"])

    print(
        f"\nSelected best model (by 5-fold CV F1): "
        f"{best_row['model_name']} + {best_row['feature_set']} "
        f"(CV F1={best_row['cv_f1_mean']:.4f}, CV PR-AUC={best_row['cv_pr_auc_mean']:.4f})",
        flush=True,
    )

    # Reuse exact leak-free OOF probabilities on train set to choose operating thresholds.
    oof_prob = oof_probs_by_key[best_key]
    thresholds = _select_thresholds_oof(y_train, oof_prob)
    print(f"OOF-tuned thresholds: {thresholds}", flush=True)

    # Refit winning self-contained Pipeline (with raw-text preprocessor baked in) on full train split.
    best_factory = dict((k, f) for k, _, f in MODEL_SPECS)[best_row["model_key"]]
    best_pipe = _make_pipeline(best_row["feature_key"], best_factory)
    best_pipe.fit(X_train, y_train)
    best_test_prob = best_pipe.predict_proba(X_test)[:, 1]
    threshold_eval = {
        mode: _compute_metrics(y_test, best_test_prob, subset_test, threshold=thr)
        for mode, thr in thresholds.items()
    }
    print("\nBest model held-out test metrics by operating mode:")
    for mode, m in threshold_eval.items():
        print(
            f"  {mode:15s} (t={m['threshold']:.4f}): "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} | "
            f"FP={m['fp']} FN={m['fn']} | HardHam FP={m['hard_ham_fp']}/{m['hard_ham_total']}"
        )

    global_features = _extract_global_top_features(best_pipe, top_n=18)
    error_examples = _collect_error_examples(
        X_test, y_test, best_test_prob, subset_test, threshold=thresholds["balanced"], limit=6
    )

    # Downsample ROC/PR curves for compact JSON storage (app plotting).
    fpr, tpr, _ = roc_curve(y_test, best_test_prob)
    prec, rec, _ = precision_recall_curve(y_test, best_test_prob)
    roc_step = max(1, len(fpr) // 160)
    pr_step = max(1, len(prec) // 160)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipe,
        "model_key": best_row["model_key"],
        "display_name": best_row["model_name"],
        "feature_key": best_row["feature_key"],
        "feature_set_label": best_row["feature_set"],
        "thresholds": thresholds,
        "classes": ["ham", "spam"],
        "best_metrics": threshold_eval["balanced"],
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nSaved model bundle to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1_048_576:.2f} MB)")

    dataset_summary = {
        "total_unique_emails": int(len(df)),
        "ham_count": int((df["label"] == 0).sum()),
        "spam_count": int((df["label"] == 1).sum()),
        "spam_ratio": round(float(df["label"].mean()), 4),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "subset_counts": {str(k): int(v) for k, v in df["subset"].value_counts().to_dict().items()},
        "html_email_ratio": round(float(df["has_html"].mean()), 4),
    }

    metrics_payload = {
        "dataset": dataset_summary,
        "best_model": {
            "model_key": best_row["model_key"],
            "model_name": best_row["model_name"],
            "feature_key": best_row["feature_key"],
            "feature_set": best_row["feature_set"],
            "cv_f1_mean": best_row["cv_f1_mean"],
            "cv_f1_std": best_row["cv_f1_std"],
            "cv_pr_auc_mean": best_row["cv_pr_auc_mean"],
            "thresholds": thresholds,
            "threshold_eval": threshold_eval,
        },
        "benchmark": sorted(results, key=lambda r: (r["cv_f1_mean"], r["cv_pr_auc_mean"]), reverse=True),
        "global_top_features": global_features,
        "error_examples": error_examples,
        "curves": {
            "roc": {
                "fpr": [round(float(x), 4) for x in fpr[::roc_step]],
                "tpr": [round(float(x), 4) for x in tpr[::roc_step]],
                "auc": threshold_eval["balanced"]["roc_auc"],
            },
            "pr": {
                "recall": [round(float(x), 4) for x in rec[::pr_step]],
                "precision": [round(float(x), 4) for x in prec[::pr_step]],
                "auc": threshold_eval["balanced"]["pr_auc"],
            },
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics & analysis to {METRICS_PATH}")

    _save_plots(
        results=results,
        best_result=best_row,
        y_test=y_test,
        best_prob=best_test_prob,
        thresholds=thresholds,
        global_features=global_features,
    )
    print(f"Saved 4 evaluation plots to {PLOTS_DIR}")
    return metrics_payload


if __name__ == "__main__":
    run_benchmark()
