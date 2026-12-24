"""Streamlit web app for the explainable Email Spam Classifier."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.predict import METRICS_PATH, MODEL_PATH, load_bundle, predict_email

PLOTS_DIR = Path(__file__).resolve().parent / "artifacts" / "plots"

SAMPLES: dict[str, dict[str, str]] = {
    "Phishing Alert": {
        "subject": "URGENT: Verify your account now to avoid suspension!!",
        "body": (
            "Dear Valued Customer,\n\n"
            "We noticed suspicious login attempts on your online banking account. "
            "Your account will be permanently suspended within 24 hours unless you verify "
            "your identity immediately.\n\n"
            "Click here to confirm your password and billing details: "
            "http://secure-verify-login.example.com/update\n\n"
            "Failure to respond will result in loss of access. Act NOW!"
        ),
    },
    "Obfuscated Promo": {
        "subject": "FR3E CA$$H BONUS — Guaranteed $5,000 payout today!!!",
        "body": (
            "Congratulations winner!! You have been exclusively selected to claim a "
            "100% FREE cash grant worth $5,000 USD. No credit check, zero risk, limited time offer!\n\n"
            "Reply with your phone number or visit http://claim-prize-fast.example.net/bonus "
            "to receive your money within 1 hour.\n\n"
            "To be removed from future special offers, reply REMOVE."
        ),
    },
    "Newsletter (Hard Ham)": {
        "subject": "This Week in Python: FastAPI 0.115, Packaging Updates & Benchmarks",
        "body": (
            "Hi subscribers,\n\n"
            "Here is your weekly digest of Python engineering articles and open-source releases:\n"
            "- Understanding scikit-learn pipelines and preventing data leakage in text classification\n"
            "- Benchmarking memory usage across pandas Arrow backends\n"
            "- Release notes and migration guide: https://docs.python.org/3/\n\n"
            "You are receiving this newsletter because you signed up at our developer portal. "
            "Manage preferences or unsubscribe at https://example.org/settings."
        ),
    },
    "Work Email (Ham)": {
        "subject": "Re: Thursday sprint review notes and Q4 metrics deck",
        "body": (
            "Hi Priya,\n\n"
            "Thanks for sharing the draft deck before the meeting. I reviewed the precision "
            "and recall breakdown on slide 6 — the hard-ham false positive numbers look much "
            "better after adding character n-grams.\n\n"
            "Can we meet at 10:30 AM tomorrow to finalize the rollout checklist and update the README?\n\n"
            "Best,\n"
            "Waseem"
        ),
    },
}

MODE_LABELS = {
    "balanced": "Balanced (Best F1)",
    "high_precision": "Protect Inbox (High Precision)",
    "high_recall": "Strict Filter (High Recall)",
    "custom": "Custom Threshold",
}

SVG_SHIELD = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'stroke="#0F766E" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)

SVG_ALERT = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'stroke="#B91C1C" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

SVG_MAIL = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#64748B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2" y="4" width="20" height="16" rx="2"/>'
    '<path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/></svg>'
)

st.set_page_config(
    page_title="Email Spam Inspector",
    page_icon="✉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }
  .stApp {
    background:
      radial-gradient(circle at 12% 0%, rgba(15, 118, 110, 0.055) 0%, transparent 42%),
      radial-gradient(circle at 90% 4%, rgba(15, 23, 42, 0.045) 0%, transparent 38%),
      #F4F7FA;
  }
  .block-container {
    max-width: 1160px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
  }

  /* Hero Banner */
  .hero-banner {
    position: relative;
    overflow: hidden;
    background:
      radial-gradient(circle at 86% 18%, rgba(45, 212, 191, 0.24) 0%, transparent 42%),
      radial-gradient(circle at 12% 85%, rgba(14, 165, 233, 0.16) 0%, transparent 45%),
      linear-gradient(135deg, #0F172A 0%, #11323A 56%, #0F4C4C 100%);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 14px 34px rgba(15, 23, 42, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #F8FAFC;
  }
  .hero-grid {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.35rem;
  }
  .hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #99F6E4;
    background: rgba(20, 184, 166, 0.16);
    border: 1px solid rgba(94, 234, 212, 0.30);
    border-radius: 999px;
    padding: 0.26rem 0.72rem;
    margin-bottom: 0.75rem;
  }
  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #2DD4BF;
    box-shadow: 0 0 0 4px rgba(45, 212, 191, 0.24);
    display: inline-block;
  }
  .hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.1;
  }
  .hero-sub {
    color: #CBD5E1;
    font-size: 0.96rem;
    margin: 0.45rem 0 0 0;
    max-width: 600px;
    line-height: 1.5;
  }
  .hero-stats {
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
  }
  .hero-stat {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 13px;
    padding: 0.72rem 1rem;
    min-width: 112px;
  }
  .hero-stat-val {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 1.25rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.15;
  }
  .hero-stat-lbl {
    font-size: 0.71rem;
    color: #99F6E4;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.18rem;
  }

  /* Tabs polish */
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: #FFFFFF;
    padding: 0.36rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
  }
  .stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 9px;
    padding: 0 1.15rem;
    font-weight: 600;
    font-size: 0.88rem;
    color: #475569;
    border: none !important;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0F766E 0%, #115E59 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.25);
  }
  .stTabs [data-baseweb="tab-highlight"] {
    display: none;
  }

  /* Inputs & buttons */
  .stTextInput input, .stTextArea textarea {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    font-size: 0.93rem !important;
  }
  .stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #0F766E !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14) !important;
  }
  .stButton button[kind="secondary"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    font-weight: 500;
    color: #1E293B;
    transition: all 0.15s ease;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .stButton button[kind="secondary"]:hover {
    border-color: #0F766E;
    color: #0F766E;
    background: #F0FDFA;
    transform: translateY(-1px);
  }
  .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
    border: none;
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: 0.01em;
    padding: 0.6rem 1.2rem;
    box-shadow: 0 6px 16px rgba(15, 118, 110, 0.28);
    transition: all 0.15s ease;
  }
  .stButton button[kind="primary"]:hover {
    filter: brightness(1.05);
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(15, 118, 110, 0.34);
  }

  /* Section eyebrow */
  .sec-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin: 1.15rem 0 0.55rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }
  .sec-accent {
    width: 4px;
    height: 18px;
    border-radius: 999px;
    background: #0F766E;
    display: inline-block;
  }
  .sec-accent-red {
    background: #B91C1C;
  }

  /* Config card */
  .mode-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.78rem 0.95rem;
    margin: 0.45rem 0 0.85rem 0;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  }
  .mode-card-title {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    font-weight: 600;
    margin-bottom: 0.35rem;
  }
  .mode-card-row {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.81rem;
    color: #0F172A;
    padding: 0.14rem 0;
  }

  /* Verdict Card */
  .verdict-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.3rem 1.5rem;
    margin-top: 0.85rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
  }
  .verdict-spam {
    border-left: 6px solid #B91C1C;
    background: linear-gradient(100deg, rgba(220, 38, 38, 0.06) 0%, #FFFFFF 36%);
  }
  .verdict-ham {
    border-left: 6px solid #0F766E;
    background: linear-gradient(100deg, rgba(15, 118, 110, 0.06) 0%, #FFFFFF 36%);
  }
  .verdict-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
  }
  .verdict-head {
    display: flex;
    align-items: center;
    gap: 0.8rem;
  }
  .icon-circle {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .icon-spam { background: rgba(185, 28, 28, 0.11); border: 1px solid rgba(185, 28, 28, 0.22); }
  .icon-ham { background: rgba(15, 118, 110, 0.11); border: 1px solid rgba(15, 118, 110, 0.22); }
  .verdict-badge {
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
  }
  .badge-spam { color: #991B1B; }
  .badge-ham { color: #115E59; }
  .verdict-sub {
    font-size: 0.84rem;
    color: #475569;
    margin-top: 0.15rem;
  }
  .verdict-prob-wrap {
    text-align: right;
  }
  .verdict-prob {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.05;
  }
  .verdict-prob-lbl {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-top: 0.15rem;
  }
  .prob-track {
    position: relative;
    height: 12px;
    background: linear-gradient(90deg, rgba(15,118,110,0.16) 0%, #E2E8F0 50%, rgba(185,28,28,0.18) 100%);
    border-radius: 999px;
    margin: 1rem 0 0.55rem 0;
  }
  .prob-fill-spam {
    height: 100%;
    background: linear-gradient(90deg, #DC2626 0%, #991B1B 100%);
    border-radius: 999px;
    box-shadow: 0 2px 8px rgba(185, 28, 28, 0.35);
  }
  .prob-fill-ham {
    height: 100%;
    background: linear-gradient(90deg, #0D9488 0%, #0F766E 100%);
    border-radius: 999px;
    box-shadow: 0 2px 8px rgba(15, 118, 110, 0.30);
  }
  .prob-threshold {
    position: absolute;
    top: -5px;
    width: 3px;
    height: 22px;
    background: #0F172A;
    border-radius: 2px;
  }
  .prob-thr-tag {
    position: absolute;
    top: -21px;
    transform: translateX(-50%);
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.67rem;
    font-weight: 600;
    color: #0F172A;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    padding: 0 4px;
    white-space: nowrap;
  }
  .meta-line {
    font-size: 0.81rem;
    color: #475569;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding-top: 0.25rem;
  }
  .ngram-split {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
  }
  .split-bar {
    width: 96px;
    height: 7px;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: #E2E8F0;
  }
  .split-word { background: #0F766E; height: 100%; }
  .split-char { background: #3B82F6; height: 100%; }

  /* KPI Strip */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
    gap: 0.72rem;
    margin-bottom: 1rem;
  }
  .kpi-mini {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.72rem 0.92rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  .kpi-mini:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.06);
  }
  .kpi-mini-label {
    font-size: 0.70rem;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
  }
  .kpi-mini-value {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 1.22rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.18rem;
  }

  /* Email Highlight Preview */
  .email-box {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 14px;
    overflow: hidden;
    margin-bottom: 1rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
  }
  .email-chrome {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 1rem;
    background: #F1F5F9;
    border-bottom: 1px solid #E2E8F0;
    font-size: 0.75rem;
    color: #64748B;
    font-weight: 500;
  }
  .email-chrome-left {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
  }
  .email-surface-subj {
    font-weight: 600;
    padding: 0.8rem 1.25rem;
    border-bottom: 1px solid #E2E8F0;
    background: #F8FAFC;
    font-size: 0.98rem;
    line-height: 1.65;
  }
  .email-surface-body {
    padding: 1.15rem 1.25rem;
    line-height: 1.9;
    font-size: 0.94rem;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .tok {
    border-radius: 5px;
    padding: 1.5px 4px;
    transition: outline 0.1s ease, filter 0.1s ease;
    cursor: help;
  }
  .tok:hover {
    outline: 1.5px solid #334155;
    filter: brightness(0.96);
  }
  .legend-bar {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 0.78rem;
    color: #475569;
    margin-bottom: 0.55rem;
    flex-wrap: wrap;
  }
  .legend-grad {
    flex: 0 0 180px;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(15,118,110,0.48) 0%, #F1F5F9 50%, rgba(185,28,28,0.50) 100%);
    border: 1px solid #CBD5E1;
  }

  /* Signal Contribution Cards */
  .signal-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 1rem 1.1rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  }
  .signal-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.52rem;
    font-size: 0.84rem;
  }
  .signal-row:last-child { margin-bottom: 0; }
  .signal-label {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    min-width: 0;
    color: #0F172A;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.8rem;
    font-weight: 500;
  }
  .tag {
    font-family: 'Inter', sans-serif;
    font-size: 0.63rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 1px 5px;
    border-radius: 4px;
    background: #F1F5F9;
    color: #475569;
    border: 1px solid #E2E8F0;
  }
  .tag-subj { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
  .tag-char { background: #FDF4FF; color: #86198F; border-color: #F0ABFC; }
  .micro-track {
    flex: 1 1 80px;
    max-width: 145px;
    height: 8px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
  }
  .micro-fill-spam { height: 100%; background: linear-gradient(90deg, #EF4444, #B91C1C); border-radius: 999px; }
  .micro-fill-ham { height: 100%; background: linear-gradient(90deg, #14B8A6, #0F766E); border-radius: 999px; }
  .signal-val {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: #334155;
    width: 58px;
    text-align: right;
  }

  /* Podium Cards */
  .podium-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.15rem;
  }
  .podium-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
  }
  .podium-winner {
    border: 1.5px solid #0F766E;
    background: linear-gradient(150deg, #F0FDFA 0%, #FFFFFF 55%);
    box-shadow: 0 8px 22px rgba(15, 118, 110, 0.12);
  }
  .podium-rank {
    display: inline-block;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    background: #E2E8F0;
    color: #334155;
    margin-bottom: 0.45rem;
  }
  .podium-winner .podium-rank {
    background: #0F766E;
    color: #FFFFFF;
  }
  .podium-name { font-size: 0.96rem; font-weight: 700; color: #0F172A; }
  .podium-feat { font-size: 0.8rem; color: #64748B; margin-bottom: 0.6rem; }
  .podium-score {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 1.25rem;
    font-weight: 700;
    color: #0F172A;
  }

  /* Pipeline flow cards */
  .pipe-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.65rem;
    margin: 0.6rem 0 1.2rem 0;
  }
  .pipe-step {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F766E;
    border-radius: 11px;
    padding: 0.75rem 0.85rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  }
  .pipe-num {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #0F766E;
    letter-spacing: 0.05em;
  }
  .pipe-title { font-size: 0.85rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0; }
  .pipe-desc { font-size: 0.76rem; color: #475569; line-height: 1.4; }

  /* Error Cards */
  .err-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #CBD5E1;
    border-radius: 11px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    font-size: 0.86rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  }
  .err-fp { border-left-color: #D97706; }
  .err-fn { border-left-color: #B91C1C; }

  /* Footer */
  .app-footer {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid #E2E8F0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    font-size: 0.78rem;
    color: #64748B;
  }
  .footer-pills {
    display: inline-flex;
    gap: 0.4rem;
    flex-wrap: wrap;
  }
  .footer-pill {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 2px 9px;
    font-weight: 500;
    color: #475569;
  }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained classifier...")
def get_model_bundle() -> dict[str, Any]:
    return load_bundle(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, Any]:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _set_sample(name: str) -> None:
    sample = SAMPLES[name]
    st.session_state["subject_input"] = sample["subject"]
    st.session_state["body_input"] = sample["body"]
    st.session_state["auto_run"] = True


def _clear_inputs() -> None:
    st.session_state["subject_input"] = ""
    st.session_state["body_input"] = ""
    st.session_state["auto_run"] = False


def _render_highlighted_tokens(tokens: list[dict[str, Any]], max_abs: float) -> str:
    if not tokens:
        return '<span style="color:#94A3B8;font-style:italic;">(empty)</span>'

    denom = max(max_abs, 1e-6)
    chunks: list[str] = []
    for tok in tokens:
        raw_text = tok["text"]
        if tok["is_space"]:
            chunks.append(html.escape(raw_text))
            continue

        score = float(tok["score"])
        escaped = html.escape(raw_text)
        intensity = min(1.0, abs(score) / denom)

        if intensity < 0.08:
            chunks.append(escaped)
            continue

        alpha = 0.13 + 0.37 * (intensity ** 0.72)
        if score > 0:
            bg = f"rgba(185, 28, 28, {alpha:.3f})"
            fg = "#7F1D1D" if intensity > 0.45 else "#0F172A"
            direction = "Spam"
        else:
            bg = f"rgba(15, 118, 110, {alpha:.3f})"
            fg = "#134E4A" if intensity > 0.45 else "#0F172A"
            direction = "Ham"

        reasons = tok.get("reasons") or []
        reason_str = ", ".join(f"{r['term']} ({r['weight']:+.3f})" for r in reasons)
        tooltip = html.escape(f"{direction} signal {score:+.3f}" + (f" | {reason_str}" if reason_str else ""))
        chunks.append(
            f'<span class="tok" style="background:{bg};color:{fg};" title="{tooltip}">{escaped}</span>'
        )
    return "".join(chunks)


def _render_signal_list(items: list[dict[str, Any]], kind: str) -> str:
    if not items:
        return (
            '<div class="signal-card" style="color:#64748B;font-size:0.85rem;">'
            'No strong terms detected in this direction.</div>'
        )

    max_val = max(abs(it["contribution"]) for it in items) or 1.0
    fill_cls = "micro-fill-spam" if kind == "spam" else "micro-fill-ham"
    rows: list[str] = []
    for it in items:
        pct = min(100.0, (abs(it["contribution"]) / max_val) * 100.0)
        term = html.escape(it["term"])
        is_subj = it["field"] == "subject"
        is_char = it["kind"] == "char"
        field_cls = "tag tag-subj" if is_subj else "tag"
        kind_cls = "tag tag-char" if is_char else "tag"
        field_tag = "subj" if is_subj else "body"
        ngram_tag = it["kind"]
        sign_val = f"{it['contribution']:+.3f}"
        rows.append(
            f'<div class="signal-row">'
            f'  <div class="signal-label">'
            f'    <span>{term}</span>'
            f'    <span class="{field_cls}">{field_tag}</span>'
            f'    <span class="{kind_cls}">{ngram_tag}</span>'
            f'  </div>'
            f'  <div class="micro-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>'
            f'  <div class="signal-val">{sign_val}</div>'
            f'</div>'
        )
    return f'<div class="signal-card">{"".join(rows)}</div>'


def main() -> None:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("Model artifacts are missing. Run `python -m src.train` first to train and export the classifier.")
        st.stop()

    bundle = get_model_bundle()
    metrics = get_metrics()
    best_meta = metrics["best_model"]
    dataset_meta = metrics["dataset"]
    bal_eval = best_meta["threshold_eval"]["balanced"]
    hp_eval = best_meta["threshold_eval"]["high_precision"]

    if "subject_input" not in st.session_state:
        st.session_state["subject_input"] = SAMPLES["Phishing Alert"]["subject"]
        st.session_state["body_input"] = SAMPLES["Phishing Alert"]["body"]
        st.session_state["auto_run"] = True

    # Hero Banner
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-grid">
            <div>
              <div class="hero-eyebrow">
                <span class="pulse-dot"></span>
                <span>Explainable NLP &middot; {html.escape(best_meta['model_name'])}</span>
              </div>
              <h1 class="hero-title">Email Spam Inspector</h1>
              <p class="hero-sub">
                Paste any email to classify it in real time and inspect the exact word and
                character n-gram signals driving the verdict. Built on deduplicated Apache
                SpamAssassin emails with zero header leakage.
              </p>
            </div>
            <div class="hero-stats">
              <div class="hero-stat">
                <div class="hero-stat-val">{dataset_meta['total_unique_emails']:,}</div>
                <div class="hero-stat-lbl">Real Emails</div>
              </div>
              <div class="hero-stat">
                <div class="hero-stat-val">{bal_eval['f1']*100:.2f}%</div>
                <div class="hero-stat-lbl">Test F1</div>
              </div>
              <div class="hero-stat">
                <div class="hero-stat-val">{hp_eval['precision']*100:.1f}%</div>
                <div class="hero-stat-lbl">High-Prec Mode</div>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_inspect, tab_bench, tab_method = st.tabs(
        ["Inspect Email", "Model Benchmark", "Methodology & Errors"]
    )

    # ------------------------------------------------------------------
    # TAB 1: INSPECT EMAIL
    # ------------------------------------------------------------------
    with tab_inspect:
        st.markdown(
            '<div style="font-size:0.82rem;color:#64748B;font-weight:500;margin-bottom:0.35rem;">'
            'Quick-load a realistic test email or paste your own below:</div>',
            unsafe_allow_html=True,
        )
        sample_cols = st.columns([1.05, 1.05, 1.25, 1.05, 0.65])
        for col, name in zip(sample_cols[:4], SAMPLES.keys()):
            col.button(name, key=f"btn_{name}", width="stretch", on_click=_set_sample, args=(name,))
        sample_cols[4].button("Clear", key="btn_clear", width="stretch", on_click=_clear_inputs)

        col_input, col_cfg = st.columns([3.05, 1.35], gap="large")
        with col_input:
            subject = st.text_input(
                "Subject Line",
                key="subject_input",
                placeholder="Enter the email subject line...",
            )
            body = st.text_area(
                "Email Body",
                key="body_input",
                height=195,
                placeholder="Paste the email body text here...",
            )
        with col_cfg:
            mode_key = st.radio(
                "Sensitivity Mode",
                options=list(MODE_LABELS.keys()),
                format_func=lambda k: MODE_LABELS[k],
                index=0,
                help=(
                    "Thresholds are calibrated on out-of-fold training probabilities. "
                    "'Protect Inbox' minimizes false positives on legitimate emails."
                ),
            )
            custom_thr = None
            if mode_key == "custom":
                custom_thr = st.slider(
                    "Spam threshold",
                    min_value=0.05,
                    max_value=0.95,
                    value=float(bundle["thresholds"]["balanced"]),
                    step=0.01,
                )
            else:
                active_thr = bundle["thresholds"][mode_key]
                mode_eval = best_meta["threshold_eval"][mode_key]
                st.markdown(
                    f"""
                    <div class="mode-card">
                      <div class="mode-card-title">Held-Out Test Performance</div>
                      <div class="mode-card-row"><span>Threshold</span><strong>{active_thr:.2f}</strong></div>
                      <div class="mode-card-row"><span>Precision</span><strong>{mode_eval['precision']*100:.2f}%</strong></div>
                      <div class="mode-card-row"><span>Recall</span><strong>{mode_eval['recall']*100:.2f}%</strong></div>
                      <div class="mode-card-row"><span>Hard Ham FP</span><strong>{mode_eval['hard_ham_fp']}/{mode_eval['hard_ham_total']}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            analyze_clicked = st.button("Analyze Email", type="primary", width="stretch")

        should_run = analyze_clicked or st.session_state.get("auto_run", False)
        if should_run and (subject.strip() or body.strip()):
            result = predict_email(
                subject=subject,
                body=body,
                threshold_mode=mode_key if mode_key != "custom" else "balanced",
                custom_threshold=custom_thr,
                bundle=bundle,
                top_k=10,
            )
            exp = result["explanation"]
            sig = result["signals"]
            is_spam = result["is_spam"]
            prob_pct = result["spam_probability"] * 100.0
            thr_pct = result["threshold_used"] * 100.0
            delta_pts = prob_pct - thr_pct

            card_cls = "verdict-spam" if is_spam else "verdict-ham"
            badge_cls = "badge-spam" if is_spam else "badge-ham"
            icon_cls = "icon-circle icon-spam" if is_spam else "icon-circle icon-ham"
            icon_svg = SVG_ALERT if is_spam else SVG_SHIELD
            fill_cls = "prob-fill-spam" if is_spam else "prob-fill-ham"
            verdict_text = "SPAM DETECTED" if is_spam else "NOT SPAM (HAM)"
            verdict_note = (
                f"Exceeds the {html.escape(MODE_LABELS.get(result['threshold_mode'], 'active'))} threshold by {abs(delta_pts):.1f} pts."
                if is_spam
                else f"Sits {abs(delta_pts):.1f} pts safely below the {html.escape(MODE_LABELS.get(result['threshold_mode'], 'active'))} threshold."
            )
            word_share = exp["word_signal_share"] * 100.0
            char_share = exp["char_signal_share"] * 100.0

            st.markdown(
                f"""
                <div class="verdict-card {card_cls}">
                  <div class="verdict-top">
                    <div class="verdict-head">
                      <div class="{icon_cls}">{icon_svg}</div>
                      <div>
                        <div class="verdict-badge {badge_cls}">{verdict_text}</div>
                        <div class="verdict-sub">{verdict_note}</div>
                      </div>
                    </div>
                    <div class="verdict-prob-wrap">
                      <div class="verdict-prob">{prob_pct:.1f}%</div>
                      <div class="verdict-prob-lbl">Spam Probability</div>
                    </div>
                  </div>
                  <div class="prob-track" style="margin-top:1.35rem;">
                    <div class="{fill_cls}" style="width:{min(100.0, max(1.2, prob_pct)):.2f}%;"></div>
                    <div class="prob-threshold" style="left:{min(98.0, max(2.0, thr_pct)):.2f}%;">
                      <div class="prob-thr-tag">t={result['threshold_used']:.2f}</div>
                    </div>
                  </div>
                  <div class="meta-line">
                    <span>Margin: <strong>{exp['raw_score']:+.3f}</strong> &middot; bias {exp['bias']:+.3f} &middot; {exp['active_features']} active features</span>
                    <span class="ngram-split">
                      <span>Word {word_share:.0f}%</span>
                      <span class="split-bar">
                        <span class="split-word" style="width:{word_share:.1f}%;"></span>
                        <span class="split-char" style="width:{char_share:.1f}%;"></span>
                      </span>
                      <span>Char {char_share:.0f}%</span>
                    </span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Structural signals KPI cards
            st.markdown(
                f"""
                <div class="kpi-strip">
                  <div class="kpi-mini"><div class="kpi-mini-label">Word Count</div><div class="kpi-mini-value">{sig['word_count']}</div></div>
                  <div class="kpi-mini"><div class="kpi-mini-label">URLs Found</div><div class="kpi-mini-value">{sig['urls']}</div></div>
                  <div class="kpi-mini"><div class="kpi-mini-label">Money Terms</div><div class="kpi-mini-value">{sig['money_mentions']}</div></div>
                  <div class="kpi-mini"><div class="kpi-mini-label">Exclamations (!)</div><div class="kpi-mini-value">{sig['exclamations']}</div></div>
                  <div class="kpi-mini"><div class="kpi-mini-label">Subject Caps</div><div class="kpi-mini-value">{sig['subject_caps_pct']:.0f}%</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Highlighted email preview
            st.markdown(
                '<div class="sec-title"><span class="sec-accent"></span><span>Token-Level Explanation</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="legend-bar">'
                '<span>Strong Ham</span><span class="legend-grad"></span><span>Strong Spam</span>'
                '<span style="margin-left:auto;">Hover any highlighted word to inspect exact feature weights</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            subj_html = _render_highlighted_tokens(exp["subject_tokens"], exp["max_token_abs"])
            body_html = _render_highlighted_tokens(exp["body_tokens"], exp["max_token_abs"])
            st.markdown(
                f"""
                <div class="email-box">
                  <div class="email-chrome">
                    <span class="email-chrome-left">{SVG_MAIL}<span>Attributed Message Preview</span></span>
                    <span>{html.escape(result['model_name'])}</span>
                  </div>
                  <div class="email-surface-subj">
                    <span style="color:#64748B;font-weight:500;margin-right:0.45rem;">Subject:</span>{subj_html}
                  </div>
                  <div class="email-surface-body">{body_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_spam, c_ham = st.columns(2, gap="medium")
            with c_spam:
                st.markdown(
                    '<div class="sec-title"><span class="sec-accent sec-accent-red"></span>'
                    '<span>Top Features Pushing Toward Spam</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(_render_signal_list(exp["top_spam"], "spam"), unsafe_allow_html=True)
            with c_ham:
                st.markdown(
                    '<div class="sec-title"><span class="sec-accent"></span>'
                    '<span>Top Features Pushing Toward Ham</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(_render_signal_list(exp["top_ham"], "ham"), unsafe_allow_html=True)
        elif analyze_clicked:
            st.info("Paste an email subject or body above to analyze it.")

    # ------------------------------------------------------------------
    # TAB 2: MODEL BENCHMARK
    # ------------------------------------------------------------------
    with tab_bench:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test F1 (Balanced)", f"{bal_eval['f1']*100:.2f}%")
        k2.metric("Test Precision", f"{bal_eval['precision']*100:.2f}%")
        k3.metric("Test Recall", f"{bal_eval['recall']*100:.2f}%")
        k4.metric("PR-AUC", f"{bal_eval['pr_auc']:.4f}")
        k5.metric(
            "Hard Ham FPR",
            f"{bal_eval['hard_ham_fpr']*100:.1f}%",
            f"{bal_eval['hard_ham_fp']}/{bal_eval['hard_ham_total']} flagged",
            delta_color="inverse",
        )

        # Top 3 Podium Cards
        st.markdown(
            '<div class="sec-title"><span class="sec-accent"></span><span>Top 3 Pipelines (5-Fold CV F1)</span></div>',
            unsafe_allow_html=True,
        )
        top3 = metrics["benchmark"][:3]
        rank_labels = ["#1 SELECTED", "#2 RUNNER-UP", "#3"]
        podium_html = []
        for idx, r in enumerate(top3):
            cls = "podium-card podium-winner" if idx == 0 else "podium-card"
            podium_html.append(
                f'<div class="{cls}">'
                f'  <span class="podium-rank">{rank_labels[idx]}</span>'
                f'  <div class="podium-name">{html.escape(r["model_name"])}</div>'
                f'  <div class="podium-feat">{html.escape(r["feature_set"])}</div>'
                f'  <div class="podium-score">{r["cv_f1_mean"]:.4f} <span style="font-size:0.78rem;color:#64748B;font-weight:500;">± {r["cv_f1_std"]:.4f}</span></div>'
                f'  <div style="font-size:0.77rem;color:#475569;margin-top:0.35rem;">Test F1 {r["f1"]*100:.2f}% &middot; Hard Ham FPR {r["hard_ham_fpr"]*100:.1f}%</div>'
                f'</div>'
            )
        st.markdown(f'<div class="podium-grid">{"".join(podium_html)}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="sec-title"><span class="sec-accent"></span>'
            '<span>Full Benchmark: 5 Models × 3 Feature Representations</span></div>',
            unsafe_allow_html=True,
        )
        df_bench = pd.DataFrame(metrics["benchmark"])
        display_df = pd.DataFrame(
            {
                "Model": df_bench["model_name"],
                "Features": df_bench["feature_set"],
                "CV F1": df_bench.apply(lambda r: f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}", axis=1),
                "CV PR-AUC": df_bench["cv_pr_auc_mean"].map(lambda v: f"{v:.4f}"),
                "Test Precision": df_bench["precision"].map(lambda v: f"{v*100:.2f}%"),
                "Test Recall": df_bench["recall"].map(lambda v: f"{v*100:.2f}%"),
                "Test F1": df_bench["f1"].map(lambda v: f"{v*100:.2f}%"),
                "Hard Ham FPR": df_bench.apply(
                    lambda r: f"{r['hard_ham_fpr']*100:.1f}% ({r['hard_ham_fp']}/{r['hard_ham_total']})", axis=1
                ),
                "ms/email": df_bench["ms_per_email"].map(lambda v: f"{v:.2f}"),
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        st.markdown(
            '<div class="sec-title"><span class="sec-accent"></span>'
            '<span>Operating Threshold Tradeoffs (Held-Out Test Set)</span></div>',
            unsafe_allow_html=True,
        )
        thr_rows = []
        for mk in ["high_recall", "balanced", "high_precision"]:
            m = best_meta["threshold_eval"][mk]
            thr_rows.append(
                {
                    "Mode": MODE_LABELS[mk],
                    "Threshold (OOF)": f"{m['threshold']:.4f}",
                    "Precision": f"{m['precision']*100:.2f}%",
                    "Recall": f"{m['recall']*100:.2f}%",
                    "F1": f"{m['f1']*100:.2f}%",
                    "TP": m["tp"],
                    "FP": m["fp"],
                    "TN": m["tn"],
                    "FN": m["fn"],
                    "Hard Ham FP": f"{m['hard_ham_fp']}/{m['hard_ham_total']}",
                }
            )
        st.dataframe(pd.DataFrame(thr_rows), width="stretch", hide_index=True)

        if (PLOTS_DIR / "model_comparison.png").exists():
            st.image(str(PLOTS_DIR / "model_comparison.png"), width="stretch")

        p1, p2 = st.columns([1.45, 1])
        with p1:
            if (PLOTS_DIR / "roc_pr_curves.png").exists():
                st.image(str(PLOTS_DIR / "roc_pr_curves.png"), width="stretch")
        with p2:
            if (PLOTS_DIR / "confusion_matrix.png").exists():
                st.image(str(PLOTS_DIR / "confusion_matrix.png"), width="stretch")

        if (PLOTS_DIR / "top_features.png").exists():
            st.image(str(PLOTS_DIR / "top_features.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: METHODOLOGY & ERRORS
    # ------------------------------------------------------------------
    with tab_method:
        st.markdown(
            '<div class="sec-title"><span class="sec-accent"></span><span>End-to-End Anti-Leakage Pipeline</span></div>',
            unsafe_allow_html=True,
        )
        steps = [
            ("STEP 01", "MIME Parsing", "Decodes multipart plain text & HTML-only RFC-822 emails cleanly."),
            ("STEP 02", "Header Stripping", "Drops X-Spam-* and routing headers — learns from content only."),
            ("STEP 03", "SHA-256 Dedup", "Removes 129 exact duplicates across archives prior to splitting."),
            ("STEP 04", "Word + Char TF-IDF", "132K separate Subject & Body features after token normalization."),
            ("STEP 05", "OOF Thresholds", "Selects winner via CV F1 and tunes thresholds strictly on train OOF."),
            ("STEP 06", "Exact Attribution", "Projects true NB log-odds or linear weights back onto each word."),
        ]
        st.markdown(
            '<div class="pipe-grid">'
            + "".join(
                f'<div class="pipe-step"><div class="pipe-num">{n}</div>'
                f'<div class="pipe-title">{t}</div><div class="pipe-desc">{d}</div></div>'
                for n, t, d in steps
            )
            + '</div>',
            unsafe_allow_html=True,
        )

        m_left, m_right = st.columns([1.25, 1], gap="large")
        with m_left:
            st.markdown(
                '<div class="sec-title"><span class="sec-accent"></span><span>Exact Feature Attribution Math</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                Every highlighted word in the **Inspect Email** tab comes directly from the classifier's exact linear decision score:
                - **Multinomial Naive Bayes:** log-odds contribution = `x_j · (log P(j|spam) − log P(j|ham))`
                - **Complement Naive Bayes:** margin contribution = `x_j · (w_spam,j − w_ham,j)`
                - **Bernoulli Naive Bayes:** binary log-odds ratio for present terms
                - **Logistic Regression / Linear SVC:** exact linear weight = `x_j · coef_j`
                """
            )
            st.info(
                "**Honest Limitations:** SpamAssassin is from 2002–2005, so some ham signals reflect "
                "mailing-list digest formatting (`url [URL]`, `date [NUMBER]`), and 3 of 6 test-set "
                "false negatives were non-English spam (Irish, German, Chinese)."
            )

        with m_right:
            st.markdown(
                '<div class="sec-title"><span class="sec-accent"></span><span>Corpus Composition</span></div>',
                unsafe_allow_html=True,
            )
            subset_df = pd.DataFrame(
                [
                    {
                        "Subset": k,
                        "Emails": v,
                        "Class": "Spam" if "spam" in k else "Ham",
                    }
                    for k, v in sorted(dataset_meta["subset_counts"].items())
                ]
            )
            st.dataframe(subset_df, width="stretch", hide_index=True)
            st.caption(
                f"Train: **{dataset_meta['train_size']:,}** emails &middot; "
                f"Test: **{dataset_meta['test_size']:,}** emails (stratified by subset) &middot; "
                f"HTML emails: **{dataset_meta['html_email_ratio']*100:.1f}%**"
            )

        st.markdown(
            '<div class="sec-title"><span class="sec-accent sec-accent-red"></span>'
            '<span>Real Test-Set Error Analysis</span></div>',
            unsafe_allow_html=True,
        )
        e_fp, e_fn = st.columns(2, gap="medium")
        errors = metrics["error_examples"]
        with e_fp:
            st.markdown(f"**False Positives — Legitimate Emails Flagged as Spam ({len(errors['false_positives'])} total)**")
            if not errors["false_positives"]:
                st.success("Zero false positives at the Balanced threshold.")
            for err in errors["false_positives"]:
                st.markdown(
                    f"""
                    <div class="err-card err-fp">
                      <div style="display:flex;justify-content:space-between;gap:0.5rem;">
                        <strong>{html.escape(err['subject'] or '(no subject)')}</strong>
                        <span class="tag">{html.escape(err['subset'])} &middot; {err['spam_probability']*100:.1f}%</span>
                      </div>
                      <div style="color:#475569;margin-top:0.3rem;font-size:0.82rem;">{html.escape(err['snippet'])}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with e_fn:
            st.markdown(f"**False Negatives — Spam Emails That Slipped Through ({len(errors['false_negatives'])} total)**")
            if not errors["false_negatives"]:
                st.success("Zero false negatives at the Balanced threshold.")
            for err in errors["false_negatives"]:
                st.markdown(
                    f"""
                    <div class="err-card err-fn">
                      <div style="display:flex;justify-content:space-between;gap:0.5rem;">
                        <strong>{html.escape(err['subject'] or '(no subject)')}</strong>
                        <span class="tag">{html.escape(err['subset'])} &middot; {err['spam_probability']*100:.1f}%</span>
                      </div>
                      <div style="color:#475569;margin-top:0.3rem;font-size:0.82rem;">{html.escape(err['snippet'])}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Footer
    st.markdown(
        """
        <div class="app-footer">
          <span><strong>Email Spam Inspector</strong> &middot; Apache SpamAssassin Public Corpus (zero header leakage)</span>
          <span class="footer-pills">
            <span class="footer-pill">scikit-learn</span>
            <span class="footer-pill">TF-IDF Word + Char</span>
            <span class="footer-pill">Linear SVC &amp; Naive Bayes</span>
            <span class="footer-pill">Streamlit</span>
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
