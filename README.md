# Email Spam Inspector

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat-square&logo=python&logoColor=white" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.5%2B-0F766E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-App-B91C1C?style=flat-square&logo=streamlit&logoColor=white" />
  <img alt="Test F1" src="https://img.shields.io/badge/Test%20F1-98.34%25-0F766E?style=flat-square" />
  <img alt="PR-AUC" src="https://img.shields.io/badge/PR--AUC-0.9991-0F766E?style=flat-square" />
  <img alt="High Precision" src="https://img.shields.io/badge/High--Prec%20Mode-99.7%25-115E59?style=flat-square" />
  <a href="https://waseem-email-spam-classifier-bat8h2jz5rnk296ok9uxjj.streamlit.app"><img alt="Live Demo" src="https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" /></a>
</p>

An end-to-end, leak-free **Email Spam Classifier** trained on **5,916 unique real emails** from the Apache SpamAssassin Public Corpus. Benchmarks **15 NLP pipelines** (5 classifiers × 3 feature representations) and ships as an interactive **Streamlit web app** with **exact word- and character n-gram-level explainability**.

> **🚀 Live Demo:** [https://waseem-email-spam-classifier-bat8h2jz5rnk296ok9uxjj.streamlit.app](https://waseem-email-spam-classifier-bat8h2jz5rnk296ok9uxjj.streamlit.app)

![Email Spam Classifier Benchmark](artifacts/plots/model_comparison.png)

---

## Key Highlights

- **Real RFC-822 Email Parsing:** Extracts `Subject` and decoded body from multipart MIME and HTML-only emails using Python's stdlib `email` and `HTMLParser`.
- **Anti-Leakage Engineering:**
  - Strips server-assigned headers (`X-Spam-Status`, `X-Spam-Level`, routing headers) so predictions rely strictly on message content.
  - Deduplicates all 5 archives with normalized SHA-256 content hashes *before* splitting (`6,045 → 5,916` unique emails; 129 exact duplicates dropped).
  - Uses a `subset`-stratified 80/20 split so `hard_ham` newsletters keep exact proportions in train (198) and test (50).
  - Selects the winning model by **5-fold CV F1** on train only and tunes thresholds strictly from **out-of-fold (OOF)** training probabilities.
- **Hard Ham Stress Testing:** Tracks false-positive rates specifically on **legitimate commercial newsletters and digests** (`hard_ham`), measuring the real-world cost of blocking wanted mail.
- **Exact Explainability (No Black-Box Approximations):** Highlights every word in both **Subject** and **Body** using exact Naive Bayes log-odds / complement margins or linear model weights (`w · x`), with hover tooltips and ranked term breakdowns.
- **Interactive Threshold Control:** Toggle between **Balanced (Best F1)**, **Protect Inbox (99.7% Precision)**, or a **Custom Threshold** slider.

---

## Architecture & Pipeline

```text
Apache SpamAssassin Public Corpus (6,045 raw RFC-822 emails)
        │
        ▼
  [src/data.py]        MIME & HTML parsing · Strip X-Spam-* headers · SHA-256 deduplication
        │              (5,916 unique emails: 4,108 Ham incl. 248 Hard Ham | 1,808 Spam)
        ▼
  [src/preprocess.py]  Normalize URLs, emails, money, percentages & long numbers
        │              (__url__, __email__, __money__, __pct__, __num__)
        ▼
  [src/features.py]    Flat ColumnTransformer with separate Subject & Body branches
        │              Word TF-IDF (1–2) · Char_wb TF-IDF (3–5) · Word + Char (132,399 features)
        ▼
  [src/train.py]       5 models × 3 feature sets = 15 pipelines (5-fold Stratified CV)
        │              Select winner on CV F1 → Tune thresholds on train OOF → Export artifacts
        ▼
  [src/explain.py]     Exact per-feature contributions → Projected onto Subject & Body tokens
        │
        ▼
  [app.py]             Streamlit Inspector · Model Benchmark · Methodology & Error Analysis
```

---

## Dataset Summary

Source: [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)

| Subset | Class | Unique Emails | Description |
| --- | --- | ---: | --- |
| `easy_ham` | Ham (`0`) | 2,472 | Mailing-list & personal legitimate emails |
| `easy_ham_2` | Ham (`0`) | 1,388 | Additional legitimate email archive |
| `hard_ham` | Ham (`0`) | 248 | Legitimate HTML/commercial newsletters |
| `spam` | Spam (`1`) | 482 | Real spam messages |
| `spam_2` | Spam (`1`) | 1,326 | Expanded spam corpus |
| **Total** | **69.4% Ham / 30.6% Spam** | **5,916** | Train: 4,732 &middot; Held-out Test: 1,184 |

*Note: Raw and processed datasets are excluded from Git (`.gitignore`) to keep the repository lightweight (~6 MB) and avoid hosting third-party spam bodies/URLs. Run `python -m src.data` to download and reproduce `data/processed/emails.csv` automatically.*

---

## Benchmark Results (5 Models × 3 Feature Sets)

Held-out test metrics below are reported at the default `0.50` threshold for fair apples-to-apples comparison across all 15 pipelines:

| Model | Feature Set | 5-Fold CV F1 | Test Precision | Test Recall | Test F1 | Hard Ham FPR |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Linear SVC (Calibrated)** | **Word (1-2) + Char (3-5)** | **0.9775 ± 0.0068** | **98.60%** | **97.78%** | **0.9819** | **10.0% (5/50)** |
| Linear SVC (Calibrated) | Char TF-IDF (3-5) | 0.9761 ± 0.0055 | 98.33% | 97.78% | 0.9806 | 10.0% (5/50) |
| Linear SVC (Calibrated) | Word TF-IDF (1-2) | 0.9744 ± 0.0048 | 98.31% | 96.95% | 0.9763 | 12.0% (6/50) |
| Multinomial NB | Word (1-2) + Char (3-5) | 0.9732 ± 0.0059 | 96.45% | 97.78% | 0.9711 | 16.0% (8/50) |
| Complement NB | Word (1-2) + Char (3-5) | 0.9717 ± 0.0073 | 95.95% | 98.34% | 0.9713 | 18.0% (9/50) |
| Complement NB | Word TF-IDF (1-2) | 0.9714 ± 0.0072 | 97.26% | 98.34% | 0.9780 | 16.0% (8/50) |
| Logistic Regression | Word (1-2) + Char (3-5) | 0.9711 ± 0.0065 | 98.87% | 96.68% | 0.9776 | 8.0% (4/50) |
| Logistic Regression | Char TF-IDF (3-5) | 0.9692 ± 0.0073 | 98.58% | 95.84% | 0.9719 | 8.0% (4/50) |
| Multinomial NB | Word TF-IDF (1-2) | 0.9670 ± 0.0067 | 97.46% | 95.57% | 0.9650 | 14.0% (7/50) |
| Logistic Regression | Word TF-IDF (1-2) | 0.9646 ± 0.0048 | 98.29% | 95.57% | 0.9691 | 12.0% (6/50) |
| Multinomial NB | Char TF-IDF (3-5) | 0.9646 ± 0.0052 | 95.36% | 96.68% | 0.9601 | 14.0% (7/50) |
| Complement NB | Char TF-IDF (3-5) | 0.9642 ± 0.0056 | 93.87% | 97.51% | 0.9565 | 20.0% (10/50) |
| Bernoulli NB | Char TF-IDF (3-5) | 0.9480 ± 0.0177 | 97.08% | 91.97% | 0.9445 | 14.0% (7/50) |
| Bernoulli NB | Word (1-2) + Char (3-5) | 0.9448 ± 0.0190 | 98.50% | 90.86% | 0.9452 | 10.0% (5/50) |
| Bernoulli NB | Word TF-IDF (1-2) | 0.9235 ± 0.0205 | 98.76% | 88.09% | 0.9312 | 8.0% (4/50) |

Adding character n-grams (`char_wb` 3–5) improved CV F1 on **Multinomial NB, Bernoulli NB, Logistic Regression, and Linear SVC**.

### Winning Model Operating Thresholds (OOF-Tuned on Train Only)

Selected model: **`Linear SVC (Calibrated)` + `Word (1-2) + Char (3-5)`** (132,399 features · CV PR-AUC **0.9980** · Test ROC-AUC **0.9996** · Test PR-AUC **0.9991**).

| Operating Mode | Threshold (OOF) | Precision | Recall | F1 | FP | FN | Hard Ham FP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Balanced (Best F1)** | `0.4288` | 98.34% | 98.34% | 0.9834 | 6 | 6 | 6 / 50 |
| **Protect Inbox (≥99% P)** | `0.7936` | **99.70%** | 92.80% | 0.9613 | **1** | 26 | **1 / 50** |
| **Strict Filter (≥98.5% R)** | `0.4288` | 98.34% | 98.34% | 0.9834 | 6 | 6 | 6 / 50 |

At the balanced F1 optimum, train OOF recall already cleared the ≥98.5% floor, so `Strict Filter` aligns with `Balanced`. In the Streamlit app, the **Custom Threshold** slider lets you lower `t` further (e.g., `0.15–0.25`) for maximum recall.

![ROC and Precision-Recall Curves](artifacts/plots/roc_pr_curves.png)
![Test Confusion Matrix](artifacts/plots/confusion_matrix.png)
![Global Top Word Features](artifacts/plots/top_features.png)

---

## Error Analysis & Honest Limitations

- **All 6 false positives were `hard_ham` newsletters (0 `easy_ham` flagged):** Every false positive on the 1,184-email held-out test set at `t=0.4288` was a commercial/promotional legitimate email (e.g., *FREE SHIPPING! No Minimum Purchase\* at Buy.com*, *CuteFTP exclusive: OmniPage Pro with DNS*). Switching to **Protect Inbox** (`t=0.7936`) cuts false positives to **1/823** legitimate emails (**99.70% precision**).
- **Non-English spam slipped through:** 3 of the 6 test-set false negatives were non-English spam (Irish, German, and Chinese), reflecting the English-heavy SpamAssassin corpus.
- **Corpus Age & Formatting Artifacts:** SpamAssassin dates from 2002–2005. As seen in the global top features chart above, several strong ham tokens (`url [URL]`, `date [NUMBER]`, `re`) reflect mailing-list/RSS digest formatting rather than general modern email.
- **Next Steps (V2):** Add a modern multilingual phishing dataset with out-of-time validation and combine content features with sender authentication signals (`SPF`, `DKIM`, `DMARC`).

---

## Project Structure

```text
email-spam-classifier/
├── app.py                     # Streamlit app (Inspect Email, Benchmark, Methodology & Errors)
├── requirements.txt           # Minimal deployment dependencies
├── .gitignore                 # Excludes datasets, caches, and secrets
├── .streamlit/config.toml     # Custom UI theme
├── src/
│   ├── __init__.py
│   ├── data.py                # Downloads, parses MIME/HTML, strips headers, deduplicates
│   ├── preprocess.py          # Domain normalization (__url__, __email__, __money__, etc.)
│   ├── features.py            # Subject/Body ColumnTransformer (word, char_wb, word+char)
│   ├── train.py               # 15-pipeline CV benchmark, OOF threshold tuning, plots & export
│   ├── explain.py             # Exact per-feature & per-token attribution for NB & linear models
│   └── predict.py             # Clean inference wrapper around saved artifact
└── artifacts/
    ├── best_model.joblib      # Serialized pipeline + OOF thresholds (5.38 MB)
    ├── metrics.json           # Benchmark metrics, curves, error examples & top features
    └── plots/                 # Evaluation charts rendered in README & app
```

---

## Quickstart (Run Locally)

```bash
git clone https://github.com/Waseemraza56/email-spam-classifier.git
cd email-spam-classifier
pip install -r requirements.txt
streamlit run app.py
```

*(On Windows PowerShell, if `streamlit` is not on your `PATH`, use `python -m streamlit run app.py`.)*

### Reproduce Data & Training From Scratch

The trained model is already committed under `artifacts/`, so running the app works immediately. To rebuild the dataset and re-run all 15 benchmark pipelines:

```bash
python -m src.data    # Downloads & parses SpamAssassin (~30s)
python -m src.train   # Runs 15-pipeline CV benchmark & saves artifacts (~8 min)
```

---

## Deploy Free on Streamlit Community Cloud

1. Push this repo to a **public** GitHub repository (keep `artifacts/` committed).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **Create app** → select your repository, branch `main`, and **Main file path** `app.py`.
4. Click **Deploy** — Streamlit installs `requirements.txt` and gives you a permanent public URL.

---

## Resume Bullets

- *Built an end-to-end Email Spam Classifier on 5,916 deduplicated Apache SpamAssassin emails with RFC-822/HTML parsing, header-stripping anti-leakage controls, and normalized SHA-256 deduplication prior to stratified splitting.*
- *Benchmarked 15 NLP pipelines (Multinomial, Complement, and Bernoulli Naive Bayes, Logistic Regression, and Calibrated Linear SVC across word and character n-grams; 132K features), achieving **98.34% test F1 (0.9991 PR-AUC)** and reducing false positives to **1/823 legitimate emails (99.7% precision)** in high-precision mode.*
- *Built and deployed an interactive Streamlit web app featuring exact per-token spam/ham attribution highlighting and configurable precision-recall operating thresholds.*

---

## Author & Credits

- **Author:** [Waseem Raza](https://github.com/Waseemraza56)
- **Dataset:** [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/) (used for research and educational benchmarking).
- **Libraries:** `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`, `matplotlib`, and `streamlit`.
