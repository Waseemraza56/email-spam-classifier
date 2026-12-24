"""Download, parse, sanitize, and deduplicate the Apache SpamAssassin Public Corpus.

Key anti-leakage decisions:
1. Only the ``Subject`` header and decoded body are extracted. Mail-server headers
   such as ``X-Spam-Status``, ``Received``, or ``SpamAssassin`` metadata are discarded.
2. Exact normalized content hashes are deduplicated across the entire corpus *before*
   any train/test split. Conflicting-label duplicates are dropped outright.
3. The ``hard_ham`` subset tag is preserved so evaluation can report false-positive
   rates specifically on legitimate commercial/newsletter emails.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import html
import re
import tarfile
import urllib.request
from email.header import decode_header, make_header
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

BASE_URL = "https://spamassassin.apache.org/old/publiccorpus/"

ARCHIVES: list[tuple[str, int, str]] = [
    ("20030228_easy_ham.tar.bz2", 0, "easy_ham"),
    ("20030228_easy_ham_2.tar.bz2", 0, "easy_ham_2"),
    ("20030228_hard_ham.tar.bz2", 0, "hard_ham"),
    ("20030228_spam.tar.bz2", 1, "spam"),
    ("20050311_spam_2.tar.bz2", 1, "spam_2"),
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "emails.csv"

_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "tr",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "blockquote",
    "hr",
}
_SKIP_TAGS = {"script", "style", "head", "title", "noscript"}


class _HTMLToTextParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor preserving hyperlinks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._pending_href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in _BLOCK_TAGS:
            self._chunks.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href and href.lower().startswith(("http://", "https://")):
                self._pending_href = href

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == "a" and self._pending_href:
            self._chunks.append(f" {self._pending_href} ")
            self._pending_href = None
        if tag in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


def html_to_text(raw_html: str) -> str:
    """Convert HTML email content into readable plain text."""
    parser = _HTMLToTextParser()
    try:
        parser.feed(raw_html)
        parser.close()
        text = parser.get_text()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw_html)
    return html.unescape(text)


def _decode_bytes(payload: bytes, charset: str | None) -> str:
    candidates = [charset, "utf-8", "cp1252", "latin-1"]
    for enc in candidates:
        if not enc:
            continue
        try:
            return payload.decode(enc, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
    return payload.decode("latin-1", errors="replace")


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        decoded = str(make_header(decode_header(value)))
    except Exception:
        decoded = value
    return re.sub(r"\s+", " ", decoded).strip()


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_raw_email(raw_bytes: bytes) -> tuple[str, str, bool]:
    """Parse raw RFC-822 bytes into ``(subject, body_text, has_html)``."""
    msg = email.message_from_bytes(raw_bytes, policy=email.policy.compat32)
    subject = _decode_mime_header(msg.get("Subject"))

    plain_parts: list[str] = []
    html_parts: list[str] = []
    has_html = False

    if msg.is_multipart():
        for part in msg.walk():
            disposition = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            ctype = (part.get_content_type() or "").lower()
            if ctype not in {"text/plain", "text/html"}:
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            charset = part.get_content_charset()
            decoded = _decode_bytes(payload, charset)
            if ctype == "text/plain":
                plain_parts.append(decoded)
            else:
                has_html = True
                html_parts.append(decoded)
    else:
        ctype = (msg.get_content_type() or "").lower()
        payload = msg.get_payload(decode=True)
        if payload is None:
            raw_payload = msg.get_payload()
            decoded = raw_payload if isinstance(raw_payload, str) else ""
        else:
            decoded = _decode_bytes(payload, msg.get_content_charset())
        if ctype == "text/html" or "<html" in decoded.lower()[:500]:
            has_html = True
            html_parts.append(decoded)
        else:
            plain_parts.append(decoded)

    if plain_parts:
        body = "\n\n".join(plain_parts)
    elif html_parts:
        body = "\n\n".join(html_to_text(part) for part in html_parts)
    else:
        body = ""

    # Some "text/plain" SpamAssassin messages still contain raw HTML tags.
    if not has_html and re.search(r"<(html|body|table|font|br|div|p|a)\b", body[:1000], re.I):
        has_html = True
        body = html_to_text(body)

    return _normalize_whitespace(subject), _normalize_whitespace(body), has_html


def _content_hash(subject: str, body: str) -> str:
    canonical = re.sub(r"\s+", " ", f"{subject}\n{body}".lower()).strip()
    return hashlib.sha256(canonical.encode("utf-8", errors="ignore")).hexdigest()[:20]


def download_archives(raw_dir: Path = RAW_DIR, force: bool = False) -> list[Path]:
    """Download SpamAssassin tar.bz2 archives if not already cached locally."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for filename, _, _ in ARCHIVES:
        dest = raw_dir / filename
        if not dest.exists() or force:
            url = BASE_URL + filename
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, dest)
            print(f"  Saved {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MB)")
        else:
            print(f"Using cached {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MB)")
        paths.append(dest)
    return paths


def build_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download (if needed), parse, deduplicate, and save the email dataset."""
    download_archives(raw_dir=raw_dir, force=force_download)

    records: list[dict] = []
    for filename, label, subset in ARCHIVES:
        archive_path = raw_dir / filename
        parsed_count = 0
        with tarfile.open(archive_path, mode="r:bz2") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                basename = Path(member.name).name
                if basename.lower() == "cmds" or basename.startswith("."):
                    continue
                fobj = tar.extractfile(member)
                if fobj is None:
                    continue
                raw_bytes = fobj.read()
                if not raw_bytes:
                    continue
                subject, body, has_html = parse_raw_email(raw_bytes)
                if not subject and not body:
                    continue
                # Truncate pathological multi-MB attachments/dumps while keeping full signal.
                body = body[:30_000]
                chash = _content_hash(subject, body)
                records.append(
                    {
                        "id": f"{subset}_{basename}",
                        "subject": subject,
                        "body": body,
                        "label": label,
                        "subset": subset,
                        "content_hash": chash,
                        "subject_len": len(subject),
                        "body_len": len(body),
                        "has_html": int(has_html),
                    }
                )
                parsed_count += 1
        print(f"Parsed {parsed_count:4d} emails from {filename} (subset={subset}, label={label})")

    df = pd.DataFrame(records)
    before_dedup = len(df)

    # Drop hashes that appear with conflicting labels (ambiguous ground truth).
    label_counts = df.groupby("content_hash")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    if conflicting:
        df = df[~df["content_hash"].isin(conflicting)].copy()
        print(f"Dropped {len(conflicting)} conflicting-label duplicate groups")

    # Prefer hard_ham tag if an identical email exists in both easy_ham and hard_ham.
    subset_priority = {"hard_ham": 0, "spam": 1, "spam_2": 2, "easy_ham": 3, "easy_ham_2": 4}
    df["_prio"] = df["subset"].map(subset_priority).fillna(9)
    df = df.sort_values("_prio").drop_duplicates(subset=["content_hash"], keep="first")
    df = df.drop(columns=["_prio"]).sort_values("id").reset_index(drop=True)

    print(
        f"Deduplicated: {before_dedup} -> {len(df)} unique emails "
        f"(removed {before_dedup - len(df)} exact duplicates)"
    )
    print("\nSubset breakdown:")
    print(df.groupby(["subset", "label"]).size().to_string())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved processed dataset to {output_path}")
    return df


if __name__ == "__main__":
    build_dataset()
