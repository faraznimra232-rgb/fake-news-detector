"""Download a news article page and extract the readable text."""
from typing import Dict
from urllib.parse import urlparse

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; FakeNewsDetector/1.0; educational project)"}


def extract_from_html(html: str) -> Dict[str, str]:
    import trafilatura

    text = trafilatura.extract(html, include_comments=False, include_tables=False,
                               favor_precision=True) or ""
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else "") or ""
    return {"title": title.strip(), "text": text.strip()}


def fetch_article(url: str, timeout: int = 15) -> Dict[str, str]:
    """Return {"title", "text", "source"} for a URL. Raises ValueError with a
    human-readable message on failure."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a full URL starting with http:// or https://")
    try:
        resp = requests.get(url.strip(), headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise ValueError(f"Could not download the page: {exc}") from exc

    art = extract_from_html(resp.text)
    if len(art["text"]) < 200:
        raise ValueError("Could not find article text on that page (it may need a login, "
                         "block bots, or load content with JavaScript). Paste the text instead.")
    art["source"] = parsed.netloc.lower().removeprefix("www.")
    return art
