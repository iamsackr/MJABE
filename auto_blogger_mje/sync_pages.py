"""Sync all local Manthan Jankari English pages/*.html to Blogger via API v3."""

import argparse
import time
from pathlib import Path
import requests

from .blogger_client import _BLOGGER_API, _require_env, get_access_token

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PAGES_DIR = _REPO_ROOT / "pages"

_PAGE_TITLES = {
    "about-us.html": "About Us",
    "about-author.html": "About Author",
    "sachin-kumar.html": "Sachin Kumar",
    "contact-us.html": "Contact Us",
    "advertise.html": "Advertise",
    "ownership-and-funding.html": "Ownership and Funding",
    "fact-checking-policy.html": "Fact-Checking Policy",
    "correction-policy.html": "Correction Policy",
    "dnpa-code-of-ethics.html": "DNPA Code of Ethics",
    "complaint-redressal.html": "Complaint Redressal",
    "privacy-policy.html": "Privacy Policy",
    "cookie-policy.html": "Cookie Policy",
    "disclaimer.html": "Disclaimer",
    "terms-of-service.html": "Terms of Service",
    "sitemap.html": "Sitemap",
}


def _list_existing_pages(blog_id: str, token: str) -> dict[str, dict]:
    url = f"{_BLOGGER_API}/blogs/{blog_id}/pages"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        params={"status": "live", "maxResults": 100},
        timeout=30,
    )
    resp.raise_for_status()
    by_slug: dict[str, dict] = {}
    for item in resp.json().get("items") or []:
        page_url = (item.get("url") or "").lower()
        if "/p/" in page_url:
            slug = page_url.split("/p/", 1)[1].strip("/")
            by_slug[slug] = item
    return by_slug


def _request_with_backoff(method: str, url: str, headers: dict, payload: dict) -> requests.Response:
    for attempt, wait_sec in enumerate((15, 30, 60), start=1):
        resp = requests.request(method, url, headers=headers, json=payload, timeout=30)
        if resp.status_code not in (429, 500, 502, 503):
            resp.raise_for_status()
            return resp
        print(f"[sync_pages] HTTP {resp.status_code} on attempt {attempt}/3; waiting {wait_sec}s...")
        time.sleep(wait_sec)
    resp.raise_for_status()
    return resp


def _upsert_page(blog_id: str, token: str, existing: dict[str, dict], slug: str, title: str, content: str, dry_run: bool = False) -> None:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    match = existing.get(slug.lower())
    if match and (match.get("content") or "").strip() == content.strip() and (match.get("title") or "").strip() == title.strip():
        print(f"[sync_pages] Unchanged /p/{slug} ({title})")
        return
    if dry_run:
        action = "UPDATE" if match else "CREATE"
        print(f"[sync_pages] [DRY-RUN] {action} /p/{slug} -> {title}")
        return
    if match:
        page_id = match["id"]
        url = f"{_BLOGGER_API}/blogs/{blog_id}/pages/{page_id}"
        _request_with_backoff("PUT", url, headers, {"kind": "blogger#page", "id": page_id, "title": title, "content": content})
        print(f"[sync_pages] Updated /p/{slug} -> {title}")
    else:
        url = f"{_BLOGGER_API}/blogs/{blog_id}/pages"
        resp = _request_with_backoff("POST", url, headers, {"kind": "blogger#page", "title": title, "content": content})
        print(f"[sync_pages] Created {resp.json().get('url', slug)} -> {title}")
    time.sleep(3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Manthan Jankari English pages to Blogger")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    blog_id = _require_env("BLOGGER_BLOG_ID")
    token = get_access_token()
    existing = _list_existing_pages(blog_id, token)

    for filename, title in _PAGE_TITLES.items():
        path = _PAGES_DIR / filename
        if not path.is_file():
            print(f"[sync_pages] Missing {path}, skipping.")
            continue
        _upsert_page(blog_id, token, existing, filename, title, path.read_text(encoding="utf-8"), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
