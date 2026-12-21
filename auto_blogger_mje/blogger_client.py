"""Blogger API v3 OAuth2 client for publishing posts automatically."""

import os
import re
import time
from typing import List
import requests

_TOKEN_URL = "https://oauth2.googleapis.com/token"
_BLOGGER_API = "https://www.googleapis.com/blogger/v3"


def _require_env(name: str) -> str:
    val = (os.environ.get(name) or "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def get_access_token() -> str:
    client_id = _require_env("BLOGGER_CLIENT_ID")
    client_secret = _require_env("BLOGGER_CLIENT_SECRET")
    refresh_token = _require_env("BLOGGER_REFRESH_TOKEN")

    resp = requests.post(
        _TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"OAuth2 token refresh failed: {resp.text}")
    return token


def get_recent_post_titles(blog_id: str, access_token: str, max_results: int = 30) -> List[str]:
    """Fetch recent published post titles to prevent duplicate topics."""
    url = f"{_BLOGGER_API}/blogs/{blog_id}/posts"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params={"maxResults": max_results, "fields": "items(title)"},
        timeout=30,
    )
    if resp.status_code != 200:
        print(f"[blogger] Warning fetching recent posts: HTTP {resp.status_code}")
        return []
    items = resp.json().get("items") or []
    return [item.get("title", "") for item in items if item.get("title")]


def _sanitize_permalink_slug(slug: str, max_len: int = 70) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (slug or "").lower()).strip("-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rsplit("-", 1)[0].strip("-") or cleaned[:max_len].strip("-")
    return cleaned


def publish_post(
    *,
    title: str,
    html_content: str,
    labels: List[str],
    blog_id: str | None = None,
    is_draft: bool = False,
    permalink_slug: str = "",
) -> dict:
    """Publish a post to Blogger via Blogger API v3, preserving an English SEO permalink."""
    target_blog_id = (blog_id or _require_env("BLOGGER_BLOG_ID")).strip()
    access_token = get_access_token()

    real_title = title.strip()
    clean_slug = _sanitize_permalink_slug(permalink_slug)
    has_non_ascii = any(ord(ch) > 127 for ch in real_title)
    use_slug_first = bool(clean_slug and (has_non_ascii or clean_slug != _sanitize_permalink_slug(real_title)))
    initial_title = clean_slug.replace("-", " ") if use_slug_first else real_title

    clean_labels = [lbl.strip()[:50] for lbl in labels if lbl and lbl.strip()][:8]
    url = f"{_BLOGGER_API}/blogs/{target_blog_id}/posts/"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "kind": "blogger#post",
        "blog": {"id": target_blog_id},
        "title": initial_title,
        "content": html_content,
        "labels": clean_labels,
    }

    resp = requests.post(
        url,
        headers=headers,
        params={"isDraft": "true" if is_draft else "false"},
        json=payload,
        timeout=45,
    )
    resp.raise_for_status()
    post_data = resp.json()

    # Blogger locks the URL slug on initial creation; PATCH restores the real Hindi title
    # while keeping the clean English permalink.
    if use_slug_first and post_data.get("id"):
        patch_url = f"{_BLOGGER_API}/blogs/{target_blog_id}/posts/{post_data['id']}"
        for attempt in range(1, 4):
            try:
                p_resp = requests.patch(
                    patch_url,
                    headers=headers,
                    json={"title": real_title},
                    timeout=30,
                )
                p_resp.raise_for_status()
                post_data = p_resp.json()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Post created ({post_data.get('url')}) but failed to restore Hindi title: {exc}") from exc
                time.sleep(2 * attempt)

    return post_data
