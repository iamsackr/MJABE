"""Auto-share published Blogger articles to Facebook, Instagram, Pinterest, and X."""

import os
import re
import time
import requests

from .x_browser import has_x_browser_credentials, post_x_via_browser

_GRAPH_BASE = "https://graph.facebook.com/v21.0"
_PINTEREST_API = "https://api.pinterest.com/v5/pins"
_X_TWEETS_URL = "https://api.twitter.com/2/tweets"

_X_DAILY_LIMIT = int(
    os.environ.get("X_DAILY_LIMIT") or ("50" if has_x_browser_credentials() else "15")
)


def _hashtags(category: str, labels: list[str] | None = None) -> str:
    tags = []
    for raw in [category, *(labels or [])]:
        cleaned = re.sub(r"[^A-Za-z0-9]", "", (raw or "").strip())
        if cleaned and cleaned.lower() != "blog" and f"#{cleaned}" not in tags:
            tags.append(f"#{cleaned}")
        if len(tags) >= 4:
            break
    return " ".join(tags)


def _post_facebook(title: str, description: str, post_url: str, tags: str) -> bool:
    page_id = (os.environ.get("FB_PAGE_ID") or "").strip()
    token = (os.environ.get("FB_PAGE_ACCESS_TOKEN") or "").strip()
    if not page_id or not token:
        return False

    message_parts = [title]
    if description:
        message_parts.append(description)
    if tags:
        message_parts.append(tags)
    message = "\n\n".join(message_parts)

    try:
        resp = requests.post(
            f"{_GRAPH_BASE}/{page_id}/feed",
            data={"message": message, "link": post_url, "access_token": token},
            timeout=25,
        )
        if resp.status_code in (200, 201):
            print(f"[social_poster] Facebook posted: {resp.json().get('id')}")
            return True
        print(f"[social_poster] Facebook warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] Facebook error: {exc}")
    return False


def _post_instagram(title: str, description: str, post_url: str, image_url: str, tags: str) -> bool:
    ig_user_id = (os.environ.get("IG_USER_ID") or "").strip()
    token = (os.environ.get("IG_ACCESS_TOKEN") or os.environ.get("FB_PAGE_ACCESS_TOKEN") or "").strip()
    if not ig_user_id or not token or not image_url.startswith("http"):
        return False

    caption_parts = [title]
    if description:
        caption_parts.append(description)
    caption_parts.append(f"Read full story: {post_url} (or via link in bio at manthanjankari.com)")
    if tags:
        caption_parts.append(tags)
    caption = "\n\n".join(caption_parts)[:2200]

    try:
        create = requests.post(
            f"{_GRAPH_BASE}/{ig_user_id}/media",
            data={"image_url": image_url, "caption": caption, "access_token": token},
            timeout=30,
        )
        if create.status_code not in (200, 201):
            print(f"[social_poster] Instagram container warning {create.status_code}: {create.text[:200]}")
            return False

        creation_id = (create.json() or {}).get("id")
        if not creation_id:
            return False

        # Wait briefly for Meta to finish fetching/processing the image URL
        for _ in range(5):
            time.sleep(3)
            st = requests.get(
                f"{_GRAPH_BASE}/{creation_id}",
                params={"fields": "status_code", "access_token": token},
                timeout=15,
            )
            if st.status_code == 200:
                code = (st.json() or {}).get("status_code")
                if code == "FINISHED":
                    break
                if code == "ERROR":
                    print(f"[social_poster] Instagram media error: {st.text[:200]}")
                    return False

        pub = requests.post(
            f"{_GRAPH_BASE}/{ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": token},
            timeout=30,
        )
        if pub.status_code in (200, 201):
            print(f"[social_poster] Instagram posted: {pub.json().get('id')}")
            return True
        print(f"[social_poster] Instagram publish warning {pub.status_code}: {pub.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] Instagram error: {exc}")
    return False


_PINTEREST_CATEGORY_BOARD_ENV = {
    "ai models": "PINTEREST_BOARD_AI_MODELS",
    "ai tools": "PINTEREST_BOARD_AI_TOOLS",
    "latest tech": "PINTEREST_BOARD_LATEST_TECH",
    "social media": "PINTEREST_BOARD_SOCIAL_MEDIA",
    "creator tips": "PINTEREST_BOARD_CREATOR_TIPS",
}


def _resolve_pinterest_board_id(category: str) -> str:
    env_name = _PINTEREST_CATEGORY_BOARD_ENV.get((category or "").strip().lower())
    if env_name:
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    return (os.environ.get("PINTEREST_BOARD_ID") or "").strip()


def _post_pinterest(title: str, description: str, post_url: str, image_url: str, category: str, tags: str) -> bool:
    token = (os.environ.get("PINTEREST_ACCESS_TOKEN") or "").strip()
    board_id = _resolve_pinterest_board_id(category)
    if not token or not board_id or not image_url.startswith("http"):
        return False

    desc = " ".join(p for p in [description, tags] if p).strip()[:500]
    payload = {
        "board_id": board_id,
        "title": title[:100],
        "description": desc or title[:100],
        "link": post_url,
        "media_source": {"source_type": "image_url", "url": image_url},
    }
    try:
        resp = requests.post(
            _PINTEREST_API,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
            timeout=25,
        )
        if resp.status_code in (200, 201):
            print(f"[social_poster] Pinterest pinned: {resp.json().get('id')}")
            return True
        print(f"[social_poster] Pinterest warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] Pinterest error: {exc}")
    return False


def _get_x_oauth2_access_token() -> str | None:
    client_id = (os.environ.get("X_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("X_CLIENT_SECRET") or "").strip()
    refresh_token = (os.environ.get("X_REFRESH_TOKEN") or "").strip()
    if not (client_id and refresh_token):
        return None
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    auth = (client_id, client_secret) if client_secret else None
    try:
        resp = requests.post(
            "https://api.x.com/2/oauth2/token",
            data=data,
            auth=auth,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )
        if resp.status_code == 200:
            return (resp.json() or {}).get("access_token")
        print(f"[social_poster] X OAuth2 token refresh warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] X OAuth2 token refresh error: {exc}")
    return None


def _post_x(
    title: str,
    post_url: str,
    tags: str,
    today_x_count: int,
    image_path: str = "",
    image_url: str = "",
) -> bool:
    if today_x_count >= _X_DAILY_LIMIT:
        print(f"[social_poster] X daily limit ({_X_DAILY_LIMIT}) reached; skipping to protect quota.")
        return False

    # Keep total tweet cleanly under 280 characters (URL counts as 23 chars via t.co)
    short_tags = " ".join(tags.split()[:2])
    max_title_len = 240 - len(short_tags)
    headline = title if len(title) <= max_title_len else title[: max_title_len - 1].rstrip() + "…"
    tweet_text = "\n\n".join(p for p in [headline, post_url, short_tags] if p)

    # Prefer free Playwright browser automation when X session cookies are configured
    if has_x_browser_credentials():
        if post_x_via_browser(tweet_text, image_path=image_path, image_url=image_url):
            return True
        print("[social_poster] Browser X post failed; checking API fallback if configured.")

    # Prefer OAuth 2.0 (required for X apps created on/after Dec 1, 2026)
    bearer_user_token = _get_x_oauth2_access_token()
    if bearer_user_token:
        try:
            resp = requests.post(
                _X_TWEETS_URL,
                headers={"Authorization": f"Bearer {bearer_user_token}", "Content-Type": "application/json"},
                json={"text": tweet_text},
                timeout=20,
            )
            if resp.status_code in (200, 201):
                tid = ((resp.json() or {}).get("data") or {}).get("id")
                print(f"[social_poster] X posted (OAuth2): {tid}")
                return True
            print(f"[social_poster] X OAuth2 warning {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            print(f"[social_poster] X OAuth2 error: {exc}")
        return False

    # Legacy OAuth 1.0a fallback
    api_key = (os.environ.get("X_API_KEY") or "").strip()
    api_secret = (os.environ.get("X_API_SECRET") or "").strip()
    access_token = (os.environ.get("X_ACCESS_TOKEN") or "").strip()
    access_secret = (os.environ.get("X_ACCESS_TOKEN_SECRET") or "").strip()
    if not (api_key and api_secret and access_token and access_secret):
        return False

    try:
        from requests_oauthlib import OAuth1
    except ImportError:
        print("[social_poster] requests-oauthlib not installed; skipping X.")
        return False

    try:
        auth = OAuth1(api_key, api_secret, access_token, access_secret)
        resp = requests.post(_X_TWEETS_URL, auth=auth, json={"text": tweet_text}, timeout=20)
        if resp.status_code in (200, 201):
            tid = ((resp.json() or {}).get("data") or {}).get("id")
            print(f"[social_poster] X posted (OAuth1): {tid}")
            return True
        print(f"[social_poster] X warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] X error: {exc}")
    return False


def _post_telegram(title: str, description: str, post_url: str, tags: str) -> bool:
    """Auto-publish to a Telegram channel via bot (best-effort)."""
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[social_poster] Telegram credentials not configured; skipping.")
        return False
    text = f"*{title}*\n\n{description or ''}\n\n{post_url}\n{tags}".strip()
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown",
                "disable_web_page_preview": False,
            },
            timeout=25,
        )
        if resp.status_code == 200:
            print("[social_poster] Telegram posted")
            return True
        print(f"[social_poster] Telegram warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] Telegram error: {exc}")
    return False


def _post_whatsapp(title: str, description: str, post_url: str, tags: str) -> bool:
    """Auto-publish to WhatsApp via WhatsApp Cloud API (best-effort)."""
    token = (os.environ.get("WHATSAPP_TOKEN") or "").strip()
    phone_id = (os.environ.get("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    to = (os.environ.get("WHATSAPP_TO") or "").strip()
    if not token or not phone_id or not to:
        print("[social_poster] WhatsApp credentials not configured; skipping.")
        return False
    text = f"*{title}*\n\n{description or ''}\n\nRead more: {post_url}\n{tags}"
    try:
        resp = requests.post(
            f"https://graph.facebook.com/v21.0/{phone_id}/messages",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"messaging_product": "whatsapp", "to": to, "type": "text", "body": text},
            timeout=25,
        )
        if resp.status_code == 200:
            print("[social_poster] WhatsApp posted")
            return True
        print(f"[social_poster] WhatsApp warning {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] WhatsApp error: {exc}")
    return False


def _post_reddit(title: str, description: str, post_url: str, tags: str) -> bool:
    """Post to Reddit (socialkittools). Requires OAuth2 credentials; best-effort."""
    client_id = (os.environ.get("REDDIT_CLIENT_ID") or "").strip()
    refresh_token = (os.environ.get("REDDIT_REFRESH_TOKEN") or "").strip()
    if not client_id or not refresh_token:
        print("[social_poster] Reddit credentials not configured; skipping.")
        return False
    print("[social_poster] Reddit OAuth2 posting not fully wired; skipping.")
    return False


def _post_tumblr(title: str, description: str, post_url: str, tags: str) -> bool:
    """Post to Tumblr (socialkittools). Requires API keys; best-effort."""
    if not (os.environ.get("TUMBLR_CONSUMER_KEY") or "").strip():
        print("[social_poster] Tumblr credentials not configured; skipping.")
        return False
    print("[social_poster] Tumblr posting not fully wired; skipping.")
    return False


def _post_threads(title: str, description: str, post_url: str, image_url: str, tags: str) -> bool:
    """Post to Threads via graph.threads.net. Needs THREADS_ACCESS_TOKEN
    (long-lived token with threads_basic + threads_content_publish)."""
    token = (os.environ.get("THREADS_ACCESS_TOKEN") or "").strip()
    if not token:
        print("[social_poster] Threads credentials not configured; skipping.")
        return False

    # Threads text limit is 500 characters.
    parts = [title]
    if description:
        parts.append(description)
    parts.append(post_url)
    if tags:
        parts.append(tags)
    text = "\n\n".join(parts)
    if len(text) > 500:
        keep = 500 - len(post_url) - len(tags) - 10
        text = (title + "\n\n" + (description or "")[:max(0, keep)]).strip()
        text = text + "\n\n" + post_url + ("\n\n" + tags if tags else "")
        text = text[:500]

    base = "https://graph.threads.net/v1.0"
    try:
        data = {"text": text, "access_token": token}
        if image_url and image_url.startswith("http"):
            data["media_type"] = "IMAGE"
            data["image_url"] = image_url
        else:
            data["media_type"] = "TEXT"
        create = requests.post(f"{base}/me/threads", data=data, timeout=30)
        if create.status_code not in (200, 201):
            print(f"[social_poster] Threads container warning {create.status_code}: {create.text[:200]}")
            return False
        creation_id = (create.json() or {}).get("id")
        if not creation_id:
            return False

        # Wait for Meta to process the container before publishing.
        for _ in range(5):
            time.sleep(3)
            st = requests.get(
                f"{base}/{creation_id}",
                params={"fields": "status,error_message", "access_token": token},
                timeout=15,
            )
            if st.status_code == 200:
                status = (st.json() or {}).get("status")
                if status == "FINISHED":
                    break
                if status == "ERROR":
                    print(f"[social_poster] Threads media error: {st.text[:200]}")
                    return False

        pub = requests.post(
            f"{base}/me/threads_publish",
            data={"creation_id": creation_id, "access_token": token},
            timeout=30,
        )
        if pub.status_code in (200, 201):
            print(f"[social_poster] Threads posted: {pub.json().get('id')}")
            return True
        print(f"[social_poster] Threads publish warning {pub.status_code}: {pub.text[:200]}")
    except Exception as exc:
        print(f"[social_poster] Threads error: {exc}")
    return False


def publish_to_social_media(
    *,
    title: str,
    description: str,
    post_url: str,
    image_url: str,
    category: str,
    labels: list[str] | None = None,
    today_x_count: int = 0,
    image_path: str = "",
) -> dict[str, bool]:
    """Share a newly published Blogger post to configured social channels (best-effort)."""
    if not post_url:
        return {}
    tags = _hashtags(category, labels)
    return {
        "facebook": _post_facebook(title, description, post_url, tags),
        "instagram": _post_instagram(title, description, post_url, image_url, tags),
        "x": _post_x(title, post_url, tags, today_x_count, image_path=image_path, image_url=image_url),
        "telegram": _post_telegram(title, description, post_url, tags),
        "whatsapp": _post_whatsapp(title, description, post_url, tags),
        "reddit": _post_reddit(title, description, post_url, tags),
        "tumblr": _post_tumblr(title, description, post_url, tags),
        "threads": _post_threads(title, description, post_url, image_url, tags),
    }
