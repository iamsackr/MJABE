"""Automatic post indexing notifications (WebSub/PubSubHubbub + IndexNow)."""

import os
import requests

from .config import SITE_URL


def notify_websub(site_url: str = SITE_URL) -> None:
    """Notify Google's PubSubHubbub / WebSub hub that the blog feed updated."""
    base = site_url.rstrip("/")
    for feed in (f"{base}/feeds/posts/default", f"{base}/atom.xml"):
        try:
            resp = requests.post(
                "https://pubsubhubbub.appspot.com/",
                data={"hub.mode": "publish", "hub.url": feed},
                timeout=15,
            )
            print(f"[indexer] WebSub ping ({feed}): HTTP {resp.status_code}")
        except Exception as exc:
            print(f"[indexer] WebSub warning ({feed}): {exc}")


def notify_indexnow(post_url: str, site_url: str = SITE_URL) -> None:
    """Submit the newly published URL to IndexNow (Bing, Yandex, Copilot/AI search)."""
    key = (os.environ.get("INDEXNOW_KEY") or "").strip()
    if not key or not post_url:
        return
    base = site_url.rstrip("/")
    host = base.replace("https://", "").replace("http://", "").split("/")[0]
    key_location = (os.environ.get("INDEXNOW_KEY_LOCATION") or "").strip()
    if not key_location:
        # Blogger cannot host /.well-known/<key>.txt, so IndexNow returns 422.
        # Only submit when a real key file URL is configured.
        print("[indexer] IndexNow skipped: INDEXNOW_KEY_LOCATION not set (Blogger cannot host the key file).")
        return

    payload = {
        "host": host,
        "key": key,
        "keyLocation": key_location,
        "urlList": [post_url],
    }
    try:
        resp = requests.post("https://api.indexnow.org/indexnow", json=payload, timeout=15)
        print(f"[indexer] IndexNow submit ({post_url}): HTTP {resp.status_code}")
    except Exception as exc:
        print(f"[indexer] IndexNow warning: {exc}")


def submit_for_indexing(post_url: str) -> None:
    """Run all configured instant-indexing notifications for a new post."""
    if not post_url:
        return
    notify_websub()
    notify_indexnow(post_url)
