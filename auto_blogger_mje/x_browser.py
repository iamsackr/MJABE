"""Free X (Twitter) posting via Playwright browser automation using session cookies."""

import json
import os
import random
import time

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def has_x_browser_credentials() -> bool:
    """Return True if X browser session cookies are configured in environment."""
    if (os.environ.get("X_COOKIES_JSON") or "").strip():
        return True
    auth_token = (os.environ.get("X_AUTH_TOKEN") or "").strip()
    ct0 = (os.environ.get("X_CT0") or "").strip()
    return bool(auth_token and ct0)


def _normalize_same_site(val: str | None) -> str:
    s = (val or "").strip().lower()
    if s in ("strict",):
        return "Strict"
    if s in ("none", "no_restriction"):
        return "None"
    return "Lax"


def _load_cookies_from_env() -> list[dict]:
    """Load and normalize Playwright cookies from X_COOKIES_JSON or X_AUTH_TOKEN/X_CT0."""
    raw_json = (os.environ.get("X_COOKIES_JSON") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and "cookies" in parsed:
                parsed = parsed["cookies"]
            if not isinstance(parsed, list):
                print("[x_browser] X_COOKIES_JSON must be a JSON list of cookie objects.")
                return []
            cookies: list[dict] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                value = str(item.get("value") or "")
                domain = str(item.get("domain") or ".x.com").strip()
                if not name:
                    continue
                cookies.append(
                    {
                        "name": name,
                        "value": value,
                        "domain": domain,
                        "path": str(item.get("path") or "/"),
                        "secure": bool(item.get("secure", True)),
                        "httpOnly": bool(item.get("httpOnly", False)),
                        "sameSite": _normalize_same_site(item.get("sameSite")),
                    }
                )
            return cookies
        except Exception as exc:
            print(f"[x_browser] Failed to parse X_COOKIES_JSON: {exc}")
            return []

    auth_token = (os.environ.get("X_AUTH_TOKEN") or "").strip()
    ct0 = (os.environ.get("X_CT0") or "").strip()
    if auth_token and ct0:
        return [
            {
                "name": "auth_token",
                "value": auth_token,
                "domain": ".x.com",
                "path": "/",
                "secure": True,
                "httpOnly": True,
                "sameSite": "None",
            },
            {
                "name": "ct0",
                "value": ct0,
                "domain": ".x.com",
                "path": "/",
                "secure": True,
                "httpOnly": False,
                "sameSite": "Lax",
            },
        ]
    return []


def post_x_via_browser(tweet_text: str, image_path: str = "", image_url: str = "") -> bool:
    """Publish a post to X using headless Chromium and session cookies, attaching an image if available."""
    cookies = _load_cookies_from_env()
    if not cookies:
        return False

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[x_browser] playwright is not installed; skipping browser X post.")
        return False

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1280, "height": 800},
                user_agent=_DEFAULT_USER_AGENT,
                locale="en-US",
            )
            context.add_cookies(cookies)
            page = context.new_page()

            page.goto("https://x.com/compose/post", wait_until="domcontentloaded", timeout=35000)
            time.sleep(random.uniform(2.0, 3.5))

            if "/login" in page.url or "/i/flow/login" in page.url:
                print("[x_browser] X session cookies are expired or invalid (redirected to login).")
                browser.close()
                return False

            # Dismiss cookie/promo banners if they appear over the composer
            for dismiss_sel in (
                'button:has-text("Refuse non-essential cookies")',
                'button:has-text("Accept all cookies")',
                'button:has-text("Got it")',
                'button[data-testid="xMigrationBottomBar"] button',
            ):
                try:
                    btn = page.locator(dismiss_sel).first
                    if btn.is_visible(timeout=800):
                        btn.click(timeout=2000)
                        time.sleep(0.5)
                except Exception:
                    pass

            if "/account/access" in page.url or "challenge" in page.url:
                print(f"[x_browser] X account challenge/verification page ({page.url}); refresh X cookies in GitHub Secrets.")
                browser.close()
                return False

            textbox = page.locator('div[data-testid="tweetTextarea_0"], div[role="textbox"][contenteditable="true"]').first
            try:
                textbox.wait_for(state="visible", timeout=15000)
            except Exception:
                # Fallback: open /home and click the New Post button
                page.goto("https://x.com/home", wait_until="domcontentloaded", timeout=25000)
                time.sleep(2.0)
                if "/login" in page.url or "/i/flow/login" in page.url or "/account/access" in page.url:
                    print(f"[x_browser] X session expired or blocked ({page.url}); refresh X_AUTH_TOKEN/X_CT0 or X_COOKIES_JSON.")
                    browser.close()
                    return False
                try:
                    page.locator('a[data-testid="SideNav_NewTweet_Button"]').first.click(timeout=5000)
                except Exception:
                    pass
                textbox = page.locator('div[data-testid="tweetTextarea_0"], div[role="textbox"][contenteditable="true"]').first
                try:
                    textbox.wait_for(state="visible", timeout=15000)
                except Exception as tb_exc:
                    print(f"[x_browser] Composer not found at url={page.url} title={page.title()!r}")
                    raise tb_exc
            textbox.click(force=True)
            time.sleep(random.uniform(0.4, 0.9))

            # Use insert_text for React/Draft.js reliability with URLs and newlines
            page.keyboard.insert_text(tweet_text)
            time.sleep(random.uniform(1.0, 2.0))

            # Attach post thumbnail directly so the X post always shows the image
            temp_media_path = ""
            media_file = image_path if (image_path and os.path.isfile(image_path)) else ""
            if not media_file and image_url and image_url.startswith("http"):
                try:
                    import tempfile
                    import requests as _req
                    _r = _req.get(image_url, timeout=20)
                    if _r.status_code == 200 and len(_r.content) > 5000:
                        fd, temp_media_path = tempfile.mkstemp(suffix=".jpg")
                        with os.fdopen(fd, "wb") as _f:
                            _f.write(_r.content)
                        media_file = temp_media_path
                except Exception as dl_exc:
                    print(f"[x_browser] Could not download image for X attachment: {dl_exc}")
            if media_file:
                try:
                    file_input = page.locator('input[data-testid="fileInput"]').first
                    file_input.set_input_files(media_file)
                    page.locator('div[data-testid="attachments"]').first.wait_for(state="visible", timeout=10000)
                    time.sleep(random.uniform(1.5, 2.5))
                except Exception as media_exc:
                    print(f"[x_browser] Image attachment warning (posting with link): {media_exc}")
            if temp_media_path and os.path.isfile(temp_media_path):
                try:
                    os.remove(temp_media_path)
                except Exception:
                    pass

            post_btn = page.locator(
                'button[data-testid="tweetButton"], button[data-testid="tweetButtonInline"]'
            ).first
            post_btn.wait_for(state="visible", timeout=10000)

            if post_btn.is_disabled():
                print("[x_browser] Tweet button remained disabled; text may exceed limit or session blocked.")
                browser.close()
                return False

            clicked = False
            try:
                post_btn.click(timeout=8000)
                clicked = True
            except Exception as click_exc:
                print(f"[x_browser] Standard click intercepted ({str(click_exc).splitlines()[0]}); trying Ctrl+Enter / JS click...")
                try:
                    textbox.focus()
                    page.keyboard.press("Control+Enter")
                    time.sleep(2.0)
                    still_here = (
                        "/compose/post" in page.url
                        and page.locator('div[data-testid="tweetTextarea_0"]').count() > 0
                        and bool(page.locator('div[data-testid="tweetTextarea_0"]').first.inner_text().strip())
                    )
                    if still_here and not post_btn.is_disabled():
                        post_btn.evaluate("el => el.click()")
                    clicked = True
                except Exception:
                    post_btn.click(force=True)
                    clicked = True

            if not clicked:
                browser.close()
                return False

            # Wait for compose dialog to close or confirmation toast
            time.sleep(random.uniform(3.0, 5.0))

            still_open = page.locator('div[data-testid="tweetTextarea_0"]').count() > 0
            if still_open and "/compose/post" in page.url:
                # Check if Draft.js editor cleared (inline composer) vs stuck
                remaining = page.locator('div[data-testid="tweetTextarea_0"]').first.inner_text().strip()
                if remaining:
                    print("[x_browser] Post did not clear composer; X may have rate-limited or flagged the action.")
                    browser.close()
                    return False

            print("[x_browser] X posted via Playwright browser automation.")
            browser.close()
            return True
    except Exception as exc:
        print(f"[x_browser] Browser X post error: {exc}")
        return False
