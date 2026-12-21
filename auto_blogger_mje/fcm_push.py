"""Send free unlimited FCM HTTP v1 web push notifications to subscribed browsers."""

import json
import os
import requests

_DEFAULT_DB_URL = "https://manthan-jankari-46c54-default-rtdb.asia-southeast1.firebasedatabase.app"


def send_fcm_push(title: str, post_url: str, image_url: str = "", body: str = "") -> None:
    """Broadcast a web push notification to all saved fcm_tokens (and topic 'all_news')."""
    raw_sa = (os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON") or "").strip()
    if not raw_sa or not post_url:
        return
    try:
        from google.oauth2 import service_account
        from google.auth.transport.requests import Request as GoogleAuthRequest

        sa_info = json.loads(raw_sa)
        project_id = (sa_info.get("project_id") or "").strip()
        if not project_id:
            print("[fcm_push] Missing project_id in FIREBASE_SERVICE_ACCOUNT_JSON.")
            return

        creds = service_account.Credentials.from_service_account_info(
            sa_info,
            scopes=[
                "https://www.googleapis.com/auth/firebase.messaging",
                "https://www.googleapis.com/auth/firebase.database",
                "https://www.googleapis.com/auth/userinfo.email",
            ],
        )
        creds.refresh(GoogleAuthRequest())
        auth_headers = {
            "Authorization": f"Bearer {creds.token}",
            "Content-Type": "application/json",
        }
        endpoint = f"https://fcm.googleapis.com/v1/projects/{project_id}/messages:send"
        notif_title = (title or "Manthan Jankari")[:100]
        notif_body = (body or "Read the latest breaking update on Manthan Jankari English").strip()[:160]

        def _build_msg(target_key: str, target_val: str) -> dict:
            return {
                "message": {
                    target_key: target_val,
                    "notification": {"title": notif_title, "body": notif_body},
                    "webpush": {
                        "fcm_options": {"link": post_url},
                        "notification": {
                            "title": notif_title,
                            "body": notif_body,
                            **({"image": image_url} if image_url else {}),
                        },
                    },
                    "data": {"url": post_url},
                }
            }

        # 1. Send to all registered browser tokens in Firebase Realtime Database
        db_url = (os.environ.get("FIREBASE_DATABASE_URL") or _DEFAULT_DB_URL).rstrip("/")
        sent_ok = 0
        try:
            tok_resp = requests.get(
                f"{db_url}/fcm_tokens.json",
                params={"access_token": creds.token},
                timeout=15,
            )
            if tok_resp.status_code == 200 and isinstance(tok_resp.json(), dict):
                tokens_map = tok_resp.json()
                for tk_key, tk_obj in tokens_map.items():
                    tok = (tk_obj or {}).get("token") if isinstance(tk_obj, dict) else None
                    if not tok:
                        continue
                    r = requests.post(endpoint, headers=auth_headers, json=_build_msg("token", tok), timeout=10)
                    if r.status_code == 200:
                        sent_ok += 1
                    elif r.status_code in (400, 404) and ("UNREGISTERED" in r.text or "NOT_FOUND" in r.text):
                        requests.delete(
                            f"{db_url}/fcm_tokens/{tk_key}.json",
                            params={"access_token": creds.token},
                            timeout=10,
                        )
                print(f"[fcm_push] Sent push to {sent_ok}/{len(tokens_map)} subscribers.")
        except Exception as db_exc:
            print(f"[fcm_push] RTDB token fetch skipped: {db_exc}")

        # 2. Also send to 'all_news' topic if any clients are subscribed
        r_topic = requests.post(endpoint, headers=auth_headers, json=_build_msg("topic", "all_news"), timeout=10)
        print(f"[fcm_push] Topic push ({project_id}): HTTP {r_topic.status_code}")
    except Exception as exc:
        print(f"[fcm_push] Warning: {exc}")
