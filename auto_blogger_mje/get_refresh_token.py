"""Get a Blogger refresh token locally (same method used for Social Kit Tools).

Run from the folder that contains the auto_blogger_mj folder:
    uv run --with requests python -m auto_blogger_mj.get_refresh_token

Before running, add this redirect URI to your OAuth client in Google Cloud:
    http://localhost:8080/callback
"""
import getpass
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

REDIRECT_URI = "http://localhost:8080/callback"
SCOPE = "https://www.googleapis.com/auth/blogger"

_result = {}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        _result["code"] = (query.get("code") or [""])[0]
        _result["error"] = (query.get("error") or [""])[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(
            b"<h2>Authorization complete!</h2>"
            b"<p>You can close this tab and return to the terminal.</p>"
        )

    def log_message(self, *args):
        pass


def main():
    print("Manthan Jankari - Blogger refresh token")
    print("Client ID aur Client Secret paste karo. Secret type karte time dikhega nahi, paste karke Enter dabana.")
    client_id = input("BLOGGER_CLIENT_ID: ").strip()
    client_secret = getpass.getpass("BLOGGER_CLIENT_SECRET: ").strip()
    if not client_id or not client_secret:
        raise SystemExit("Client ID / Secret khaali hai, dobara chalao.")

    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": REDIRECT_URI,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",
        "prompt": "consent",
    })

    server = HTTPServer(("localhost", 8080), _Handler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()

    print("Browser khul raha hai. Manthan Jankari wale Blogger Gmail se sign in karo...")
    print("Agar browser na khule to ye link khud kholo:")
    print(auth_url)
    webbrowser.open(auth_url)

    thread.join(timeout=300)
    server.server_close()

    if _result.get("error"):
        raise SystemExit(f"Authorization error: {_result['error']}")
    code = _result.get("code")
    if not code:
        raise SystemExit("Code nahi mila. Redirect URI check karo: " + REDIRECT_URI)

    resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=30,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise SystemExit(f"Token exchange failed: {data}")

    refresh = data.get("refresh_token")
    if not refresh:
        raise SystemExit(
            "Refresh token nahi mila. Google Account > Security > Third-party access me "
            "app ka access remove karke script dobara chalao."
        )

    print()
    print("=" * 60)
    print("BLOGGER_REFRESH_TOKEN:")
    print(refresh)
    print("=" * 60)
    print("Ise GitHub Secret BLOGGER_REFRESH_TOKEN me daal do. Kisi ko bhejna mat.")


if __name__ == "__main__":
    main()
