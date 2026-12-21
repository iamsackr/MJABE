"""Audit live Blogger posts (word count, style, layout, thumbnail health), export JSON report, or revert flagged posts."""

import argparse
import json
from pathlib import Path
import re
import time
import requests

from .blogger_client import get_access_token, _BLOGGER_API, _require_env
from .writer import _place_summary_box_after_first_p

_REPORT_PATH = Path(__file__).resolve().parent / "audit_posts_report.json"

_CLICHE_RE = re.compile(
    r"\b(in today's fast-paced|ever-evolving landscape|delve into|furthermore,|moreover,|in conclusion,|it is worth noting)\b",
    re.I,
)


def _plain_word_count(html_text: str) -> int:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html_text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\bSource:\s*.*$", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return len(text.split()) if text else 0


def _dedupe_source_lines(html_text: str) -> str:
    matches = list(re.finditer(r"(?is)<p[^>]*>\s*(?:<strong>)?\s*source\s*:.*?</p>", html_text or ""))
    if len(matches) <= 1:
        return html_text
    out = html_text
    for m in reversed(matches[:-1]):
        out = out[:m.start()] + out[m.end():]
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _extract_first_img(html_text: str) -> str:
    m = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', html_text or "", re.I)
    return m.group(1).strip() if m else ""


def _check_thumbnail(img_url: str) -> tuple[bool, str]:
    if not img_url:
        return False, "missing_thumbnail"
    try:
        r = requests.get(img_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, stream=True)
        if r.status_code != 200:
            return False, f"thumbnail_http_{r.status_code}"
        ctype = (r.headers.get("content-type") or "").lower()
        if "image" not in ctype:
            return False, f"thumbnail_not_image_{ctype}"
        chunk = r.raw.read(16384)
        if len(chunk) < 2000:
            return False, "thumbnail_too_small"
        return True, "ok"
    except Exception as exc:
        return False, f"thumbnail_err_{type(exc).__name__}"


def _list_live_posts(blog_id: str, token: str) -> list[dict]:
    posts = []
    page_token = None
    while True:
        params = {
            "status": "LIVE",
            "maxResults": 50,
            "fields": "nextPageToken,items(id,title,url,published,content)",
        }
        if page_token:
            params["pageToken"] = page_token
        r = requests.get(
            f"{_BLOGGER_API}/blogs/{blog_id}/posts",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        posts.extend(data.get("items") or [])
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return posts


def _revert_post(blog_id: str, pid: str, token: str) -> None:
    r = requests.post(
        f"{_BLOGGER_API}/blogs/{blog_id}/posts/{pid}/revert",
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
    )
    if r.status_code == 429:
        time.sleep(5)
        r = requests.post(
            f"{_BLOGGER_API}/blogs/{blog_id}/posts/{pid}/revert",
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
        )
    r.raise_for_status()


def _patch_post(blog_id: str, pid: str, token: str, content: str) -> None:
    r = requests.patch(
        f"{_BLOGGER_API}/blogs/{blog_id}/posts/{pid}",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"content": content},
        timeout=30,
    )
    if r.status_code == 429:
        time.sleep(5)
        r = requests.patch(
            f"{_BLOGGER_API}/blogs/{blog_id}/posts/{pid}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"content": content},
            timeout=30,
        )
    r.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-words", type=int, default=350)
    parser.add_argument("--mode", choices=("audit", "apply_auto", "apply_report"), default="audit")
    args = parser.parse_args()

    blog_id = _require_env("BLOGGER_BLOG_ID").strip()
    token = get_access_token()

    if args.mode == "apply_report":
        if not _REPORT_PATH.is_file():
            raise RuntimeError(f"Report file not found: {_REPORT_PATH}")
        report = json.loads(_REPORT_PATH.read_text(encoding="utf-8"))
        items = report.get("posts") or []
        reverted = 0
        patched = 0
        for row in items:
            if row.get("revert"):
                _revert_post(blog_id, row["id"], token)
                print(f"[cleanup] Reverted from report: {row.get('title')}")
                reverted += 1
                time.sleep(1.2)
            elif "layout_fixable" in (row.get("issues") or []):
                r = requests.get(
                    f"{_BLOGGER_API}/blogs/{blog_id}/posts/{row['id']}",
                    headers={"Authorization": f"Bearer {token}"},
                    params={"fields": "content"},
                    timeout=30,
                )
                if r.status_code == 200:
                    orig = (r.json() or {}).get("content") or ""
                    fixed = _place_summary_box_after_first_p(_dedupe_source_lines(orig))
                    if fixed and fixed != orig:
                        _patch_post(blog_id, row["id"], token, fixed)
                        print(f"[cleanup] Patched layout from report: {row.get('title')}")
                        patched += 1
                        time.sleep(1.2)
        print(f"[cleanup] apply_report complete: reverted={reverted}, layout_patched={patched}")
        return

    posts = _list_live_posts(blog_id, token)
    print(f"[cleanup] Auditing {len(posts)} live posts (min_words={args.min_words}, mode={args.mode})...")

    audit_rows = []
    reverted = 0
    patched = 0

    for idx, post in enumerate(posts, 1):
        pid = post["id"]
        title = (post.get("title") or "").strip()
        url = post.get("url") or ""
        content = post.get("content") or ""
        wc = _plain_word_count(content)
        img_url = _extract_first_img(content)
        img_ok, img_status = _check_thumbnail(img_url)

        issues = []
        if wc < args.min_words:
            issues.append(f"thin_content_{wc}w")
        if not img_ok:
            issues.append(img_status)
        if _CLICHE_RE.search(content):
            issues.append("ai_cliche_phrase")

        fixed = _dedupe_source_lines(content)
        fixed = _place_summary_box_after_first_p(fixed)
        needs_layout_fix = fixed != content
        if needs_layout_fix:
            issues.append("layout_fixable")

        should_revert = (wc < args.min_words) or (not img_ok)
        audit_rows.append({
            "id": pid,
            "title": title,
            "url": url,
            "published": post.get("published") or "",
            "word_count": wc,
            "image_url": img_url,
            "image_status": img_status,
            "issues": issues,
            "revert": should_revert,
        })

        if args.mode == "apply_auto":
            if should_revert:
                _revert_post(blog_id, pid, token)
                print(f"[cleanup] ({idx}/{len(posts)}) Reverted ({issues}): {title}")
                reverted += 1
                time.sleep(1.2)
            elif needs_layout_fix:
                _patch_post(blog_id, pid, token, fixed)
                print(f"[cleanup] ({idx}/{len(posts)}) Patched layout ({wc}w): {title}")
                patched += 1
                time.sleep(1.2)

    flagged = [r for r in audit_rows if r["issues"]]
    _REPORT_PATH.write_text(
        json.dumps(
            {
                "total_live": len(audit_rows),
                "flagged_count": len(flagged),
                "recommended_revert_count": sum(1 for r in audit_rows if r["revert"]),
                "posts": audit_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[cleanup] Done ({args.mode}): total={len(audit_rows)}, "
        f"recommended_revert={sum(1 for r in audit_rows if r['revert'])}, "
        f"flagged={len(flagged)}, reverted={reverted}, patched={patched}"
    )


if __name__ == "__main__":
    main()
