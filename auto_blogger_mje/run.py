"""Main orchestrator: Trend -> Source-Grounded Writer -> Quality Gate -> 1200x675 Image -> Publish."""

import argparse
import datetime as dt
import html
import json
import os
import sys
from pathlib import Path

from .blogger_client import get_access_token, get_recent_post_titles, publish_post
from .config import DISCOVER_IMAGE_HEIGHT, DISCOVER_IMAGE_WIDTH, MENU_CATEGORIES
from .image_gen import build_public_image_url, generate_discover_image, slugify
from .gemini_client import LLMProvidersExhausted, print_ai_summary, providers_degraded
from .fcm_push import send_fcm_push
from .indexer import submit_for_indexing
from .quality_gate import evaluate as evaluate_quality
from .social_embeds import inject_embeds_into_html
from .social_poster import publish_to_social_media
from .trends import collect_candidates, pick_best_discover_topic
from .writer import TopicSkipped, build_seo_slug, rewrite_to_pass_gate, write_humanized_article

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_HISTORY_FILE = _PKG_DIR / "published_history.json"
_CHECKPOINT_FILE = _PKG_DIR / "pending_checkpoint.json"
_QUALITY_QUEUE_FILE = _PKG_DIR / "pending_quality.json"
_IMAGES_DIR = _PKG_DIR / "images"
_PUBLISHED_THIS_RUN = False


def _load_history() -> dict:
    if _HISTORY_FILE.is_file():
        try:
            return json.loads(_HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"posts": []}


def _save_history(history: dict) -> None:
    history["posts"] = history.get("posts", [])[-300:]
    _HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


def _load_checkpoint() -> dict | None:
    if _CHECKPOINT_FILE.is_file():
        try:
            data = json.loads(_CHECKPOINT_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("article") and data.get("plan"):
                return data
        except Exception:
            pass
    return None


def _save_checkpoint(data: dict) -> None:
    data = {**data, "saved_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    _CHECKPOINT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _clear_checkpoint() -> None:
    if _CHECKPOINT_FILE.is_file():
        try:
            _CHECKPOINT_FILE.unlink()
        except Exception:
            pass


def _load_quality_queue() -> list:
    """Articles that failed the quality gate but must not be lost.

    Separate from the publish checkpoint so a queued article never blocks
    fresh topics and is never overwritten when another article publishes.
    """
    if _QUALITY_QUEUE_FILE.is_file():
        try:
            data = json.loads(_QUALITY_QUEUE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [q for q in data if isinstance(q, dict) and q.get("article") and q.get("plan")]
        except Exception:
            pass
    return []


def _save_quality_queue(queue: list) -> None:
    _QUALITY_QUEUE_FILE.write_text(json.dumps(queue[-3:], indent=2), encoding="utf-8")


def _enqueue_quality(plan: dict, article: dict, reasons: list) -> None:
    queue = _load_quality_queue()
    fp = plan.get("fingerprint")
    url = (plan.get("source_url") or "").strip()
    if any(
        q.get("plan", {}).get("fingerprint") == fp
        or (url and (q.get("plan", {}).get("source_url") or "").strip() == url)
        for q in queue
    ):
        print("[run] Same story already in quality queue; not queueing twice.")
        return
    queue.append({
        "plan": plan,
        "article": article,
        "reasons": reasons,
        "attempts": 0,
        "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    _save_quality_queue(queue)
    print(f"[run] Saved to quality queue ({len(queue[-3:])} pending); will retry next runs, fresh topics not blocked.")


def _finalize_and_publish(
    chosen_plan: dict,
    chosen_article: dict,
    history: dict,
    dry_run: bool = False,
    slug: str = "",
    rel_img: str = "",
    attempts: int = 0,
    embeds_done: bool = False,
) -> dict:
    """Inject embeds (if needed), generate Full HD image (if needed), checkpoint, and publish."""
    global _PUBLISHED_THIS_RUN
    title = chosen_article["title"].strip()
    if not embeds_done:
        embed_query = title or chosen_plan.get("topic") or chosen_plan.get("primary_keyword") or ""
        chosen_article["html_body"] = inject_embeds_into_html(
            chosen_article["html_body"],
            embed_query,
            source_url=chosen_plan.get("source_url", ""),
        )
    seo_slug = chosen_article.get("slug") or build_seo_slug(
        chosen_article, chosen_plan, chosen_plan.get("source_url", "")
    )
    if not slug:
        slug = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M')}-{slugify(seo_slug)}"

    if not dry_run:
        _save_checkpoint(
            {
                "stage": "imaged" if rel_img else "written",
                "plan": chosen_plan,
                "article": chosen_article,
                "slug": slug,
                "rel_img": rel_img,
                "attempts": attempts,
            }
        )

    img_path = (_REPO_ROOT / rel_img) if rel_img else None
    if (not img_path or not img_path.is_file()) and attempts > 0:
        print("[run] Image-only retry: article is unchanged, only the image is regenerated.")
    if not img_path or not img_path.is_file():
        print(f"[run] Generating {DISCOVER_IMAGE_WIDTH}x{DISCOVER_IMAGE_HEIGHT} Google Discover image...")
        img_bytes_path = None
        for img_attempt in range(1, 4):
            try:
                img_bytes_path = generate_discover_image(
                    chosen_article.get("image_prompt") or title,
                    slug=slug,
                    platform=chosen_plan.get("platform", "general"),
                    out_dir=_IMAGES_DIR,
                    title=title,
                    source_url=chosen_plan.get("source_url") or "",
                    category=chosen_plan.get("category") or "",
                )
                break
            except Exception as img_exc:
                print(f"[run] Image generation attempt {img_attempt}/3 failed: {img_exc}")
                if img_attempt < 3:
                    import time as _t
                    _t.sleep(3 * img_attempt)
        if not img_bytes_path:
            raise RuntimeError("Image generation failed after 3 retries; refusing to publish without a valid image.")
        img_path = img_bytes_path
        rel_img = img_path.relative_to(_REPO_ROOT).as_posix()
        if not dry_run:
            _save_checkpoint(
                {
                    "stage": "imaged",
                    "plan": chosen_plan,
                    "article": chosen_article,
                    "slug": slug,
                    "rel_img": rel_img,
                    "attempts": attempts,
                }
            )

    public_img_url = build_public_image_url(rel_img)
    if not dry_run and os.environ.get("GITHUB_ACTIONS") == "true":
        import subprocess as _sp
        try:
            _sp.run(["git", "config", "user.name", "github-actions[bot]"], cwd=str(_REPO_ROOT), check=False)
            _sp.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], cwd=str(_REPO_ROOT), check=False)
            _sp.run(["git", "add", rel_img], cwd=str(_REPO_ROOT), check=False)
            diff_res = _sp.run(["git", "diff", "--cached", "--quiet"], cwd=str(_REPO_ROOT))
            if diff_res.returncode != 0:
                _sp.run(["git", "commit", "-m", f"chore: upload image {slug}"], cwd=str(_REPO_ROOT), check=False)
                _sp.run(["git", "pull", "--rebase", "--autostash", "origin", "main"], cwd=str(_REPO_ROOT), check=False)
                _sp.run(["git", "push", "origin", "main"], cwd=str(_REPO_ROOT), check=False)
                print(f"[run] Pushed image to GitHub before publishing: {rel_img}")
        except Exception as git_exc:
            print(f"[run] Pre-publish image push warning: {git_exc}")

    final_html = _wrap_post_html(
        image_url=public_img_url if not dry_run else img_path.name,
        image_alt=chosen_article.get("image_alt") or title,
        image_title=title,
        search_desc=chosen_article.get("search_description") or "",
        body_html=chosen_article["html_body"],
    )

    if dry_run:
        preview_dir = _PKG_DIR / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_html = preview_dir / f"{slug}.html"
        preview_html.write_text(
            f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
            f"<body style='max-width:780px;margin:40px auto;font-family:system-ui,sans-serif;line-height:1.7;'>"
            f"<h1>{html.escape(title)}</h1>{final_html}</body></html>",
            encoding="utf-8",
        )
        print(f"[dry-run] Saved preview HTML: {preview_html}")
        print(f"[dry-run] Saved {DISCOVER_IMAGE_WIDTH}x{DISCOVER_IMAGE_HEIGHT} image: {img_path}")
        return {}

    raw_cat = (chosen_plan.get("category") or "").strip()
    matched_cat = next((c for c in MENU_CATEGORIES if c.lower() == raw_cat.lower()), "Finance")
    menu_cat_set = {c.lower() for c in MENU_CATEGORIES}
    post_labels = ["Blog", matched_cat]
    for lbl in chosen_plan.get("labels") or []:
        clean = (lbl or "").strip()
        if clean and clean.lower() not in menu_cat_set and clean not in post_labels and len(post_labels) < 4:
            post_labels.append(clean)

    print(f"[run] Publishing to Blogger (category={matched_cat}, labels={post_labels})...")
    import time as _time
    result = None
    last_pub_err = None
    for pub_try in range(1, 6):
        try:
            result = publish_post(
                title=title,
                html_content=final_html,
                labels=post_labels,
                is_draft=False,
                permalink_slug=seo_slug,
            )
            break
        except Exception as pub_exc:
            last_pub_err = pub_exc
            print(f"[run] Blogger publish attempt {pub_try}/5 failed: {pub_exc}")
            if pub_try < 5:
                _time.sleep(5 * pub_try)
    if not result:
        raise RuntimeError(f"Blogger publish failed after 5 attempts: {last_pub_err}")
    print(f"[run] Published! URL: {result.get('url')}")
    _PUBLISHED_THIS_RUN = True
    post_url = result.get("url", "")
    submit_for_indexing(post_url)
    send_fcm_push(title=title, post_url=post_url, image_url=public_img_url, body=chosen_article.get('meta_description', ''))

    today_prefix = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    today_x_count = sum(
        1 for p in history.get("posts", [])
        if p.get("x_shared") and str(p.get("published_at", "")).startswith(today_prefix)
    )
    history.setdefault("posts", []).append(
        {
            "published_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "title": title,
            "category": matched_cat,
            "source_title": chosen_plan.get("source_title", ""),
            "source_url": chosen_plan.get("source_url", ""),
            "fingerprint": chosen_plan.get("fingerprint", ""),
            "url": post_url,
            "image": rel_img,
            "format": chosen_article.get("format_used", ""),
            "summary_label": chosen_article.get("summary_label", ""),
            "x_shared": False,
            "telegram_shared": False,
            "whatsapp_shared": False,
            "reddit_shared": False,
            "tumblr_shared": False,
            "threads_shared": False,
        }
    )
    _save_history(history)
    _clear_checkpoint()

    social_results = publish_to_social_media(
        title=title,
        description=chosen_article.get("search_description") or "",
        post_url=post_url,
        image_url=public_img_url,
        category=matched_cat,
        labels=post_labels,
        today_x_count=today_x_count,
        image_path=str(img_path),
    )
    last = history["posts"][-1]
    last["x_shared"] = bool(social_results.get("x"))
    last["telegram_shared"] = bool(social_results.get("telegram"))
    last["whatsapp_shared"] = bool(social_results.get("whatsapp"))
    last["reddit_shared"] = bool(social_results.get("reddit"))
    last["tumblr_shared"] = bool(social_results.get("tumblr"))
    last["threads_shared"] = bool(social_results.get("threads"))
    _save_history(history)
    return result


def _clean_alt_text(raw_alt: str, fallback_title: str) -> str:
    """Ensure image alt text is post-relevant SEO copy, never an AI image prompt."""
    import re as _re
    alt = (raw_alt or "").strip()
    prompt_junk = (
        "editorial photography", "studio lighting", "shallow depth of field",
        "photorealistic", "8k", "16:9", "wired", "the verge", "no watermarks",
        "garbled", "widescreen", "magazine cover",
    )
    if not alt or any(j in alt.lower() for j in prompt_junk) or len(alt) > 130:
        alt = fallback_title
    return _re.sub(r"\s+", " ", alt).strip()


def _wrap_post_html(image_url: str, image_alt: str, image_title: str, search_desc: str, body_html: str) -> str:
    clean_alt = _clean_alt_text(image_alt, image_title)
    safe_alt = html.escape(clean_alt or "Social media creator update", quote=True)
    safe_title = html.escape((image_title or clean_alt or "Social Kit Tools").strip(), quote=True)
    safe_url = html.escape(image_url, quote=True)
    safe_desc = html.escape(search_desc or "", quote=True)
    hero_block = (
        f'<figure class="discover-hero" style="margin:0 0 22px 0;">'
        f'<img src="{safe_url}" alt="{safe_alt}" title="{safe_title}" width="{DISCOVER_IMAGE_WIDTH}" '
        f'height="{DISCOVER_IMAGE_HEIGHT}" loading="eager" fetchpriority="high" '
        f'style="width:100%;max-width:100%;height:auto;border-radius:12px;display:block;" />'
        f"</figure>\n"
    )
    meta_comment = f"<!-- summary: {safe_desc} -->\n" if safe_desc else ""
    return f"{meta_comment}{hero_block}{body_html}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-publish trending Discover articles to Blogger.")
    parser.add_argument("--dry-run", action="store_true", help="Generate article & image locally without posting.")
    args = parser.parse_args()

    history = _load_history()
    past_posts = history.get("posts", [])
    excluded_titles = {p.get("title", "") for p in past_posts} | {p.get("source_title", "") for p in past_posts}
    excluded_hashes = {p.get("fingerprint", "") for p in past_posts if p.get("fingerprint")}
    excluded_urls = {p.get("source_url", "") for p in past_posts if p.get("source_url")}
    recent_titles = [p.get("title", "") for p in past_posts[-25:] if p.get("title")]
    # Titles that are REALLY published, before queue titles are mixed into
    # excluded_titles below. The queue check must use this set: it used
    # excluded_titles, which contains the queued article's own title, so
    # every queued article failed as "too similar to existing post: <itself>"
    # and could never publish.
    published_only_titles = set(excluded_titles)
    # A story already in the quality queue / checkpoint must not be picked
    # again as a "fresh" topic in the same run (that burned a full write +
    # rewrite + judge cycle on the Gemini teen lawsuit story).
    for _item in _load_quality_queue():
        _plan = _item.get("plan", {})
        _art = _item.get("article", {})
        for _t in (_art.get("title"), _plan.get("topic"), _plan.get("source_title")):
            if _t:
                excluded_titles.add(_t)
                recent_titles.append(_t)
        if _plan.get("fingerprint"):
            excluded_hashes.add(_plan["fingerprint"])
        if _plan.get("source_url"):
            excluded_urls.add(_plan["source_url"])
    _pending = _load_checkpoint()
    if _pending:
        _plan = _pending.get("plan", {})
        if _plan.get("fingerprint"):
            excluded_hashes.add(_plan["fingerprint"])
        if _plan.get("source_url"):
            excluded_urls.add(_plan["source_url"])

    if not args.dry_run:
        pending = _load_checkpoint()
        if pending:
            attempts = int(pending.get("attempts") or 0)
            if attempts >= 3:
                print("[run] Clearing checkpoint after 3 failed resume attempts (article too stale to keep blocking new posts).")
                _clear_checkpoint()
            else:
                p_plan = pending["plan"]
                p_article = pending["article"]
                p_title = (p_article.get("title") or "").strip()
                stage = pending.get("stage", "written")
                print(f"[run] Resuming SAME pending article first (stage={stage}, attempt {attempts + 1}/3): {p_title}")
                try:
                    _save_checkpoint({**pending, "attempts": attempts + 1})
                    if stage == "quality_failed":
                        print(f"[run] Fixing quality issues on same article: {pending.get('reasons')}")
                        p_article = rewrite_to_pass_gate(p_article, pending.get("reasons") or [], pass_no=attempts + 1)
                        verdict = evaluate_quality(p_article, published_titles=list(published_only_titles))
                        print(f"[quality_gate] Resume re-check Decision={verdict['decision']} Reasons={verdict['reasons']}")
                        if verdict["decision"] != "publish":
                            # A quality-failed article must not block fresh
                            # topics for days. Drop it and fall through to
                            # today's candidates in this same run.
                            _clear_checkpoint()
                            raise RuntimeError(f"QUALITY_DROP: {verdict['reasons']}")
                    _finalize_and_publish(
                        p_plan,
                        p_article,
                        history,
                        dry_run=False,
                        slug=pending.get("slug", ""),
                        rel_img=pending.get("rel_img", ""),
                        attempts=attempts + 1,
                        embeds_done=True,
                    )
                    print("[run] Pending article published. One post per run, stopping here.")
                    return
                except Exception as exc:
                    if str(exc).startswith("QUALITY_DROP"):
                        print("[run] Dropped quality-failed pending article; moving to fresh topics.")
                    else:
                        # Publish-stage failures keep the checkpoint so the
                        # same article is retried, not lost or duplicated.
                        raise RuntimeError(
                            f"Pending article retry failed, will retry same article next run: {exc}"
                        ) from exc

        # Quality queue: important articles that failed the gate earlier.
        # Try the oldest once; if it still fails, keep it queued (max 3
        # attempts / 24h) and move on to fresh topics in the same run.
        ist_tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
        today_ist_str = dt.datetime.now(ist_tz).strftime("%Y-%m-%d")
        all_mj_cats = (
            "India", "Finance", "Gold Silver", "Sarkari Yojana", "Jobs",
            "Education", "Auto", "Tech", "Cricket", "Entertainment",
            "Lifestyle", "Health", "Festival",
        )
        early_today_counts = {c: 0 for c in all_mj_cats}
        for _p in past_posts:
            _cn = _p.get("category")
            if _cn in early_today_counts:
                try:
                    if dt.datetime.fromisoformat((_p.get("published_at") or "").replace("Z", "+00:00")).astimezone(ist_tz).strftime("%Y-%m-%d") == today_ist_str:
                        early_today_counts[_cn] += 1
                except Exception:
                    pass
        has_zero_today = any(v == 0 for v in early_today_counts.values())

        queue = _load_quality_queue()
        if queue:
            item = queue[0]
            q_attempts = int(item.get("attempts") or 0)
            q_cat = (item.get("plan") or {}).get("category") or ""
            try:
                saved_at = dt.datetime.fromisoformat(item.get("saved_at") or "")
                age_hours = (dt.datetime.now(dt.timezone.utc) - saved_at).total_seconds() / 3600
            except Exception:
                age_hours = 0
            try:
                next_retry = dt.datetime.fromisoformat(item.get("next_retry_at") or "")
                queue_not_due = dt.datetime.now(dt.timezone.utc) < next_retry
            except Exception:
                queue_not_due = False
            if has_zero_today and q_cat and early_today_counts.get(q_cat, 0) > 0:
                print(f"[run] Deferring queued {q_cat} article so zero-post categories publish first.")
            elif queue_not_due:
                # A queued article must not eat quota on every run. It retries
                # after its backoff; fresh topics use this run instead.
                print(f"[run] Queued article backing off until {item.get('next_retry_at')}; trying fresh topics.")
            elif q_attempts >= 3 or age_hours > 24:
                print(f"[run] Removing stale queued article after {q_attempts} attempts / {age_hours:.0f}h: {item['article'].get('title')}")
                _save_quality_queue(queue[1:])
            else:
                print(f"[run] Retrying queued article (attempt {q_attempts + 1}/3): {item['article'].get('title')}")
                try:
                    q_article = item["article"]
                    if (q_article.get("title") or "").strip() in published_only_titles:
                        raise TopicSkipped("queued article already published; dropping duplicate")
                    if not (q_article.get("html_body") or "").strip():
                        # Plan-only entry saved when providers died before drafting.
                        q_article = write_humanized_article(item["plan"])
                    elif not any("judge failed" in r.lower() for r in item.get("reasons") or []):
                        q_article = rewrite_to_pass_gate(q_article, item.get("reasons") or [], pass_no=q_attempts + 1)
                    verdict = evaluate_quality(q_article, published_titles=list(published_only_titles))
                    print(f"[quality_gate] Queue re-check Decision={verdict['decision']} Reasons={verdict['reasons']}")
                    if verdict["decision"] == "publish":
                        _save_quality_queue(queue[1:])
                        _finalize_and_publish(item["plan"], q_article, history, dry_run=False)
                        print("[run] Queued article published. One post per run, stopping here.")
                        return
                    item = {**item, "article": q_article, "reasons": verdict["reasons"], "attempts": q_attempts + 1,
                            "next_retry_at": (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2)).isoformat()}
                    _save_quality_queue([item] + queue[1:] if q_attempts + 1 < 3 else queue[1:])
                    print("[run] Queued article still failing; keeping it queued and moving to fresh topics.")
                except LLMProvidersExhausted as exc:
                    item = {**item, "next_retry_at": (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()}
                    _save_quality_queue([item] + queue[1:])
                    print(f"[run] All LLM providers rate-limited ({exc}); stopping this run cleanly, queued article retries later.")
                    return
                except TopicSkipped as exc:
                    print(f"[run] Queued topic no longer usable ({exc}); dropping it, moving to fresh topics.")
                    _save_quality_queue(queue[1:])
                except Exception as exc:
                    print(f"[run] Queued article retry failed ({exc}); keeping it queued, moving to fresh topics.")

    if not args.dry_run and os.environ.get("BLOGGER_BLOG_ID") and os.environ.get("BLOGGER_REFRESH_TOKEN"):
        try:
            token = get_access_token()
            excluded_titles.update(get_recent_post_titles(os.environ["BLOGGER_BLOG_ID"], token))
        except Exception as exc:
            print(f"[run] Could not fetch recent Blogger titles (continuing with local history): {exc}")

    # Ideal category mix for Manthan Jankari (Hindi Discover).
    # Deficit-based: whichever category is furthest below its target share
    # in the last 100 published posts becomes the next target, so the real
    # published mix stays at 30/25/20/15/10 even when a fallback category
    # had to be used in an earlier run.
    category_mix = {
        "India": 6,
        "Finance": 18,
        "Tech": 16,
        "Auto": 12,
        "Cricket": 14,
        "Careers": 12,
        "Entertainment": 8,
        "Lifestyle": 6,
    }
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    today_ist = dt.datetime.now(ist).strftime("%Y-%m-%d")
    today_cats = []
    for p in past_posts:
        cat_name = p.get("category")
        if cat_name not in category_mix:
            continue
        pub_raw = p.get("published_at") or ""
        try:
            pub_ist = dt.datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone(ist).strftime("%Y-%m-%d")
            if pub_ist == today_ist:
                today_cats.append(cat_name)
        except Exception:
            pass
    today_counts = {cat: today_cats.count(cat) for cat in category_mix}

    recent_cats = [
        p.get("category") for p in past_posts if p.get("category") in category_mix
    ][-100:]
    category_counts = {cat: recent_cats.count(cat) for cat in category_mix}
    next_total = len(recent_cats) + 1
    category_order = sorted(
        category_mix,
        key=lambda cat: (
            1 if today_counts[cat] == 0 else 0,
            category_mix[cat] / 100 * next_total - category_counts[cat],
            category_mix[cat],
        ),
        reverse=True,
    )
    target_category = category_order[0]

    print("[run] Fetching live trending topics...")
    candidates = collect_candidates(
        excluded_titles=excluded_titles,
        excluded_hashes=excluded_hashes,
        excluded_urls=excluded_urls,
        target_categories=category_order[:3],
    )
    print(f"[run] Found {len(candidates)} fresh niche candidates.")

    # Prioritize direct publisher URLs so full source text is available for grounding
    candidates.sort(key=lambda c: (0 if "news.google.com" in c.url else 1, c.score), reverse=True)

    print(
        f"[run] Target category for mix: {target_category} "
        f"(today={today_counts[target_category]}, last {len(recent_cats)} posts: {category_counts})"
    )

    chosen_plan = None
    chosen_article = None
    recent_formats = [p.get("format", "") for p in past_posts[-5:] if p.get("format")]
    recent_summary_labels = [p.get("summary_label", "") for p in past_posts[-6:] if p.get("summary_label")]

    # Fallback order follows the same mix deficit: if the target category
    # has no good story, try the next most-needed category, not a random one.
    attempts_per_category = 2
    max_total_attempts = 8
    total_attempt = 0

    for cat_idx, cat in enumerate(category_order):
        if chosen_article or not candidates or total_attempt >= max_total_attempts:
            break
        print(f"[run] Searching category: {cat}")
        for cat_try in range(1, attempts_per_category + 1):
            if not candidates or total_attempt >= max_total_attempts:
                break
            total_attempt += 1
            try:
                topic_plan = pick_best_discover_topic(
                    candidates,
                    target_category=cat,
                    recent_titles=recent_titles,
                )
            except LLMProvidersExhausted as exc:
                print(f"[run] All LLM providers rate-limited during topic pick ({exc}); stopping this run cleanly.")
                return
            print(
                f"[run] Attempt {total_attempt} ({cat} {cat_try}/{attempts_per_category}): "
                f"{topic_plan.get('topic')} ({topic_plan.get('source_url', '')[:60]})"
            )
            if "trends.google.com" in (topic_plan.get("source_url") or ""):
                print("[run] Skipping Google Trends candidate: no full source article to ground on.")
                candidates = [c for c in candidates if c.fingerprint != topic_plan.get("fingerprint")]
                total_attempt -= 1
                continue
            plan_category = topic_plan.get("category") or cat
            if plan_category != cat:
                if today_counts.get(cat, 0) == 0 and today_counts.get(plan_category, 0) > 0:
                    has_more_zero_cats = any(today_counts.get(c, 0) == 0 for c in category_order[cat_idx + 1 :])
                    if has_more_zero_cats:
                        print(f"[run] Deferring {plan_category} story (already posted today) so zero-post categories get priority.")
                        total_attempt -= 1
                        break
                print(f"[run] Accepting best available story under its true category {plan_category} (target was {cat}).")

            try:
                article = write_humanized_article(topic_plan, recent_formats=recent_formats, recent_summary_labels=recent_summary_labels)
            except LLMProvidersExhausted as exc:
                # Save the chosen topic itself so an important story is not
                # lost, then stop cleanly. Crashing here made the workflow
                # retry the whole pipeline 20s later and burn more quota.
                if not args.dry_run:
                    _enqueue_quality(
                        topic_plan,
                        {"title": topic_plan.get("topic", ""), "html_body": "", "plan_only": True},
                        [f"judge failed: providers exhausted before drafting: {exc}"],
                    )
                print("[run] All LLM providers rate-limited; topic queued, stopping this run cleanly.")
                return
            except TopicSkipped as exc:
                if "older than" in str(exc).lower() and float(topic_plan.get("max_source_age_hours") or 8.0) < 24.0:
                    print(f"[run] Retrying {cat} topic with 24h freshness fallback...")
                    topic_plan["max_source_age_hours"] = 24.0
                    try:
                        article = write_humanized_article(topic_plan, recent_formats=recent_formats, recent_summary_labels=recent_summary_labels)
                    except LLMProvidersExhausted as exc:
                        if not args.dry_run:
                            _enqueue_quality(
                                topic_plan,
                                {"title": topic_plan.get("topic", ""), "html_body": "", "plan_only": True},
                                [f"judge failed: providers exhausted before drafting: {exc}"],
                            )
                        print("[run] All LLM providers rate-limited; topic queued, stopping this run cleanly.")
                        return
                    except TopicSkipped as retry_exc:
                        print(f"[run] Skipping topic: {retry_exc}")
                        candidates = [c for c in candidates if c.fingerprint != topic_plan.get("fingerprint")]
                        continue
                else:
                    print(f"[run] Skipping topic: {exc}")
                    candidates = [c for c in candidates if c.fingerprint != topic_plan.get("fingerprint")]
                    continue

            verdict = evaluate_quality(article, published_titles=list(excluded_titles))
            print(f"[quality_gate] Decision={verdict['decision']} Reasons={verdict['reasons']}")
            # Reasons a rewrite can never fix: duplicate event, no source,
            # or the judge itself is down because every LLM provider failed.
            unfixable = ("same event", "too similar", "no full source", "judge failed")
            for rw in range(1, 2):
                if verdict["decision"] == "publish":
                    break
                if any(k in " ".join(verdict["reasons"]).lower() for k in unfixable):
                    print("[run] Skipping rewrite: reason is not fixable by rewriting.")
                    break
                print(f"[run] Rewriting article (pass {rw}/1) to fix: {verdict['reasons']}")
                try:
                    article = rewrite_to_pass_gate(article, verdict["reasons"], pass_no=rw)
                except Exception as exc:
                    if not args.dry_run:
                        _enqueue_quality(topic_plan, article, verdict["reasons"])
                    print(f"[run] Rewrite failed ({exc}); article queued, stopping this run cleanly.")
                    return
                verdict = evaluate_quality(article, published_titles=list(excluded_titles))
                print(f"[quality_gate] Re-check Decision={verdict['decision']} Reasons={verdict['reasons']}")
            if any("judge failed" in r.lower() for r in verdict["reasons"]):
                # Judge down is not the article's fault. Queue it so an
                # important story is retried next run, never published
                # unchecked and never lost.
                if not args.dry_run:
                    _enqueue_quality(topic_plan, article, verdict["reasons"])
                print("[run] All LLM providers are down; stopping this run cleanly. Queued article will retry next run.")
                return

            if verdict["decision"] == "publish":
                chosen_plan = topic_plan
                chosen_article = article
                break

            # Quality gate failed after two structural rewrites. Queue the
            # article for later runs (it may be an important story) and try
            # the next candidate now. Duplicates and no-source topics are
            # not queued: rewriting can never fix those.
            reasons_low = " ".join(verdict["reasons"]).lower()
            if not args.dry_run and not any(k in reasons_low for k in ("same event", "too similar", "no full source")):
                _enqueue_quality(topic_plan, article, verdict["reasons"])
            print("[run] Dropping topic for this run after quality gate failure; trying next candidate.")
            candidates = [c for c in candidates if c.fingerprint != topic_plan.get("fingerprint")]

    if not chosen_article or not chosen_plan:
        # Exit cleanly: failing here makes the workflow retry the whole
        # pipeline immediately and burn API quota on the same candidates.
        print("[run] No candidate passed quality checks this run; nothing published. Next scheduled run will try fresh topics.")
        return

    # Humanizer runs only on the ONE article that already passed the gate,
    # not on every rejected candidate. Its output must pass the gate again;
    # if it does not, the original passed version is published instead.
    try:
        if providers_degraded():
            # Fact-check pass already did human editing; a separate
            # humanizer + re-judge costs 2 calls we do not have.
            raise RuntimeError("providers degraded, quota saved")
        from .article_humanizer import humanize_article

        humanized = humanize_article(chosen_article)
        h_html = (humanized.get("html_body") or "").strip()
        if h_html and "<p" in h_html.lower() and h_html != chosen_article.get("html_body"):
            candidate = {**chosen_article, "html_body": h_html}
            verdict = evaluate_quality(candidate, published_titles=list(excluded_titles))
            print(f"[quality_gate] Post-humanizer Decision={verdict['decision']} Reasons={verdict['reasons']}")
            if verdict["decision"] == "publish":
                chosen_article = candidate
                print("[run] Humanized version passed the gate; publishing it.")
            else:
                print("[run] Humanized version failed the gate; publishing the original passed version.")
    except Exception as exc:
        print(f"[run] Humanizer skipped; publishing gate-passed article as-is: {exc}")

    _finalize_and_publish(chosen_plan, chosen_article, history, dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        main()
    finally:
        print_ai_summary()
    if not _PUBLISHED_THIS_RUN and "--dry-run" not in sys.argv:
        # Truthful status: no post went out, so the run is NOT a success.
        # Exit 3 (not 1) tells the workflow "do not retry immediately and
        # burn quota"; the workflow still commits queue/history changes.
        print("::warning title=No post published::This run published nothing. See the quality_gate lines above for why.")
        _summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if _summary:
            with open(_summary, "a", encoding="utf-8") as _fh:
                _fh.write("## No post published this run\n\nSee the `[quality_gate]` lines in the log for the exact reasons.\n")
        sys.exit(3)
