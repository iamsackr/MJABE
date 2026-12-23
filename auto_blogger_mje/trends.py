"""Live Hindi trending topic discovery for Manthan Jankari (Google Discover India)."""

import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import List, Set
from urllib.parse import parse_qs, quote_plus, urlparse
import requests

from .config import (
    DIRECT_TECH_RSS_FEEDS,
    GOOGLE_NEWS_RSS_FEEDS,
    GOOGLE_TRENDS_RSS_FEEDS,
    MENU_CATEGORIES,
    NICHE_KEYWORDS,
    REDDIT_JSON_FEEDS,
)
from .gemini_client import _discover_text_models, extract_json, generate_text, get_api_key

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ManthanAutoBlogger/1.0; +https://en.manthanjankari.com)"
}


@dataclass
class TrendCandidate:
    title: str
    url: str
    source: str
    summary: str
    published: str
    score: int = 0

    @property
    def fingerprint(self) -> str:
        norm = re.sub(r"[^\u0900-\u097Fa-z0-9]+", " ", self.title.lower()).strip()
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


_NICHE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in NICHE_KEYWORDS) + r")\b",
    re.IGNORECASE,
)



_POLITICAL_PENALTY = re.compile(
    r"\b(?:bjp|congress|aap|tmc|sp|bsp|election|poll|mla|mp|rally|opposition|lok sabha|rajya sabha|vidhan sabha|vote|campaign|चुनाव|भाजपा|कांग्रेस|संसद|रैली|विपक्ष|विधायक|सांसद)\b",
    re.IGNORECASE,
)

def _matches_niche(text: str) -> bool:
    return bool(_NICHE_PATTERN.search(text or ""))


def _clean_html_text(raw: str) -> str:
    return re.sub(r"<[^>]+>", " ", raw or "").strip()


_POLITICS_PENALTY_RE = re.compile(
    r"(चुनाव|रैली|संसद|भाजपा|बीजेपी|कांग्रेस|सपा|विधायक|सांसद|लोकसभा|विधानसभा|मुख्यमंत्री|प्रधानमंत्री|bjp|congress|election|rally|parliament)",
    re.IGNORECASE,
)


def _politics_penalty(text: str) -> int:
    return -6 if _POLITICS_PENALTY_RE.search(text or "") else 0


def fetch_direct_tech_rss() -> List[TrendCandidate]:
    """Fetch direct publisher RSS/Atom feeds with real, crawlable article URLs."""
    items: List[TrendCandidate] = []
    atom_ns = "{http://www.w3.org/2005/Atom}"
    for feed_url in DIRECT_TECH_RSS_FEEDS:
        is_utility_first = any(h in feed_url for h in ("informalnewz.com", "timesbull.com"))
        max_items = 20 if is_utility_first else 10
        base_score = 9 if is_utility_first else 7
        try:
            resp = requests.get(feed_url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            # Standard RSS 2.0
            rss_items = root.findall("./channel/item")
            if rss_items:
                for item in rss_items[:max_items]:
                    title = (item.findtext("title") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    pub = (item.findtext("pubDate") or "").strip()
                    desc = _clean_html_text(item.findtext("description") or "")
                    if title and link:
                        items.append(
                            TrendCandidate(
                                title=title,
                                url=link,
                                source=feed_url.split("/")[2],
                                summary=desc[:400],
                                published=pub,
                                score=base_score + _politics_penalty(f"{title} {desc}"),
                            )
                        )
            else:
                # Atom feed (e.g. The Verge)
                for entry in root.findall(f"{atom_ns}entry")[:max_items]:
                    title = (entry.findtext(f"{atom_ns}title") or "").strip()
                    link_el = entry.find(f"{atom_ns}link")
                    link = link_el.attrib.get("href", "").strip() if link_el is not None else ""
                    pub = (entry.findtext(f"{atom_ns}published") or entry.findtext(f"{atom_ns}updated") or "").strip()
                    desc = _clean_html_text(entry.findtext(f"{atom_ns}summary") or entry.findtext(f"{atom_ns}content") or "")
                    if title and link:
                        items.append(
                            TrendCandidate(
                                title=title,
                                url=link,
                                source=feed_url.split("/")[2],
                                summary=desc[:400],
                                published=pub,
                                score=base_score + _politics_penalty(f"{title} {desc}"),
                            )
                        )
        except Exception as exc:
            print(f"[trends] Direct RSS warning ({feed_url}): {exc}")
    return items


def fetch_google_news_rss() -> List[TrendCandidate]:
    items: List[TrendCandidate] = []
    for feed_url in GOOGLE_NEWS_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:12]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                desc = _clean_html_text(item.findtext("description") or "")
                if title and link:
                    items.append(
                        TrendCandidate(
                            title=title,
                            url=link,
                            source="Google News",
                            summary=desc[:400],
                            published=pub,
                            score=5,
                        )
                    )
        except Exception as exc:
            print(f"[trends] Google News RSS warning ({feed_url[:50]}): {exc}")
    return items


def _unwrap_bing_news_url(link: str) -> str:
    if "bing.com/news/apiclick" in (link or ""):
        qs = parse_qs(urlparse(link).query)
        real = (qs.get("url") or [""])[0]
        if real.startswith("http"):
            return real
    return link


_CATEGORY_SEARCH_QUERIES_HI = {
    "India": "India big news today hindi OR mausam alert OR railway update",
    "Finance": "RBI UPI EPFO DA hike 8th pay commission bank rule India hindi",
    "Gold Silver": "aaj ka sona chandi bhav gold silver rate today India hindi",
    "Sarkari Yojana": "PM Kisan ladli behna awas ration card sarkari yojana hindi",
    "Jobs": "sarkari naukri railway SSC UPSC police bharti vacancy hindi",
    "Education": "board exam result admit card NEET JEE scholarship India hindi",
    "Auto": "new bike car SUV electric scooter launch India mileage hindi",
    "Tech": "5G smartphone launch Jio Airtel BSNL plan WhatsApp AI India hindi",
    "Cricket": "Team India cricket IPL match Virat Kohli Rohit Sharma hindi",
    "Entertainment": "Bollywood movie box office OTT release Netflix Prime hindi",
    "Lifestyle": "lifestyle travel home tips India hindi",
    "Health": "health tips yoga diet bimari ilaj India hindi",
    "Festival": "rashifal ekadashi purnima festival date muhurat India hindi",
}

_CATEGORY_SEARCH_QUERIES_EN = {
    "India": "India breaking policy Vande Bharat IMD weather alert",
    "Finance": "RBI UPI EPFO 8th Pay Commission income tax gold silver India",
    "Tech": "5G smartphone India Jio Airtel iPhone AI launch",
    "Auto": "Tata Mahindra Maruti SUV electric scooter launch India",
    "Cricket": "Team India cricket IPL BCCI Virat Kohli Rohit Sharma",
    "Careers": "IT hiring India TCS Infosys UPSC SSC NEET exam result",
    "Entertainment": "Bollywood OTT release Netflix Prime JioHotstar box office India",
    "Lifestyle": "health fitness sleep diet travel lifestyle trends India",
}


def _scrape_bing_news_html(q_encoded: str, mkt: str, cat: str) -> List[TrendCandidate]:
    """Fallback HTML scraper when RSS fails: fetches latest search results sorted by date and picks #1+.""" 
    out: List[TrendCandidate] = []
    search_url = f"https://www.bing.com/news/search?q={q_encoded}&qft=sortbydate%3d%221%22&mkt={mkt}"
    browser_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "hi-IN,hi;q=0.9,en-IN;q=0.8,en;q=0.7" if "en" == "hi" else "en-IN,en;q=0.9",
    }
    try:
        resp = requests.get(search_url, headers=browser_headers, timeout=20)
        resp.raise_for_status()
        now_pub = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        matches = re.findall(r'<a[^>]+class="title"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', resp.text, flags=re.I | re.S)
        for rank, (href, raw_title) in enumerate(matches[:6]):
            link = html.unescape(_unwrap_bing_news_url(href.strip()))
            title = html.unescape(_clean_html_text(raw_title))
            if title and link.startswith("http"):
                out.append(
                    TrendCandidate(
                        title=title,
                        url=link,
                        source=urlparse(link).netloc or "Bing Search",
                        summary=f"Latest {cat} search result (#{rank + 1}): {title}"[:400],
                        published=now_pub,
                        score=(11 - rank) + _politics_penalty(title),
                    )
                )
    except Exception as exc:
        print(f"[trends] Bing HTML search scrape warning ({cat}): {exc}")
    return out


def fetch_category_search_news(categories: List[str] | None = None) -> List[TrendCandidate]:
    """Search live top & latest articles for target categories via Bing News RSS, falling back to HTML scraping.""" 
    items: List[TrendCandidate] = []
    qmap = _CATEGORY_SEARCH_QUERIES_HI if "en" == "hi" else _CATEGORY_SEARCH_QUERIES_EN
    mkt = "hi-IN" if "en" == "hi" else "en-IN"
    cats = [c for c in (categories or []) if c in qmap][:3]
    if not cats:
        cats = list(qmap.keys())[:3]
    for cat in cats:
        q = quote_plus(qmap[cat])
        feed_url = f"https://www.bing.com/news/search?q={q}&format=rss&mkt={mkt}"
        cat_items: List[TrendCandidate] = []
        try:
            resp = requests.get(feed_url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for rank, item in enumerate(root.findall("./channel/item")[:10]):
                title = (item.findtext("title") or "").strip()
                raw_link = (item.findtext("link") or "").strip()
                link = _unwrap_bing_news_url(raw_link)
                pub = (item.findtext("pubDate") or "").strip()
                desc = _clean_html_text(item.findtext("description") or "")
                if title and link.startswith("http"):
                    cat_items.append(
                        TrendCandidate(
                            title=title,
                            url=link,
                            source=urlparse(link).netloc or "Bing News",
                            summary=desc[:400],
                            published=pub,
                            score=(10 if rank == 0 else 9) + _politics_penalty(f"{title} {desc}"),
                        )
                    )
        except Exception as exc:
            print(f"[trends] Category RSS search warning ({cat}): {exc}")
        if not cat_items:
            print(f"[trends] RSS empty/unavailable for {cat}; scraping Bing News search (#1 latest)...")
            cat_items = _scrape_bing_news_html(q, mkt, cat)
        items.extend(cat_items)
    return items


def fetch_google_trends_rss() -> List[TrendCandidate]:
    """Fetch Google Trends / Discover India RSS and extract real publisher article URLs.""" 
    items: List[TrendCandidate] = []
    for feed_url in GOOGLE_TRENDS_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:25]:
                trend_title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                desc = _clean_html_text(item.findtext("description") or "")
                news_items = [el for el in item.iter() if el.tag.endswith("news_item")]
                added_real = False
                for ni in news_items[:2]:
                    ni_title = ""
                    ni_url = ""
                    ni_snippet = ""
                    ni_source = ""
                    for child in ni:
                        if child.tag.endswith("news_item_title"): ni_title = (child.text or "").strip()
                        elif child.tag.endswith("news_item_url"): ni_url = (child.text or "").strip()
                        elif child.tag.endswith("news_item_snippet"): ni_snippet = _clean_html_text(child.text or "")
                        elif child.tag.endswith("news_item_source"): ni_source = (child.text or "").strip()
                    if ni_title and ni_url.startswith("http"):
                        combined = f"{trend_title} {ni_title} {ni_snippet}"
                        sc = 8 if _matches_niche(combined) else 6
                        items.append(
                            TrendCandidate(
                                title=ni_title,
                                url=ni_url,
                                source=f"Google Discover ({ni_source or 'Trends IN'})",
                                summary=(ni_snippet or desc or trend_title)[:400],
                                published=pub,
                                score=sc + _politics_penalty(combined),
                            )
                        )
                        added_real = True
                if not added_real and trend_title and _matches_niche(f"{trend_title} {desc}"):
                    link = (item.findtext("link") or "").strip()
                    items.append(
                        TrendCandidate(
                            title=trend_title,
                            url=link,
                            source="Google Trends",
                            summary=desc[:400],
                            published=pub,
                            score=2,
                        )
                    )
        except Exception as exc:
            print(f"[trends] Google Trends RSS warning ({feed_url}): {exc}")
    return items


def fetch_reddit_trends() -> List[TrendCandidate]:
    items: List[TrendCandidate] = []
    for feed_url in REDDIT_JSON_FEEDS:
        try:
            resp = requests.get(feed_url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
            for child in children[:10]:
                post = child.get("data", {})
                if post.get("stickied"):
                    continue
                title = (post.get("title") or "").strip()
                ups = int(post.get("ups") or 0)
                if not title or ups < 15:
                    continue
                items.append(
                    TrendCandidate(
                        title=title,
                        url=f"https://www.reddit.com{post.get('permalink', '')}",
                        source=f"Reddit r/{post.get('subreddit', 'social')}",
                        summary=(post.get("selftext") or "")[:350],
                        published="",
                        score=2 if ups < 100 else 4,
                    )
                )
        except Exception as exc:
            print(f"[trends] Reddit warning ({feed_url}): {exc}")
    return items


def fetch_x_trending_tech() -> List[TrendCandidate]:
    """Use Gemini Google Search grounding to find breaking tech & social media discussions on X right now."""
    items: List[TrendCandidate] = []
    try:
        api_key = get_api_key()
    except Exception:
        return items

    prompt = (
        "Find 6 breaking tech, AI, YouTube, Instagram, Facebook, X, or creator news stories "
        "that people are actively discussing on X (Twitter) and tech news in the last 1 to 2 hours. "
        "For each story, return a JSON array of objects with keys: "
        '"title", "url" (real article or official x.com post URL), "summary". '
        "Return JSON array only."
    )
    models = _discover_text_models(api_key) or ["gemini-flash-latest", "gemini-2.5-flash"]
    for model in models[:3]:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"temperature": 0.2},
                },
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            text_blob = ""
            for cand in data.get("candidates") or []:
                for p in cand.get("content", {}).get("parts") or []:
                    if p.get("text"):
                        text_blob += p["text"] + "\n"
            parsed = extract_json(text_blob)
            if isinstance(parsed, list):
                now_iso = datetime.now(timezone.utc).isoformat()
                for row in parsed[:6]:
                    t = (row.get("title") or "").strip()
                    u = (row.get("url") or "").strip()
                    s = (row.get("summary") or "").strip()
                    if t and u.startswith("http"):
                        items.append(
                            TrendCandidate(
                                title=t,
                                url=u,
                                source="X & Live Search",
                                summary=s[:400],
                                published=now_iso,
                                score=9,
                            )
                        )
            if items:
                break
        except Exception:
            continue
    return items


def _age_hours(published: str) -> float | None:
    """Return candidate age in hours, or None if timestamp is missing/unparseable."""
    raw = (published or "").strip()
    if not raw:
        return None
    dt = None
    try:
        dt = parsedate_to_datetime(raw)
    except Exception:
        pass
    if dt is None:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 3600.0)


_EVENT_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "its",
    "your", "what", "when", "where", "how", "why", "now", "new", "adds", "add",
    "using", "about", "after", "more", "than", "will", "just", "rolls", "out",
    "launches", "launch", "announces", "announced", "unveils", "brings", "gets",
    "update", "updates", "feature", "features", "users", "tool", "tools", "app",
    "can", "are", "was", "has", "have", "says", "said", "report", "reports",
}


def _content_tokens(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 3 and w not in _EVENT_STOPWORDS
    }


def _is_same_event(title_a: str, title_b: str) -> bool:
    """Return True if two headlines likely describe the same news event or topic."""
    ta = _content_tokens(title_a)
    tb = _content_tokens(title_b)
    if not ta or not tb:
        return False
    shared = ta & tb
    if len(shared) >= 3:
        return True
    overlap = len(shared) / max(1, min(len(ta), len(tb)))
    return len(shared) >= 2 and overlap >= 0.50


def collect_candidates(
    excluded_titles: Set[str],
    excluded_hashes: Set[str],
    excluded_urls: Set[str] | None = None,
    target_categories: List[str] | None = None,
) -> List[TrendCandidate]:
    """Gather, deduplicate, and filter trending candidates (prefer <=1h, max 2h, never yesterday)."""
    raw = (
        fetch_category_search_news(target_categories)
        + fetch_google_trends_rss()
        + fetch_direct_tech_rss()
        + fetch_x_trending_tech()
        + fetch_google_news_rss()
    )
    norm_excluded = {re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() for t in excluded_titles if t}
    bad_urls = {(u or "").strip().rstrip("/") for u in (excluded_urls or set()) if u}

    def _filter_by_window(max_hrs: float, allow_undated: bool = False) -> List[TrendCandidate]:
        seen_fp = set(excluded_hashes)
        out: List[TrendCandidate] = []
        for c in raw:
            age = _age_hours(c.published)
            if age is None and not allow_undated:
                continue
            if age is not None and age > max_hrs:
                continue
            clean_url = (c.url or "").strip().rstrip("/")
            if clean_url and clean_url in bad_urls:
                continue
            fp = c.fingerprint
            norm = re.sub(r"[^\u0900-\u097Fa-z0-9]+", " ", c.title.lower()).strip()
            if fp in seen_fp or norm in norm_excluded:
                continue
            if any(_is_same_event(c.title, ex) for ex in excluded_titles if ex):
                continue
            if any(_is_same_event(c.title, prev.title) for prev in out):
                continue
            seen_fp.add(fp)
            recency_bonus = 6 if (age is not None and age <= 1.0) else (3 if (age is not None and age <= 2.0) else 0)
            out.append(
                TrendCandidate(
                    title=c.title,
                    url=c.url,
                    source=c.source,
                    summary=c.summary,
                    published=c.published,
                    score=c.score + recency_bonus - (8 if _POLITICAL_PENALTY.search(f'{c.title} {c.summary}') else 0),
                )
            )
        return out

    unique = _filter_by_window(1.0, allow_undated=False)
    direct_count = sum(1 for c in unique if "news.google.com" not in c.url)
    if direct_count < 3:
        print("[trends] Fewer than 3 direct candidates within 1 hour; expanding window to 2 hours...")
        unique = _filter_by_window(2.0, allow_undated=False)
        direct_count = sum(1 for c in unique if "news.google.com" not in c.url)
    if direct_count < 3:
        print("[trends] Fewer than 3 direct candidates within 2 hours; expanding to 6 hours...")
        unique = _filter_by_window(6.0, allow_undated=True)

    # Always prefer direct crawlable publisher URLs over news.google.com wrappers
    unique.sort(key=lambda x: (0 if "news.google.com" in x.url else 1, x.score), reverse=True)
    return unique[:35]


_CATEGORY_KEYWORDS = {
    "India": ["india", "delhi", "mumbai", "parliament", "supreme court", "vande bharat", "expressway", "visa", "passport", "weather", "imd", "aqi"],
    "Finance": ["rbi", "upi", "tax", "income tax", "epfo", "pf", "8th pay", "da hike", "credit card", "gold", "silver", "ipo", "nifty", "sensex", "fd", "loan", "emi"],
    "Tech": ["5g", "smartphone", "iphone", "samsung", "oneplus", "redmi", "xiaomi", "realme", "jio", "airtel", "vi", "bsnl", "recharge", "whatsapp", "ai", "chatgpt", "gemini", "flipkart", "amazon", "cyber"],
    "Auto": ["suv", "car", "bike", "scooter", "ev", "electric", "tata", "mahindra", "maruti", "hyundai", "ola", "ather", "fastag", "challan", "mileage"],
    "Cricket": ["cricket", "ipl", "wpl", "bcci", "virat", "kohli", "rohit", "dhoni", "bumrah", "gill", "match", "playing xi"],
    "Careers": ["tcs", "infosys", "wipro", "hiring", "layoff", "upsc", "ssc", "neet", "jee", "gate", "cat", "job", "vacancy", "exam", "result", "admit card"],
    "Entertainment": ["ott", "netflix", "prime video", "jiohotstar", "box office", "bollywood", "movie", "series", "bigg boss", "actor", "actress", "kpop", "k-pop", "kdrama", "k-drama", "bts", "blackpink", "stray kids", "seventeen", "korean"],
    "Lifestyle": ["health", "fitness", "diet", "yoga", "sleep", "travel", "lifestyle", "fashion", "wellness"],
}


def _kw_in_text(kw: str, text: str) -> bool:
    if not kw or not text:
        return False
    if re.search(r"[\u0900-\u097F]", kw):
        return bool(re.search(r"(?<![\u0900-\u097F])" + re.escape(kw) + r"(?![\u0900-\u097F])", text))
    return bool(re.search(r"\b" + re.escape(kw) + r"\b", text))


def _category_match_score(c: TrendCandidate, category: str) -> int:
    kws = _CATEGORY_KEYWORDS.get(category, [])
    if not kws:
        return 0
    title = c.title.lower()
    rest = f"{c.summary} {c.source}".lower()
    return sum(3 for kw in kws if _kw_in_text(kw, title)) + sum(1 for kw in kws if _kw_in_text(kw, rest))


def pick_best_discover_topic(
    candidates: List[TrendCandidate],
    target_category: str = "",
    recent_titles: List[str] | None = None,
) -> dict:
    """Use Gemini to pick the single best trending topic for Google Discover & Search."""
    if not candidates:
        raise RuntimeError("No fresh trending candidates found across RSS/Reddit feeds.")

    direct_pool = [c for c in candidates if "news.google.com" not in c.url]
    pool = direct_pool if len(direct_pool) >= 3 else list(candidates)
    category_fallback = False
    if target_category:
        # Hard filter: when enough stories genuinely fit the target
        # category, the editor may only choose among those. Sorting alone
        # let it keep picking the best overall story from another category,
        # and the caller then threw that best article away.
        matches = [c for c in pool if _category_match_score(c, target_category) >= 3]
        if len(matches) >= 3:
            pool = matches
        else:
            category_fallback = True
        pool.sort(
            key=lambda c: (
                _category_match_score(c, target_category) > 0,
                0 if "news.google.com" in c.url else 1,
                _category_match_score(c, target_category),
                c.score,
            ),
            reverse=True,
        )
    else:
        pool.sort(key=lambda c: (0 if "news.google.com" in c.url else 1, c.score), reverse=True)
    pool = pool[:30]

    formatted = "\n".join(
        f"{idx + 1}. [{c.source}] {c.title} — {c.summary[:180]}"
        for idx, c in enumerate(pool)
    )

    categories_list = ", ".join(f'"{c}"' for c in MENU_CATEGORIES)
    if target_category and not category_fallback:
        cat_hint = (
            f'\nMANDATORY CATEGORY: Every story below was pre-filtered to fit "{target_category}". '
            f'Pick the best one and set "category" to exactly "{target_category}".\n'
        )
    elif target_category:
        cat_hint = (
            f'\nCATEGORY NOTE: Too few stories genuinely fit "{target_category}" right now. '
            f'Pick the single best story overall and assign its TRUE category from {categories_list}. '
            f'NEVER force a story into a category it does not belong to.\n'
        )
    else:
        cat_hint = ""
    recent_block = ""
    if recent_titles:
        recent_lines = "\n".join(f"- {t}" for t in recent_titles[-25:] if t)
        recent_block = (
            "\nALREADY PUBLISHED TOPICS (STRICTLY DO NOT pick any story about these same events, "
            "announcements, or products — every post must be a completely different event):\n"
            f"{recent_lines}\n"
        )
    prompt = f"""You are the Managing Editor for Manthan Jankari English (en.manthanjankari.com), an English Google Discover website for Indian readers, covering India, Finance, Tech, Auto, Cricket, Careers, Entertainment, and Lifestyle.

Below are live trending topics right now:
{formatted}
{cat_hint}{recent_block}
Pick the ONE topic with the highest potential to go viral on Google Discover AND rank in Google Search today.
Optimize for what actually drives high Discover CTR across Indian audiences while staying 100% Google AdSense & Discover policy-safe:
- Money, Career, Sarkari Yojana, Jobs & Finance: clear rupees/payouts, deadlines, direct benefit, or major policy shifts.
- Sports, Cricket & Politics: high-stakes rivalries, big records, or major turning points.
- Entertainment & Celebrities: high-curiosity reactions, viral moments, glamour/red-carpet appearances, or major releases.
- Lifestyle, Beauty & Health: aspirational, practical, high-interest wellness or beauty trends.
Prefer stories with a named public figure, clear numbers/dates, or a strong curiosity hook over dry routine press releases.
STRICTLY AVOID minor local petty crime, obscure district-level incidents, or low-impact filler stories—pick only the biggest, most widely relevant story of the day in the target category.

Return valid JSON only with these exact keys:
{{
  "chosen_index": 1,
  "topic": "Clear, specific topic summary",
  "category": "EXACTLY ONE OF: {categories_list}",
  "platform": "general",
  "discover_angle": "Why readers on Google Discover will click this right now (specific hook, not clickbait)",
  "primary_keyword": "main SEO search phrase",
  "secondary_keywords": ["kw1", "kw2", "kw3", "kw4"],
  "labels": ["Exact Category Name", "Specific Subtag 1", "Specific Subtag 2"],
  "key_facts": ["fact 1 from the trend", "fact 2", "fact 3"]
}}"""

    raw = generate_text(
        prompt,
        temperature=0.4,
        response_mime_type="application/json",
    )
    choice = extract_json(raw)
    idx = max(0, min(len(pool) - 1, int(choice.get("chosen_index", 1)) - 1))
    picked = pool[idx]
    choice["source_title"] = picked.title
    choice["source_url"] = picked.url
    choice["fingerprint"] = picked.fingerprint
    choice["category_fallback"] = category_fallback
    llm_cat = (choice.get("category") or "").strip()
    if target_category and not category_fallback:
        if llm_cat in MENU_CATEGORIES and llm_cat != target_category and _category_match_score(picked, llm_cat) > _category_match_score(picked, target_category):
            choice["category"] = llm_cat
        else:
            choice["category"] = target_category

    # Guard against mismatched category labels
    if (choice.get("category") or "").strip() not in MENU_CATEGORIES:
        best = max(MENU_CATEGORIES, key=lambda c: _category_match_score(picked, c))
        choice["category"] = best if _category_match_score(picked, best) > 0 else "Finance"
    return choice
