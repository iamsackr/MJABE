"""Fetch official, source-backed Tweet and YouTube video embeds for articles."""

import os
import re
import urllib.parse
import requests

from .gemini_client import _discover_text_models, get_api_key

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

# Official verified brand/company X handles & display names
_OFFICIAL_ACCOUNTS = {
    "openai": ("OpenAI", "OpenAI"),
    "chatgpt": ("OpenAI", "OpenAI"),
    "sora": ("OpenAI", "OpenAI"),
    "gemini": ("Google", "Google"),
    "google": ("Google", "Google"),
    "deepmind": ("GoogleDeepMind", "Google DeepMind"),
    "android": ("Android", "Android"),
    "pixel": ("madebygoogle", "Made by Google"),
    "youtube": ("YouTube", "YouTube"),
    "shorts": ("YouTubeCreators", "YouTube Creators"),
    "anthropic": ("AnthropicAI", "Anthropic"),
    "claude": ("AnthropicAI", "Anthropic"),
    "meta": ("Meta", "Meta"),
    "llama": ("AIatMeta", "AI at Meta"),
    "instagram": ("instagram", "Instagram"),
    "reels": ("creators", "Instagram Creators"),
    "tiktok": ("tiktok_us", "TikTok"),
    "whatsapp": ("WhatsApp", "WhatsApp"),
    "threads": ("threads", "Threads"),
    "grok": ("xai", "xAI"),
    "xai": ("xai", "xAI"),
    "deepseek": ("deepseek_ai", "DeepSeek"),
    "perplexity": ("perplexity_ai", "Perplexity AI"),
    "midjourney": ("midjourney", "Midjourney"),
    "adobe": ("Adobe", "Adobe"),
    "snapchat": ("Snapchat", "Snapchat"),
    "pinterest": ("Pinterest", "Pinterest"),
    "reddit": ("Reddit", "Reddit"),
    "discord": ("discord", "Discord"),
    "telegram": ("telegram", "Telegram"),
    "apple": ("Apple", "Apple"),
    "iphone": ("Apple", "Apple"),
    "microsoft": ("Microsoft", "Microsoft"),
    "copilot": ("Microsoft", "Microsoft"),
    "nvidia": ("nvidia", "NVIDIA"),
    "amd": ("AMD", "AMD"),
    "intel": ("intel", "Intel"),
    "samsung": ("SamsungMobile", "Samsung"),
    "oneplus": ("oneplus", "OnePlus"),
    "xiaomi": ("Xiaomi", "Xiaomi"),
    "nothing": ("nothing", "Nothing"),
    "tesla": ("Tesla", "Tesla"),
    "spacex": ("SpaceX", "SpaceX"),
    "netflix": ("netflix", "Netflix"),
    "spotify": ("Spotify", "Spotify"),
    "amazon": ("amazon", "Amazon"),
    "flipkart": ("Flipkart", "Flipkart"),
    "tata": ("TataCompanies", "Tata"),
    "tata motors": ("TataMotors", "Tata Motors"),
    "mahindra": ("MahindraRise", "Mahindra"),
    "maruti": ("Maruti_Corp", "Maruti Suzuki"),
    "hyundai": ("HyundaiIndia", "Hyundai"),
    "reliance": ("RIL_Updates", "Reliance"),
    "jio": ("reliancejio", "Jio"),
    "airtel": ("airtelindia", "Airtel"),
    "zomato": ("zomato", "Zomato"),
    "swiggy": ("Swiggy", "Swiggy"),
    "paytm": ("Paytm", "Paytm"),
    "phonepe": ("PhonePe", "PhonePe"),
    "ola": ("Olacabs", "Ola"),
    "isro": ("isro", "ISRO"),
    "rbi": ("RBI", "RBI"),
    "twitter": ("X", "X"),
}


_NEWS_DOMAINS = (
    "theverge.com", "wired.com", "9to5google.com", "9to5mac.com", "engadget.com",
    "androidauthority.com", "techcrunch.com", "searchenginejournal.com", "ppc.land",
    "mediapost.com", "socialmediaexaminer.com", "buffer.com", "reuters.com",
    "bloomberg.com", "wsj.com", "nytimes.com", "cnbc.com", "forbes.com",
    "businessinsider.com", "theguardian.com", "bbc.com", "bbc.co.uk", "cnn.com",
    "arstechnica.com", "mashable.com", "gizmodo.com", "zdnet.com", "cnet.com",
    "news.google.com", "doubleclick.net", "googletagmanager.com",
    "google-analytics.com", "schema.org", "w3.org", "facebook.com/sharer",
    "twitter.com/intent", "x.com/intent", "linkedin.com/sharing",
    "trends.google.com", "google.com/trends", "aajtak.in", "ndtv.com",
    "indiatoday.in", "timesofindia.indiatimes.com", "hindustantimes.com",
    "indianexpress.com", "livemint.com", "economictimes.indiatimes.com",
    "moneycontrol.com", "zeenews.india.com", "abplive.com", "news18.com",
    "bhaskar.com", "jagran.com", "amarujala.com", "livehindustan.com",
    "ptinews.com", "aninews.in", "ians.in", "apnews.com", "afp.com",
    "thomsonpress.com", "freepressjournal.in",
)


def _is_official_primary_url(url: str) -> bool:
    low = (url or "").lower()
    if not low.startswith("http"):
        return False
    if any(bad in low for bad in _NEWS_DOMAINS):
        return False
    if re.search(r"https?://(?:x|twitter)\.com/[A-Za-z0-9_]+/status/\d+", low):
        return True
    parsed = urllib.parse.urlparse(low)
    host = parsed.netloc.lstrip("www.")
    path = parsed.path or ""
    if host.startswith(("blog.", "newsroom.", "press.", "official.")):
        return True
    if any(seg in path for seg in ("/newsroom", "/press-release", "/press/")):
        return True
    if any(k in low for k in (
        "blog.google", "openai.com", "anthropic.com", "about.fb.com", "ai.meta.com",
        "support.google.com", "developers.", "github.com/", ".gov",
        "youtube.com/watch", "youtu.be/", "apple.com/newsroom",
        "blogs.microsoft.com", "nvidianews.", "fujifilm.com",
        "pib.gov.in", "rbi.org.in", "isro.gov.in", "sebi.gov.in",
        "uidai.gov.in", "npci.org.in", "mygov.in",
    )):
        return True
    return False


_TRUSTED_OUTLETS = {
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "afp.com": "AFP",
    "ptinews.com": "PTI",
    "aninews.in": "ANI",
    "ians.in": "IANS",
    "uniindia.com": "UNI",
    "bloomberg.com": "Bloomberg",
    "wsj.com": "The Wall Street Journal",
    "ft.com": "Financial Times",
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    "nytimes.com": "The New York Times",
    "cnbc.com": "CNBC",
    "theverge.com": "The Verge",
    "wired.com": "Wired",
    "techcrunch.com": "TechCrunch",
    "arstechnica.com": "Ars Technica",
    "9to5google.com": "9to5Google",
    "9to5mac.com": "9to5Mac",
    "engadget.com": "Engadget",
    "androidauthority.com": "Android Authority",
    "searchenginejournal.com": "Search Engine Journal",
    "socialmediaexaminer.com": "Social Media Examiner",
    "buffer.com": "Buffer",
    "aajtak.in": "Aaj Tak",
    "ndtv.com": "NDTV",
    "indiatoday.in": "India Today",
    "timesofindia.indiatimes.com": "Times of India",
    "hindustantimes.com": "Hindustan Times",
    "indianexpress.com": "The Indian Express",
    "livemint.com": "Mint",
    "economictimes.indiatimes.com": "The Economic Times",
    "moneycontrol.com": "Moneycontrol",
    "zeenews.india.com": "Zee News",
    "abplive.com": "ABP News",
    "news18.com": "News18",
    "bhaskar.com": "Dainik Bhaskar",
    "jagran.com": "Dainik Jagran",
    "amarujala.com": "Amar Ujala",
    "livehindustan.com": "Hindustan",
    "thomsonpress.com": "Thomson Press",
    "pib.gov.in": "PIB",
    "rbi.org.in": "RBI",
    "isro.gov.in": "ISRO",
}


def _trusted_outlet_label(url: str) -> str | None:
    low = (url or "").lower()
    for dom, name in _TRUSTED_OUTLETS.items():
        if dom in low:
            return name
    return None


def _outlet_label_from_url(url: str, fallback_name: str = "") -> str | None:
    low = (url or "").lower()
    if not url or any(b in low for b in ("news.google.com", "trends.google.com", "google.com/trends")):
        return None
    outlet = _trusted_outlet_label(url)
    if outlet:
        return outlet
    clean_fb = re.sub(r"\s+", " ", (fallback_name or "")).strip()
    if clean_fb and clean_fb.lower() not in ("google news", "google trends", "news", "rss", "feed"):
        return clean_fb
    domain = urllib.parse.urlparse(url).netloc.lower().replace("www.", "")
    return domain or None


_MENTIONED_AGENCIES = (
    ("PTI", r"(?:\(\s*PTI\s*\)|\bPTI\b|\bPress Trust of India\b)"),
    ("ANI", r"(?:\(\s*ANI\s*\)|\bANI\b|\bAsian News International\b)"),
    ("IANS", r"(?:\(\s*IANS\s*\)|\bIANS\b)"),
    ("Reuters", r"(?:\(\s*Reuters\s*\)|\bReuters\b)"),
    ("Associated Press", r"(?:\(\s*AP\s*\)|\bAssociated Press\b)"),
    ("AFP", r"(?:\(\s*AFP\s*\)|\bAFP\b)"),
    ("Bloomberg", r"(?:\(\s*Bloomberg\s*\)|\bBloomberg\b)"),
)


def _detect_mentioned_agencies(text: str) -> list[str]:
    if not text:
        return []
    found = []
    for name, pat in _MENTIONED_AGENCIES:
        if re.search(pat, text[:4000]):
            found.append(name)
    return found


_SKIP_LINK_SUBSTRINGS = (
    "facebook.com/sharer", "twitter.com/intent", "x.com/intent", "linkedin.com/sharing",
    "api.whatsapp.com", "wa.me/", "t.me/share", "pinterest.com/pin", "reddit.com/submit",
    "doubleclick.net", "googletagmanager.com", "google-analytics.com", "googlesyndication.com",
    "schema.org", "w3.org", "mailto:", "javascript:", "play.google.com/store",
    "apps.apple.com", "/tag/", "/tags/", "/category/", "/author/", "/topics/",
    "/subscribe", "/login", "/signup", "/privacy", "/terms", "/about", "/contact",
)


def _clean_anchor_label(raw_html_text: str, url: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw_html_text or "")
    txt = re.sub(r"\s+", " ", txt).strip(" -|:\"'")
    low = txt.lower()
    generic = {"here", "click here", "read more", "source", "link", "this", "more", "view", "post", "tweet", "video", "report"}
    if not txt or len(txt) < 3 or len(txt) > 48 or low in generic or txt.startswith("http"):
        if "x.com/" in url.lower() or "twitter.com/" in url.lower():
            m = re.search(r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/", url, re.I)
            return f"@{m.group(1)} on X" if m else "Statement on X"
        if "youtube.com/" in url.lower() or "youtu.be/" in url.lower():
            return "YouTube"
        return _outlet_label_from_url(url) or urllib.parse.urlparse(url).netloc.replace("www.", "")
    return txt


def _extract_cited_sources_from_html(html: str, source_url: str, limit: int = 3) -> list[tuple[str, str]]:
    if not html:
        return []
    src_host = urllib.parse.urlparse(source_url or "").netloc.lower().replace("www.", "")
    matches = re.findall(
        r'<a\b[^>]*href=["\'](https?://[^"\'>\s]+)["\'][^>]*>(.*?)</a>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    official_hits: list[tuple[str, str]] = []
    other_hits: list[tuple[str, str]] = []
    seen_hosts: set[str] = set()
    for raw_u, anchor_html in matches:
        u = raw_u.split("#")[0].strip()
        low = u.lower()
        if any(bad in low for bad in _SKIP_LINK_SUBSTRINGS):
            continue
        if any(low.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg", ".css", ".js")):
            continue
        host = urllib.parse.urlparse(low).netloc.replace("www.", "")
        if not host or (src_host and host == src_host and ".pdf" not in low and "/press" not in low):
            continue
        if host in seen_hosts:
            continue
        seen_hosts.add(host)
        label = _clean_anchor_label(anchor_html, u)
        if _is_official_primary_url(u):
            official_hits.append((u, label))
        elif _trusted_outlet_label(u) or ".pdf" in low or "/report" in low or "/study" in low:
            other_hits.append((u, label))
    return (official_hits + other_hits)[:limit]


def find_official_primary_source(topic: str, source_url: str = "") -> tuple[str | None, str | None]:
    """Prefer primary/cited source referenced inside the news article; fall back to the source article itself."""
    # 1. Check official or cited external source links inside the source article first
    if source_url and "news.google.com" not in source_url:
        try:
            resp = requests.get(source_url, headers=_HEADERS, timeout=12)
            if resp.status_code == 200:
                links = re.findall(r'href=["\'](https?://[^"\'>\s]+)["\']', resp.text)
                for u in links:
                    if _is_official_primary_url(u):
                        label = "Official Statement on X" if ("x.com/" in u or "twitter.com/" in u) else (_outlet_label_from_url(u) or "Official Announcement")
                        return u, label
                cited = _extract_cited_sources_from_html(resp.text, source_url, limit=1)
                if cited:
                    cu, clbl = cited[0]
                    return cu, (clbl or _outlet_label_from_url(cu) or "Primary Source")
        except Exception:
            pass

    # 2. Use Gemini Google Search grounding to find an official primary statement/tweet
    try:
        api_key = get_api_key()
        prompt = (
            f"Find the official primary source URL for this topic: {topic}. "
            "It MUST be an official company blog post, official press release, official support/docs page, "
            "government regulator notice, or official X/Twitter post from the company itself — "
            "NOT a news article (no The Verge, Wired, 9to5Google, TechCrunch, Reuters, etc.). "
            "Return ONLY the exact https:// URL, or NONE if no official primary link exists."
        )
        models = _discover_text_models(api_key) or ["gemini-flash-latest", "gemini-2.5-flash"]
        for model in models[:4]:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=20,
            )
            if r.status_code != 200:
                continue
            data = r.json()
            urls = []
            for cand in data.get("candidates") or []:
                for p in cand.get("content", {}).get("parts") or []:
                    if p.get("text"):
                        urls.extend(re.findall(r"https?://[^\s<>\"')]+", p["text"]))
                gm = cand.get("groundingMetadata") or {}
                for ch in gm.get("groundingChunks") or []:
                    u = (ch.get("web") or {}).get("uri") or ""
                    if u:
                        urls.append(u)
            for u in urls:
                u_clean = u.rstrip(".,;:)")
                if _is_official_primary_url(u_clean):
                    label = "Official Statement on X" if ("x.com/" in u_clean or "twitter.com/" in u_clean) else (_outlet_label_from_url(u_clean) or "Official Announcement")
                    print(f"[social_embeds] Found official primary source: {u_clean}")
                    return u_clean, label
    except Exception:
        pass

    # 3. Trusted third-party fallback (prefer top wire/tech publication; never Google Trends/News)
    label = _outlet_label_from_url(source_url)
    if label:
        return source_url, label
    return None, None


_EVERGREEN_TIPS_RE = re.compile(
    r"(?:\bhow\s+to\b|\btips\b|\brecipe\b|\bdiy\b|\bbenefits\b|\bhome\s+remed|"
    r"कैसे\s+बनाएं|कैसे\s+करें|नुस्खे|उपाय|फायदे|घरेलू|रेसिपी|तरीका|योगर्ट)",
    re.IGNORECASE,
)
_HARD_NEWS_RE = re.compile(
    r"(?:\blaunched\b|\bannounced\b|\bdeath\b|\baccident\b|\bpolice\b|\bcourt\b|"
    r"\bgovernment\b|\bcabinet\b|\bbudget\b|\brbi\b|\bpay\s+commission\b|"
    r"निधन|हादसा|ऐलान|सरकार|योजना|लॉन्च|आयोग|बजट|कोर्ट|पुलिस)",
    re.IGNORECASE,
)


def _is_evergreen_tips_post(topic: str, category: str = "", format_name: str = "") -> bool:
    if _HARD_NEWS_RE.search(topic or ""):
        return False
    if _EVERGREEN_TIPS_RE.search(topic or ""):
        return True
    if (category or "").strip().lower() in ("health", "lifestyle", "festival") and (format_name or "").strip().lower() in ("practical guide", "myth versus fact"):
        return True
    return False


_STRICT_POLITICAL_RE = re.compile(
    r"\b(?:bjp|congress|aap|tmc|trinamool|left\s+front|cpm|cpi|dmk|aiadmk|shiv\s+sena|ncp|rjd|jdu|election|elections|"
    r"parliament|lok\s*sabha|rajya\s*sabha|assembly|vidhan\s*sabha|minister|chief\s*minister|prime\s*minister|"
    r"cabinet|government|opposition|ruling\s+party|political|politics|legislation|bill|modi|rahul\s+gandhi|"
    r"amit\s+shah|mamata|yogi|kejriwal|supreme\s*court|high\s*court|rally|protest)\b",
    re.IGNORECASE,
)

_POLITICAL_NEWS_RE = re.compile(
    r"\b(?:bjp|congress|aap|election|elections|parliament|lok\s*sabha|rajya\s*sabha|assembly|minister|chief\s*minister|prime\s*minister|modi|rahul|supreme\s*court|political|politics|cabinet|legislation|bill|"
    r"crash|accident|arrest|protest|rally|court|verdict|hearing|summit|conference|match|trailer|award|launch\s+event)\b",
    re.IGNORECASE,
)


def _has_real_person_in_topic(topic: str) -> bool:
    try:
        from .image_gen import _detect_real_person_candidates
        return bool(_detect_real_person_candidates(topic or ""))
    except Exception:
        return False


def find_all_sources(
    topic: str,
    source_url: str = "",
    source_name: str = "",
    source_text: str = "",
    category: str = "",
    format_name: str = "",
) -> list[dict[str, str]]:
    """Return a primary source ONLY for political articles (never for non-political articles)."""
    is_political = bool(_STRICT_POLITICAL_RE.search(f"{topic or ''} {(source_text or '')[:400]}"))
    if not is_political:
        return []
    evergreen_tips = _is_evergreen_tips_post(topic, category=category, format_name=format_name)
    if evergreen_tips:
        return []

    # 1. Prefer a single official primary announcement if available, else the originating outlet
    official_u, official_lbl = find_official_primary_source(topic, source_url=source_url)
    if official_u and official_lbl:
        return [{"url": official_u.strip(), "label": re.sub(r"\s+", " ", official_lbl).strip()}]

    outlet_label = _outlet_label_from_url(source_url, fallback_name=source_name)
    if outlet_label:
        return [{"url": (source_url or "").strip(), "label": re.sub(r"\s+", " ", outlet_label).strip()}]

    # 2. Fallback to a single explicitly credited wire agency if no URL is available
    agencies = _detect_mentioned_agencies(source_text)
    if agencies:
        return [{"url": "", "label": agencies[0]}]

    return []


def _extract_from_source_page(source_url: str) -> tuple[str | None, str | None]:
    """Extract tweet URL and YouTube videoId directly cited in the source article."""
    if not source_url or "news.google.com" in source_url:
        return None, None
    try:
        resp = requests.get(source_url, headers=_HEADERS, timeout=12)
        if resp.status_code != 200:
            return None, None
        html = resp.text
        tweet_m = re.search(r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/(\d+)", html)
        tweet_url = None
        if tweet_m and tweet_m.group(1).lower() not in ("intent", "share", "home", "search"):
            tweet_url = f"https://twitter.com/{tweet_m.group(1)}/status/{tweet_m.group(2)}"

        yt_m = re.search(
            r"(?:youtube\.com/embed/|youtube-nocookie\.com/embed/|youtu\.be/)([A-Za-z0-9_-]{11})",
            html,
        )
        yt_id = yt_m.group(1) if yt_m else None
        return tweet_url, yt_id
    except Exception:
        return None, None


def _oembed_tweet(tweet_url: str) -> str | None:
    try:
        oembed = requests.get(
            "https://publish.twitter.com/oembed",
            params={"url": tweet_url, "omit_script": "false", "dnt": "true"},
            timeout=10,
        )
        if oembed.status_code == 200:
            embed_html = (oembed.json().get("html") or "").strip()
            if embed_html:
                return f'<div class="skt-embed-tweet" style="margin:24px auto;max-width:550px;">{embed_html}</div>'
    except Exception:
        pass
    return None


def _detect_official_brand(topic_query: str) -> tuple[str, str] | None:
    low = (topic_query or "").lower()
    for kw, pair in _OFFICIAL_ACCOUNTS.items():
        if re.search(rf"\b{re.escape(kw.strip())}\b", low):
            return pair
    return None


def _find_tweet_via_gemini_search(topic_query: str, handle: str | None = None) -> str | None:
    """Use Gemini Google Search grounding to find a real, verifiable X/Twitter status URL."""
    try:
        api_key = get_api_key()
    except Exception:
        return None
    target = f"from @{handle} (or an official tech/news account) " if handle else ""
    prompt = (
        f"Find one real, recent X (Twitter) post URL {target}about: {topic_query}. "
        "Return ONLY the exact https://x.com/.../status/... URL, or NONE if not found."
    )
    models = _discover_text_models(api_key) or ["gemini-flash-latest", "gemini-2.5-flash"]
    for model in models[:4]:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            text_parts = []
            for cand in data.get("candidates") or []:
                for p in cand.get("content", {}).get("parts") or []:
                    if p.get("text"):
                        text_parts.append(p["text"])
                gm = cand.get("groundingMetadata") or {}
                for ch in gm.get("groundingChunks") or []:
                    u = (ch.get("web") or {}).get("uri") or ""
                    if u:
                        text_parts.append(u)
            blob = "\n".join(text_parts)
            m = re.search(r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/(\d{10,22})", blob)
            if m and m.group(1).lower() not in ("intent", "share", "home", "search", "i"):
                return f"https://twitter.com/{m.group(1)}/status/{m.group(2)}"
        except Exception:
            continue
    return None


def find_official_tweet(topic_query: str, source_url: str = "") -> str | None:
    """Prefer tweet from the source article; else search via Gemini Google Search + oEmbed."""
    src_tweet, _ = _extract_from_source_page(source_url)
    if src_tweet:
        emb = _oembed_tweet(src_tweet)
        if emb:
            print(f"[social_embeds] Embedded Tweet from source article: {src_tweet}")
            return emb

    brand = _detect_official_brand(topic_query)
    handle = brand[0] if brand else None
    gs_tweet = _find_tweet_via_gemini_search(topic_query, handle=handle)
    if gs_tweet:
        emb = _oembed_tweet(gs_tweet)
        if emb:
            print(f"[social_embeds] Embedded Tweet via Gemini Google Search: {gs_tweet}")
            return emb

    short_kw = " ".join((topic_query or "").split()[:5])
    queries = []
    if brand:
        handle, _ = brand
        queries.append((handle, f"site:x.com/{handle}/status {short_kw}"))
    queries.append((None, f"site:x.com/*/status {short_kw}"))

    for handle, q_raw in queries:
        try:
            q = urllib.parse.quote(q_raw)
            r = requests.get(f"https://html.duckduckgo.com/html/?q={q}", headers=_HEADERS, timeout=12)
            if r.status_code != 200:
                continue
            pattern = (
                rf"https?://(?:x|twitter)\.com/{re.escape(handle)}/status/(\d+)"
                if handle
                else r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/(\d+)"
            )
            m = re.search(pattern, urllib.parse.unquote(r.text), re.IGNORECASE)
            if m:
                if handle:
                    url = f"https://twitter.com/{handle}/status/{m.group(1)}"
                else:
                    if m.group(1).lower() in ("intent", "share", "home", "search", "i"):
                        continue
                    url = f"https://twitter.com/{m.group(1)}/status/{m.group(2)}"
                emb = _oembed_tweet(url)
                if emb:
                    print(f"[social_embeds] Embedded Tweet via search: {url}")
                    return emb
        except Exception:
            pass
    return None


_YT_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over",
    "your", "what", "when", "where", "how", "why", "now", "new", "adds",
    "using", "about", "after", "more", "than", "will", "just",
}


def _youtube_video_matches_topic(vid: str, topic_query: str) -> bool:
    """Verify via YouTube oEmbed that the candidate video title is strongly related to the post title."""
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"},
            timeout=8,
        )
        if r.status_code != 200:
            return False
        title = (r.json().get("title") or "").lower()
        if not title:
            return False
        tokens = list(dict.fromkeys(
            w for w in re.findall(r"[a-z0-9]+", (topic_query or "").lower())
            if len(w) >= 3 and w not in _YT_STOPWORDS
        ))
        if not tokens:
            return True
        matches = sum(1 for t in tokens if t in title)
        required = 1 if len(tokens) <= 1 else min(3, max(2, (len(tokens) + 1) // 2))
        return matches >= required
    except Exception:
        return False


def _find_youtube_via_gemini_search(topic_query: str) -> str | None:
    """Use Gemini Google Search grounding to find a YouTube video matching the exact post title."""
    try:
        api_key = get_api_key()
    except Exception:
        return None
    prompt = (
        f"Find one real, relevant YouTube video specifically about this topic/headline: {topic_query}. "
        "Prefer an official product announcement, demo, or reputable tech coverage of this exact story. "
        "Return ONLY the exact https://www.youtube.com/watch?v=... or https://youtu.be/... URL, or NONE if not found."
    )
    models = _discover_text_models(api_key) or ["gemini-flash-latest", "gemini-2.5-flash"]
    for model in models[:4]:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            text_parts = []
            for cand in data.get("candidates") or []:
                for p in cand.get("content", {}).get("parts") or []:
                    if p.get("text"):
                        text_parts.append(p["text"])
                gm = cand.get("groundingMetadata") or {}
                for ch in gm.get("groundingChunks") or []:
                    u = (ch.get("web") or {}).get("uri") or ""
                    if u:
                        text_parts.append(u)
            blob = "\n".join(text_parts)
            ids = list(dict.fromkeys(re.findall(
                r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{11})",
                blob,
            )))
            for vid in ids[:4]:
                if _youtube_video_matches_topic(vid, topic_query):
                    return vid
        except Exception:
            continue
    return None


def find_official_youtube_id(topic_query: str, source_url: str = "") -> str | None:
    """Prefer relevant YouTube video from source article; else search and verify title relevance."""
    _, src_yt = _extract_from_source_page(source_url)
    if src_yt and _youtube_video_matches_topic(src_yt, topic_query):
        print(f"[social_embeds] Using relevant YouTube video from source article: {src_yt}")
        return src_yt

    gs_vid = _find_youtube_via_gemini_search(topic_query)
    if gs_vid:
        print(f"[social_embeds] Found relevant YouTube video via Gemini Google Search: {gs_vid}")
        return gs_vid

    brand = _detect_official_brand(topic_query)
    search_term = f"{brand[1]} {topic_query}" if brand else topic_query
    q = urllib.parse.quote(search_term)
    try:
        resp = requests.get(
            f"https://www.youtube.com/results?search_query={q}",
            headers=_HEADERS,
            cookies={"CONSENT": "YES+cb"},
            timeout=15,
        )
        if resp.status_code == 200:
            ids = list(dict.fromkeys(re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', resp.text)))
            for vid in ids[:5]:
                if _youtube_video_matches_topic(vid, topic_query):
                    print(f"[social_embeds] Found relevant YouTube video via search: {vid}")
                    return vid
    except Exception:
        pass

    # Fallback: DuckDuckGo site:youtube.com/watch (useful when datacenter IPs hit YouTube walls)
    try:
        ddg_q = urllib.parse.quote(f"site:youtube.com/watch {search_term}")
        r = requests.get(f"https://html.duckduckgo.com/html/?q={ddg_q}", headers=_HEADERS, timeout=12)
        if r.status_code == 200:
            ids = list(dict.fromkeys(re.findall(r"youtube\.com/watch\?v=([A-Za-z0-9_-]{11})", urllib.parse.unquote(r.text))))
            for vid in ids[:5]:
                if _youtube_video_matches_topic(vid, topic_query):
                    print(f"[social_embeds] Found relevant YouTube video via DDG fallback: {vid}")
                    return vid
    except Exception:
        pass
    return None


def _build_youtube_embed_html(vid: str) -> str:
    return (
        '<div class="skt-embed-video" style="margin:26px 0;">'
        '<div style="position:relative;padding-bottom:56.25%;height:0;overflow:hidden;border-radius:12px;border:1px solid #e2e8f0;">'
        f'<iframe src="https://www.youtube.com/embed/{vid}" title="Official Related Video" '
        'style="position:absolute;top:0;left:0;width:100%;height:100%;border:0;" '
        'loading="lazy" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>'
        '</div></div>'
    )


def build_social_embeds_html(topic_query: str, source_url: str = "") -> str:
    """Return official, source-backed Tweet and/or YouTube embed."""
    blocks = []
    tweet_html = find_official_tweet(topic_query, source_url=source_url)
    if tweet_html:
        blocks.append(tweet_html)

    vid = find_official_youtube_id(topic_query, source_url=source_url)
    if vid:
        blocks.append(_build_youtube_embed_html(vid))
    return "\n".join(blocks)


def _pick_section_slot(sections: list[str], keywords: tuple[str, ...], default_idx: int, avoid_idx: int = -1) -> int:
    """Pick the best <h2> boundary index matching keywords while avoiding another embed's slot."""
    best_idx = -1
    best_score = 0
    for idx, text in enumerate(sections):
        if idx == avoid_idx or idx == 0:
            continue
        low = re.sub(r"<[^>]+>", " ", text).lower()
        if "frequently asked questions" in low or "faq" in low[:40]:
            continue
        score = sum(1 for kw in keywords if kw in low)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx != -1:
        return best_idx
    if default_idx != avoid_idx and 0 < default_idx < len(sections):
        return default_idx
    for idx in range(1, len(sections)):
        if idx != avoid_idx:
            return idx
    return -1


def inject_embeds_into_html(body_html: str, topic_query: str, source_url: str = "") -> str:
    """Place official X/Twitter post and YouTube video separately in relevant sections."""
    tweet_html = find_official_tweet(topic_query, source_url=source_url)
    vid = find_official_youtube_id(topic_query, source_url=source_url)
    video_html = _build_youtube_embed_html(vid) if vid else None

    if not tweet_html and not video_html:
        return body_html

    h2_matches = list(re.finditer(r"<h2\b", body_html, flags=re.IGNORECASE))
    if len(h2_matches) >= 3:
        # Build list of section slices ending at each <h2>
        bounds = [m.start() for m in h2_matches]
        sections = [body_html[:bounds[0]]]
        for i in range(len(bounds)):
            end = bounds[i + 1] if i + 1 < len(bounds) else len(body_html)
            sections.append(body_html[bounds[i]:end])

        tweet_slot = -1
        video_slot = -1
        if tweet_html:
            tweet_slot = _pick_section_slot(
                sections,
                ("announced", "statement", "post", "twitter", "x ", "said", "shared", "ceo", "company", "update"),
                default_idx=1,
            )
        if video_html:
            video_slot = _pick_section_slot(
                sections,
                ("video", "demo", "watch", "how ", "works", "feature", "shorts", "reels", "guide", "steps", "example"),
                default_idx=min(3, len(sections) - 1),
                avoid_idx=tweet_slot,
            )

        # Insert from end to start so string offsets stay valid
        insertions = []
        if tweet_html and 0 < tweet_slot < len(bounds):
            insertions.append((bounds[tweet_slot], tweet_html))
        elif tweet_html:
            insertions.append((bounds[0], tweet_html))

        if video_html and 0 < video_slot < len(bounds):
            insertions.append((bounds[video_slot], video_html))
        elif video_html:
            # Place before trailing Source: paragraph if present, else at end
            src_m = re.search(r"(?is)<p[^>]*>\s*(?:<strong>)?\s*source\s*:", body_html)
            pos = src_m.start() if src_m else len(body_html)
            insertions.append((pos, video_html))

        out = body_html
        for pos, block in sorted(insertions, key=lambda x: x[0], reverse=True):
            out = out[:pos] + block + "\n" + out[pos:]
        return out

    # Fallback for short articles with fewer than 3 <h2> tags: separate by paragraphs
    out = body_html
    if tweet_html:
        p_ends = [m.end() for m in re.finditer(r"</p>", out, flags=re.IGNORECASE)]
        if len(p_ends) >= 2:
            pos = p_ends[1]
            out = out[:pos] + "\n" + tweet_html + out[pos:]
        else:
            out = out + "\n" + tweet_html
    if video_html:
        src_m = re.search(r"(?is)<p[^>]*>\s*(?:<strong>)?\s*source\s*:", out)
        pos = src_m.start() if src_m else len(out)
        out = out[:pos] + video_html + "\n" + out[pos:]
    return out
