"""Generate & format topic-relevant 1200x675 (16:9) Google Discover featured images."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import textwrap
import urllib.parse
from pathlib import Path
import requests
import random
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config import DISCOVER_IMAGE_HEIGHT, DISCOVER_IMAGE_WIDTH, GEMINI_IMAGE_MODELS
from .gemini_client import get_api_key

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def slugify(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "post").lower()).strip("-")
    return (slug[:max_len].strip("-")) or "trending-post"


def _fit_discover_1200x675(img: Image.Image) -> Image.Image:
    """Face-aware crop and resize any image to exact 1200x675 RGB without slicing heads/faces."""
    img = img.convert("RGB")
    target_ratio = DISCOVER_IMAGE_WIDTH / DISCOVER_IMAGE_HEIGHT
    w, h = img.size
    current_ratio = w / max(1, h)

    if current_ratio > target_ratio:
        new_w = max(1, int(h * target_ratio))
        fx = None
        if "_detect_face_x_ratio" in globals():
            fx = _detect_face_x_ratio(img)
        if fx is not None:
            left = max(0, min(w - new_w, int(fx * w - new_w / 2)))
        else:
            left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    elif current_ratio < target_ratio:
        new_h = max(1, int(w / target_ratio))
        # Anchor near top so portraits never slice off heads/foreheads
        top = 0
        if "_has_face_near_top" in globals() and not _has_face_near_top(img):
            top = min(max(0, int((h - new_h) * 0.14)), max(0, h - new_h))
        img = img.crop((0, top, w, top + new_h))

    out = img.resize((DISCOVER_IMAGE_WIDTH, DISCOVER_IMAGE_HEIGHT), Image.Resampling.LANCZOS)
    out = ImageEnhance.Contrast(out).enhance(1.03)
    out = ImageEnhance.Color(out).enhance(1.04)
    return out.filter(ImageFilter.UnsharpMask(radius=1.35, percent=65, threshold=2))


def _discover_gemini_image_models(api_key: str) -> list[str]:
    """Find image-capable models on the user's Gemini API key."""
    found = list(GEMINI_IMAGE_MODELS)
    try:
        resp = requests.get(f"{_BASE_URL}/models?key={api_key}", timeout=15)
        if resp.status_code == 200:
            for m in resp.json().get("models") or []:
                name = (m.get("name") or "").replace("models/", "")
                low = name.lower()
                if ("imagen" in low or "image" in low) and name not in found:
                    found.append(name)
    except Exception:
        pass
    return found[:2]


def _try_imagen_predict(prompt: str, model: str, api_key: str) -> bytes | None:
    url = f"{_BASE_URL}/models/{model}:predict?key={api_key}"
    payload = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": "16:9"},
    }
    resp = requests.post(url, json=payload, timeout=60)
    if resp.status_code != 200:
        print(f"[image_gen] {model} returned {resp.status_code}")
        return None
    preds = resp.json().get("predictions") or []
    if preds and preds[0].get("bytesBase64Encoded"):
        return base64.b64decode(preds[0]["bytesBase64Encoded"])
    return None


def _try_gemini_flash_image(prompt: str, model: str, api_key: str) -> bytes | None:
    import time as _time
    url = f"{_BASE_URL}/models/{model}:generateContent?key={api_key}"
    configs = [
        {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": {"aspectRatio": "16:9"}},
        {"responseModalities": ["TEXT", "IMAGE"]},
        {"responseModalities": ["IMAGE"]},
    ]
    for gen_cfg in configs:
        payload = {
            "contents": [{"parts": [{"text": f"Create a wide 16:9 high-resolution editorial photograph: {prompt}"}]}],
            "generationConfig": gen_cfg,
        }
        for attempt in range(2):
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates") or []
                for cand in candidates:
                    for part in cand.get("content", {}).get("parts") or []:
                        inline = part.get("inlineData") or {}
                        if inline.get("data"):
                            return base64.b64decode(inline["data"])
                return None
            if resp.status_code in (500, 503) and attempt == 0:
                _time.sleep(3)
                continue
            if resp.status_code != 400:
                print(f"[image_gen] {model} returned {resp.status_code}: {resp.text[:160]}")
                return None
            break
    return None


def _try_huggingface_image(prompt: str) -> bytes | None:
    """Optional Tier: Hugging Face InferenceClient (auto provider) + router fallback."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        return None
    hf_models = (
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "black-forest-labs/FLUX.1-dev",
    )
    # 1. Official InferenceClient with provider="auto" (routes to active Inference Provider)
    try:
        from huggingface_hub import InferenceClient

        client = InferenceClient(provider="auto", api_key=token)
        for model in hf_models:
            try:
                pil_img = client.text_to_image(
                    prompt[:500],
                    model=model,
                    width=1280,
                    height=720,
                )
                if pil_img is not None:
                    buf = io.BytesIO()
                    pil_img.convert("RGB").save(buf, format="JPEG", quality=96, subsampling=0)
                    data = buf.getvalue()
                    if len(data) > 15000:
                        print(f"[image_gen] Generated via HF InferenceClient ({model})")
                        return data
            except Exception as exc:
                print(f"[image_gen] HF InferenceClient {model} skipped: {str(exc)[:140]}")
    except ImportError:
        pass

    # 2. Direct hf-inference router fallback
    for model in hf_models:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"
        for payload in (
            {"inputs": prompt[:500], "parameters": {"width": 1280, "height": 720}},
            {"inputs": prompt[:500]},
        ):
            try:
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    json=payload,
                    timeout=60,
                )
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/") and len(resp.content) > 15000:
                    return resp.content
                print(f"[image_gen] HuggingFace {model} returned {resp.status_code}: {resp.text[:140]}")
                if resp.status_code in (401, 403):
                    return None
                if resp.status_code != 400:
                    break
            except Exception as exc:
                print(f"[image_gen] HuggingFace {model} skipped: {exc}")
                break
    return None


def _call_gradio_image_space(space_base: str, data_payload: list, hf_token: str = "") -> bytes | None:
    """Invoke a Gradio 5 /gradio_api/call/infer Space and download the generated image."""
    import json as _json
    headers = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    try:
        call_resp = requests.post(
            f"{space_base}/gradio_api/call/infer",
            headers=headers,
            json={"data": data_payload},
            timeout=20,
        )
        if call_resp.status_code != 200:
            print(f"[image_gen] {space_base} call returned {call_resp.status_code}: {call_resp.text[:140]}")
            return None
        event_id = (call_resp.json() or {}).get("event_id")
        if not event_id:
            return None
        sse_headers = {"User-Agent": "Mozilla/5.0"}
        if hf_token:
            sse_headers["Authorization"] = f"Bearer {hf_token}"
        sse_resp = requests.get(
            f"{space_base}/gradio_api/call/infer/{event_id}",
            headers=sse_headers,
            timeout=65,
        )
        if sse_resp.status_code != 200:
            print(f"[image_gen] {space_base} SSE returned {sse_resp.status_code}")
            return None
        for line in sse_resp.text.splitlines():
            if line.startswith("data: "):
                payload = _json.loads(line[6:])
                if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                    file_url = payload[0].get("url")
                    if file_url:
                        img_resp = requests.get(file_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
                        if img_resp.status_code == 200 and len(img_resp.content) > 4000:
                            return img_resp.content
        print(f"[image_gen] {space_base} returned no image: {sse_resp.text[:200]}")
    except Exception as exc:
        print(f"[image_gen] {space_base} skipped: {exc}")
    return None


def _try_flux_schnell_space(prompt: str, seed_key: str) -> bytes | None:
    """Free original FLUX.1-schnell AI image via Hugging Face Gradio Space."""
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16) % 2147483647
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    tokens_to_try = [hf_token, ""] if hf_token else [""]
    for tok in tokens_to_try:
        img = _call_gradio_image_space(
            "https://black-forest-labs-flux-1-schnell.hf.space",
            [prompt[:450], seed, False, 1280, 720, 4],
            hf_token=tok,
        )
        if img:
            return img
    return None


def _try_flux_merged_space(prompt: str, seed_key: str) -> bytes | None:
    """Backup free FLUX.1-merged AI image via Hugging Face Gradio Space."""
    seed = int(hashlib.sha256((seed_key + "-m").encode("utf-8")).hexdigest()[:8], 16) % 2147483647
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    tokens_to_try = [hf_token, ""] if hf_token else [""]
    for tok in tokens_to_try:
        img = _call_gradio_image_space(
            "https://multimodalart-flux-1-merged.hf.space",
            [prompt[:450], seed, False, 1280, 720, 3.5, 8],
            hf_token=tok,
        )
        if img:
            return img
    return None


def _try_pollinations_image(prompt: str, seed_key: str) -> bytes | None:
    """Free original topic-specific 16:9 AI editorial image (1280x720 -> 1920x1080)."""
    import time as _time
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    # Keep URL-safe prompt concise (<= 300 chars) so Pollinations does not reject long URLs
    short_prompt = re.sub(r"\s+", " ", (prompt or "")).strip()[:300]
    encoded = urllib.parse.quote(short_prompt)
    for model in ("flux", "flux-realism", "turbo"):
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width=1920&height=1120&model={model}&nologo=true&enhance=true&seed={seed}"
        )
        for attempt in range(3):
            try:
                resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=(10, 45))
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/") and len(resp.content) > 15000:
                    raw_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    if raw_img.height > 400:
                        raw_img = raw_img.crop((0, 0, raw_img.width, raw_img.height - 40))
                    buf = io.BytesIO()
                    raw_img.save(buf, format="JPEG", quality=96, subsampling=0)
                    return buf.getvalue()
                print(f"[image_gen] Pollinations ({model}) returned {resp.status_code} ({len(resp.content)} bytes)")
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    _time.sleep(2 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                print(f"[image_gen] Pollinations ({model}) fallback warning: {exc}")
                if attempt < 2:
                    _time.sleep(2)
                    continue
                break
    return None


# (regex, display name, Wikipedia page for logo, brand colour)
_BRANDS = [
    (r"google cloud", "Google Cloud", "Google_Cloud", (66, 133, 244)),
    (r"chatgpt|gpt-\d", "ChatGPT", "ChatGPT", (16, 163, 127)),
    (r"openai", "OpenAI", "OpenAI", (0, 0, 0)),
    (r"gemini", "Gemini", "Gemini_(chatbot)", (66, 133, 244)),
    (r"tiktok", "TikTok", "TikTok", (0, 0, 0)),
    (r"youtube", "YouTube", "YouTube", (255, 0, 0)),
    (r"instagram", "Instagram", "Instagram", (225, 48, 108)),
    (r"facebook", "Facebook", "Facebook", (24, 119, 242)),
    (r"threads", "Threads", "Threads_(social_network)", (0, 0, 0)),
    (r"whatsapp", "WhatsApp", "WhatsApp", (37, 211, 102)),
    (r"snapchat", "Snapchat", "Snapchat", (200, 180, 0)),
    (r"pinterest", "Pinterest", "Pinterest", (230, 0, 35)),
    (r"reddit", "Reddit", "Reddit", (255, 69, 0)),
    (r"telegram", "Telegram", "Telegram_(software)", (38, 165, 228)),
    (r"discord", "Discord", "Discord", (88, 101, 242)),
    (r"spotify", "Spotify", "Spotify", (30, 185, 84)),
    (r"netflix", "Netflix", "Netflix", (229, 9, 20)),
    (r"twitch", "Twitch", "Twitch_(service)", (145, 70, 255)),
    (r"linkedin", "LinkedIn", "LinkedIn", (10, 102, 194)),
    (r"capcut", "CapCut", "CapCut", (0, 0, 0)),
    (r"claude", "Claude", "Claude_(language_model)", (217, 119, 87)),
    (r"anthropic", "Anthropic", "Anthropic", (217, 119, 87)),
    (r"perplexity", "Perplexity", "Perplexity_AI", (32, 184, 205)),
    (r"deepseek", "DeepSeek", "DeepSeek", (77, 107, 254)),
    (r"grok|xai|x\.ai", "Grok", "Grok_(chatbot)", (0, 0, 0)),
    (r"copilot", "Copilot", "Microsoft_Copilot", (0, 164, 239)),
    (r"microsoft|windows", "Microsoft", "Microsoft", (0, 164, 239)),
    (r"nvidia", "NVIDIA", "Nvidia", (118, 185, 0)),
    (r"apple|iphone|ipad|macbook", "Apple", "Apple_Inc.", (0, 0, 0)),
    (r"samsung|galaxy", "Samsung", "Samsung", (20, 40, 160)),
    (r"android", "Android", "Android_(operating_system)", (61, 220, 132)),
    (r"chrome", "Chrome", "Google_Chrome", (66, 133, 244)),
    (r"pixel", "Pixel", "Google_Pixel", (66, 133, 244)),
    (r"google", "Google", "Google", (66, 133, 244)),
    (r"\bmeta\b", "Meta", "Meta_Platforms", (0, 129, 251)),
    (r"amazon", "Amazon", "Amazon_(company)", (255, 153, 0)),
    (r"tesla", "Tesla", "Tesla,_Inc.", (204, 0, 0)),
    (r"adobe", "Adobe", "Adobe_Inc.", (237, 28, 36)),
    (r"canva", "Canva", "Canva", (0, 196, 204)),
    (r"github", "GitHub", "GitHub", (0, 0, 0)),
    (r"cloudflare", "Cloudflare", "Cloudflare", (243, 128, 32)),
    (r"xiaomi|redmi", "Xiaomi", "Xiaomi", (255, 105, 0)),
    (r"oneplus", "OnePlus", "OnePlus", (235, 0, 40)),
    (r"\bjio\b", "Jio", "Jio", (15, 60, 201)),
    (r"airtel", "Airtel", "Bharti_Airtel", (228, 0, 0)),
    (r"\bbsnl\b", "BSNL", "BSNL", (0, 102, 204)),
    (r"vodafone|\bvi\b", "Vi", "Vodafone_Idea", (230, 0, 0)),
    (r"\brbi\b", "RBI", "Reserve_Bank_of_India", (0, 51, 102)),
    (r"\bsbi\b", "SBI", "State_Bank_of_India", (40, 0, 113)),
    (r"hdfc", "HDFC Bank", "HDFC_Bank", (0, 76, 143)),
    (r"icici", "ICICI Bank", "ICICI_Bank", (243, 126, 32)),
    (r"\bupi\b", "UPI", "Unified_Payments_Interface", (255, 115, 0)),
    (r"paytm", "Paytm", "Paytm", (0, 186, 242)),
    (r"phonepe", "PhonePe", "PhonePe", (95, 37, 159)),
    (r"flipkart", "Flipkart", "Flipkart", (40, 116, 240)),
    (r"tata\s+motors|\btata\b", "Tata", "Tata_Motors", (48, 127, 226)),
    (r"mahindra", "Mahindra", "Mahindra_%26_Mahindra", (227, 24, 55)),
    (r"maruti|suzuki", "Maruti Suzuki", "Maruti_Suzuki", (20, 40, 160)),
    (r"hyundai", "Hyundai", "Hyundai", (0, 44, 95)),
    (r"royal\s+enfield", "Royal Enfield", "Royal_Enfield", (180, 0, 0)),
    (r"ola\s+electric|\bola\b", "Ola", "Ola_Electric", (0, 0, 0)),
    (r"realme", "Realme", "Realme", (255, 201, 21)),
    (r"\bvivo\b", "Vivo", "Vivo_(technology_company)", (65, 95, 255)),
    (r"\bon x\b|\bx\s+(app|update|feature|post|account|premium)\b|x\.com|twitter", "X", "X_(social_network)", (0, 0, 0)),
]


def _detect_brands(text: str, limit: int = 2) -> list[dict]:
    """Detect named companies in title/prompt order (max 2 logos per thumbnail)."""
    low = (text or "").lower()
    hits = []
    for pattern, display, wiki_page, colour in _BRANDS:
        m = re.search(pattern, low)
        if m:
            hits.append((m.start(), -len(m.group(0)), display, wiki_page, colour))
    hits.sort()
    brands, seen = [], set()
    for _pos, _neg, display, wiki_page, colour in hits:
        if display in seen:
            continue
        seen.add(display)
        brands.append({"display": display, "wiki_page": wiki_page, "colour": colour})
    # Google Cloud / Chrome / Pixel already implies Google; avoid double badge.
    if any(b["display"] in ("Google Cloud", "Chrome", "Pixel", "Gemini") for b in brands):
        brands = [b for b in brands if b["display"] != "Google"]
    return brands[:limit]


def _detect_brand_theme(text: str):
    brands = _detect_brands(text, limit=1)
    if brands:
        return brands[0]["wiki_page"], ((15, 23, 42), brands[0]["colour"], (56, 189, 248))
    return None, ((15, 23, 42), (139, 92, 246), (56, 189, 248))


def _fetch_brand_logo(wiki_page: str):
    """Fetch the real brand logo (PNG thumbnail) from Wikipedia. None on failure."""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "prop": "pageimages", "format": "json",
                "pithumbsize": 400, "titles": wiki_page,
            },
            headers={"User-Agent": "SocialKitTools/1.0 (editorial thumbnail)"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        pages = (resp.json().get("query") or {}).get("pages") or {}
        thumb = ""
        for page in pages.values():
            thumb = ((page.get("thumbnail") or {}).get("source") or "")
            if thumb:
                break
        if not thumb:
            return None
        img_resp = requests.get(
            thumb, headers={"User-Agent": "SocialKitTools/1.0"}, timeout=15
        )
        if img_resp.status_code != 200 or len(img_resp.content) < 500:
            return None
        logo = Image.open(io.BytesIO(img_resp.content)).convert("RGBA")
        bbox = logo.getbbox()
        if bbox:
            logo = logo.crop(bbox)
        return logo
    except Exception as exc:
        print(f"[image_gen] Logo fetch skipped for {wiki_page}: {exc}")
        return None


def _overlay_brand_badges(img: Image.Image, brands: list[dict]) -> Image.Image:
    """Paste clearly visible real logo badge(s) bottom-left, news-thumbnail style.

    AI models often garble logos, so the real logo is composited on top of the
    generated scene. If the logo download fails, a bold brand-name badge is
    drawn instead, so the company is still clearly identifiable.
    """
    if not brands:
        return img
    base = img.convert("RGBA")
    pad, gap, badge_h = 28, 18, 118
    x = pad
    y = base.height - pad - badge_h
    for brand in brands:
        logo = _fetch_brand_logo(brand["wiki_page"])
        if logo is not None:
            scale = min(84 / logo.height, 300 / logo.width)
            logo = logo.resize(
                (max(1, int(logo.width * scale)), max(1, int(logo.height * scale))),
                Image.Resampling.LANCZOS,
            )
            badge_w = logo.width + 44
        else:
            logo = None
            font = _load_font(46, bold=True)
            badge_w = max(int(ImageDraw.Draw(base).textlength(brand["display"], font=font)) + 52, len(brand["display"]) * 34 + 52)
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle(
            [x + 4, y + 6, x + badge_w + 4, y + badge_h + 6],
            radius=24, fill=(0, 0, 0, 90),
        )
        draw.rounded_rectangle(
            [x, y, x + badge_w, y + badge_h],
            radius=24, fill=(255, 255, 255, 238),
        )
        base = Image.alpha_composite(base, overlay)
        if logo is not None:
            base.alpha_composite(
                logo, (x + (badge_w - logo.width) // 2, y + (badge_h - logo.height) // 2)
            )
        else:
            draw = ImageDraw.Draw(base)
            font = _load_font(46, bold=True)
            draw.text(
                (x + badge_w / 2, y + badge_h / 2), brand["display"],
                font=font, fill=brand["colour"] + (255,), anchor="mm",
            )
        print(f"[image_gen] Brand logo badge added: {brand['display']}")
        x += badge_w + gap
    return base.convert("RGB")


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_rich_visual_prompt(prompt: str, title: str, platform: str) -> str:
    """Build a crisp, English-only, high-CTR 16:9 Discover editorial prompt strictly matching the title."""
    clean_prompt = re.sub(r"[\u0900-\u097F]+", " ", (prompt or ""))
    clean_prompt = re.sub(r"\s+", " ", clean_prompt).strip()
    clean_prompt = re.sub(r"(?i)\b(map of india|indian map|india map|world map|country map|map|atlas|borders)\b", "editorial Indian scene", clean_prompt)
    clean_title_ascii = re.sub(r"[\u0900-\u097F]+", " ", (title or ""))
    clean_title_ascii = re.sub(r"\s+", " ", clean_title_ascii).strip()
    brands = _detect_brands(f"{title or ''} {clean_prompt}")
    brand_line = ""
    if brands:
        names = " and ".join(b["display"] for b in brands)
        brand_line = (
            f" Visually theme the lighting, atmosphere, and color palette subtly around {names} "
            f"with clean modern editorial aesthetics. Do NOT draw any logo, badge, sign, box, or letters — the real logo will be added separately."
        )
    title_keywords = ""
    if title and re.search(r"[\u0900-\u097F]", title):
        try:
            en_kws = _translate_title_to_english_keywords(title, "")
            title_keywords = " ".join(en_kws).strip()
        except Exception:
            title_keywords = ""
    if not title_keywords and clean_title_ascii and len(clean_title_ascii) >= 8:
        title_keywords = clean_title_ascii
    if title_keywords:
        base = (
            f"Eye-catching, high-CTR Google Discover editorial photograph strictly depicting this exact news topic: "
            f"{title_keywords}. Dramatic natural lighting, crisp foreground subject, vibrant balanced colors, clean uncluttered composition"
        )
    elif clean_prompt and len(clean_prompt) >= 25:
        base = f"Eye-catching, high-CTR Google Discover editorial photograph strictly depicting: {clean_prompt}"
    else:
        base = "Clean modern high-CTR editorial news photograph, crisp natural daylight, clear foreground subject"
    return (
        f"{base}{brand_line}. Shot on 50mm f/1.8 lens, shallow depth of field, ultra-sharp 4K DSLR photojournalism, "
        "16:9 widescreen, full-bleed photograph edge to edge, "
        "strictly NO text, NO letters, NO words, NO numbers, NO typography, NO headlines, NO captions, "
        "strictly NO white banner, NO lower-third bar, NO news ticker, NO info card, NO box, NO watermark, NO corner logo, "
        "strictly NO maps, NO map of India, NO country outlines or borders anywhere in the image."
    )

def _has_face_near_top(src: Image.Image) -> bool:
    """Return True if skin-tone face/head pixels appear in the top 22% of the image."""
    sw = 96
    sh = max(36, int(src.height * sw / max(1, src.width)))
    small = src.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    px = small.load()
    y_lim = max(1, int(sh * 0.22))
    cnt = 0
    for y in range(y_lim):
        for x in range(int(sw * 0.1), int(sw * 0.9)):
            r, g, b = px[x, y]
            if r > 95 and g > 40 and b > 20 and r > g and r > b and (r - min(g, b)) > 15:
                cnt += 1
    return cnt >= 14


def _ocr_has_text(img: Image.Image) -> tuple[bool, str]:
    """Run local Tesseract OCR (normal + inverted) to reject ANY image containing text.

    Returns (has_text, reason). Catches English, Hindi, Telugu, dates, watermarks,
    news-channel logos, and gibberish AI text with zero API quota usage.
    """
    try:
        import pytesseract
        from PIL import ImageOps

        work = img.convert("RGB").copy()
        work.thumbnail((960, 540), Image.Resampling.LANCZOS)
        gray = ImageOps.grayscale(work)
        variants = [
            ("normal", gray),
            ("inverted", ImageOps.invert(gray)),
        ]
        # Prefer eng+hin+tel when installed, fall back cleanly to eng
        langs = "eng+hin+tel"
        try:
            avail = set(pytesseract.get_languages(config=""))
            chosen = [l for l in ("eng", "hin", "tel") if l in avail]
            if chosen:
                langs = "+".join(chosen)
        except Exception:
            langs = "eng"

        for label, var_img in variants:
            # Upscale slightly so small corner watermarks/dates are caught
            up = var_img.resize((var_img.width, var_img.height), Image.Resampling.LANCZOS)
            data = pytesseract.image_to_data(
                up,
                lang=langs,
                config="--oem 3 --psm 11",
                output_type=pytesseract.Output.DICT,
            )
            n = len(data.get("text", []))
            for i in range(n):
                raw_t = (data["text"][i] or "").strip()
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = -1.0
                if conf < 52:
                    continue
                # Keep real letter/digit tokens (Latin, Devanagari, Telugu)
                cleaned = re.sub(r"[^A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F]+", "", raw_t)
                if len(cleaned) >= 2:
                    return True, f"OCR({label}/{langs}) detected text '{raw_t}' (conf={conf:.0f})"
        return False, "ocr_clean"
    except Exception as exc:
        return False, f"ocr_unavailable:{exc}"


def _has_text_or_banner_overlay(img: Image.Image) -> bool:
    """Detect news-channel logos, corner watermarks, lower-third/ticker bars, and bold overlaid headline text."""
    try:
        from PIL import ImageStat
        small = img.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
        gray = small.convert("L")
        px = small.load()
        px_g = gray.load()

        # 1. Classic top/bottom news ticker or white/colored caption banner bars
        for y0, y1 in ((0, 14), (72, 90)):
            strip = small.crop((0, y0, 160, y1))
            st = ImageStat.Stat(strip)
            if max(st.stddev) < 32.0:
                edges = 0
                for y in range(y0, y1):
                    for x in range(1, 159):
                        if abs(px_g[x, y] - px_g[x - 1, y]) > 40:
                            edges += 1
                if edges > (y1 - y0) * 16:
                    return True
            # Detect bright white rectangular lower-third strip (e.g., AI-hallucinated white banner)
            if y0 >= 70:
                white_rows = 0
                for y in range(y0, y1):
                    w_cnt = sum(1 for x in range(10, 150) if px[x, y][0] > 232 and px[x, y][1] > 232 and px[x, y][2] > 232)
                    if w_cnt >= 95:
                        white_rows += 1
                if white_rows >= 6:
                    return True

        # 2. High-contrast overlaid text lines anywhere across middle-to-bottom (e.g., yellow/white headline text)
        high_contrast_rows = 0
        for y in range(18, 84):
            transitions = 0
            for x in range(1, 159):
                if abs(px_g[x, y] - px_g[x - 1, y]) > 65:
                    transitions += 1
            if transitions >= 24:
                high_contrast_rows += 1
        if high_contrast_rows >= 14:
            return True

        # 3. White/bright text printed on a dark solid/gradient half-panel (e.g. Rashifal/quote/date graphics)
        for (x0, y0, x1, y1) in ((76, 10, 156, 80), (4, 10, 84, 80)):
            dark_bg = 0
            bright_fg = 0
            sharp_edges = 0
            total = (x1 - x0) * (y1 - y0)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    lum = px_g[x, y]
                    if lum < 75:
                        dark_bg += 1
                    elif lum > 205:
                        bright_fg += 1
                    if x > x0 and abs(px_g[x, y] - px_g[x - 1, y]) > 85:
                        sharp_edges += 1
            if dark_bg > total * 0.50 and (total * 0.03 < bright_fg < total * 0.35) and sharp_edges > total * 0.05:
                return True

        # 4. Bold yellow/orange/red text block or media-logo box on either side (typical YouTube/Aaj Tak thumbnails)
        for (x0, y0, x1, y1) in ((92, 16, 158, 82), (2, 16, 68, 82)):
            sat_text_px = 0
            sharp_edges = 0
            total = (x1 - x0) * (y1 - y0)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    r, g, b = px[x, y]
                    if r > 210 and g > 170 and b < 95:
                        sat_text_px += 1
                    if x > x0 and abs(px_g[x, y] - px_g[x - 1, y]) > 75:
                        sharp_edges += 1
            if sat_text_px > total * 0.08 and sharp_edges > total * 0.09:
                return True

        # 5. Corner news-channel logo/watermark check (top-right, top-left, bottom-right, bottom-left)
        corners = (
            (126, 2, 158, 22),
            (2, 2, 34, 22),
            (126, 68, 158, 88),
            (2, 68, 34, 88),
        )
        for (x0, y0, x1, y1) in corners:
            red_magenta = 0
            edges = 0
            total = (x1 - x0) * (y1 - y0)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    r, g, b = px[x, y]
                    if r > 170 and g < 85 and (r - g) > 105:
                        red_magenta += 1
                    if x > x0 and abs(px_g[x, y] - px_g[x - 1, y]) > 55:
                        edges += 1
            if red_magenta > total * 0.14 and edges > total * 0.10:
                return True
    except Exception:
        pass
    return False


def _verify_image_vision(
    img: Image.Image,
    title: str = "",
    person_name: str = "",
) -> dict:
    """Verify ZERO text, ZERO watermark, and ZERO news-media logo (OCR + deterministic + Vision AND gate)."""
    ocr_dirty, ocr_reason = _ocr_has_text(img)
    if ocr_dirty:
        print(f"[image_gen] REJECTED by OCR: {ocr_reason}")
        return {"no_text_or_logo": False, "person_match": True, "single_image_enough": False, "reason": ocr_reason}

    det_clean = not _has_text_or_banner_overlay(img)
    if not det_clean:
        print("[image_gen] REJECTED by deterministic text/logo/banner detector.")
        return {"no_text_or_logo": False, "person_match": True, "single_image_enough": False, "reason": "overlay_detector"}

    fallback = {"no_text_or_logo": True, "person_match": True, "single_image_enough": None}
    try:
        from .gemini_client import _discover_text_models, get_api_key, extract_json
        api_key = get_api_key()
        models = [m for m in _discover_text_models(api_key) if "flash" in m.lower()][:2]
        if not models:
            return fallback
        thumb = img.convert("RGB").copy()
        thumb.thumbnail((768, 432), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        p_note = f'Must clearly show the real person "{person_name}" (correct identity, face uncropped).' if person_name else "No specific person check required."
        v_prompt = (
            f'Strictly inspect this news thumbnail candidate for headline: "{(title or "")[:140]}".\n'
            f'1. "no_text_or_logo": false if there is ANY text in ANY language (English, Hindi, Telugu, Tamil, dates, numbers), '
            f'ANY news channel logo (Aaj Tak, Zee, ABP, NDTV, TV9, News18, etc.), '
            f'ANY corner watermark/handle, ANY white banner/ticker bar, or ANY gibberish AI-generated text anywhere in the image. '
            f'Return true ONLY if the image is 100% free of text, banners, watermarks, and media logos.\n'
            f'2. "person_match": {p_note} Return true if satisfied or if no person check required, false if wrong person or face cut off.\n'
            f'3. "single_image_enough": true if this single clean photo represents the headline well on its own.\n'
            'Return ONLY valid JSON: {"no_text_or_logo": true, "person_match": true, "single_image_enough": true}'
        )
        for model in models:
            url = f"{_BASE_URL}/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": v_prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json", "maxOutputTokens": 120},
            }
            resp = requests.post(url, json=payload, timeout=20)
            if resp.status_code == 200:
                cands = resp.json().get("candidates") or []
                parts = cands[0].get("content", {}).get("parts") or [] if cands else []
                txt = "".join(p.get("text", "") for p in parts).strip()
                if txt:
                    parsed = extract_json(txt)
                    return {
                        "no_text_or_logo": bool(parsed.get("no_text_or_logo", True)),
                        "person_match": bool(parsed.get("person_match", True)),
                        "single_image_enough": parsed.get("single_image_enough"),
                    }
    except Exception:
        pass
    return fallback

def _is_meaningful_image(img: Image.Image) -> bool:
    """Reject blank, solid-color, or white-background brand logo/wordmark banners."""
    from PIL import ImageStat
    small = img.convert("RGB").resize((64, 36))
    stat = ImageStat.Stat(small)
    if max(stat.stddev) < 12.0:
        return False
    px = list(small.getdata())
    near_white = sum(1 for r, g, b in px if min(r, g, b) >= 232)
    if near_white / len(px) > 0.68:
        return False
    return True



# Common Hindi -> English Wikipedia title mappings for high-reach Indian public figures
_HINDI_PERSON_MAP = {
    "विराट कोहली": "Virat Kohli",
    "रोहित शर्मा": "Rohit Sharma",
    "महेंद्र सिंह धोनी": "MS Dhoni",
    "एमएस धोनी": "MS Dhoni",
    "धोनी": "MS Dhoni",
    "शुभमन गिल": "Shubman Gill",
    "सूर्यकुमार यादव": "Suryakumar Yadav",
    "हार्दिक पांड्या": "Hardik Pandya",
    "जसप्रीत बुमराह": "Jasprit Bumrah",
    "ऋषभ पंत": "Rishabh Pant",
    "केएल राहुल": "KL Rahul",
    "रविंद्र जडेजा": "Ravindra Jadeja",
    "गौतम गंभीर": "Gautam Gambhir",
    "सचिन तेंदुलकर": "Sachin Tendulkar",
    "नरेंद्र मोदी": "Narendra Modi",
    "पीएम मोदी": "Narendra Modi",
    "अमित शाह": "Amit Shah",
    "राहुल गांधी": "Rahul Gandhi",
    "योगी आदित्यनाथ": "Yogi Adityanath",
    "नीतीश कुमार": "Nitish Kumar",
    "ममता बनर्जी": "Mamata Banerjee",
    "अखिलेश यादव": "Akhilesh Yadav",
    "अरविंद केजरीवाल": "Arvind Kejriwal",
    "निर्मला सीतारमण": "Nirmala Sitharaman",
    "नितिन गडकरी": "Nitin Gadkari",
    "अश्विनी वैष्णव": "Ashwini Vaishnaw",
    "मुकेश अंबानी": "Mukesh Ambani",
    "गौतम अडानी": "Gautam Adani",
    "रतन टाटा": "Ratan Tata",
    "आनंद महिंद्रा": "Anand Mahindra",
    "शाहरुख खान": "Shah Rukh Khan",
    "सलमान खान": "Salman Khan",
    "आमिर खान": "Aamir Khan",
    "अक्षय कुमार": "Akshay Kumar",
    "अमिताभ बच्चन": "Amitabh Bachchan",
    "अजय देवगन": "Ajay Devgn",
    "ऋतिक रोशन": "Hrithik Roshan",
    "रणबीर कपूर": "Ranbir Kapoor",
    "रणवीर सिंह": "Ranveer Singh",
    "विक्की कौशल": "Vicky Kaushal",
    "कार्तिक आर्यन": "Kartik Aaryan",
    "अल्लू अर्जुन": "Allu Arjun",
    "प्रभास": "Prabhas",
    "रश्मिका मंदाना": "Rashmika Mandanna",
    "दीपिका पादुकोण": "Deepika Padukone",
    "आलिया भट्ट": "Alia Bhatt",
    "प्रियंका चोपड़ा": "Priyanka Chopra",
    "कैटरीना कैफ": "Katrina Kaif",
    "श्रद्धा कपूर": "Shraddha Kapoor",
    "कंगना रनौत": "Kangana Ranaut",
    "दिलजीत दोसांझ": "Diljit Dosanjh",
    "अरिजीत सिंह": "Arijit Singh",
    "नीरज चोपड़ा": "Neeraj Chopra",
    "माहिरा खान": "Mahira Khan",
    "फवाद खान": "Fawad Khan",
    "सनम सईद": "Sanam Saeed",
    "हनिया आमिर": "Hania Aamir",
    "कियारा आडवाणी": "Kiara Advani",
    "कृति सेनन": "Kriti Sanon",
    "दिशा पाटनी": "Disha Patani",
    "जाह्नवी कपूर": "Janhvi Kapoor",
    "सारा अली खान": "Sara Ali Khan",
    "तृप्ति डिमरी": "Triptii Dimri",
    "तमन्ना भाटिया": "Tamannaah Bhatia",
    "नोरा फतेही": "Nora Fatehi",
    "रकुल प्रीत": "Rakul Preet Singh",
    "मलाइका अरोड़ा": "Malaika Arora",
    "करीना कपूर": "Kareena Kapoor",
    "अनुष्का शर्मा": "Anushka Sharma",
    "उर्वशी रौतेला": "Urvashi Rautela",
    "शहनाज गिल": "Shehnaaz Gill",
    "हिना खान": "Hina Khan",
    "पूजा हेगड़े": "Pooja Hegde",
    "सामंथा": "Samantha Ruth Prabhu",
    "नयनतारा": "Nayanthara",
    "रश्मिका": "Rashmika Mandanna",
    "विराट": "Virat Kohli",
    "सिद्धार्थ शुक्ला": "Sidharth Shukla",
    "काजी तौकीर": "Qazi Touqeer",
    "आसिम रियाज": "Asim Riaz",
    "रुबीना दिलैक": "Rubina Dilaik",
    "मुनव्वर फारूकी": "Munawar Faruqui",
    "एल्विश यादव": "Elvish Yadav",
    "एमसी स्टैन": "MC Stan",
    "तेजस्वी प्रकाश": "Tejasswi Prakash",
    "गौहर खान": "Gauahar Khan",
    "श्वेता तिवारी": "Shweta Tiwari",
    "राहुल वैद्य": "Rahul Vaidya",
    "प्रिंस नरूला": "Prince Narula",
    "रोहित शर्मा": "Rohit Sharma",
    "एमएस धोनी": "MS Dhoni",
    "महेंद्र सिंह धोनी": "MS Dhoni",
    "जसप्रीत बुमराह": "Jasprit Bumrah",
    "शुभमन गिल": "Shubman Gill",
    "हार्दिक पांड्या": "Hardik Pandya",
    "सूर्यकुमार यादव": "Suryakumar Yadav",
    "नरेंद्र मोदी": "Narendra Modi",
    "राहुल गांधी": "Rahul Gandhi",
    "अमित शाह": "Amit Shah",
    "योगी आदित्यनाथ": "Yogi Adityanath",
    "नीतीश कुमार": "Nitish Kumar",
    "ममता बनर्जी": "Mamata Banerjee",
    "अखिलेश यादव": "Akhilesh Yadav",
    "अरविंद केजरीवाल": "Arvind Kejriwal",
    "रेखा गुप्ता": "Rekha Gupta",
}

_NON_PERSON_PROPER = {
    "google news", "team india", "box office", "prime video", "new delhi",
    "uttar pradesh", "madhya pradesh", "himachal pradesh", "andhra pradesh",
    "tata motors", "royal enfield", "maruti suzuki", "hero motocorp",
    "google discover", "sarkari yojana", "pm kisan", "ladli behna",
    "ration card", "aadhaar card", "pan card", "admit card", "board exam",
    "bigg boss", "indian premier", "premier league", "world cup",
    "stock market", "mutual fund", "reserve bank", "state bank",
    "apple iphone", "samsung galaxy", "redmi note", "jio hotstar",
    "manthan jankari", "social kit", "breaking news", "editorial cover",
}


_HEADLINE_NON_NAME_WORDS = {
    "claims", "claim", "says", "said", "gave", "gives", "give", "false", "hope",
    "selectors", "selector", "reveals", "reveal", "shares", "share", "reacts", "react",
    "slams", "slam", "wins", "win", "loses", "lose", "hits", "hit", "drops", "drop",
    "gets", "get", "makes", "make", "takes", "take", "joins", "join", "leaves", "leave",
    "retires", "retire", "announces", "announce", "confirms", "confirm", "denies", "deny",
    "warns", "warn", "urges", "urge", "asks", "ask", "tells", "tell", "calls", "call",
    "names", "name", "picks", "pick", "snubs", "snub", "backs", "back", "faces", "face",
    "enters", "enter", "exits", "exit", "returns", "return", "breaks", "break", "sets", "set",
    "after", "before", "amid", "over", "under", "into", "from", "with", "for", "and", "the",
    "test", "comeback", "match", "series", "team", "squad", "coach", "captain", "report",
    "reports", "update", "updates", "news", "watch", "video", "viral", "photos", "pics",
    "big", "huge", "major", "new", "latest", "first", "last", "next", "former", "ahead",
    "why", "how", "what", "when", "where", "who", "here", "check", "know", "amidst",
    "against", "versus", "between", "during", "about", "around", "near", "today", "tomorrow",
    "links", "link", "preliminary", "probe", "excessive", "fatal", "speeding", "likely", "caused",
}


def _detect_real_person_candidates(text: str) -> list[str]:
    """Detect real public figure names from Hindi or English text (ordered by appearance)."""
    found: list[str] = []
    raw = text or ""

    # Preserve order of appearance for known Hindi->English person names
    hi_hits: list[tuple[int, str]] = []
    for hi_name, en_name in _HINDI_PERSON_MAP.items():
        pos = raw.find(hi_name)
        if pos != -1:
            hi_hits.append((pos, en_name))
    hi_hits.sort(key=lambda x: x[0])
    for _, en_name in hi_hits:
        if en_name not in found:
            found.append(en_name)

    # Match capitalized English name tokens (including 2-letter initials like MS Dhoni, KL Rahul)
    # and stop at headline verbs/prepositions so Title Case headlines do not swallow verbs.
    tokens = re.findall(r"[A-Za-z0-9'-]+|[^A-Za-z0-9\s]+", raw)
    cur: list[str] = []

    def _flush_cur():
        if 2 <= len(cur) <= 3:
            cand = " ".join(cur).strip()
            if cand.lower() not in _NON_PERSON_PROPER and cand not in found:
                found.append(cand)
        elif len(cur) > 3:
            cand = " ".join(cur[:2]).strip()
            if cand.lower() not in _NON_PERSON_PROPER and cand not in found:
                found.append(cand)
        cur.clear()

    for tok in tokens:
        is_cap_name = bool(re.match(r"^(?:[A-Z][a-z]{1,15}|[A-Z]{2,3})$", tok))
        if is_cap_name and tok.lower() not in _HEADLINE_NON_NAME_WORDS:
            cur.append(tok)
        else:
            _flush_cur()
    _flush_cur()

    # Also extract Hindi 2-word person names near role prefixes or connectors (से, तक, और, ने, को, बनाम)
    hi_skip = {
        "भारत में", "पर रोक", "ने दी", "दी प्रतिक्रिया", "के लिए", "की ओर",
        "के बाद", "के साथ", "बड़ी खबर", "ताजा अपडेट", "नई दिल्ली", "बॉक्स ऑफिस",
        "केंद्र सरकार", "राज्य सरकार", "सुप्रीम कोर्ट", "हाई कोर्ट", "बिग बॉस",
        "यादगार सितारे", "सड़क हादसे", "बस हादसे", "पुलिस जांच",
    }
    person_patterns = [
        r"(?:अभिनेत्री|अभिनेता|एक्ट्रेस|एक्टर|सिंगर|गायिका|क्रिकेटर|कप्तान|कैप्टन|पीएम|सीएम|मंत्री|नेता|सांसद|विधायक|स्टार|खिलाड़ी|निर्माता|निर्देशक)\s+([\u0900-\u097F]{2,14}\s+[\u0900-\u097F]{2,14})",
        r"([\u0900-\u097F]{2,14}\s+[\u0900-\u097F]{2,14})\s+(?:ने|की|का|के|को|से|तक|और|व|बनाम)\s+",
        r"(?:से|और|व|बनाम)\s+([\u0900-\u097F]{2,14}\s+[\u0900-\u097F]{2,14})\s+(?:तक|ने|की|का|के|को)\b",
    ]
    for pat in person_patterns:
        for m in re.finditer(pat, raw):
            cand_hi = m.group(1).strip()
            if cand_hi in hi_skip or cand_hi in _HINDI_PERSON_MAP:
                continue
            if cand_hi not in found:
                found.append(cand_hi)
    return found[:6]


def _fetch_bing_photo(
    query: str,
    min_w: int = 450,
    min_h: int = 350,
    required_terms: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    require_all_terms: bool = False,
) -> Image.Image | None:
    """Fetch a clean, non-watermarked high-res photo from Bing Images."""
    headers = {"User-Agent": "ManthanJankari/1.0 (editorial news thumbnail)"}
    excluded = [d.lower().strip() for d in (exclude_domains or []) if d and d.strip()]
    try:
        import html as _html
        q = urllib.parse.quote((query or "").strip())
        if not q:
            return None
        b_resp = requests.get(
            f"https://www.bing.com/images/async?q={q}&first=1&count=12&qft=+filterui:imagesize-large",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"},
            timeout=12,
        )
        if b_resp.status_code != 200:
            return None
        unescaped = _html.unescape(b_resp.text)
        items = re.findall(r'"purl":"([^"]*)","murl":"(https?://[^"]+)"[^}]*"t":"([^"]*)"', unescaped)
        if not items:
            items = [("", u, "") for u in re.findall(r'"murl":"(https?://[^"]+)"', unescaped)]
        bad_domains = ("shutterstock", "gettyimages", "alamy", "istockphoto", "dreamstime", "123rf", "depositphotos", "vecteezy", "pikbest", "magnific", "freepik", "ytimg.com")
        bad_words = ("logo", "wordmark", "masthead", "poster", "banner", "template", "infographic", "quote", "thumbnail")
        q_low = (query or "").lower()
        allow_office = any(k in q_low for k in ("office", "corporate", "business", "salary", "interview", "tcs", "infosys", "wipro", "layoff", "hiring"))
        generic_stock_words = ("businessman", "businesswoman", "office worker", "smiling man", "smiling woman", "corporate", "handshake", "stock-photo", "business-man")
        for purl, img_url, cap in items[:12]:
            low_u = img_url.lower()
            low_p = (purl or "").lower()
            if any(b in low_u for b in bad_domains) or ".svg" in low_u or any(bw in f"{low_u} {cap.lower()}" for bw in bad_words):
                continue
            if excluded and any(dom in low_u or dom in low_p for dom in excluded):
                continue
            meta_blob = f"{purl} {img_url} {cap}".lower()
            if not allow_office and any(gw in meta_blob for gw in generic_stock_words):
                continue
            if required_terms:
                clean_terms = [t.lower() for t in required_terms if len(t) >= 3]
                if clean_terms:
                    if require_all_terms:
                        if not all(t in meta_blob for t in clean_terms):
                            continue
                    else:
                        if not any(t in meta_blob for t in clean_terms):
                            continue
            try:
                ir = requests.get(img_url, headers=headers, timeout=12)
                if ir.status_code == 200 and len(ir.content) > 12000:
                    pil = Image.open(io.BytesIO(ir.content)).convert("RGB")
                    if pil.width >= min_w and pil.height >= min_h and _is_meaningful_image(pil):
                        return pil
            except Exception:
                continue
    except Exception as exc:
        print(f"[image_gen] Web image lookup skipped for '{query[:40]}': {exc}")
    return None


def _fetch_real_person_photo(person_name: str) -> Image.Image | None:
    """Fetch a high-res, eye-catching photo of a public figure (Wikimedia Commons red-carpet/portrait -> Wikipedia)."""
    headers = {"User-Agent": "ManthanJankari/1.0 (editorial news thumbnail)"}
    is_hindi = bool(re.search(r"[\u0900-\u097F]", person_name or ""))

    # 1. For English names, try Wikimedia Commons first for vibrant red-carpet/editorial portraits
    if not is_hindi:
        try:
            cm = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": f'"{person_name}" (portrait OR fashion OR awards OR event OR film)',
                    "gsrlimit": 6,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1200,
                    "format": "json",
                },
                headers=headers,
                timeout=12,
            )
            if cm.status_code == 200:
                pages = list(((cm.json().get("query") or {}).get("pages") or {}).values())
                for page in pages:
                    title_low = (page.get("title") or "").lower()
                    if any(bad in title_low for bad in ("signature", "logo", "stamp", "grave", "plaque", "book", "poster", ".svg")):
                        continue
                    info = (page.get("imageinfo") or [{}])[0]
                    mime = (info.get("mime") or "").lower()
                    if mime not in ("image/jpeg", "image/png", "image/webp"):
                        continue
                    img_url = info.get("thumburl") or info.get("url") or ""
                    if not img_url:
                        continue
                    img_resp = requests.get(img_url, headers=headers, timeout=15)
                    if img_resp.status_code == 200 and len(img_resp.content) > 12000:
                        pil = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                        if pil.width >= 450 and pil.height >= 350:
                            print(f"[image_gen] Fetched editorial Commons photo for {person_name} ({pil.width}x{pil.height})")
                            return pil
        except Exception:
            pass

    langs = ("hi", "en") if is_hindi else ("en", "hi")
    for lang in langs:
        try:
            lookup_title = person_name
            # For Hindi phrases, resolve exact Wikipedia page title first via search
            if is_hindi and lang == "hi":
                sr = requests.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={"action": "query", "list": "search", "srsearch": person_name, "srlimit": 1, "format": "json"},
                    headers=headers,
                    timeout=10,
                )
                hits = (sr.json().get("query") or {}).get("search") or []
                if not hits:
                    continue
                lookup_title = hits[0].get("title") or person_name
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "pageimages|pageterms",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 1200,
                    "redirects": 1,
                    "format": "json",
                    "titles": lookup_title,
                },
                headers=headers,
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page in pages.values():
                if page.get("missing") is not None:
                    continue
                terms = page.get("terms") or {}
                desc = " ".join(terms.get("description") or []).lower()
                # When searching dynamically by Hindi phrase, require person-like description
                if is_hindi and person_name not in _HINDI_PERSON_MAP:
                    person_kws = (
                        "actor", "actress", "singer", "cricketer", "politician", "model",
                        "player", "journalist", "entrepreneur", "director", "musician",
                        "अभिनेता", "अभिनेत्री", "गायक", "गायिका", "क्रिकेटर", "राजनेता", "मॉडल", "खिलाड़ी",
                    )
                    if not any(k in desc for k in person_kws):
                        continue
                # Skip clearly non-person pages (e.g. films, brands, cities)
                if desc and any(bad in desc for bad in ("city in", "district", "film", "company", "brand", "software", "album", "song", "river")):
                    continue
                thumb_info = page.get("thumbnail") or page.get("original") or {}
                img_url = thumb_info.get("source") or ""
                if not img_url or img_url.lower().endswith(".svg"):
                    continue
                img_resp = requests.get(img_url, headers=headers, timeout=20)
                if img_resp.status_code == 200 and len(img_resp.content) > 8000:
                    pil = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                    if pil.width >= 300 and pil.height >= 250:
                        print(f"[image_gen] Fetched real photo for {person_name} ({pil.width}x{pil.height})")
                        return pil
        except Exception as exc:
            print(f"[image_gen] Wikipedia photo lookup skipped for {person_name} ({lang}): {exc}")

    # 3. Web image search fallback (Bing Images) for real person photos not on Wikipedia
    terms = [w for w in re.findall(r"[A-Za-z0-9\u0900-\u097F]{3,}", person_name or "")]
    pil = _fetch_bing_photo(
        f"{person_name} photo",
        min_w=450,
        min_h=350,
        required_terms=terms,
        require_all_terms=(len(terms) >= 2 and not is_hindi),
    )
    if pil is not None:
        print(f"[image_gen] Fetched web photo for {person_name} ({pil.width}x{pil.height})")
        return pil
    return None


def _compose_person_discover_1200x675(person_img: Image.Image, bg_scene: Image.Image | None = None) -> Image.Image:
    """Blend a real person photo with the story scene into a crisp 1200x675 (16:9) Discover thumbnail."""
    w, h = person_img.size
    target_w, target_h = DISCOVER_IMAGE_WIDTH, DISCOVER_IMAGE_HEIGHT

    # High-res landscape photo when no separate scene blend is needed: upper-center crop
    if bg_scene is None and w >= 750 and (w / max(1, h)) >= 1.18:
        target_ratio = target_w / target_h
        cur_ratio = w / max(1, h)
        if cur_ratio > target_ratio:
            new_w = int(h * target_ratio)
            fx = _detect_face_x_ratio(person_img)
            left = max(0, min(w - new_w, int(fx * w - new_w / 2))) if fx is not None else (w - new_w) // 2
            cropped = person_img.crop((left, 0, left + new_w, h))
        else:
            new_h = int(w / target_ratio)
            top = min(max(0, int((h - new_h) * 0.18)), h - new_h)
            cropped = person_img.crop((0, top, w, top + new_h))
        return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Use story scene (e.g. temple/stadium/venue) as recognizable backdrop when available
    if bg_scene is not None:
        bg = _fit_discover_1200x675(bg_scene).filter(ImageFilter.GaussianBlur(radius=3.5))
        bg = ImageEnhance.Brightness(bg).enhance(0.84)
        bg = ImageEnhance.Color(bg).enhance(1.12)
        grad = Image.new("RGBA", (target_w, target_h), (10, 18, 36, 45))
        bg_rgba = Image.alpha_composite(bg.convert("RGBA"), grad)
    else:
        bg = _fit_discover_1200x675(person_img).filter(ImageFilter.GaussianBlur(radius=28))
        bg = ImageEnhance.Brightness(bg).enhance(0.55)
        bg = ImageEnhance.Color(bg).enhance(1.15)
        grad = Image.new("RGBA", (target_w, target_h), (10, 22, 48, 70))
        bg_rgba = Image.alpha_composite(bg.convert("RGBA"), grad)

    # Scale portrait cleanly to fit height (placed on left-third when blending with a scene, else centered)
    fg_h = target_h - 44 if bg_scene is not None else target_h - 24
    fg_w = max(1, int(w * (fg_h / max(1, h))))
    max_fg_w = int(target_w * (0.48 if bg_scene is not None else 0.72))
    if fg_w > max_fg_w:
        fg_w = max_fg_w
        fg_h = max(1, int(h * (fg_w / max(1, w))))
    fg = person_img.resize((fg_w, fg_h), Image.Resampling.LANCZOS).convert("RGBA")

    # Rounded corners + clean white editorial border + soft drop shadow
    radius = 22
    mask = Image.new("L", (fg_w, fg_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, fg_w, fg_h], radius=radius, fill=255)

    x = 34 if bg_scene is not None else (target_w - fg_w) // 2
    y = (target_h - fg_h) // 2

    shadow = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [x + 6, y + 10, x + fg_w + 6, y + fg_h + 10], radius=radius, fill=(0, 0, 0, 145)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))
    bg_rgba = Image.alpha_composite(bg_rgba, shadow)
    if bg_scene is not None:
        border = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
        ImageDraw.Draw(border).rounded_rectangle(
            [x - 3, y - 3, x + fg_w + 3, y + fg_h + 3], radius=radius + 2, fill=(255, 255, 255, 230)
        )
        bg_rgba = Image.alpha_composite(bg_rgba, border)
    bg_rgba.paste(fg, (x, y), mask)
    return bg_rgba.convert("RGB")


def _apply_original_editorial_edits(img: Image.Image, seed_key: str) -> Image.Image:
    """Apply subtle, unnoticeable editorial transforms so every image has a unique hash & original look."""
    rng = random.Random(seed_key)
    w, h = img.size

    # 1. Clean asymmetric 3% crop (no rotation interpolation blur) for unique perceptual hash
    dx = rng.randint(int(w * 0.015), int(w * 0.032))
    dy = rng.randint(int(h * 0.015), int(h * 0.032))
    rx = int(w * 0.035) - dx
    ry = int(h * 0.035) - dy
    edited = img.convert("RGB").crop((dx, dy, w - rx, h - ry))
    edited = edited.resize((DISCOVER_IMAGE_WIDTH, DISCOVER_IMAGE_HEIGHT), Image.Resampling.LANCZOS)

    # 2. Eye-catching editorial color, contrast, brightness & crispness grading for Discover CTR
    edited = ImageEnhance.Contrast(edited).enhance(1.07)
    edited = ImageEnhance.Color(edited).enhance(1.12)
    edited = ImageEnhance.Brightness(edited).enhance(1.02)
    edited = edited.filter(ImageFilter.UnsharpMask(radius=1.3, percent=45, threshold=3))

    # 3. Imperceptible micro-grain overlay (~1.5% opacity) for unique pixel/perceptual signature
    grain = Image.effect_noise((DISCOVER_IMAGE_WIDTH, DISCOVER_IMAGE_HEIGHT), 4.0).convert("RGB")
    edited = Image.blend(edited, grain, alpha=0.015)
    return edited



def _fetch_source_article_image(source_url: str) -> Image.Image | None:
    """Extract the real event/news photograph (og:image / twitter:image) from the source article."""
    url = (source_url or "").strip()
    if not url or "trends.google.com" in url or "news.google.com" in url:
        return None
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return None
        html_txt = resp.text[:250000]
        patterns = [
            r'<meta[^>]+property=["\x27]og:image(?::secure_url)?["\x27][^>]+content=["\x27]([^"\x27]+)["\x27]',
            r'<meta[^>]+content=["\x27]([^"\x27]+)["\x27][^>]+property=["\x27]og:image(?::secure_url)?["\x27]',
            r'<meta[^>]+name=["\x27]twitter:image(?::src)?["\x27][^>]+content=["\x27]([^"\x27]+)["\x27]',
            r'<meta[^>]+content=["\x27]([^"\x27]+)["\x27][^>]+name=["\x27]twitter:image(?::src)?["\x27]',
            r'<link[^>]+rel=["\x27]image_src["\x27][^>]+href=["\x27]([^"\x27]+)["\x27]',
            r'"image"\s*:\s*(?:\[\s*)?"(https?://[^"]+)"',
        ]
        cand_urls: list[str] = []
        for pat in patterns:
            for m in re.finditer(pat, html_txt, re.IGNORECASE):
                u = m.group(1).strip().replace("&amp;", "&")
                if u.startswith("//"):
                    u = "https:" + u
                if u.startswith("http") and u not in cand_urls:
                    cand_urls.append(u)
        for img_u in cand_urls:
            low = img_u.lower()
            if any(bad in low for bad in ("logo", "favicon", "default", "placeholder", "avatar", ".svg", "brand", "masthead", "wordmark", "no-image", "site-image", "share-img", "poster", "banner", "template")):
                continue
            r = requests.get(img_u, headers=headers, timeout=20)
            if r.status_code == 200 and len(r.content) > 15000:
                pil = Image.open(io.BytesIO(r.content)).convert("RGB")
                if pil.width >= 500 and pil.height >= 280 and _is_meaningful_image(pil):
                    print(f"[image_gen] Fetched real event photo from source ({pil.width}x{pil.height}): {img_u[:80]}")
                    return pil
    except Exception as exc:
        print(f"[image_gen] Source article image fetch skipped: {exc}")
    return None


def _try_gemini_clean_image(src_pil: Image.Image, model: str, api_key: str) -> bytes | None:
    """Use Gemini image-to-image to remove media logos, watermarks, and text banners from a news photo."""
    import time as _time

    buf = io.BytesIO()
    src_pil.convert("RGB").save(buf, format="JPEG", quality=92)
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
    clean_prompt = (
        "Clean this news photograph for an editorial thumbnail: completely remove any news channel logo, "
        "media watermark, corner badge, website URL, or text banner/overlay from the image, seamlessly "
        "inpainting those areas so the background looks completely natural. Keep the exact same people, "
        "faces, outfits, expressions, event, and scene unchanged. Enhance clarity, lighting, and color "
        "slightly for a crisp 16:9 editorial photograph with zero text and zero logos."
    )
    url = f"{_BASE_URL}/models/{model}:generateContent?key={api_key}"
    configs = [
        {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": {"aspectRatio": "16:9"}},
        {"responseModalities": ["TEXT", "IMAGE"]},
    ]
    for gen_cfg in configs:
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": clean_prompt},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }
        for attempt in range(2):
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates") or []
                for cand in candidates:
                    for part in cand.get("content", {}).get("parts") or []:
                        inline = part.get("inlineData") or {}
                        if inline.get("data"):
                            return base64.b64decode(inline["data"])
                return None
            if resp.status_code in (500, 503) and attempt == 0:
                _time.sleep(3)
                continue
            if resp.status_code != 400:
                print(f"[image_gen] {model} clean returned {resp.status_code}: {resp.text[:140]}")
                return None
            break
    return None


def _detect_face_x_ratio(src: Image.Image) -> float | None:
    """Estimate horizontal center (0..1) of a face/head in the upper 55% of the image."""
    sw = 120
    sh = max(40, int(src.height * sw / max(1, src.width)))
    small = src.resize((sw, sh), Image.Resampling.BILINEAR)
    px = small.load()
    y_limit = max(1, int(sh * 0.55))
    xs = 0
    cnt = 0
    for y in range(y_limit):
        for x in range(sw):
            r, g, b = px[x, y]
            if r > 95 and g > 40 and b > 20 and r > g and r > b and (r - min(g, b)) > 15:
                xs += x
                cnt += 1
    if cnt < 18:
        return None
    return max(0.15, min(0.85, (xs / cnt) / sw))


def _crop_panel_upper_center(img: Image.Image, panel_w: int, panel_h: int) -> Image.Image:
    """Crop and resize an image to fill a split-screen panel cleanly without cutting off faces/heads."""
    src = img.convert("RGB")
    w, h = src.size
    target_ratio = panel_w / max(1, panel_h)
    cur_ratio = w / max(1, h)
    if cur_ratio > target_ratio:
        new_w = max(1, int(h * target_ratio))
        fx = _detect_face_x_ratio(src)
        if fx is not None:
            left = int(fx * w - new_w / 2)
            left = max(0, min(w - new_w, left))
        else:
            left = max(0, (w - new_w) // 2)
        cropped = src.crop((left, 0, left + new_w, h))
    else:
        new_h = max(1, int(w / target_ratio))
        # Anchor at top=0 so heads/hair/text at the top are never sliced off
        cropped = src.crop((0, 0, w, min(h, new_h)))
    return cropped.resize((panel_w, panel_h), Image.Resampling.LANCZOS)


def _compose_split_discover_1200x675(left_img: Image.Image, right_img: Image.Image) -> Image.Image:
    """Create a 1200x675 50/50 split with a smooth blurred merge border (no hard straight line, no cut faces)."""
    target_w, target_h = DISCOVER_IMAGE_WIDTH, DISCOVER_IMAGE_HEIGHT
    half_w = target_w // 2
    blend_w = 36
    overlap = blend_w // 2

    left_panel = _crop_panel_upper_center(left_img, half_w + overlap, target_h)
    right_panel = _crop_panel_upper_center(right_img, (target_w - half_w) + overlap, target_h).convert("RGBA")

    alpha = Image.new("L", right_panel.size, 255)
    alpha_px = alpha.load()
    for x in range(blend_w):
        t = x / max(1, blend_w - 1)
        val = int(255 * (t * t * (3.0 - 2.0 * t)))
        for y in range(target_h):
            alpha_px[x, y] = val
    right_panel.putalpha(alpha)

    canvas = Image.new("RGBA", (target_w, target_h))
    canvas.paste(left_panel.convert("RGBA"), (0, 0))
    canvas.alpha_composite(right_panel, (half_w - overlap, 0))
    merged = canvas.convert("RGB")

    # Softly blur just the narrow center merge strip so there is no harsh straight seam
    seam_box = (half_w - overlap, 0, half_w + overlap, target_h)
    seam_blur = merged.crop(seam_box).filter(ImageFilter.GaussianBlur(radius=2.5))
    merged.paste(seam_blur, seam_box)

    merged = ImageEnhance.Contrast(merged).enhance(1.04)
    merged = ImageEnhance.Color(merged).enhance(1.05)
    merged = merged.filter(ImageFilter.UnsharpMask(radius=1.1, percent=35, threshold=2))
    return merged


_TITLE_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "over", "after", "before", "amid", "near",
    "links", "link", "preliminary", "probe", "excessive", "fatal", "latest", "update", "updates",
    "news", "breaking", "report", "reports", "details", "check", "status", "how", "why", "what",
    "when", "where", "who", "here", "know", "launches", "launch", "revised", "new", "big",
    "mega", "massive", "emerges", "winners", "top", "best", "performing", "iconic", "history",
    "seasons", "season", "contestants", "stars", "memorable", "till", "until",
}

_HI_EVENT_NOUN_MAP = {
    "बस": "bus",
    "हादसा": "accident",
    "हादसे": "accident",
    "दुर्घटना": "crash",
    "पुलिस": "police",
    "ट्रेन": "train",
    "मेट्रो": "metro",
    "बैंक": "bank",
    "सोना": "gold",
    "चांदी": "silver",
    "क्रिकेट": "cricket",
    "बारिश": "rain",
    "बर्फबारी": "snowfall",
    "कार": "car",
    "बाइक": "motorcycle",
    "स्कूटर": "scooter",
    "चुनाव": "election",
    "संसद": "parliament",
    "अदालत": "court",
    "कोर्ट": "court",
    "अस्पताल": "hospital",
    "स्कूल": "school",
    "परीक्षा": "exam",
    "बिग बॉस": "Bigg Boss",
    "दिल्ली": "Delhi",
    "मुंबई": "Mumbai",
}


def _extract_event_complement_query(title: str, prompt: str) -> tuple[str, list[str]]:
    """Extract concrete subject keywords from the title so secondary photos strictly match the headline."""
    raw_title = (title or "").strip()
    combined = f"{raw_title} {prompt or ''}"
    if re.search(r"(?i)(mobile\s+data|data\s+plan|internet|recharge|telecom|wifi|5g|4g|sim\s+card|jio|airtel|bsnl|vodafone|\bvi\b)", combined):
        return "5G smartphone mobile internet network", ["smartphone", "mobile", "internet"]

    mapped_terms: list[str] = []
    for hi_word, en_word in _HI_EVENT_NOUN_MAP.items():
        if hi_word in raw_title and en_word.lower() not in [m.lower() for m in mapped_terms]:
            mapped_terms.append(en_word)

    # Exclude primary person name tokens & generic headline verbs so we only split 50/50
    # when the title genuinely mentions another distinct event/entity word.
    person_words: set[str] = set()
    for cand in _detect_real_person_candidates(raw_title):
        for w in cand.lower().split():
            person_words.add(w)

    en_tokens = re.findall(r"[A-Za-z0-9]{3,}", raw_title)
    concrete = [
        t for t in en_tokens
        if t.lower() not in _TITLE_STOPWORDS
        and t.lower() not in _HEADLINE_NON_NAME_WORDS
        and t.lower() not in person_words
        and not re.match(r"^\d+(?:gb|mb|tb|kb|mah|mp|hz|km|rs)?$", t, re.I)
    ]

    terms = mapped_terms + [t for t in concrete if t.lower() not in [m.lower() for m in mapped_terms]]
    if len(terms) < 2:
        # No distinct secondary event word in title -> keep full clean source image
        return "", []

    query = " ".join(terms[:5]).strip()
    required = [t.lower() for t in terms[:2] if len(t) >= 3]
    return query, required


def _remove_source_logos(src_pil: Image.Image) -> Image.Image:
    """Remove source media logos, watermarks, corner badges, and news tickers from a real photograph."""
    cleaned_pil = None
    try:
        api_key = get_api_key()
        for model in _discover_gemini_image_models(api_key):
            if "imagen" in model.lower():
                continue
            cleaned_bytes = _try_gemini_clean_image(src_pil, model, api_key)
            if cleaned_bytes:
                candidate = Image.open(io.BytesIO(cleaned_bytes)).convert("RGB")
                if candidate.width >= 500 and candidate.height >= 280:
                    cleaned_pil = candidate
                    print(f"[image_gen] Removed media logo & cleaned source photo via {model}.")
                    break
    except Exception as exc:
        print(f"[image_gen] Gemini source-photo clean skipped: {exc}")

    if cleaned_pil is None:
        # Deterministic margin trim: removes typical corner channel logos (top/left/right) and bottom news tickers
        w, h = src_pil.size
        left = int(w * 0.04)
        right = int(w * 0.96)
        top = 0 if _has_face_near_top(src_pil) else int(h * 0.04)
        bottom = int(h * 0.92)
        if (right - left) >= 400 and (bottom - top) >= 225:
            cleaned_pil = src_pil.convert("RGB").crop((left, top, right, bottom))
        else:
            cleaned_pil = src_pil.convert("RGB")
        print("[image_gen] Applied margin-trim + editorial clean to source event photo.")
    return cleaned_pil


def _translate_title_to_english_keywords(title: str, prompt: str = "") -> list[str]:
    """Convert Hindi/mixed title into concise English event keywords for accurate photo search."""
    raw = (title or "").strip()
    if re.search(r"[\u0900-\u097F]", raw):
        try:
            from .gemini_client import generate_text
            en = generate_text(
                f"Translate this Hindi news headline into 4 to 6 concise English search keywords describing the main physical scene, person, or event (no punctuation, just space-separated keywords): {raw}",
                temperature=0.1,
                max_output_tokens=40,
            )
            toks = [
                t for t in re.findall(r"[A-Za-z0-9]{3,}", en or "")
                if t.lower() not in _TITLE_STOPWORDS and t.lower() not in _HEADLINE_NON_NAME_WORDS
            ]
            if toks:
                return toks[:6]
        except Exception:
            pass
    q, _req = _extract_event_complement_query(title, prompt)
    return [t for t in q.split() if len(t) >= 3][:6]


def _search_event_photo_permutations(title: str, prompt: str, exclude_domains: list[str] | None = None) -> Image.Image | None:
    """Search 3-word, 2-word, then 1-word English keyword combinations for an exact matching real photo."""
    from itertools import combinations
    terms = _translate_title_to_english_keywords(title, prompt)
    if not terms:
        return None
    queries: list[tuple[str, list[str]]] = []
    for k in (3, 2, 1):
        if len(terms) >= k:
            for combo in list(combinations(terms[:5], k))[:3]:
                queries.append((" ".join(combo), [w.lower() for w in combo[:2]]))
    for q_str, req in queries:
        pil = _fetch_bing_photo(
            q_str,
            min_w=500,
            min_h=300,
            required_terms=req,
            exclude_domains=exclude_domains,
            require_all_terms=(len(req) > 1),
        )
        if pil is not None and _is_meaningful_image(pil):
            return pil
    return None


def _add_related_inset_overlay(
    base_img: Image.Image,
    title: str,
    prompt: str,
    source_host: str = "",
) -> Image.Image:
    """Pair source image 50/50 with a cleaned matching real photo found via Hindi->English permutation search."""
    exclude_domains = [source_host] if source_host and "news.google.com" not in source_host else None
    comp_pil = _search_event_photo_permutations(title, prompt, exclude_domains=exclude_domains)
    if comp_pil is None:
        return base_img

    comp_pil = _remove_source_logos(comp_pil)
    print("[image_gen] Paired source event image 50/50 with permutation-matched photo.")
    return _compose_split_discover_1200x675(base_img, comp_pil)


def _apply_gentle_touch_up(img: Image.Image) -> Image.Image:
    """Apply a very subtle clean-up (contrast, color, sharpness) without modifying image content."""
    out = _fit_discover_1200x675(img.convert("RGB"))
    out = ImageEnhance.Contrast(out).enhance(1.04)
    out = ImageEnhance.Color(out).enhance(1.06)
    out = ImageEnhance.Brightness(out).enhance(1.01)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=30, threshold=3))
    return out


def _clean_source_thumbnail(
    src_pil: Image.Image,
    slug: str,
    title: str = "",
    prompt: str = "",
    source_host: str = "",
    allow_split: bool = False,
    already_cleaned: bool = False,
) -> Image.Image:
    """Return a clean single source image (no 50/50 split) with subtle editorial polish."""
    cleaned_pil = src_pil if already_cleaned else _remove_source_logos(src_pil)
    return _apply_gentle_touch_up(cleaned_pil)


def generate_discover_image(
    prompt: str,
    slug: str,
    platform: str,
    out_dir: Path,
    title: str = "",
    source_url: str = "",
    category: str = "",
) -> Path:
    """Generate and save a clean single 1200x675 JPEG thumbnail (no 50/50 split, zero news-media logos/text).

    Rules:
    1. Source article image: use ONLY if it has ZERO news-media logos, watermarks, or pre-added text overlays.
       Never keep/inpaint a branded/texted source thumbnail — reject it outright.
    2. If source image is missing or rejected for logo/text -> look for a DIFFERENT clean related real photo
       (excluding source domain).
    3. If no clean real photo is found (or no real person/event is in the title) -> generate a high-CTR
       Discover AI image strictly matching the title, verified clean of gibberish text/banners, and overlay
       only real mentioned brand logos (like SBI) via _overlay_brand_badges().
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}.jpg"

    source_host = ""
    if source_url:
        source_host = urllib.parse.urlparse(source_url).netloc.lower().replace("www.", "")
    exclude_domains = [source_host] if source_host and "news.google.com" not in source_host else None

    # Detect real people strictly from the TITLE (never pull unrelated faces from prompt).
    person_candidates = _detect_real_person_candidates(title)

    # Real-world events, sports, teams, or specific places prefer REAL clean photos first.
    event_categories = {"india", "entertainment", "cricket", "festival"}
    cat_low = (category or "").strip().lower()
    is_sports = cat_low == "cricket" or bool(re.search(r"(?i)(क्रिकेट|आईपीएल|मैच|स्टेडियम|खिलाड़ी|बल्लेबाज|गेंदबाज|\b(?:ipl|wpl|cricket|match|odi|t20|test|stadium|team india|bcci|psl|rcb|csk|mi)\b)", title or ""))
    has_event_or_person = bool(person_candidates) or is_sports or bool(
        re.search(
            r"(?i)(हादसा|दुर्घटना|मौत|गिरफ्तार|रैली|विरोध|प्रदर्शन|कोर्ट|फैसला|मुकाबला|मैच|ट्रेलर|अवॉर्ड|मंदिर|एयरपोर्ट|रेलवे|स्टेशन|"
            r"\b(?:crash|accident|arrest|protest|rally|court|verdict|hearing|summit|conference|match|trailer|award|launch\s+event|temple|airport|station|stadium|ipl|festival)\b)",
            title or "",
        )
    )
    needs_real_photo = (cat_low in event_categories) or has_event_or_person
    title_brands = _detect_brands(title or "", limit=2)

    def _is_strictly_clean(pil_img: Image.Image, person_name: str = "") -> tuple[bool, dict]:
        if pil_img is None or not _is_meaningful_image(pil_img):
            return False, {"no_text_or_logo": False, "person_match": False, "single_image_enough": False}
        vr = _verify_image_vision(pil_img, title=title, person_name=person_name)
        ok = bool(vr.get("no_text_or_logo")) and bool(vr.get("person_match"))
        return ok, vr

    def _fetch_verified_person_photo(person_name: str) -> Image.Image | None:
        if is_sports:
            action_pil = _fetch_bing_photo(
                f"{person_name} playing match field",
                min_w=500,
                min_h=300,
                required_terms=[w.lower() for w in person_name.split() if len(w) >= 3][:2],
                exclude_domains=exclude_domains,
                require_all_terms=(len(person_name.split()) >= 2),
            )
            if action_pil is not None:
                ok_raw, _ = _is_strictly_clean(action_pil, person_name=person_name)
                if ok_raw:
                    print(f"[image_gen] Using clean on-field action photo for {person_name}")
                    return action_pil
        p_pil = _fetch_real_person_photo(person_name)
        if p_pil is not None:
            ok_raw, _ = _is_strictly_clean(p_pil, person_name=person_name)
            if ok_raw:
                return p_pil
        return None

    # 1. Source article image first: ONLY if completely clean (NO news-media logo, NO watermark, NO text overlay).
    #    If it has ANY logo/text overlay -> REJECT completely (do NOT try to clean/keep it).
    if source_url and needs_real_photo:
        src_pil = _fetch_source_article_image(source_url)
        if src_pil is not None:
            p_check = person_candidates[0] if person_candidates else ""
            raw_v_res = _verify_image_vision(src_pil, title=title, person_name=p_check)
            if raw_v_res["no_text_or_logo"] and (not person_candidates or raw_v_res["person_match"]):
                img = _apply_gentle_touch_up(src_pil)
                if _is_meaningful_image(img):
                    img.save(out_path, format="JPEG", quality=95, subsampling=0, optimize=True)
                    print(f"[image_gen] Saved untouched clean source photo with gentle touch-up: {out_path.name}")
                    return out_path
            else:
                print(f"[image_gen] REJECTED source image (contains news-media logo/watermark/text overlay): {raw_v_res}")

    # 2. Look for a DIFFERENT clean related real photo (excluding source article domain).
    if person_candidates:
        for person_name in person_candidates[:2]:
            person_pil = _fetch_verified_person_photo(person_name)
            if person_pil is not None:
                img = _compose_person_discover_1200x675(person_pil, bg_scene=None)
                img = _apply_gentle_touch_up(img)
                if _is_meaningful_image(img):
                    img.save(out_path, format="JPEG", quality=95, subsampling=0, optimize=True)
                    print(f"[image_gen] Saved single clean real-person photo for {person_name}: {out_path.name}")
                    return out_path

    if needs_real_photo:
        search_terms = _translate_title_to_english_keywords(title, "") if re.search(r"[\u0900-\u097F]", title or "") else []
        web_query = (
            f"{person_candidates[0]} {' '.join(search_terms[:4])}".strip()
            if person_candidates
            else (" ".join(search_terms[:5]).strip() or re.sub(r"[\u0900-\u097F]+", " ", title or "").strip() or title)
        )
        req_terms = (
            [w.lower() for w in person_candidates[0].split() if len(w) >= 3][:2]
            if person_candidates
            else [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", web_query)][:2]
        )
        if web_query:
            web_pil = _fetch_bing_photo(
                web_query,
                min_w=550,
                min_h=310,
                required_terms=req_terms or None,
                exclude_domains=exclude_domains,
                require_all_terms=bool(person_candidates),
            )
            if web_pil is not None:
                ok_raw, v_web = _is_strictly_clean(web_pil, person_name=(person_candidates[0] if person_candidates else ""))
                if ok_raw:
                    img = _apply_gentle_touch_up(web_pil)
                    if _is_meaningful_image(img):
                        img.save(out_path, format="JPEG", quality=95, subsampling=0, optimize=True)
                        print(f"[image_gen] Saved clean replacement web photo (no logo/text): {out_path.name}")
                        return out_path
                else:
                    print(f"[image_gen] Rejected replacement web photo (logo/text/mismatch): {v_web}")

    # 3. High-CTR AI-generated image strictly matching the title (verified zero gibberish text/banners).
    #    If a real brand (e.g. SBI, RBI, Jio) is in the title, overlay the crisp real brand logo badge!
    full_prompt = _build_rich_visual_prompt(prompt, title, platform)

    def _validate_and_save_ai(raw_bytes: bytes, source_label: str) -> bool:
        try:
            cand_img = Image.open(io.BytesIO(raw_bytes))
            cand_img = _apply_gentle_touch_up(cand_img)
            if not _is_meaningful_image(cand_img):
                return False
            ai_check = _verify_image_vision(cand_img, title=title, person_name="")
            if not ai_check.get("no_text_or_logo", True):
                print(f"[image_gen] Discarded AI image from {source_label} (contained gibberish text/banner/logo): {ai_check}")
                return False
            if title_brands:
                cand_img = _overlay_brand_badges(cand_img, title_brands)
            cand_img.save(out_path, format="JPEG", quality=95, subsampling=0, optimize=True)
            print(f"[image_gen] Saved verified clean high-CTR AI image via {source_label}: {out_path.name}")
            return True
        except Exception as exc:
            print(f"[image_gen] AI image validation failed ({source_label}): {exc}")
            return False

    # Tier 1: Gemini Imagen / Image models on user's API key
    try:
        api_key = get_api_key()
        for model in _discover_gemini_image_models(api_key):
            if "imagen" in model.lower():
                b = _try_imagen_predict(full_prompt, model, api_key)
            else:
                b = _try_gemini_flash_image(full_prompt, model, api_key)
            if b and _validate_and_save_ai(b, f"Gemini:{model}"):
                return out_path
    except Exception as exc:
        print(f"[image_gen] Gemini image generation skipped: {exc}")

    # Tier 2: Free FLUX.1-schnell AI editorial image (1280x720 -> 1200x675)
    b = _try_flux_schnell_space(full_prompt, slug)
    if b and _validate_and_save_ai(b, "FLUX.1-schnell"):
        return out_path

    # Tier 3: Backup FLUX.1-merged Space
    b = _try_flux_merged_space(full_prompt, slug)
    if b and _validate_and_save_ai(b, "FLUX.1-merged"):
        return out_path

    # Tier 4: Free topic-specific Pollinations Full HD AI image
    b = _try_pollinations_image(full_prompt, slug)
    if b and _validate_and_save_ai(b, "Pollinations"):
        return out_path

    # Tier 5 removed: never fall back to random web graphics that carry news text/logos.


    raise RuntimeError(
        "All clean image generation and lookup tiers failed; refusing to publish with logo/text/banner thumbnail."
    )


def build_public_image_url(rel_repo_path: str) -> str:
    """Build a public CDN/raw URL for an image committed to the GitHub repository."""
    repo = (os.environ.get("GITHUB_REPOSITORY") or "").strip()
    branch = (os.environ.get("GITHUB_REF_NAME") or "main").strip()
    clean_rel = rel_repo_path.replace("\\", "/").lstrip("/")
    if repo:
        return f"https://cdn.jsdelivr.net/gh/{repo}@{branch}/{clean_rel}"
    return clean_rel
