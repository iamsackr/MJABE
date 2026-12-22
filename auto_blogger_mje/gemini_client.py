"""Shared LLM helper: Gemini first, then free Groq / NVIDIA / OpenRouter fallback.

Fixes from the 18-Dec-2026 log:
- Dead models (404) and quota-exhausted models (429) are remembered for the
  whole run, so they are not retried on every single call.
- No 5-second sleep on 429: daily quota does not refill in 5 seconds.
- Max 3 Gemini models per call, then it moves to the free fallback providers
  instead of trying 10+ Gemini models again and again.
"""

import inspect
import json
import os
import re
import time

import requests

from .config import GEMINI_TEXT_FALLBACKS, GEMINI_TEXT_MODEL

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DISCOVERED_MODEL: str | None = None
_DISCOVERED_MODELS_CACHE: list[str] | None = None
_DEAD_MODELS: set[str] = set()
_EXHAUSTED_MODELS: set[str] = set()
_DEAD_PROVIDER_MODELS: set[tuple[str, str]] = set()
_PROVIDER_COOLDOWN: dict[tuple[str, str], float] = {}
_PROVIDER_MODELS_CACHE: dict[str, list[str]] = {}
_WARNED_NO_FALLBACK = False


class LLMProvidersExhausted(RuntimeError):
    """Every provider is rate-limited/dead right now. Caller should queue and stop,
    not crash (a crash makes the workflow retry immediately and burn more quota)."""

# Free OpenAI-compatible fallback providers, tried in this order.
# Model names can be changed from GitHub Secrets / env without code change:
# GROQ_MODEL, NVIDIA_MODEL, OPENROUTER_MODEL
_FALLBACK_PROVIDERS = [
    (
        "Groq",
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1/chat/completions",
        "GROQ_MODEL",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
    ),
    (
        "NVIDIA",
        "NVIDIA_API_KEY",
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "NVIDIA_MODEL",
        # nemotron-3-super-120b-a12b returned 410 Gone (retired) on 19-Dec-2026.
        ["nvidia/llama-3.1-nemotron-70b-instruct", "openai/gpt-oss-20b", "meta/llama-3.3-70b-instruct"],
    ),
    (
        "Cerebras",
        "CEREBRAS_API_KEY",
        "https://api.cerebras.ai/v1/chat/completions",
        "CEREBRAS_MODEL",
        ["llama-3.3-70b", "qwen-3-32b"],
    ),
    (
        "Mistral",
        "MISTRAL_API_KEY",
        "https://api.mistral.ai/v1/chat/completions",
        "MISTRAL_MODEL",
        ["mistral-small-latest", "open-mistral-nemo"],
    ),
    (
        "OpenRouter",
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_MODEL",
        ["openrouter/free", "z-ai/glm-5.3:free"],
    ),
    (
        "HuggingFace",
        "HF_TOKEN",
        "https://router.huggingface.co/v1/chat/completions",
        "HF_TEXT_MODEL",
        ["Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"],
    ),
]


_AI_USAGE_LOG: list[dict] = []


def _infer_caller_step() -> str:
    for frame in inspect.stack()[2:]:
        mod = frame.frame.f_globals.get("__name__", "").rsplit(".", 1)[-1]
        fn = frame.function
        if mod != "gemini_client" and fn not in ("<module>", "generate_text"):
            return f"{mod}.{fn}"
    return "unknown"


def record_ai_usage(step: str, provider: str, model: str, elapsed_s: float = 0.0, status: str = "ok") -> None:
    _AI_USAGE_LOG.append({
        "step": step or "unknown",
        "provider": provider,
        "model": model,
        "elapsed_s": round(elapsed_s, 1),
        "status": status,
    })


def print_ai_summary() -> None:
    print("\n================ AI USAGE SUMMARY ================")
    if not _AI_USAGE_LOG:
        print("No AI provider calls recorded in this run.")
        print("==================================================\n")
        return
    print(f"{'#':<3} {'Step':<34} {'Provider':<11} {'Model':<34} {'Time':<7} {'Status'}")
    for idx, row in enumerate(_AI_USAGE_LOG, 1):
        print(f"{idx:<3} {row['step'][:34]:<34} {row['provider'][:11]:<11} {row['model'][:34]:<34} {row['elapsed_s']:<6.1f}s {row['status']}")
    print("==================================================\n")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write("\n### AI Usage Summary\n\n| # | Step | Provider | Model | Time | Status |\n|---|---|---|---|---|---|\n")
                for idx, row in enumerate(_AI_USAGE_LOG, 1):
                    fh.write(f"| {idx} | {row['step']} | {row['provider']} | {row['model']} | {row['elapsed_s']:.1f}s | {row['status']} |\n")
        except Exception:
            pass

def get_api_key() -> str:
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Add it to GitHub Secrets or your local environment."
        )
    return key


def _discover_text_models(api_key: str) -> list[str]:
    """Query ListModels once per run to find available generateContent models."""
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is not None:
        return _DISCOVERED_MODELS_CACHE
    try:
        resp = requests.get(f"{_BASE_URL}/models?key={api_key}", timeout=20)
        if resp.status_code != 200:
            return []
        models = resp.json().get("models") or []
        flash_candidates = []
        other_candidates = []
        skip_terms = ("vision", "image", "tts", "audio", "embedding", "deep-research", "robotics", "computer-use", "omni", "live")
        for m in models:
            name = (m.get("name") or "").replace("models/", "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods or "gemini" not in name.lower():
                continue
            if any(t in name.lower() for t in skip_terms):
                continue
            if "flash" in name.lower():
                flash_candidates.append(name)
            else:
                other_candidates.append(name)
        def _ver(n):
            m = re.search(r"gemini-(\d+)\.(\d+)", n)
            return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        # Newest full flash first; lite variants last (their quota dies first).
        flash_candidates.sort(key=lambda n: ("lite" in n, tuple(-x for x in _ver(n))))
        ordered = flash_candidates + other_candidates
        if ordered:
            print(f"[gemini] Discovered available models: {ordered[:4]}")
        _DISCOVERED_MODELS_CACHE = ordered
        return ordered
    except Exception:
        return []


_PROVIDER_MODELS_URL = {
    "NVIDIA": "https://integrate.api.nvidia.com/v1/models",
    "OpenRouter": "https://openrouter.ai/api/v1/models",
}
_NON_CHAT_TERMS = (
    "embed", "rerank", "vision", "audio", "tts", "speech", "image",
    "guard", "safety", "clip", "parse", "reward", "detector", "ocr",
    "translate", "code-embed", "nv-embed", "whisper", "diffusion",
    # Reasoning / vision-language models leak chain-of-thought into the
    # article ("let me...", "the reference says..."). Never write with them.
    "-vl", "vl-", "reasoning", "thinking", "qwq", "-r1", "ultra", "super",
)
_PREFERRED_FAMILIES = ("llama", "qwen", "deepseek", "glm", "kimi", "mistral", "gemma")


def _discover_provider_models(provider: str, api_key: str) -> list[str]:
    """Ask the provider which chat models exist right now.

    Hardcoded NVIDIA names keep returning 410 Gone as models retire
    (three in a row on 19-Dec-2026). The /models list is free to query
    and always current, same trick already used for Gemini.
    """
    if provider in _PROVIDER_MODELS_CACHE:
        return _PROVIDER_MODELS_CACHE[provider]
    url = _PROVIDER_MODELS_URL.get(provider)
    found: list[str] = []
    if url:
        try:
            resp = requests.get(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=20,
            )
            if resp.status_code == 200:
                scored = []
                for item in resp.json().get("data") or []:
                    model_id = (item.get("id") or "").strip()
                    low = model_id.lower()
                    if not model_id or any(t in low for t in _NON_CHAT_TERMS):
                        continue
                    if provider == "OpenRouter":
                        pricing = item.get("pricing") or {}
                        try:
                            free = float(pricing.get("prompt") or 0) == 0 and float(pricing.get("completion") or 0) == 0
                        except (TypeError, ValueError):
                            free = low.endswith(":free")
                        if not free:
                            continue
                    size_match = re.search(r"(\d+(?:\.\d+)?)b\b", low)
                    size = float(size_match.group(1)) if size_match else 30.0
                    if size < 7:
                        continue
                    # Biggest is not best: the 550B reasoning model wrote
                    # the worst articles. Prefer proven instruct chat models.
                    score = min(size, 70.0)
                    if any(f in low for f in _PREFERRED_FAMILIES):
                        score += 40
                    if "nemotron" in low or "gpt-oss" in low:
                        score += 5
                    if "instruct" in low or "chat" in low:
                        score += 30
                    scored.append((score, model_id))
                scored.sort(reverse=True)
                found = [m for _, m in scored[:6]]
                if found:
                    print(f"[llm] {provider} live models: {found[:3]}")
        except Exception as exc:
            print(f"[llm] {provider} model discovery failed ({exc}); using defaults.")
    _PROVIDER_MODELS_CACHE[provider] = found
    return found


def _retry_after_seconds(resp) -> float | None:
    """Seconds to wait from Retry-After / rate-limit reset headers, if present."""
    raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    reset = resp.headers.get("x-ratelimit-reset-tokens") or ""
    total = 0.0
    for value, unit in re.findall(r"([0-9.]+)(ms|s|m|h)", reset):
        total += float(value) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total or None


def providers_degraded() -> bool:
    """True once any Gemini model has hit quota this run (save optional calls)."""
    return bool(_EXHAUSTED_MODELS)


def _looks_broken(text, response_mime_type):
    """Return a reason if model output is unusable, else ''.

    A provider returning garbage used to count as success, so the next
    provider (OpenRouter) was never tried and the garbage went to the
    quality gate. Broken output now falls through to the next model.
    """
    low = (text or "").lower()
    meta = (
        r"\blet me (think|check|see|analy[sz]e|work)\b",
        r"\bwait,?\s+(the|let|i)\b",
        r"\bthe reference (says|states|mentions|provided|material)\b",
        r"\bthe article provided\b",
        r"\bas an ai\b",
        r"\bi need to (write|rewrite|check|fix)\b",
        r"\bthe user (wants|asked)\b",
    )
    if sum(1 for pattern in meta if re.search(pattern, low)) >= 2:
        return "reasoning/meta text leaked into output"
    if response_mime_type == "application/json":
        try:
            extract_json(text)
        except Exception:
            return "invalid or truncated JSON"
    plain = re.sub(r"<[^>]+>", " ", text or "")
    sentences = [
        s.strip().lower()
        for s in re.split(r"(?<=[.!?])\s+", plain)
        if len(s.split()) >= 6
    ]
    if sentences and max(sentences.count(s) for s in set(sentences)) >= 3:
        return "same sentence repeated 3+ times"
    return ""


def _try_fallback_providers(prompt, system_instruction, temperature, response_mime_type, max_output_tokens=3072, step_name=""):
    """Try Groq, then NVIDIA, then OpenRouter. Return text or None.

    429 handling: Groq free tier is 8K tokens/minute, so most 429s clear in
    under a minute. Wait out a short Retry-After and retry the SAME model once
    instead of instantly burning every other provider. OpenRouter free caps
    are per-account and failed attempts count, so one 429 ends that provider.
    """
    global _WARNED_NO_FALLBACK
    any_key = False
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    for provider, env_key, url, model_env, default_models in _FALLBACK_PROVIDERS:
        api_key = (os.environ.get(env_key) or "").strip()
        if not api_key:
            continue
        any_key = True
        models = []
        env_model = (os.environ.get(model_env) or "").strip()
        if env_model:
            models.append(env_model)
        # Live-discovered models first (hardcoded names retire -> 410),
        # defaults only as a safety net. Cap attempts per provider.
        for m in _discover_provider_models(provider, api_key) + list(default_models):
            if m not in models:
                models.append(m)
        models = models[:5]

        provider_capped = False
        for model in models:
            if provider_capped:
                break
            tag = (provider, model)
            if tag in _DEAD_PROVIDER_MODELS:
                continue
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            if provider == "OpenRouter":
                headers["HTTP-Referer"] = "https://www.socialkittools.com"
                headers["X-Title"] = "Social Kit Tools"
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                # Was 8192: prompt + 8192 alone blew Groq's 8K tokens/minute.
                "max_tokens": max_output_tokens,
            }
            if response_mime_type == "application/json":
                payload["response_format"] = {"type": "json_object"}

            for attempt in (1, 2):
                remaining = _PROVIDER_COOLDOWN.get(tag, 0) - time.time()
                if remaining > 75:
                    break
                if remaining > 0:
                    print(f"[llm] {provider} {model} cooling down; waiting {remaining:.0f}s...")
                    time.sleep(remaining + 1)
                try:
                    resp = requests.post(url, json=payload, headers=headers, timeout=(15, 120))
                    if resp.status_code == 400 and "response_format" in payload:
                        payload.pop("response_format")
                        resp = requests.post(url, json=payload, headers=headers, timeout=(15, 120))
                    if resp.status_code == 429:
                        wait = _retry_after_seconds(resp)
                        wait = 25.0 if wait is None else wait
                        _PROVIDER_COOLDOWN[tag] = time.time() + wait
                        if wait <= 75 and attempt == 1:
                            print(f"[llm] {provider} {model} hit 429; waiting {wait:.0f}s and retrying same model...")
                            time.sleep(wait + 1)
                            continue
                        print(f"[llm] {provider} {model} hit 429 (retry after {wait:.0f}s), trying next provider...")
                        if provider == "OpenRouter":
                            provider_capped = True
                        break
                    if resp.status_code in (401, 403, 404, 410):
                        print(f"[llm] {provider} {model} returned {resp.status_code}, skipping this model for this run.")
                        _DEAD_PROVIDER_MODELS.add(tag)
                        break
                    if resp.status_code != 200:
                        print(f"[llm] {provider} {model} returned {resp.status_code}: {resp.text[:160]}")
                        break
                    choices = resp.json().get("choices") or []
                    text = ""
                    if choices:
                        msg = choices[0].get("message") or {}
                        # NEVER fall back to reasoning_content: that is the
                        # model's private chain-of-thought, and publishing
                        # it is how "let me / the reference" reached articles.
                        text = (msg.get("content") or "").strip()
                    if text:
                        broken = _looks_broken(text, response_mime_type)
                        if broken:
                            print(f"[llm] {provider} {model} output rejected ({broken}); trying next model...")
                            _DEAD_PROVIDER_MODELS.add(tag)
                            break
                        print(f"[llm] Generated via {provider} ({model})")
                        record_ai_usage(step_name or _infer_caller_step(), provider, model, status="ok")
                        return text
                    break
                except requests.RequestException as exc:
                    print(f"[llm] {provider} {model} warning: {exc}")
                    break

    if not any_key and not _WARNED_NO_FALLBACK:
        _WARNED_NO_FALLBACK = True
        print("[llm] WARNING: GROQ_API_KEY / NVIDIA_API_KEY / OPENROUTER_API_KEY not set. "
              "Add at least one free key in GitHub Secrets, otherwise only Gemini quota is available.")
    return None

def generate_text(
    prompt: str,
    *,
    system_instruction: str = "",
    temperature: float = 0.8,
    response_mime_type: str = "text/plain",
    model: str = GEMINI_TEXT_MODEL,
    max_retries: int = 2,
    max_output_tokens: int | None = None,
    step_name: str = "",
) -> str:
    """Call Gemini with smart fallback, then free Groq/NVIDIA/OpenRouter."""
    global _DISCOVERED_MODEL
    _t0 = time.time()
    _step = step_name or _infer_caller_step()
    api_key = get_api_key()
    if max_output_tokens is None:
        max_output_tokens = 2048 if response_mime_type == "application/json" else 3072

    # Discover first (ListModels costs no generation quota): the newest flash
    # models often still have quota after lite/latest are exhausted, and they
    # must be tried BEFORE the free fallback providers, not after them.
    discovered = _discover_text_models(api_key)
    candidates = []
    for m in [_DISCOVERED_MODEL, model, *discovered[:6], *GEMINI_TEXT_FALLBACKS]:
        if m and m not in candidates and m not in _DEAD_MODELS and m not in _EXHAUSTED_MODELS:
            candidates.append(m)

    payload: dict = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": response_mime_type,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    last_err = None
    tried = 0
    for active_model in candidates:
        if tried >= 8:
            break
        tried += 1
        url = f"{_BASE_URL}/models/{active_model}:generateContent?key={api_key}"
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=(15, 120))
                if resp.status_code == 404:
                    print(f"[gemini] Model {active_model} returned 404, removing it for this run.")
                    _DEAD_MODELS.add(active_model)
                    last_err = RuntimeError(f"Model {active_model} returned 404")
                    break
                if resp.status_code == 429:
                    wait = _retry_after_seconds(resp)
                    if wait is not None and wait <= 60 and attempt < max_retries:
                        print(f"[gemini] Model {active_model} hit 429; waiting {wait:.0f}s and retrying...")
                        time.sleep(wait + 1)
                        continue
                    print(f"[gemini] Model {active_model} quota exhausted (429), removing it for this run.")
                    _EXHAUSTED_MODELS.add(active_model)
                    last_err = RuntimeError(f"Model {active_model} returned 429")
                    break
                if resp.status_code in (500, 502, 503, 504):
                    last_err = RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
                    if attempt < max_retries:
                        time.sleep(2 * attempt)
                        continue
                    break
                resp.raise_for_status()
                data = resp.json()
                cand = data.get("candidates") or []
                if not cand:
                    raise RuntimeError(f"Gemini returned no candidates: {data}")
                parts = cand[0].get("content", {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts).strip()
                if not text:
                    raise RuntimeError(f"Gemini returned empty text: {data}")
                broken = _looks_broken(text, response_mime_type)
                if broken:
                    raise RuntimeError(f"Gemini {active_model} output rejected: {broken}")
                _DISCOVERED_MODEL = active_model
                record_ai_usage(_step, "gemini", active_model, time.time() - _t0, "ok")
                return text
            except requests.RequestException as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(2 * attempt)

    # Gemini quota finished / models dead: use free fallback providers.
    text = _try_fallback_providers(prompt, system_instruction, temperature, response_mime_type, max_output_tokens, step_name=_step)
    if text:
        return text

    # Last chance only if no fallback key worked: try up to 2 discovered models.
    discovered = [m for m in discovered
                  if m not in _DEAD_MODELS and m not in _EXHAUSTED_MODELS][:2]
    for active_model in discovered:
        url = f"{_BASE_URL}/models/{active_model}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=(15, 120))
            if resp.status_code == 404:
                print(f"[gemini] Discovered model {active_model} returned 404, removing it for this run.")
                _DEAD_MODELS.add(active_model)
                last_err = RuntimeError(f"Model {active_model} returned 404")
                continue
            if resp.status_code == 429:
                print(f"[gemini] Discovered model {active_model} quota exhausted (429), removing it for this run.")
                _EXHAUSTED_MODELS.add(active_model)
                last_err = RuntimeError(f"Model {active_model} returned 429")
                continue
            resp.raise_for_status()
            cand = resp.json().get("candidates") or []
            parts = cand[0].get("content", {}).get("parts") or [] if cand else []
            text = "".join(p.get("text", "") for p in parts).strip()
            if text and not _looks_broken(text, response_mime_type):
                _DISCOVERED_MODEL = active_model
                record_ai_usage(_step, "gemini", active_model, time.time() - _t0, "ok")
                return text
        except Exception as exc:
            last_err = exc

    record_ai_usage(_step, "none", "exhausted", time.time() - _t0, "failed")
    raise LLMProvidersExhausted(
        f"All LLM providers failed. Gemini: {last_err}. "
        "Check GROQ_API_KEY / NVIDIA_API_KEY / OPENROUTER_API_KEY in GitHub Secrets."
    )


def extract_json(raw_text: str) -> dict:
    """Parse JSON from model output, stripping optional markdown fences or surrounding prose."""
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise
