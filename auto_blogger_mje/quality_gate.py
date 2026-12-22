"""Automatic quality gate: decides 'publish' or 'skip' with no human in the loop.

Fails closed: anything ungrounded or templated is skipped so only verified articles publish.
"""

import difflib
import re
from datetime import datetime, timezone
from typing import List

from .gemini_client import extract_json, generate_text

MIN_WORDS = 220
MAX_SOURCE_OVERLAP = 0.12      # share of 8-word runs copied from the source
MAX_UNSUPPORTED_NUMBERS = 1    # numbers in the article that appear nowhere in the source
MIN_JUDGE_SCORE = 5
MIN_ORIGINALITY_SCORE = 4
MIN_REPETITION_SCORE = 6
TITLE_SIMILARITY_LIMIT = 0.75


def _plain(html: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ngram_overlap(article_text: str, source_text: str, n: int = 8) -> float:
    a, b = article_text.lower().split(), source_text.lower().split()
    if len(a) < n or len(b) < n:
        return 0.0
    source_grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    total = len(a) - n + 1
    hits = sum(1 for i in range(total) if tuple(a[i:i + n]) in source_grams)
    return hits / max(1, total)


def _numbers(text: str) -> set:
    found = set()
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        cleaned = m.replace(",", "").rstrip(".")
        if not cleaned:
            continue
        try:
            if float(cleaned) > 31:          # ignore small counts and calendar days
                found.add(cleaned)
        except ValueError:
            pass
    return found


_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "as", "at", "by", "from", "into", "once", "when", "you", "your",
}


def _without_summary(html: str) -> str:
    """Drop the summary box: it is meant to echo the intro, so it must not
    count as body repetition."""
    return re.sub(
        r'(?is)<div[^>]*class="[^"]*skt-quick-takeaway[^"]*"[^>]*>.*?</div>',
        " ",
        html or "",
    )


def _repetition_problems(html: str, title: str) -> List[str]:
    """Catch the same fact restated across sections.

    Two signals: sentence pairs that share most of their content words,
    and content-word pairs repeated across three or more sentences.
    Title words are excluded from the second signal because naming the
    subject repeatedly is normal.
    """
    text = _plain(_without_summary(html))
    text = re.sub(r"\bSource:\s*.*$", "", text, flags=re.I).strip()
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]

    def tokens(sentence: str) -> List[str]:
        return [
            w for w in re.findall(r"[a-z0-9\u0900-\u097f]+", sentence.lower())
            if w not in _STOPWORDS and len(w) > 2
        ]

    token_sets = [set(tokens(sentence)) for sentence in sentences]
    similar_pairs = 0
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            a, b = token_sets[i], token_sets[j]
            if len(a) >= 5 and len(b) >= 5:
                if len(a & b) / min(len(a), len(b)) >= 0.5:
                    similar_pairs += 1

    title_tokens = set(tokens(title or ""))
    bigram_sentences = {}
    for sentence in sentences:
        words = tokens(sentence)
        grams = {
            (words[k], words[k + 1])
            for k in range(len(words) - 1)
            if not (words[k] in title_tokens and words[k + 1] in title_tokens)
            and not words[k].isdigit()
            and not words[k + 1].isdigit()
        }
        for gram in grams:
            bigram_sentences[gram] = bigram_sentences.get(gram, 0) + 1
    repeated = sorted(
        (" ".join(gram) for gram, count in bigram_sentences.items() if count >= 3)
    )

    problems = []
    if similar_pairs >= 3:
        problems.append(
            f"repetition: {similar_pairs} sentence pairs restate the same fact"
        )
    if len(repeated) >= 4:
        problems.append(
            "repetition: key phrases repeated across sections: "
            + ", ".join(repeated[:5])
        )
    return problems


_GENERIC_HEADING = re.compile(
    r"^(background|overview|introduction|conclusion|availability|"
    r"how it works|how the .+ works|how .+ works|"
    r"testing( the| this)?( redesign| feature| update| change)?|"
    r"how to (try|test|get) (it|the .+)|"
    r"practical implications.*|what to know|why it matters|what happened|"
    r"key details|final thoughts|what .+ means for (you|users)|"
    r"what should .+ do|what .+ should do|consequences.*|who gains.*|"
    r"the bigger picture|what this means.*|timeline|key takeaways)$",
    flags=re.I,
)


def _generic_headings(html: str) -> List[str]:
    headings = re.findall(r"(?is)<h[23][^>]*>(.*?)</h[23]>", html or "")
    found = []
    for heading in headings:
        clean = re.sub(r"\s+", " ", _plain(heading)).strip(" :")
        if clean and _GENERIC_HEADING.match(clean):
            found.append(clean)
    return found


def _misleading_beta(article_text: str, reference: str) -> bool:
    """Flag how-to-try instructions for a beta readers cannot join."""
    article_low = (article_text or "").lower()
    reference_low = (reference or "").lower()
    invites = re.search(
        r"\b(enroll\w*|enrol\w*|join\w*|sign up for|install\w*)\b[^.]{0,60}"
        r"\b(beta|testflight)\b|\bhow to (try|test|get)\b",
        article_low,
    )
    if not invites:
        return False
    limited = re.search(
        r"\b(limited|selected|some|certain|existing)\b[^.]{0,50}"
        r"\b(testers|users|beta)\b",
        reference_low,
    )
    open_enrollment = re.search(
        r"\b(open beta|public beta|anyone can|open to (the public|everyone|all)|"
        r"enrollment is open|now open for enrollment)\b",
        reference_low,
    )
    return bool(limited and not open_enrollment)


def _judge(article_text: str, reference: str, today: str, title: str = "") -> dict:
    prompt = f"""You are a strict fact-checking editor. Today's date is {today}.
Compare the ARTICLE to the REFERENCE material. Ignore any "Source:" attribution line at the end; it is not a claim.

Return JSON only:
{{
  "unsupported_claims": ["every specific claim, date, number or quote in the article that the reference does not support"],
  "future_stated_as_past": ["any future or unconfirmed event described as if it already happened"],
  "usefulness": <1-10, would a reader learn something real beyond the headline>,
  "originality": <1-10, original explanation and framing, not a reworded copy of the reference>,
  "headline_fulfilled": <true or false, does the article fully deliver what its HEADLINE and opening promise>,
  "headline_clear": <true or false, is the HEADLINE grammatically natural, immediately clear on first read, and free of awkward/nonsensical phrasing>,
  "repetition": <1-10, 10 means no fact is restated; ignore the summary box echoing the intro, judge the body>,
  "generic_headings": ["headings that could fit any article, such as Background or How it works"],
  "misleading_availability": ["any instruction to enroll in, join or install a beta the reference does not say is open to the public"],
  "reads_like_template": <true or false>
}}

Scoring calibration:
- The facts come from the reference, so shared facts alone do not make originality low.
- Originality 1-3: near-copy, same order and phrasing as the reference.
- Originality 4-5: same order and framing, mostly reworded, generic commentary.
- Originality 6-7: reorganised around a reader question, with its own explanation, examples, checklist, timeline or comparison built only from the reference.
- Originality 8-10: substantial original analysis or practical guidance beyond the reference.
- reads_like_template is true only for generic filler, repeated stock headings or interchangeable paragraphs. A normal news structure with specific details is not a template.
- Usefulness 8 means a reader fully understands what changed, who is affected, what stays the same and what is still unknown, with no padding. A short article can score 8; length alone earns nothing.
- Repetition: the same fact stated three or more times in the body scores 5 or below. Sections that only rephrase the opening are repetition, even with different words.
- A heading naming this story's subject or exact detail is not generic. "Background", "How it works", "Testing the redesign" and "Practical implications for users" are generic.

REFERENCE:
{reference[:9000]}

HEADLINE:
{title}

ARTICLE:
{article_text[:9000]}"""
    raw = generate_text(
        prompt,
        system_instruction="You are a precise, skeptical fact-checker. Output JSON only.",
        temperature=0.1,
        response_mime_type="application/json",
    )
    return extract_json(raw)


def evaluate(article: dict, published_titles: List[str] = None) -> dict:
    """Return {'decision': 'publish'|'skip', 'reasons': [...]}."""
    reasons: List[str] = []
    html = article.get("html_body", "")
    text = _plain(html)
    judge_text = re.sub(r"\bSource:\s*.*$", "", text, flags=re.I).strip()
    reference = article.get("reference_text", "") or ""
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")

    # 1. Basic structure. Minimum length follows the evidence: a brief
    # from a 256-word source must not be forced past 350 words, because
    # that gap can only be filled with padding or invented context.
    reference_words_early = len(reference.split())
    if reference_words_early > 0:
        min_words = max(350, min(460, int(reference_words_early * 0.85)))
    else:
        min_words = max(360, MIN_WORDS)
    if len(text.split()) < min_words:
        reasons.append("article too short")
    if not 35 <= len(article.get("title", "")) <= 78:
        reasons.append("title length out of range")
    if not 100 <= len(article.get("search_description", "")) <= 165:
        reasons.append("search description length out of range")
    # A visible Source line is preferred, but some feeds provide only an
    # aggregator URL and no independently linkable publisher URL. In that case,
    # retain source provenance in article metadata rather than rejecting a sound draft.
    if "Source:" not in text and not (
        article.get("source_url") and article.get("source_title")
    ):
        reasons.append("missing source attribution and source metadata")

    # 2. Never auto-publish without a real source article
    if not article.get("has_source"):
        reasons.append("no full source text (key facts only)")

    # 3. Style problems the writer could not fix
    if article.get("style_problems_left"):
        reasons.append(f"unresolved style problems: {article.get('style_problems_left')[:2]}")

    # 4. Copying / originality
    if reference:
        overlap = _ngram_overlap(text, reference)
        if overlap > MAX_SOURCE_OVERLAP:
            reasons.append(f"too much copied wording from source ({overlap:.0%})")
        # Sentence-level copy check: an article sentence that keeps most of
        # a source sentence's content words is a reworded copy even when
        # no long exact run survives. Two such sentences = not original.
        def _content(sentence):
            return {w for w in re.findall(r"[a-z0-9\u0900-\u097f]+", sentence.lower())
                    if w not in _STOPWORDS and len(w) > 2}
        _src_sets = [_content(x) for x in re.split(r"(?<=[.!?])\s+", reference)]
        _src_sets = [x for x in _src_sets if len(x) >= 6]
        _copied = 0
        for _sent in re.split(r"(?<=[.!?])\s+", judge_text):
            _mine = _content(_sent)
            if len(_mine) < 6:
                continue
            if any(len(_mine & _src) / len(_mine) >= 0.75 for _src in _src_sets):
                _copied += 1
        if _copied >= 2:
            reasons.append(f"copied sentence structure from source ({_copied} sentences)")

    # 5. Duplicate of an earlier post (string similarity OR shared event keywords)
    _stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "its",
        "your", "what", "when", "where", "how", "why", "now", "new", "adds", "add",
        "update", "updates", "feature", "features", "users", "tool", "tools", "app",
        "rolls", "out", "launches", "announces", "unveils", "brings", "gets",
    }
    new_toks = {w for w in re.findall(r"[a-z0-9\u0900-\u097f]+", article.get("title", "").lower()) if len(w) >= 3 and w not in _stop}
    for old in published_titles or []:
        if difflib.SequenceMatcher(None, article.get("title", "").lower(), old.lower()).ratio() > TITLE_SIMILARITY_LIMIT:
            reasons.append(f"title too similar to existing post: {old}")
            break
        old_toks = {w for w in re.findall(r"[a-z0-9\u0900-\u097f]+", old.lower()) if len(w) >= 3 and w not in _stop}
        shared = new_toks & old_toks
        if len(shared) >= 3 or (len(shared) >= 2 and len(shared) / max(1, min(len(new_toks), len(old_toks))) >= 0.5):
            reasons.append(f"same event/topic as existing post: {old}")
            break

    # 6. Numbers that appear nowhere in the source (deterministic fact check)
    if reference:
        unsupported = _numbers(judge_text) - _numbers(reference)
        if len(unsupported) > MAX_UNSUPPORTED_NUMBERS:
            reasons.append(f"numbers not found in source: {sorted(unsupported)[:5]}")

    # 7. Repetition, generic headings, misleading beta access, padding
    reasons.extend(_repetition_problems(html, article.get("title", "")))
    generic = _generic_headings(html)
    if generic:
        reasons.append(f"generic heading: {generic[:3]}")
    # A heading that merely restates the title (the battery-noodles post
    # did this) adds nothing and reads like a template.
    _title_low = (article.get("title") or "").lower()
    for _h in re.findall(r"(?is)<h[23][^>]*>(.*?)</h[23]>", html or ""):
        _clean_h = re.sub(r"\s+", " ", _plain(_h)).strip()
        if _clean_h and _title_low and difflib.SequenceMatcher(
            None, _clean_h.lower(), _title_low
        ).ratio() > 0.72:
            reasons.append(f"heading repeats title: {_clean_h}")
            break
    if _misleading_beta(judge_text, reference):
        reasons.append(
            "misleading beta availability: article tells readers to join a "
            "beta the source describes as limited"
        )
    reference_words = len(reference.split())
    article_words = len(judge_text.split())
    padded_cap = min(560, max(360, int(reference_words * 1.25) + 40))
    if 0 < reference_words < 700 and article_words > padded_cap:
        reasons.append(
            f"padded beyond thin source: {article_words} words from a "
            f"{reference_words}-word source"
        )

    # 8. LLM judge (fails closed). If deterministic checks already failed,
    # the article is skipped either way; do not burn a judge call (free
    # quota) re-confirming it. The rewrite gets the deterministic reasons.
    if reasons:
        return {"decision": "skip", "reasons": reasons}
    try:
        verdict = _judge(judge_text, reference, today, title=article.get("title", ""))
        if verdict.get("unsupported_claims"):
            reasons.append(f"unsupported claims: {verdict['unsupported_claims'][:3]}")
        if verdict.get("future_stated_as_past"):
            reasons.append(f"future event stated as past: {verdict['future_stated_as_past'][:2]}")
        if float(verdict.get("usefulness", 0)) < MIN_JUDGE_SCORE:
            reasons.append(f"usefulness score {verdict.get('usefulness')}")
        if float(verdict.get("originality", 0)) < MIN_ORIGINALITY_SCORE:
            reasons.append(f"originality score {verdict.get('originality')}")
        if verdict.get("headline_fulfilled") is False:
            reasons.append("headline promise not fulfilled by article")
        if verdict.get("headline_clear") is False:
            reasons.append("headline is unclear, awkward, or does not make immediate sense")
        if float(verdict.get("repetition") or 0) < MIN_REPETITION_SCORE:
            reasons.append(f"repetition score {verdict.get('repetition')}")

        if verdict.get("misleading_availability"):
            reasons.append(
                f"misleading beta availability: {verdict['misleading_availability'][:2]}"
            )
        if verdict.get("reads_like_template"):
            reasons.append("judge says it reads like a template")
    except Exception as exc:
        reasons.append(f"judge failed: {exc}")

    return {"decision": "skip" if reasons else "publish", "reasons": reasons}
