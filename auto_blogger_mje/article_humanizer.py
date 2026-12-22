"""
Article editorial line editor for Social Kit Tools.

Purpose:
- Rewrite source-based news drafts into clear, natural technology journalism.
- Preserve facts, names, dates, figures, quotations, and uncertainty.
- Avoid generic AI-sounding filler and repetitive transitions.
- Never invent firsthand testing, quotes, sources, or personal experience.

Important:
No script can guarantee "100% human-written" or a particular AI-detector score.
This module improves editorial quality; it is not an AI-detector bypass.

Integration:
Place this file beside config.py and gemini_client.py in the same package.
It uses the existing generate_text() helper shown in quality_gate.py.

Expected article keys:
    title, html_body, reference_text
Optional:
    search_description, source_url, category

Usage:
    from .article_humanizer import humanize_article

    article = humanize_article(article)
    # article["html_body"] now contains the revised article.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List

from .gemini_client import generate_text, providers_degraded

try:
    from .config import BANNED_AI_PHRASES
except ImportError:
    BANNED_AI_PHRASES = []


def _strip_html(value: str) -> str:
    """Convert HTML to readable text for prompting and word-count checks."""
    value = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", value or "")
    value = re.sub(r"(?i)<br\s*/?>", "\n", value)
    value = re.sub(r"(?i)</(p|div|h[1-6]|li|blockquote)>", "\n", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"&nbsp;", " ", value, flags=re.I)
    value = re.sub(r"&amp;", "&", value, flags=re.I)
    value = re.sub(r"&quot;", '"', value, flags=re.I)
    return re.sub(r"[ \t]+", " ", value).strip()


def _banned_phrase_hits(text: str) -> List[str]:
    """Return configured cliché phrases found in the generated draft."""
    lowered = (text or "").lower()
    hits = []
    for phrase in BANNED_AI_PHRASES:
        try:
            if re.search(phrase, lowered, flags=re.I):
                hits.append(phrase)
        except re.error:
            if phrase.lower() in lowered:
                hits.append(phrase)
    return hits


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", _strip_html(text)))


def _build_prompt(
    title: str,
    draft: str,
    source: str,
    search_description: str = "",
    category: str = "",
) -> str:
    return f"""
You are an experienced technology-news editor rewriting a draft for Social Kit Tools.

EDITORIAL TASK
Rewrite the draft so it reads like clear, naturally written technology journalism.
Do not try to imitate a particular journalist and do not write to fool AI detectors.
The goal is useful, accurate, original editorial writing.

NON-NEGOTIABLE FACT RULES
1. Use only facts supported by the SOURCE MATERIAL or the supplied DRAFT.
2. Preserve all names, product/model names, dates, amounts, figures, legal distinctions,
   attributions, and uncertainty.
3. Do not turn allegations, reported plans, or unconfirmed details into established facts.
4. Do not invent quotes, firsthand testing, personal experience, screenshots, or sources.
5. If the draft makes a claim the source does not support, remove it or qualify it.
6. Do not add legal conclusions. Attribute legal arguments to the named party/source.
7. Keep source links and attribution intact if they appear in the draft.

WRITING RULES
1. Prefer direct, everyday language over inflated or academic wording.
2. Vary sentence length naturally: mix short direct sentences with longer
   ones. Do not make every paragraph or sentence the same length, and do
   not start three sentences with the same words.
2b. Rebuild sentences, do not swap synonyms in the draft's sentence
   structure. Combine two short facts into one sentence where it reads
   better, split a long one where it drags. Use specific verbs instead
   of "is/are" plus an adjective where the facts allow it.
3. Avoid repetitive openings, predictable transitions, and generic concluding remarks.
4. Explain technical or legal terms only where readers need the explanation.
5. Do not add phrases merely to increase word count.
6. Avoid clichés and stock phrases. Never use phrases from this list:
   {", ".join(BANNED_AI_PHRASES) if BANNED_AI_PHRASES else "(no configured list)"}
7. Do not use fake conversational touches, rhetorical questions, or first-person claims
   just to make the article seem human.
8. Keep a neutral news tone. Do not sensationalize.
9. Preserve the draft's approximate length; do not pad it.
10. Keep useful section headings, but rewrite headings that are vague or repetitive.

ANTI-AI PATTERNS TO ELIMINATE (from blader/humanizer):
- Staging instead of stating: Cut "not X, but Y" / "isn't just X, it's Y" contrasts, staged run-ups ("Here's why this matters", "Let's break this down"), pseudo-deep sayings, strawman setups ("Some say X, but..."), and dramatic one-line closer fragments. State the fact directly.
- Mechanical rhythm: Break up forced groups of three (triads), varied openings instead of repeating starters, and replace em-dashes used as universal connectors with normal punctuation or separate sentences. Use active subjects instead of vague passive ("is widely seen as", "it is worth noting").
- Inflated or stock AI wording: Never use words like delve, crucial, pivotal, testament, landscape, tapestry, underscore, foster, showcase, vibrant, intricate, seamless, leverage, navigate, realm, paradigm, robust, elevate, empower, or game-changer. Cut inflated significance ("marks a turning point", "reshaping the future"), shallow "-ing" participle tails (", highlighting...", ", underscoring..."), vague "amid/against a backdrop of" framing, sales hype, and forced "serves as/stands as" substitutes for plain "is/are/has".
- Formatting & draft leftovers: Do not add decorative bold lead-in labels on every bullet ("<strong>Key point:</strong> ...") unless the draft already needs them, do not repeat a section heading verbatim in the first sentence below it, and never write meta-commentary about the article ("In this post...").

OUTPUT RULES
- Return only the revised article body.
- Preserve the existing HTML structure and tags. The supplied draft includes
  its HTML markup; do not convert it into plain text or remove useful headings,
  lists, links or paragraph boundaries.
- Do not include a preface, explanation, markdown code fence, AI disclosure, or editor notes.
- Do not output a new headline unless the draft body already contains one.

ARTICLE TITLE:
{title}

CATEGORY:
{category}

SEARCH DESCRIPTION:
{search_description}

SOURCE MATERIAL:
{source[:7000]}

DRAFT TO REWRITE:
{draft[:9000]}
""".strip()


def humanize_article(article: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return a copied article dict with a fact-grounded editorial rewrite in html_body.

    This function does not publish the article. Run the result through the project's
    quality_gate.evaluate() and a human fact-check before publication.
    """
    if not isinstance(article, dict):
        raise TypeError("article must be a dictionary")

    draft_html = article.get("html_body", "") or ""
    source = article.get("reference_text", "") or ""

    if not draft_html.strip():
        raise ValueError("article['html_body'] is empty")
    if not source.strip():
        raise ValueError(
            "article['reference_text'] is empty; refusing to rewrite without source material"
        )

    title = article.get("title", "") or ""
    search_description = article.get("search_description", "") or ""
    category = article.get("category", "") or ""
    prompt = _build_prompt(
        title=title,
        draft=draft_html,
        source=source,
        search_description=search_description,
        category=category,
    )

    revised = generate_text(
        prompt,
        system_instruction=(
            "You are a careful technology-news editor. Accuracy and clarity come before "
            "style. Never invent information. Return only the revised article body."
        ),
        temperature=0.65,
    )

    revised = (revised or "").strip()
    revised = re.sub(r"^```(?:html)?\s*|\s*```$", "", revised, flags=re.I).strip()

    if not revised:
        raise RuntimeError("The writing model returned an empty article")

    # One restrained cleanup pass only if configured cliché phrases remain.
    hits = _banned_phrase_hits(revised)
    if hits and not providers_degraded():
        cleanup_prompt = f"""
Edit the article below to remove these exact stock phrases:
{", ".join(hits)}

Replace them with plain, specific wording. Do not change facts, add information,
expand the article, or alter source attributions. Return only the article body.

ARTICLE:
{revised}
""".strip()
        cleaned = generate_text(
            cleanup_prompt,
            system_instruction=(
                "You are a line editor. Make only the requested phrase-level edits. "
                "Preserve every factual detail and return only the edited article."
            ),
            temperature=0.2,
        )
        if cleaned and cleaned.strip():
            revised = cleaned.strip()
            revised = re.sub(
                r"^```(?:html)?\s*|\s*```$", "", revised, flags=re.I
            ).strip()

    result = copy.deepcopy(article)
    result["html_body"] = revised
    result["humanization_word_count"] = _word_count(revised)
    result["humanization_banned_phrase_hits"] = _banned_phrase_hits(revised)
    result["humanization_review_required"] = True
    return result


def humanize_text(
    draft: str,
    source: str,
    title: str = "",
    category: str = "",
) -> str:
    """
    Convenience wrapper for plain-text drafts.
    Returns revised text; it still requires fact-checking before publication.
    """
    article = {
        "title": title,
        "category": category,
        "html_body": draft,
        "reference_text": source,
    }
    return humanize_article(article)["html_body"]
