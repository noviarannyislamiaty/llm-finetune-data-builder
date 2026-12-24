"""Rule-based quality filters. Each filter returns a reason string or None."""
from __future__ import annotations

import re
from typing import Callable

_WORDS = re.compile(r"[A-Za-z']+")

EN_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "it",
    "my", "your", "you", "i", "this", "that", "be", "do", "does", "not", "if", "from",
    "at", "by", "are", "was", "can", "will", "have", "has", "what", "how", "then", "after",
    "when", "please", "try", "until", "keep", "so", "we", "me", "about", "up", "into",
}
# Mild, illustrative list. Real projects should swap in a maintained lexicon or a classifier.
TOXIC_TERMS = {"idiot", "moron", "stupid", "garbage", "trash", "shut up", "dumb"}
REFUSAL_PATTERNS = [re.compile(p, re.I) for p in [
    r"\bI(?:'m| am)? (?:sorry,? but I )?(?:can(?:'|no)t|cannot|am unable to|'m unable to) (?:help|assist)",
    r"\bunable to assist\b",
    r"\bas an AI\b",
]]
FILLER_PATTERNS = [re.compile(p, re.I) for p in [
    r"let me check (?:that|this) for you",
    r"one moment,? please",
    r"please hold on",
    r"i understand you(?:'re| are) frustrated",
    r"let's keep going",
]]


def words(text: str) -> list[str]:
    return _WORDS.findall(text.lower())


def english_score(text: str) -> float:
    """Share of tokens that are common English function words, scaled by ASCII share."""
    toks = words(text)
    if not toks:
        return 0.0
    stop = sum(t in EN_STOPWORDS for t in toks) / len(toks)
    ascii_share = sum(c.isascii() for c in text) / max(1, len(text))
    return stop * ascii_share


def check_length(ex: dict, min_prompt_words: int = 3, min_resp_words: int = 8,
                 max_resp_words: int = 400) -> str | None:
    pw, rw = len(words(ex["prompt"])), len(words(ex["response"]))
    if pw < min_prompt_words:
        return "prompt_too_short"
    if rw < min_resp_words:
        return "response_too_short"
    if rw > max_resp_words:
        return "response_too_long"
    return None


def check_language(ex: dict, threshold: float = 0.12) -> str | None:
    if english_score(ex["prompt"]) < threshold or english_score(ex["response"]) < threshold:
        return "not_english"
    return None


def check_boilerplate(ex: dict, max_content_words: int = 14) -> str | None:
    """A response that is mostly holding/filler phrasing teaches nothing."""
    resp = ex["response"]
    stripped = resp
    hits = 0
    for p in FILLER_PATTERNS:
        stripped, n = p.subn(" ", stripped)
        hits += n
    if hits and len(words(stripped)) < max_content_words:
        return "boilerplate_response"
    return None


def check_toxicity(ex: dict) -> str | None:
    blob = " " + " ".join([ex["prompt"], ex["response"]]).lower() + " "
    for term in TOXIC_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", blob):
            return "toxic_language"
    return None


def check_refusal(ex: dict) -> str | None:
    if any(p.search(ex["response"]) for p in REFUSAL_PATTERNS):
        return "assistant_refusal"
    return None


FILTERS: list[tuple[str, Callable[[dict], str | None]]] = [
    ("length", check_length),
    ("language", check_language),
    ("toxicity", check_toxicity),
    ("refusal", check_refusal),
    ("boilerplate", check_boilerplate),
]


def apply_filters(examples: list[dict]) -> tuple[list[dict], list[tuple[str, int]], dict]:
    """Run filters in order. Returns (kept, funnel [(stage, remaining)], reason_counts)."""
    funnel = [("segmented", len(examples))]
    reasons: dict[str, int] = {}
    kept = examples
    for name, fn in FILTERS:
        nxt = []
        for ex in kept:
            r = fn(ex)
            if r is None:
                nxt.append(ex)
            else:
                reasons[r] = reasons.get(r, 0) + 1
        kept = nxt
        funnel.append((name, len(kept)))
    return kept, funnel, reasons
