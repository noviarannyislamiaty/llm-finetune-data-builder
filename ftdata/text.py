"""Ingestion, normalization, minimal PII scrubbing, segmentation and token estimates."""
from __future__ import annotations

import html
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

# ---------------------------------------------------------------- ingestion

def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:  # skip, but say where
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------ normalization
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_LI = re.compile(r"<li>(.*?)</li>", re.S)

BOILERPLATE_PATTERNS = [
    re.compile(p, re.I) for p in [
        r"thank(s| you) for (contacting|reaching out to|choosing) \w+( support)?[.!]?",
        r"my name is \w+ and i will be helping you today[.!]?",
        r"welcome to \w+ support[.!]?",
        r"is there anything else i can help you with( today)?\??",
        r"have a (great|nice|good) day!?",
        r"please rate this chat after it closes\.?",
        r"goodbye!?",
        r"was this article helpful\? yes / no",
    ]
] + [  # case-sensitive: agent self-introductions ("I'm Sam, happy to help.")
    re.compile(r"\bI'?m [A-Z][a-z]+, happy to help[.!]?"),
    re.compile(r"(?:^|(?<=[.!] ))This is [A-Z][a-z]+\.(?=\s|$)"),
]


def normalize(text: str) -> str:
    """NFKC, HTML unescape, strip tags, collapse whitespace."""
    t = unicodedata.normalize("NFKC", html.unescape(text or ""))
    t = _TAG.sub(" ", t)
    t = t.replace("\u00a0", " ")
    return _WS.sub(" ", t).strip()


def strip_boilerplate(text: str) -> str:
    out = text
    for pat in BOILERPLATE_PATTERNS:
        out = pat.sub(" ", out)
    out = _WS.sub(" ", out).strip()
    return out.strip(" ,;")


# ---------------------------------------------------------------- PII (minimal)
PII_RULES = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"\+?\d[\d\s().-]{7,}\d")),
    ("ORDER_ID", re.compile(r"\bVT-\d{6}\b")),
]


def scrub_pii(text: str) -> tuple[str, int]:
    """Replace e-mail, phone and order-number patterns with typed placeholders.

    Deliberately small: a dedicated redaction service should sit upstream in
    production. Returns (text, number_of_replacements).
    """
    total = 0
    for label, pat in PII_RULES:
        text, n = pat.subn(f"[{label}]", text)
        total += n
    # a name that directly follows an order number ("..., name Alex Rivers.")
    text, n = re.subn(r"(\[ORDER_ID\], name )[A-Z][a-z]+ [A-Z][a-z]+", r"\1[NAME]", text)
    return text, total + n


# -------------------------------------------------------------- segmentation
SYSTEM_PROMPT = ("You are a helpful support assistant for a consumer-electronics brand. "
                 "Give clear, numbered troubleshooting steps and stay polite.")


def _merge_turns(turns: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for t in turns:
        role = "user" if t["speaker"] == "customer" else "assistant"
        text = t["text"]
        if not text:
            continue
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] += " " + text
        else:
            merged.append({"role": role, "content": text})
    return merged


def segment_transcript(rec: dict, max_history: int = 2) -> tuple[list[dict], int]:
    """Turn one transcript into chat examples: each user turn -> next assistant turn.

    Prior exchanges (up to ``max_history``) are kept as context. Returns
    (examples, pii_replacements).
    """
    pii = 0
    cleaned = []
    for t in rec["turns"]:
        txt = strip_boilerplate(normalize(t["text"]))
        txt, n = scrub_pii(txt)
        pii += n
        cleaned.append({"speaker": t["speaker"], "text": txt})
    msgs = _merge_turns(cleaned)
    while msgs and msgs[0]["role"] == "assistant":  # leading greeting-only turn
        msgs.pop(0)
    examples = []
    for i in range(len(msgs) - 1):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            hist_start = max(0, i - 2 * max_history)
            history = msgs[hist_start:i]
            examples.append({
                "id": f"{rec['id']}-{i // 2}",
                "conversation_id": rec["id"],
                "source": "transcript",
                "category": rec.get("category", "unknown"),
                "history": [dict(m) for m in history],
                "prompt": msgs[i]["content"],
                "response": msgs[i + 1]["content"],
            })
    return examples, pii


def segment_article(rec: dict) -> list[dict]:
    steps = [normalize(s) for s in _LI.findall(rec["body"])]
    title = normalize(rec["title"])
    if not steps:
        body = strip_boilerplate(normalize(rec["body"]))
        response = body
    else:
        response = "Please try these steps: " + " ".join(f"{i + 1}) {s}" for i, s in enumerate(steps))
    prompt = title if title.endswith("?") else title + "."
    if not prompt.lower().startswith(("how", "what", "why", "can", "i ", "my ", "the ", "after", "there")):
        prompt = "Help: " + prompt
    return [{
        "id": f"{rec['id']}-0", "conversation_id": rec["id"], "source": "article",
        "category": rec.get("category", "unknown"), "history": [],
        "prompt": prompt, "response": response,
    }]


# -------------------------------------------------------------- tokens
_WORD = re.compile(r"\w+|[^\w\s]")


def approx_tokens(text: str) -> int:
    """Approximate BPE token count: mean of chars/4 and word-piece*1.3 heuristics.

    Not an exact tokenizer; good to roughly +/-15% on English prose and used only
    for budgeting and the dataset card.
    """
    if not text:
        return 0
    pieces = len(_WORD.findall(text))
    return int(math.ceil((len(text) / 4.0 + pieces * 1.3 * 0.75) / 2))


def example_tokens(ex: dict) -> int:
    parts = [SYSTEM_PROMPT, ex["prompt"], ex["response"]] + [m["content"] for m in ex.get("history", [])]
    # +4 per message for role/format overhead
    return sum(approx_tokens(p) for p in parts) + 4 * (len(parts))


def to_chat_record(ex: dict) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in ex.get("history", [])]
    messages.append({"role": "user", "content": ex["prompt"]})
    messages.append({"role": "assistant", "content": ex["response"]})
    meta = {k: ex[k] for k in ("id", "conversation_id", "source", "category") if k in ex}
    for k in ("augmented", "augmented_from", "group_id"):
        if k in ex:
            meta[k] = ex[k]
    return {"messages": messages, "metadata": meta}
