"""Synthetic augmentation of user prompts.

Two backends share one interface (``paraphrase(text) -> str``):

* ``OfflineParaphraser`` (default, used by tests and the demo): deterministic,
  rule-based rewrites; no network, same input -> same output.
* ``AnthropicParaphraser``: calls the Claude Messages API through the official
  ``anthropic`` SDK. It is optional, never called in tests or in the demo, and
  needs credentials (``ant auth login`` or ``ANTHROPIC_API_KEY``).
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

SYNONYMS = {
    "keeps disconnecting": "drops the connection",
    "will not charge": "won't charge",
    "cannot find": "can't see",
    "How do I": "What is the way to",
    "I want to": "I'd like to",
    "I would like to": "I want to",
    "is stuck at": "has been frozen at",
    "feels slow": "is sluggish",
    "There is": "I'm hearing",
    "is weaker": "seems weaker",
    "arrived with": "was delivered with",
    "drains from full to empty": "goes from 100% to 0%",
}
PREFIXES = ["Quick question: ", "Can you help? ", "Hoping you can help. ", ""]
SUFFIXES = ["", " Any ideas?", " What should I try first?", " Thanks in advance."]


class Paraphraser(Protocol):
    name: str

    def paraphrase(self, text: str) -> str: ...


class OfflineParaphraser:
    name = "offline-rules-v1"

    def paraphrase(self, text: str) -> str:
        h = int(hashlib.md5(text.encode()).hexdigest(), 16)
        out = text
        for src, dst in SYNONYMS.items():
            if src in out:
                out = out.replace(src, dst, 1)
                break
        out = re.sub(r"^(Hi|Hello|Hey there|Good morning),\s*", "", out)
        pre, suf = PREFIXES[h % len(PREFIXES)], SUFFIXES[(h // 7) % len(SUFFIXES)]
        out = f"{pre}{out}{suf}".strip()
        if out == text:  # guarantee a change
            out = "Hoping you can help. " + text
        return out


class AnthropicParaphraser:
    """LLM-backed paraphraser. ``client`` can be injected (tests use a fake)."""

    name = "anthropic"
    PROMPT = ("Rewrite the customer message below so it keeps exactly the same meaning, product "
              "and numbers but uses different wording. Reply with the rewritten message only.\n\n"
              "<message>\n{text}\n</message>")

    def __init__(self, model: str = "claude-opus-5-5", client=None, max_tokens: int = 1024):
        if client is None:
            import anthropic  # optional dependency, imported lazily

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def paraphrase(self, text: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": self.PROMPT.format(text=text)}],
        )
        if getattr(resp, "stop_reason", None) == "refusal":
            raise RuntimeError("model declined the paraphrase request")
        parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        out = " ".join(p.strip() for p in parts).strip()
        if not out:
            raise RuntimeError("empty paraphrase returned")
        return out


def augment_examples(train: list[dict], paraphraser: Paraphraser, per_category_target: int
                     ) -> list[dict]:
    """Add paraphrased copies for categories below ``per_category_target`` (train only).

    Augmented rows inherit the source ``group_id`` and are only ever added to the
    training split, so they cannot leak into validation or test.
    """
    from collections import Counter, defaultdict

    counts = Counter(e["category"] for e in train)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for e in train:
        if not e.get("augmented"):
            by_cat[e["category"]].append(e)
    new_rows: list[dict] = []
    for cat in sorted(by_cat):
        need = per_category_target - counts[cat]
        pool = by_cat[cat]
        for i in range(max(0, min(need, len(pool)))):
            src = pool[i]
            row = dict(src)
            row["history"] = [dict(m) for m in src.get("history", [])]
            row["prompt"] = paraphraser.paraphrase(src["prompt"])
            row["id"] = f"{src['id']}-aug"
            row["augmented"] = paraphraser.name
            row["augmented_from"] = src["id"]
            new_rows.append(row)
    return new_rows
