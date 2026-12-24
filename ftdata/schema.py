"""Schema validation for chat-format JSONL (one training example per line)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

ROLES = {"system", "user", "assistant"}
MAX_CONTENT_CHARS = 20_000


@dataclass
class ValidationReport:
    total_lines: int = 0
    valid: int = 0
    errors: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.total_lines > 0 and not self.errors

    def to_dict(self, max_errors: int = 50) -> dict:
        return {"ok": self.ok, "total_lines": self.total_lines, "valid": self.valid,
                "invalid": self.total_lines - self.valid, "errors": self.errors[:max_errors]}


def validate_record(obj) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["line is not a JSON object"]
    extra = set(obj) - {"messages", "metadata"}
    if extra:
        errs.append(f"unexpected keys: {sorted(extra)}")
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return errs + ["'messages' must be a list with at least 2 items"]
    if "metadata" in obj and not isinstance(obj["metadata"], dict):
        errs.append("'metadata' must be an object")
    roles = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            errs.append(f"messages[{i}] is not an object")
            continue
        if set(m) - {"role", "content"}:
            errs.append(f"messages[{i}] has unexpected keys")
        role, content = m.get("role"), m.get("content")
        if role not in ROLES:
            errs.append(f"messages[{i}].role invalid: {role!r}")
        if not isinstance(content, str) or not content.strip():
            errs.append(f"messages[{i}].content must be a non-empty string")
        elif len(content) > MAX_CONTENT_CHARS:
            errs.append(f"messages[{i}].content exceeds {MAX_CONTENT_CHARS} chars")
        roles.append(role)
    if "system" in roles[1:]:
        errs.append("'system' is only allowed as the first message")
    conv = roles[1:] if roles and roles[0] == "system" else roles
    if not conv or conv[0] != "user":
        errs.append("conversation must start with a 'user' message")
    if conv and conv[-1] != "assistant":
        errs.append("conversation must end with an 'assistant' message")
    for a, b in zip(conv, conv[1:]):
        if a == b:
            errs.append("user/assistant messages must alternate")
            break
    return errs


def validate_lines(lines) -> ValidationReport:
    rep = ValidationReport()
    for lineno, raw in enumerate(lines, 1):
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not raw.strip():
            continue
        rep.total_lines += 1
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            rep.errors.append({"line": lineno, "errors": [f"invalid JSON: {exc.msg}"]})
            continue
        errs = validate_record(obj)
        if errs:
            rep.errors.append({"line": lineno, "errors": errs})
        else:
            rep.valid += 1
    return rep


def validate_file(path) -> ValidationReport:
    with open(path, encoding="utf-8") as f:
        return validate_lines(f)
