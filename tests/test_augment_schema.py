import json
from types import SimpleNamespace

import pytest

from ftdata.augment import AnthropicParaphraser, OfflineParaphraser, augment_examples
from ftdata.schema import validate_lines, validate_record

GOOD = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                     {"role": "assistant", "content": "a"}], "metadata": {"id": "x"}}


def test_offline_paraphrase_deterministic_and_changes_text():
    p = OfflineParaphraser()
    t = "My Orbit mesh router keeps disconnecting from Bluetooth every 5 minutes."
    assert p.paraphrase(t) == p.paraphrase(t)
    assert p.paraphrase(t) != t


def test_offline_paraphrase_keeps_numbers():
    out = OfflineParaphraser().paraphrase("The firmware update is stuck at 42 percent.")
    assert "42" in out


def test_augment_only_fills_gap_and_links_source():
    train = [{"id": f"b{i}", "category": "battery", "prompt": f"battery issue {i}", "response": "r",
              "group_id": f"G{i}"} for i in range(5)]
    train += [{"id": "a0", "category": "audio", "prompt": "There is a crackle.", "response": "r", "group_id": "GA"}]
    new = augment_examples(train, OfflineParaphraser(), per_category_target=3)
    assert len(new) == 1 and new[0]["category"] == "audio"
    assert new[0]["augmented_from"] == "a0" and new[0]["group_id"] == "GA"


class FakeClient:
    def __init__(self, text, stop="end_turn"):
        self.calls = []
        self._resp = SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return self._resp


def test_anthropic_adapter_with_fake_client():
    fc = FakeClient("  My router drops Bluetooth every 5 minutes.  ")
    p = AnthropicParaphraser(client=fc)
    assert p.paraphrase("x") == "My router drops Bluetooth every 5 minutes."
    assert fc.calls[0]["model"] == "claude-opus-5-5"
    assert "temperature" not in fc.calls[0]


def test_anthropic_adapter_refusal_raises():
    with pytest.raises(RuntimeError):
        AnthropicParaphraser(client=FakeClient("", stop="refusal")).paraphrase("x")


def test_schema_accepts_valid_record():
    assert validate_record(GOOD) == []


@pytest.mark.parametrize("bad,needle", [
    ({"messages": [{"role": "user", "content": "u"}]}, "at least 2"),
    ({"messages": [{"role": "user", "content": "u"}, {"role": "bot", "content": "a"}]}, "role invalid"),
    ({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": " "}]}, "non-empty"),
    ({"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}]}, "start with a 'user'"),
    ({"messages": [{"role": "user", "content": "u"}, {"role": "user", "content": "v"},
                   {"role": "assistant", "content": "a"}]}, "alternate"),
    ({"messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "s"},
                   {"role": "assistant", "content": "a"}]}, "only allowed as the first"),
    ({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}], "extra": 1}, "unexpected keys"),
])
def test_schema_rejects(bad, needle):
    errs = validate_record(bad)
    assert any(needle in e for e in errs), errs


def test_validate_lines_reports_line_numbers():
    lines = [json.dumps(GOOD), "{not json", "", json.dumps({"messages": []})]
    rep = validate_lines(lines)
    assert rep.total_lines == 3 and rep.valid == 1 and not rep.ok
    assert [e["line"] for e in rep.errors] == [2, 4]
