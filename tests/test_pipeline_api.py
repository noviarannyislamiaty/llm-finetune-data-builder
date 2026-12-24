import json

import pytest
from fastapi.testclient import TestClient

from ftdata.api import app
from ftdata.cli import main
from ftdata.data_gen import generate, write_raw
from ftdata.pipeline import BuildConfig, build
from ftdata.schema import validate_file

GOOD = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}


def test_generator_is_deterministic_and_noisy():
    t1, a1 = generate(150, seed=3)
    t2, _ = generate(150, seed=3)
    assert t1 == t2 and len(a1) > 0
    blob = json.dumps(t1)
    assert "@example.com" in blob or "VT-" in blob


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    write_raw(d / "raw", n_transcripts=250, seed=11)
    stats = build(d / "raw", d / "out", BuildConfig(diversity_budget=120, diversity_k=8))
    return d, stats


def test_pipeline_outputs_valid_jsonl(built):
    d, stats = built
    for split in ("train", "val", "test"):
        rep = validate_file(d / "out" / f"{split}.jsonl")
        assert rep.ok and rep.valid == stats["splits"][split]


def test_pipeline_funnel_and_no_leakage(built):
    _, stats = built
    counts = [n for _, n in stats["funnel"]]
    assert counts == sorted(counts, reverse=True)
    assert stats["funnel"][-1][1] == 120
    assert stats["leakage_including_augmented"] == {"groups_in_multiple_splits": 0, "texts_in_multiple_splits": 0}


def test_pipeline_removes_pii_and_writes_card(built):
    d, stats = built
    text = "".join((d / "out" / f"{s}.jsonl").read_text() for s in ("train", "val", "test"))
    assert "@example.com" not in text and "VT-" not in text
    card = (d / "out" / "DATASET_CARD.md").read_text()
    assert "Curation funnel" in card and str(stats["splits"]["train"]) in card


def test_augmented_rows_only_in_train(built):
    d, stats = built
    for split in ("val", "test"):
        assert '"augmented"' not in (d / "out" / f"{split}.jsonl").read_text()
    assert stats["augmented_rows"] == (d / "out" / "train.jsonl").read_text().count('"augmented"')


def test_cli_validate_exit_codes(tmp_path):
    ok = tmp_path / "ok.jsonl"
    ok.write_text(json.dumps(GOOD) + "\n")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    assert main(["validate", str(ok)]) == 0
    assert main(["validate", str(bad)]) == 1


def test_api_validate_endpoint():
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    body = (json.dumps(GOOD) + "\n" + '{"messages": []}\n').encode()
    r = c.post("/validate", files={"file": ("d.jsonl", body, "application/jsonl")})
    assert r.status_code == 200
    js = r.json()
    assert js["total_lines"] == 2 and js["valid"] == 1 and js["errors"][0]["line"] == 2


def test_api_rejects_empty_and_non_utf8():
    c = TestClient(app)
    assert c.post("/validate", files={"file": ("e.jsonl", b"\n\n", "text/plain")}).status_code == 400
    assert c.post("/validate", files={"file": ("b.jsonl", b"\xff\xfe\x00", "text/plain")}).status_code == 400
