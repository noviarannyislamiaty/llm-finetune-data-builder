from ftdata.diversity import diversity_sample, entropy
from ftdata.split import assign_groups, leakage_report, stratified_group_split

TOPICS = {
    "battery": "battery drains fast charge cable adapter",
    "audio": "crackling sound speaker bass equaliser",
    "returns": "refund return label box order",
}


def _rows(n_per=30):
    rows = []
    for cat, words in TOPICS.items():
        w = words.split()
        for i in range(n_per if cat != "returns" else 6):
            rows.append({"id": f"{cat}{i}", "conversation_id": f"{cat}{i}", "category": cat,
                         "prompt": f"{w[i % 5]} {w[(i + 1) % 5]} issue number {i} {cat}",
                         "response": f"step {i}: check the {w[(i + 2) % 5]} and {w[(i + 3) % 5]} then retry"})
    return rows


def test_entropy_bounds():
    assert entropy([0, 1, 2, 3], 4) == 1.0
    assert entropy([0, 0, 0, 1], 2) < 1.0


def test_diversity_sample_budget_and_coverage():
    rows = _rows()
    sel, stats = diversity_sample(rows, budget=20, k=3)
    assert len(sel) == 20
    assert stats["clusters_covered_after"] == 3
    assert stats["entropy_after"] >= stats["entropy_before"]


def test_diversity_sample_keeps_all_when_budget_large():
    rows = _rows()
    sel, _ = diversity_sample(rows, budget=10_000, k=3)
    assert len(sel) == len(rows)


def test_groups_join_same_conversation():
    rows = _rows()
    rows[1]["conversation_id"] = rows[0]["conversation_id"]
    assign_groups(rows, 0.95)
    assert rows[0]["group_id"] == rows[1]["group_id"]


def test_split_has_no_group_leakage_and_is_stratified():
    rows = _rows()
    for i in range(0, 20, 2):  # pairs of rows share a conversation
        rows[i + 1]["conversation_id"] = rows[i]["conversation_id"]
    assign_groups(rows, 0.9)
    splits = stratified_group_split(rows, (0.8, 0.1, 0.1), seed=1)
    assert sum(len(v) for v in splits.values()) == len(rows)
    assert leakage_report(splits)["groups_in_multiple_splits"] == 0
    for cat in ("battery", "audio"):
        assert any(r["category"] == cat for r in splits["val"])
        assert any(r["category"] == cat for r in splits["test"])


def test_split_deterministic():
    a = _rows(); b = _rows()
    assign_groups(a, 0.9); assign_groups(b, 0.9)
    sa, sb = stratified_group_split(a, seed=5), stratified_group_split(b, seed=5)
    assert [r["id"] for r in sa["test"]] == [r["id"] for r in sb["test"]]
