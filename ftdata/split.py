"""Stratified, group-aware train/val/test split (no leakage across duplicate clusters)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .dedup import UnionFind, example_text, near_duplicate_clusters


def assign_groups(examples: list[dict], family_threshold: float = 0.5) -> list[dict]:
    """Group = connected component of (same conversation) OR (Jaccard >= family_threshold).

    Near-duplicates removed earlier used a strict threshold; here a looser one
    catches paraphrase "families" so that close variants never straddle splits.
    """
    n = len(examples)
    uf = UnionFind(n)
    fam = near_duplicate_clusters([example_text(e) for e in examples], threshold=family_threshold,
                                  bands=64)
    first_of: dict = {}
    for i, (e, f) in enumerate(zip(examples, fam)):
        for key in (("conv", e["conversation_id"]), ("fam", f)):
            if key in first_of:
                uf.union(i, first_of[key])
            else:
                first_of[key] = i
    for i, e in enumerate(examples):
        e["group_id"] = f"G{uf.find(i):05d}"
    return examples


def stratified_group_split(examples: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 13
                           ) -> dict[str, list[dict]]:
    """Assign whole groups to splits, stratified by each group's majority category."""
    names = ("train", "val", "test")
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in examples:
        groups[e["group_id"]].append(e)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for gid, members in groups.items():
        cat = Counter(m["category"] for m in members).most_common(1)[0][0]
        by_cat[cat].append(gid)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {k: [] for k in names}
    for cat in sorted(by_cat):
        gids = sorted(by_cat[cat])
        rng.shuffle(gids)
        gids.sort(key=lambda g: -len(groups[g]))  # big groups first, then fill
        total = sum(len(groups[g]) for g in gids)
        filled = {k: 0 for k in names}
        for g in gids:
            deficits = {k: ratios[i] * total - filled[k] for i, k in enumerate(names)}
            target = max(names, key=lambda k: (deficits[k], -names.index(k)))
            filled[target] += len(groups[g])
            out[target].extend(groups[g])
    return out


def leakage_report(splits: dict[str, list[dict]]) -> dict:
    """Count groups and canonical prompt/response texts that appear in more than one split."""
    from .dedup import canonical

    seen_g: dict[str, set] = defaultdict(set)
    seen_t: dict[str, set] = defaultdict(set)
    for name, rows in splits.items():
        for e in rows:
            seen_g[e["group_id"]].add(name)
            seen_t[canonical(example_text(e))].add(name)
    return {
        "groups_in_multiple_splits": sum(len(v) > 1 for v in seen_g.values()),
        "texts_in_multiple_splits": sum(len(v) > 1 for v in seen_t.values()),
    }
