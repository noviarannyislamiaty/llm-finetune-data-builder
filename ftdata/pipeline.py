"""End-to-end build: raw JSONL -> curated chat JSONL splits + stats + dataset card."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from . import card
from .augment import OfflineParaphraser, Paraphraser, augment_examples
from .dedup import exact_dedup, near_dedup
from .diversity import diversity_sample
from .filters import apply_filters, words
from .schema import validate_file
from .split import assign_groups, leakage_report, stratified_group_split
from .text import (example_tokens, read_jsonl, segment_article, segment_transcript,
                   to_chat_record, write_jsonl)


@dataclass
class BuildConfig:
    near_dup_threshold: float = 0.8
    family_threshold: float = 0.6
    diversity_budget: int = 400
    diversity_k: int = 20
    split_ratios: tuple = (0.8, 0.1, 0.1)
    augment: bool = True
    augment_target_per_category: int | None = None  # default: largest train category
    seed: int = 13


def _length_stats(rows: list[dict]) -> dict:
    out = {}
    for key in ("prompt", "response"):
        lens = [len(words(r[key])) for r in rows] or [0]
        out[key] = {"min": min(lens), "median": statistics.median(lens), "max": max(lens),
                    "mean": round(statistics.mean(lens), 1)}
    return out


def build(raw_dir: str | Path, out_dir: str | Path, cfg: BuildConfig | None = None,
          paraphraser: Paraphraser | None = None) -> dict:
    cfg = cfg or BuildConfig()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transcripts = list(read_jsonl(raw_dir / "transcripts.jsonl"))
    articles_path = raw_dir / "articles.jsonl"
    articles = list(read_jsonl(articles_path)) if articles_path.exists() else []

    examples, pii = [], 0
    for t in transcripts:
        ex, n = segment_transcript(t)
        examples.extend(ex)
        pii += n
    for a in articles:
        examples.extend(segment_article(a))

    kept, funnel, reasons = apply_filters(examples)
    kept, n_exact = exact_dedup(kept)
    funnel.append(("exact_dedup", len(kept)))
    kept, n_near, near_clusters = near_dedup(kept, cfg.near_dup_threshold)
    funnel.append(("near_dedup", len(kept)))
    kept, div = diversity_sample(kept, cfg.diversity_budget, cfg.diversity_k, seed=0)
    funnel.append(("diversity_sample", len(kept)))

    assign_groups(kept, cfg.family_threshold)
    splits = stratified_group_split(kept, cfg.split_ratios, cfg.seed)

    aug_rows: list[dict] = []
    if cfg.augment:
        p = paraphraser or OfflineParaphraser()
        counts = {}
        for e in splits["train"]:
            counts[e["category"]] = counts.get(e["category"], 0) + 1
        target = cfg.augment_target_per_category or max(counts.values())
        aug_rows = augment_examples(splits["train"], p, target)
        splits["train"] = splits["train"] + aug_rows

    leak = leakage_report({k: [e for e in v if not e.get("augmented")] for k, v in splits.items()})
    leak_with_aug = leakage_report(splits)

    files, validation, tokens, cats = {}, {}, {}, {}
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        write_jsonl(path, (to_chat_record(r) for r in rows))
        files[name] = str(path.name)
        rep = validate_file(path)
        validation[name] = {"lines": rep.total_lines, "valid": rep.valid, "errors": len(rep.errors)}
        toks = [example_tokens(r) for r in rows]
        tokens[name] = {"examples": len(rows), "total": sum(toks),
                        "mean": round(statistics.mean(toks), 1) if toks else 0,
                        "max": max(toks) if toks else 0}
        c: dict[str, int] = {}
        for r in rows:
            c[r["category"]] = c.get(r["category"], 0) + 1
        cats[name] = dict(sorted(c.items()))

    stats = {
        "inputs": {"transcripts": len(transcripts), "articles": len(articles)},
        "pii_replacements": pii,
        "funnel": funnel,
        "filter_reasons": dict(sorted(reasons.items())),
        "exact_duplicates_removed": n_exact,
        "near_duplicates_removed": n_near,
        "near_duplicate_clusters": near_clusters,
        "diversity": div,
        "groups": len({e["group_id"] for e in kept}),
        "splits": {k: len(v) for k, v in splits.items()},
        "augmented_rows": len(aug_rows),
        "augmenter": (paraphraser or OfflineParaphraser()).name if cfg.augment else None,
        "category_counts": cats,
        "tokens": tokens,
        "length_words_final": _length_stats([e for rows in splits.values() for e in rows]),
        "leakage_original_rows": leak,
        "leakage_including_augmented": leak_with_aug,
        "validation": validation,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }
    # lengths of every segmented example vs final, for charts
    stats["_lengths"] = {
        "segmented_response": [len(words(e["response"])) for e in examples],
        "final_response": [len(words(e["response"])) for rows in splits.values() for e in rows],
        "segmented_prompt": [len(words(e["prompt"])) for e in examples],
        "final_prompt": [len(words(e["prompt"])) for rows in splits.values() for e in rows],
    }
    public = {k: v for k, v in stats.items() if not k.startswith("_")}
    (out_dir / "stats.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    (out_dir / "DATASET_CARD.md").write_text(card.render(public), encoding="utf-8")
    return stats
