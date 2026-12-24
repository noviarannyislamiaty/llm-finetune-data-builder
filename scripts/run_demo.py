"""Regenerate sample data, run the full pipeline, write charts and demo metrics."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftdata.charts import render_all  # noqa: E402
from ftdata.data_gen import write_raw  # noqa: E402
from ftdata.pipeline import build  # noqa: E402

t0 = time.perf_counter()
counts = write_raw(ROOT / "data" / "raw")
stats = build(ROOT / "data" / "raw", ROOT / "output")
elapsed = time.perf_counter() - t0
charts = render_all(stats, ROOT / "docs")
public = {k: v for k, v in stats.items() if not k.startswith("_")}
public["runtime_seconds_generate_plus_build"] = round(elapsed, 2)
(ROOT / "docs" / "demo_metrics.json").write_text(json.dumps(public, indent=2))
print(json.dumps({"raw": counts, "funnel": stats["funnel"], "reasons": stats["filter_reasons"],
                  "splits": stats["splits"], "diversity": {k: v for k, v in stats["diversity"].items() if "sizes" not in k},
                  "leak": stats["leakage_including_augmented"], "tokens": stats["tokens"],
                  "pii": stats["pii_replacements"], "groups": stats["groups"],
                  "near": [stats["near_duplicates_removed"], stats["near_duplicate_clusters"]],
                  "validation": stats["validation"], "cats": stats["category_counts"],
                  "secs": round(elapsed, 2)}, indent=1))
