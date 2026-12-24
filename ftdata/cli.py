"""Command line interface: generate | build | validate | charts."""
from __future__ import annotations

import argparse
import json
import sys

from .data_gen import write_raw
from .pipeline import BuildConfig, build
from .schema import validate_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ftdata", description="Fine-tuning dataset builder & QA")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write synthetic raw transcripts/articles")
    g.add_argument("--out", default="data/raw")
    g.add_argument("--n", type=int, default=700)
    g.add_argument("--seed", type=int, default=7)

    b = sub.add_parser("build", help="run the curation pipeline")
    b.add_argument("--raw", default="data/raw")
    b.add_argument("--out", default="output")
    b.add_argument("--budget", type=int, default=400)
    b.add_argument("--k", type=int, default=20)
    b.add_argument("--no-augment", action="store_true")
    b.add_argument("--llm", action="store_true",
                   help="use the Anthropic paraphraser (needs credentials; not used in the demo)")
    b.add_argument("--charts", default=None, help="directory for PNG charts")

    v = sub.add_parser("validate", help="validate a chat JSONL file")
    v.add_argument("path")

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        print(json.dumps(write_raw(args.out, args.n, args.seed)))
        return 0
    if args.cmd == "build":
        para = None
        if args.llm:
            from .augment import AnthropicParaphraser
            para = AnthropicParaphraser()
        cfg = BuildConfig(diversity_budget=args.budget, diversity_k=args.k, augment=not args.no_augment)
        stats = build(args.raw, args.out, cfg, para)
        if args.charts:
            from .charts import render_all
            render_all(stats, args.charts)
        print(json.dumps({"funnel": stats["funnel"], "splits": stats["splits"],
                          "leakage": stats["leakage_including_augmented"]}, indent=2))
        return 0
    if args.cmd == "validate":
        rep = validate_file(args.path)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
