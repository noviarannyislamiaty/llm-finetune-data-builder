"""Static PNG charts for the README (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.title.set_color(INK)


def funnel_chart(stats: dict, path: str | Path) -> None:
    stages = [s for s, _ in stats["funnel"]]
    counts = [n for _, n in stats["funnel"]]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    y = list(range(len(stages)))[::-1]
    ax.barh(y, counts, color=BLUE, height=0.6)
    for yi, n in zip(y, counts):
        ax.text(n + max(counts) * 0.01, yi, str(n), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, stages)
    ax.set_xlabel("examples remaining", color=INK2)
    ax.set_title("Curation funnel: segmented pairs to final sampled set", loc="left", fontsize=11)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def length_chart(stats: dict, path: str | Path) -> None:
    L = stats["_lengths"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    for ax, key, title in ((axes[0], "prompt", "User prompt"), (axes[1], "response", "Assistant response")):
        seg, fin = L[f"segmented_{key}"], L[f"final_{key}"]
        hi = max(seg + fin)
        bins = list(range(0, hi + 5, max(1, hi // 30)))
        ax.hist(seg, bins=bins, color=BLUE, alpha=0.45, label=f"segmented (n={len(seg)})")
        ax.hist(fin, bins=bins, color=ORANGE, alpha=0.85, label=f"final (n={len(fin)})",
                histtype="step", linewidth=2)
        ax.set_title(f"{title} length (words)", loc="left", fontsize=11)
        ax.set_ylabel("examples", color=INK2)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def coverage_chart(stats: dict, path: str | Path) -> None:
    d = stats["diversity"]
    before, after = d["cluster_sizes_before"], d["cluster_sizes_after"]
    order = sorted(range(len(before)), key=lambda i: -before[i])
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    w = 0.4
    ax.bar([i - w / 2 for i in x], [before[i] for i in order], width=w, color=BLUE,
           label="after dedup (pool)")
    ax.bar([i + w / 2 for i in x], [after[i] for i in order], width=w, color=AQUA,
           label="after diversity sampling")
    ax.set_xticks(x, [str(i) for i in order], fontsize=8)
    ax.set_xlabel("TF-IDF k-means cluster (sorted by pool size)", color=INK2)
    ax.set_ylabel("examples", color=INK2)
    ax.set_title(f"Cluster coverage: entropy {d['entropy_before']} -> {d['entropy_after']}, "
                 f"largest share {d['largest_cluster_share_before']} -> {d['largest_cluster_share_after']}",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_all(stats: dict, docs_dir: str | Path) -> list[str]:
    d = Path(docs_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = [d / "filter_funnel.png", d / "length_distributions.png", d / "cluster_coverage.png"]
    funnel_chart(stats, paths[0])
    length_chart(stats, paths[1])
    coverage_chart(stats, paths[2])
    return [str(p) for p in paths]
