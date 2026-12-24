"""Semantic diversity sampling: TF-IDF vectors + k-means, then round-robin over clusters."""
from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def cluster_examples(texts: list[str], k: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, distance_to_own_centroid)."""
    k = max(1, min(k, len(texts)))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)
    d = km.transform(X)[np.arange(X.shape[0]), labels]
    return labels, d


def entropy(labels, k: int | None = None) -> float:
    """Normalised Shannon entropy of the cluster distribution (1.0 = perfectly even)."""
    vals, counts = np.unique(np.asarray(labels), return_counts=True)
    k = k or len(vals)
    if k <= 1:
        return 1.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / math.log(k))


def diversity_sample(examples: list[dict], budget: int, k: int = 20, seed: int = 0) -> tuple[list[dict], dict]:
    """Pick up to ``budget`` examples so every semantic cluster is represented.

    Round-robin over clusters; inside a cluster, examples closest to the centroid
    come first (most typical), which keeps rare clusters from being crowded out by
    the dominant intents.
    """
    texts = [e["prompt"] + " " + e["response"] for e in examples]
    labels, dist = cluster_examples(texts, k, seed)
    for e, lab in zip(examples, labels):
        e["semantic_cluster"] = int(lab)
    before = np.bincount(labels, minlength=k)
    if budget >= len(examples):
        chosen = list(range(len(examples)))
    else:
        queues = {c: sorted(np.where(labels == c)[0].tolist(), key=lambda i: dist[i])
                  for c in range(k)}
        chosen = []
        while len(chosen) < budget:
            progressed = False
            for c in range(k):
                if queues[c] and len(chosen) < budget:
                    chosen.append(queues[c].pop(0))
                    progressed = True
            if not progressed:
                break
        chosen.sort()
    sel_labels = labels[chosen]
    after = np.bincount(sel_labels, minlength=k)
    stats = {
        "k": k,
        "cluster_sizes_before": before.tolist(),
        "cluster_sizes_after": after.tolist(),
        "clusters_covered_after": int((after > 0).sum()),
        "entropy_before": round(entropy(labels, k), 4),
        "entropy_after": round(entropy(sel_labels, k), 4),
        "largest_cluster_share_before": round(float(before.max() / before.sum()), 4),
        "largest_cluster_share_after": round(float(after.max() / max(1, after.sum())), 4),
    }
    return [examples[i] for i in chosen], stats
