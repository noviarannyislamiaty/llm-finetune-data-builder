"""Exact and near-duplicate detection with MinHash + LSH banding (pure Python/NumPy)."""
from __future__ import annotations

import hashlib
import re
import zlib

import numpy as np

_MERSENNE = np.uint64((1 << 61) - 1)
_MAX32 = np.uint64((1 << 32) - 1)


def canonical(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def shingles(text: str, k: int = 5) -> set[int]:
    """Word k-shingles hashed to 32-bit ints (char shingles for very short texts)."""
    toks = canonical(text).split()
    if len(toks) < k:
        grams = {canonical(text)[i:i + 4] for i in range(max(1, len(canonical(text)) - 3))}
    else:
        grams = {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}
    return {zlib.crc32(g.encode()) for g in grams}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 1):
        rng = np.random.RandomState(seed)
        self.num_perm = num_perm
        self.a = rng.randint(1, 1 << 31, size=num_perm, dtype=np.int64).astype(np.uint64)
        self.b = rng.randint(0, 1 << 31, size=num_perm, dtype=np.int64).astype(np.uint64)

    def signature(self, sh: set[int]) -> np.ndarray:
        if not sh:
            return np.full(self.num_perm, _MAX32, dtype=np.uint64)
        x = np.fromiter(sh, dtype=np.uint64)[:, None]
        h = ((x * self.a[None, :] + self.b[None, :]) % _MERSENNE) & _MAX32
        return h.min(axis=0)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.p[max(ri, rj)] = min(ri, rj)


def lsh_candidates(sigs: np.ndarray, bands: int) -> set[tuple[int, int]]:
    n, num_perm = sigs.shape
    rows = num_perm // bands
    pairs: set[tuple[int, int]] = set()
    for b in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i in range(n):
            key = sigs[i, b * rows:(b + 1) * rows].tobytes()
            buckets.setdefault(key, []).append(i)
        for members in buckets.values():
            if len(members) > 1:
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        pairs.add((members[x], members[y]))
    return pairs


def near_duplicate_clusters(texts: list[str], threshold: float = 0.8, num_perm: int = 128,
                            bands: int = 32, k: int = 5) -> list[int]:
    """Cluster ids (smallest member index) for texts whose Jaccard >= threshold.

    LSH proposes candidate pairs; every candidate is verified with the exact
    Jaccard similarity of the shingle sets, so false positives are removed.
    """
    sh = [shingles(t, k) for t in texts]
    mh = MinHasher(num_perm)
    sigs = np.vstack([mh.signature(s) for s in sh]) if texts else np.zeros((0, num_perm))
    uf = UnionFind(len(texts))
    for i, j in lsh_candidates(sigs, bands):
        if jaccard(sh[i], sh[j]) >= threshold:
            uf.union(i, j)
    return [uf.find(i) for i in range(len(texts))]


def example_text(ex: dict) -> str:
    return ex["prompt"] + " || " + ex["response"]


def exact_dedup(examples: list[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    out = []
    for ex in examples:
        h = hashlib.sha1(canonical(example_text(ex)).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(ex)
    return out, len(examples) - len(out)


def near_dedup(examples: list[dict], threshold: float = 0.8) -> tuple[list[dict], int, int]:
    """Keep the first member of each near-duplicate cluster.

    Returns (kept, removed_count, clusters_with_duplicates).
    """
    ids = near_duplicate_clusters([example_text(e) for e in examples], threshold)
    kept, seen = [], set()
    multi: dict[int, int] = {}
    for ex, cid in zip(examples, ids):
        multi[cid] = multi.get(cid, 0) + 1
        if cid in seen:
            continue
        seen.add(cid)
        kept.append(ex)
    return kept, len(examples) - len(kept), sum(1 for v in multi.values() if v > 1)
