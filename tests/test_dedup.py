import numpy as np

from ftdata.dedup import (MinHasher, exact_dedup, jaccard, lsh_candidates, near_dedup,
                          near_duplicate_clusters, shingles)

A = "My tablet will not charge when I plug it in. Please try a different USB-C cable and a 20 W adapter, then restart."
B = "Hi again, my tablet will not charge when I plug it in. Please try a different USB-C cable and a 20 W adapter, then restart."
C = "The soundbar crackles at high volume. Lower the bass boost and update the firmware to the newest release."


def test_minhash_estimate_close_to_jaccard():
    sa, sb = shingles(A, 3), shingles(B, 3)
    mh = MinHasher(256)
    est = float(np.mean(mh.signature(sa) == mh.signature(sb)))
    assert abs(est - jaccard(sa, sb)) < 0.12


def test_minhash_deterministic():
    s = shingles(A)
    assert np.array_equal(MinHasher(64, seed=3).signature(s), MinHasher(64, seed=3).signature(s))


def test_near_duplicate_clusters_groups_variants_only():
    ids = near_duplicate_clusters([A, B, C], threshold=0.7, k=3)
    assert ids[0] == ids[1] and ids[2] != ids[0]


def test_lsh_identical_signatures_collide():
    sigs = np.vstack([np.arange(32, dtype=np.uint64)] * 2 + [np.arange(32, 64, dtype=np.uint64)])
    assert lsh_candidates(sigs, bands=8) == {(0, 1)}


def test_exact_dedup_is_case_and_punctuation_insensitive():
    rows = [{"prompt": "Reset?", "response": "Hold power 10 s."},
            {"prompt": "reset", "response": "hold power 10 s"},
            {"prompt": "Other", "response": "thing"}]
    kept, removed = exact_dedup(rows)
    assert removed == 1 and len(kept) == 2


def test_near_dedup_keeps_first():
    rows = [{"prompt": A, "response": "x y z"}, {"prompt": B, "response": "x y z"},
            {"prompt": C, "response": "x y z"}]
    kept, removed, clusters = near_dedup(rows, threshold=0.7)
    assert removed == 1 and clusters == 1 and kept[0]["prompt"] == A
