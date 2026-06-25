"""
Test suite for the from-scratch vector database.

Each test targets one layer of the system and explains, in its name and body,
what guarantee it is pinning down. Run with:  python3 -m pytest -v
"""

import numpy as np
import pytest

from vectordb import (
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    VectorDB,
    cosine_similarity,
    dot_similarity,
    euclidean_similarity,
)


# --- Metrics: the math must be correct before anything built on it matters ---

def test_cosine_identical_vectors_score_one():
    v = np.array([1.0, 2.0, 3.0])
    # A vector is perfectly aligned with itself -> cosine 1.0.
    assert cosine_similarity(v, v)[0] == pytest.approx(1.0, abs=1e-5)


def test_cosine_ignores_magnitude():
    a = np.array([1.0, 0.0])
    b = np.array([10.0, 0.0])  # same direction, 10x longer
    # Cosine only sees direction, so these are identical.
    assert cosine_similarity(a, b)[0] == pytest.approx(1.0, abs=1e-5)


def test_cosine_orthogonal_is_zero():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_similarity(a, b)[0] == pytest.approx(0.0, abs=1e-5)


def test_dot_rewards_magnitude_unlike_cosine():
    q = np.array([1.0, 0.0])
    short = np.array([1.0, 0.0])
    long = np.array([5.0, 0.0])
    scores = dot_similarity(q, np.vstack([short, long]))
    # Unlike cosine, the longer aligned vector scores higher.
    assert scores[1] > scores[0]


def test_euclidean_closer_scores_higher():
    q = np.array([0.0, 0.0])
    near = np.array([1.0, 0.0])
    far = np.array([9.0, 0.0])
    scores = euclidean_similarity(q, np.vstack([near, far]))
    # We return *negative* distance, so the nearer point has the larger score.
    assert scores[0] > scores[1]


# --- Brute-force index: this is our exact ground truth ---

def test_bruteforce_finds_exact_match_first():
    idx = BruteForceIndex(dim=3, metric="cosine")
    idx.add(np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]]))
    ids, scores = idx.search(np.array([1.0, 0.0, 0.0]), k=3)
    assert ids[0] == 0                       # the identical vector ranks first
    assert scores[0] == pytest.approx(1.0, abs=1e-5)
    assert len(ids) == 3                      # returns all k


def test_bruteforce_respects_k():
    idx = BruteForceIndex(dim=2, metric="euclidean")
    idx.add(np.random.RandomState(0).randn(100, 2))
    ids, _ = idx.search(np.array([0.0, 0.0]), k=5)
    assert len(ids) == 5


def test_bruteforce_empty_index_returns_nothing():
    idx = BruteForceIndex(dim=4)
    ids, scores = idx.search(np.zeros(4), k=5)
    assert len(ids) == 0 and len(scores) == 0


def test_search_ranking_is_descending():
    idx = BruteForceIndex(dim=2, metric="cosine")
    idx.add(np.random.RandomState(1).randn(50, 2))
    _, scores = idx.search(np.array([1.0, 1.0]), k=10)
    # Results must come back best-first.
    assert np.all(np.diff(scores) <= 1e-6)


# --- IVF index: must approximate the exact answer well ---

def test_ivf_high_recall_against_bruteforce():
    """The whole point of ANN: with enough probes, it should agree with exact
    search on the vast majority of queries. We measure recall@1 directly."""
    rng = np.random.RandomState(42)
    data = rng.randn(2000, 16).astype(np.float32)

    exact = BruteForceIndex(dim=16, metric="euclidean")
    exact.add(data)

    ivf = IVFIndex(dim=16, metric="euclidean", nlist=32, nprobe=8, seed=0)
    ivf.add(data)
    ivf.train()

    hits = 0
    trials = 100
    for _ in range(trials):
        q = rng.randn(16).astype(np.float32)
        true_top = exact.search(q, k=1)[0][0]
        approx_top = ivf.search(q, k=1)[0][0]
        if true_top == approx_top:
            hits += 1
    recall = hits / trials
    # Approximate, not exact — but probing 8/32 cells should land high recall.
    assert recall >= 0.85, f"recall too low: {recall}"


def test_ivf_more_probes_never_worse_recall():
    """nprobe is the speed/accuracy knob. Probing every cell (nprobe == nlist)
    degenerates to exact search, so recall must be perfect there."""
    rng = np.random.RandomState(7)
    data = rng.randn(500, 8).astype(np.float32)

    exact = BruteForceIndex(dim=8, metric="euclidean")
    exact.add(data)

    ivf = IVFIndex(dim=8, metric="euclidean", nlist=10, nprobe=10, seed=0)
    ivf.add(data)
    ivf.train()

    for _ in range(30):
        q = rng.randn(8).astype(np.float32)
        assert exact.search(q, 1)[0][0] == ivf.search(q, 1)[0][0]


def test_ivf_train_on_empty_raises():
    with pytest.raises(ValueError):
        IVFIndex(dim=4).train()


# --- HNSW index: graph-based ANN, must also approximate exact search well ---

def test_hnsw_empty_index_returns_nothing():
    idx = HNSWIndex(dim=4)
    ids, scores = idx.search(np.zeros(4), k=5)
    assert len(ids) == 0 and len(scores) == 0


def test_hnsw_finds_exact_match():
    idx = HNSWIndex(dim=3, metric="cosine", seed=0)
    idx.add(np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]]))
    ids, scores = idx.search(np.array([1.0, 0.0, 0.0]), k=1)
    assert ids[0] == 0
    assert scores[0] == pytest.approx(1.0, abs=1e-5)


def test_hnsw_results_ranked_descending():
    idx = HNSWIndex(dim=8, metric="euclidean", seed=1)
    idx.add(np.random.RandomState(1).randn(300, 8).astype(np.float32))
    _, scores = idx.search(np.random.RandomState(2).randn(8), k=10)
    assert np.all(np.diff(scores) <= 1e-6)


def test_hnsw_high_recall_against_bruteforce():
    """The headline property: HNSW should agree with exact search on almost
    every query. We measure recall@1 on clustered data (what embeddings look
    like) and expect it to be very high."""
    rng = np.random.RandomState(42)
    # Clustered data — HNSW (like all ANN) thrives on real structure.
    centers = rng.randn(20, 16).astype(np.float32) * 4.0
    labels = rng.randint(0, 20, size=1500)
    data = (centers[labels] + rng.randn(1500, 16)).astype(np.float32)

    exact = BruteForceIndex(dim=16, metric="euclidean")
    exact.add(data)

    hnsw = HNSWIndex(dim=16, metric="euclidean", M=16,
                     ef_construction=200, ef_search=64, seed=0)
    hnsw.add(data)

    hits = 0
    trials = 100
    for i in range(trials):
        c = centers[rng.randint(0, 20)]
        q = (c + rng.randn(16)).astype(np.float32)
        if exact.search(q, k=1)[0][0] == hnsw.search(q, k=1)[0][0]:
            hits += 1
    recall = hits / trials
    assert recall >= 0.95, f"recall too low: {recall}"


def test_hnsw_higher_ef_search_improves_recall():
    """ef_search is the query-time recall/speed knob: a wider beam should never
    do worse than a narrow one on the same graph."""
    rng = np.random.RandomState(11)
    centers = rng.randn(15, 12).astype(np.float32) * 4.0
    labels = rng.randint(0, 15, size=1000)
    data = (centers[labels] + rng.randn(1000, 12)).astype(np.float32)

    exact = BruteForceIndex(dim=12, metric="euclidean")
    exact.add(data)
    hnsw = HNSWIndex(dim=12, metric="euclidean", seed=0)
    hnsw.add(data)

    queries = [(centers[rng.randint(0, 15)] + rng.randn(12)).astype(np.float32)
               for _ in range(60)]
    truth = [exact.search(q, 1)[0][0] for q in queries]

    def recall_at(ef):
        hnsw.ef_search = ef
        return np.mean([hnsw.search(q, 1)[0][0] == t for q, t in zip(queries, truth)])

    assert recall_at(64) >= recall_at(4)


# --- VectorDB facade: ids, metadata, filtering, persistence ---

def test_db_add_and_query_returns_metadata():
    db = VectorDB(dim=3, metric="cosine")
    db.add("a", [1, 0, 0], {"label": "x-axis"})
    db.add("b", [0, 1, 0], {"label": "y-axis"})
    results = db.query([1, 0, 0], k=1)
    assert results[0]["id"] == "a"
    assert results[0]["metadata"]["label"] == "x-axis"
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_db_rejects_duplicate_id():
    db = VectorDB(dim=2)
    db.add("dup", [1, 0])
    with pytest.raises(ValueError):
        db.add("dup", [0, 1])


def test_db_rejects_wrong_dimension():
    db = VectorDB(dim=3)
    with pytest.raises(ValueError):
        db.add("bad", [1, 0])  # 2D vector into a 3D db


def test_db_metadata_filter():
    db = VectorDB(dim=2, metric="cosine")
    db.add("apple", [1.0, 0.1], {"category": "fruit"})
    db.add("banana", [1.0, 0.05], {"category": "fruit"})
    db.add("carrot", [1.0, 0.2], {"category": "veg"})
    # Query is closest to carrot, but we restrict to fruit only.
    results = db.query([1.0, 0.2], k=5, where={"category": "fruit"})
    assert len(results) == 2
    assert all(r["metadata"]["category"] == "fruit" for r in results)


def test_db_query_empty_returns_empty():
    db = VectorDB(dim=4)
    assert db.query([0, 0, 0, 0], k=3) == []


def test_db_save_and_load_roundtrip(tmp_path):
    db = VectorDB(dim=3, metric="cosine")
    db.add("a", [1, 0, 0], {"n": 1})
    db.add("b", [0, 1, 0], {"n": 2})
    db.add("c", [0, 0, 1], {"n": 3})
    db.save(str(tmp_path / "store"))

    loaded = VectorDB.load(str(tmp_path / "store"))
    assert len(loaded) == 3
    # Same query must give the same answer after a round-trip to disk.
    before = db.query([1, 0, 0], k=3)
    after = loaded.query([1, 0, 0], k=3)
    assert [r["id"] for r in before] == [r["id"] for r in after]
    assert loaded.get("b").metadata["n"] == 2


def test_db_with_ivf_index_end_to_end():
    """The facade should work the same whichever index backs it."""
    rng = np.random.RandomState(3)
    db = VectorDB(dim=8, metric="cosine", index="ivf", nlist=5, nprobe=3)
    for i in range(200):
        db.add(f"vec-{i}", rng.randn(8))
    results = db.query(rng.randn(8), k=5)
    assert len(results) == 5
    assert all("id" in r and "score" in r for r in results)


def test_db_with_hnsw_index_end_to_end():
    """The facade should work identically whichever index backs it — including
    metadata filtering on top of an HNSW search."""
    rng = np.random.RandomState(5)
    db = VectorDB(dim=8, metric="cosine", index="hnsw",
                  M=8, ef_construction=100, ef_search=50)
    for i in range(200):
        db.add(f"vec-{i}", rng.randn(8), {"even": i % 2 == 0})
    results = db.query(rng.randn(8), k=5)
    assert len(results) == 5
    filtered = db.query(rng.randn(8), k=5, where={"even": True})
    assert all(r["metadata"]["even"] is True for r in filtered)
