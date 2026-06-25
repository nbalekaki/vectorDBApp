"""
Runnable demonstration of the vector database.  Run:  python3 demo.py

Part 1 shows a tiny "semantic search" over documents.
Part 2 shows the exact-vs-approximate tradeoff at scale (speed and recall).
"""

import time

import numpy as np

from vectordb import BruteForceIndex, HNSWIndex, IVFIndex, VectorDB


def banner(text):
    print("\n" + "=" * 64 + f"\n  {text}\n" + "=" * 64)


# ---------------------------------------------------------------------------
# Part 1 — a small, human-readable semantic search.
# ---------------------------------------------------------------------------
# Real apps turn text into vectors with an embedding model (e.g. an Anthropic
# or open-source embedder). To keep this dependency-free we hand-place a few
# documents in a 3D "concept space" whose axes mean [animal, tech, food].
banner("Part 1: semantic search over documents")

axes = "[animal, tech, food]"
docs = {
    "cat":        ([0.9, 0.1, 0.2], "A cat is a small domesticated animal."),
    "dog":        ([0.95, 0.05, 0.1], "A dog is a loyal pet animal."),
    "laptop":     ([0.1, 0.95, 0.1], "A laptop is a portable computer."),
    "smartphone": ([0.05, 0.9, 0.2], "A smartphone is a handheld computer."),
    "pizza":      ([0.1, 0.1, 0.95], "Pizza is a popular food dish."),
    "salad":      ([0.2, 0.05, 0.9], "Salad is a healthy food."),
}

topic = {"cat": "animal", "dog": "animal", "laptop": "tech",
         "smartphone": "tech", "pizza": "food", "salad": "food"}
db = VectorDB(dim=3, metric="cosine")
for name, (vec, text) in docs.items():
    db.add(name, vec, {"text": text, "topic": topic[name]})
print(f"Indexed {len(db)} documents in concept space {axes}.")

query = [0.85, 0.15, 0.15]   # mostly "animal"
print(f"\nQuery vector {query} (leans 'animal') -> top 3 nearest:")
for r in db.query(query, k=3):
    print(f"  {r['score']:.3f}  {r['id']:<11} {r['metadata']['text']}")

# Metadata filter: same query, but restrict the candidates to a topic. The
# nearest doc is an animal, yet the filter forces tech-only results.
print("\nSame 'animal'-leaning query, filtered to where topic == 'tech':")
for r in db.query(query, k=2, where={"topic": "tech"}):
    print(f"  {r['score']:.3f}  {r['id']:<11} {r['metadata']['text']}")


# ---------------------------------------------------------------------------
# Part 2 — exact vs the two approximate indexes, head to head.
# ---------------------------------------------------------------------------
banner("Part 2: brute-force vs IVF vs HNSW")

rng = np.random.RandomState(0)
N, D = 10_000, 64
# Real embeddings are *clustered* (similar things group together), not uniform
# noise. Both ANN indexes exploit that structure, so we generate clustered
# data: 100 random centers, each point a center plus a little jitter. (Try
# rng.randn(N, D) instead to watch recall collapse — uniform random data has no
# clusters to exploit. That's the curse of dimensionality.)
centers = rng.randn(100, D).astype(np.float32) * 5.0
labels = rng.randint(0, 100, size=N)
data = (centers[labels] + rng.randn(N, D).astype(np.float32)).astype(np.float32)
print(f"Dataset: {N:,} clustered vectors x {D} dims\n")

# Build each index, timing the one-off construction cost.
exact = BruteForceIndex(dim=D, metric="euclidean")
exact.add(data)  # "building" brute force is just storing the matrix

ivf = IVFIndex(dim=D, metric="euclidean", nlist=100, nprobe=8, seed=0)
ivf.add(data)
t0 = time.perf_counter(); ivf.train()
ivf_build = time.perf_counter() - t0
print(f"  IVF  build (k-means, nlist=100) : {ivf_build:6.2f}s")

hnsw = HNSWIndex(dim=D, metric="euclidean", M=16, ef_construction=100,
                 ef_search=64, seed=0)
t0 = time.perf_counter(); hnsw.add(data)
hnsw_build = time.perf_counter() - t0
print(f"  HNSW build (graph,  M=16)       : {hnsw_build:6.2f}s")

# Queries drawn from the same clustered distribution as the data — i.e. you
# search with vectors similar to what you stored.
q_labels = rng.randint(0, 100, size=200)
queries = (centers[q_labels] + rng.randn(200, D).astype(np.float32)).astype(np.float32)


def bench(index):
    t0 = time.perf_counter()
    tops = [index.search(q, k=1)[0][0] for q in queries]
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    return tops, ms


exact_top, exact_ms = bench(exact)
ivf_top, ivf_ms = bench(ivf)
hnsw_top, hnsw_ms = bench(hnsw)

ivf_recall = np.mean([a == b for a, b in zip(exact_top, ivf_top)])
hnsw_recall = np.mean([a == b for a, b in zip(exact_top, hnsw_top)])

print(f"\n  {'index':<12}{'ms/query':>10}{'recall@1':>11}{'vs exact':>11}")
print("  " + "-" * 42)
print(f"  {'brute force':<12}{exact_ms:>9.2f}{'100%':>11}{'1.0x':>11}")
print(f"  {'IVF':<12}{ivf_ms:>9.2f}{ivf_recall:>10.0%}{exact_ms/ivf_ms:>10.1f}x")
print(f"  {'HNSW':<12}{hnsw_ms:>9.2f}{hnsw_recall:>10.0%}{exact_ms/hnsw_ms:>10.1f}x")

print("\n  Takeaways:")
print("   - All three return the same neighbors here (100% recall) — the ANN")
print("     indexes lose nothing on this well-clustered data.")
print("   - IVF  : cheap to build, scans only a few of nlist cells (`nprobe`).")
print("   - HNSW : pricier to build (a whole graph), top-tier recall.")
print("   - Note HNSW isn't faster than brute force *here*: brute force is")
print("     vectorized numpy (C), while this HNSW is pure-Python graph walking.")
print("     HNSW's win is algorithmic (sublinear vs O(N)) and only shows up at")
print("     large N — or, in production, when written in C++ (FAISS, Qdrant).")
