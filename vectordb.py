"""
A minimal vector database, built from scratch to show how the real ones work.

A "vector database" stores high-dimensional vectors (embeddings) and answers
one core question fast: "given a query vector, which stored vectors are most
similar?" Everything else — metadata, persistence, indexing — exists to serve
that query.

This file implements, in order of increasing sophistication:

  1. Distance / similarity metrics       (how we compare two vectors)
  2. A brute-force (exact) index         (compare against everything — correct, slow)
  3. An IVF index (approximate / ANN)    (compare against a shortlist — fast, ~correct)
  4. An HNSW index (graph-based ANN)     (navigate a graph — fast, high recall)
  5. The VectorDB facade                 (vectors + metadata + persistence + search)

Only dependency is numpy.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Distance / similarity metrics
# ---------------------------------------------------------------------------
# A metric turns two vectors into a single number describing how close they are.
# The choice of metric defines what "similar" *means* for your data.
#
#   - cosine:    angle between vectors. Ignores magnitude — good for text
#                embeddings where direction encodes meaning. Returns a score in
#                [-1, 1] where 1 == identical direction.
#   - dot:       inner product. Cares about both direction AND magnitude.
#   - euclidean: straight-line (L2) distance. Smaller == closer. Good when the
#                raw geometry of the space is meaningful.
#
# We normalize everything to a *similarity score where higher == more similar*
# so the rest of the code can always just take the top-k largest scores.


def _as_2d(x: np.ndarray) -> np.ndarray:
    """Promote a single vector (1D) to a 1-row matrix (2D). No-op if already 2D."""
    x = np.asarray(x, dtype=np.float32)
    return x[None, :] if x.ndim == 1 else x


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and every row of `matrix`.

    cos(a, b) = (a . b) / (||a|| * ||b||)
    Returns a 1D array of length len(matrix); higher == more similar.
    """
    q = _as_2d(query)
    m = _as_2d(matrix)
    # Normalize to unit length, then the dot product *is* the cosine.
    # eps guards against divide-by-zero on a zero vector.
    eps = 1e-12
    q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + eps)
    m_norm = m / (np.linalg.norm(m, axis=1, keepdims=True) + eps)
    return (m_norm @ q_norm.T).ravel()


def dot_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Raw inner product. Higher == more similar (and longer vectors win)."""
    q = _as_2d(query)
    m = _as_2d(matrix)
    return (m @ q.T).ravel()


def euclidean_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Negative L2 distance, so that — like the others — higher == more similar.

    We negate because Euclidean distance is *smaller* for closer points, but the
    rest of the code always asks for the largest scores.
    """
    q = _as_2d(query)
    m = _as_2d(matrix)
    dists = np.linalg.norm(m - q, axis=1)
    return -dists


METRICS = {
    "cosine": cosine_similarity,
    "dot": dot_similarity,
    "euclidean": euclidean_similarity,
}


# ---------------------------------------------------------------------------
# 2. Brute-force (exact) index
# ---------------------------------------------------------------------------
# The simplest possible search: score the query against *every* stored vector,
# then keep the best k. This is always 100% correct ("exact search"). Its cost
# is O(N * d) per query — fine for thousands of vectors, painful for millions.
# This is the ground truth we measure the approximate index against.


class BruteForceIndex:
    def __init__(self, dim: int, metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {list(METRICS)}")
        self.dim = dim
        self.metric = metric
        self._score = METRICS[metric]
        # Vectors live in one contiguous (N, dim) matrix so numpy can score the
        # whole thing in a single vectorized pass.
        self.vectors = np.empty((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = _as_2d(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (indices, scores) of the k most similar stored vectors."""
        if len(self.vectors) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        scores = self._score(query, self.vectors)
        k = min(k, len(scores))
        # argpartition finds the top-k in O(N) without fully sorting, then we
        # sort just those k descending. Cheaper than sorting all N scores.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return top, scores[top]


# ---------------------------------------------------------------------------
# 3. IVF index (approximate nearest neighbor)
# ---------------------------------------------------------------------------
# Brute force compares against all N vectors. The trick behind fast ANN is:
# don't. IVF ("inverted file") partitions the space into `nlist` clusters using
# k-means. Each vector is filed under its nearest cluster centroid. At query
# time we only look inside the `nprobe` clusters whose centroids are closest to
# the query — typically a tiny fraction of all vectors.
#
# This is *approximate*: the true nearest neighbor could sit just across a
# cluster border we didn't probe. `nprobe` is the knob that trades recall for
# speed — probe more cells, get closer to exact, spend more time. This is
# exactly the mechanism FAISS's IndexIVFFlat uses.


class IVFIndex:
    def __init__(self, dim: int, metric: str = "cosine", nlist: int = 16,
                 nprobe: int = 2, seed: int = 0):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {list(METRICS)}")
        self.dim = dim
        self.metric = metric
        self._score = METRICS[metric]
        self.nlist = nlist          # number of clusters (cells)
        self.nprobe = nprobe        # clusters to scan at query time
        self.seed = seed
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.centroids: Optional[np.ndarray] = None   # (nlist, dim)
        self.assignments: Optional[np.ndarray] = None  # cluster id per vector
        self._trained = False

    def add(self, vectors: np.ndarray) -> None:
        vectors = _as_2d(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self.vectors = np.vstack([self.vectors, vectors])
        self._trained = False  # adding data invalidates the existing clustering

    def train(self) -> None:
        """Learn cluster centroids with a small, dependency-free k-means."""
        n = len(self.vectors)
        if n == 0:
            raise ValueError("cannot train an empty index")
        # Can't have more clusters than data points.
        nlist = min(self.nlist, n)
        rng = np.random.default_rng(self.seed)

        # Initialize centroids at nlist randomly chosen distinct points.
        init = rng.choice(n, size=nlist, replace=False)
        centroids = self.vectors[init].copy()

        for _ in range(25):  # Lloyd's algorithm: assign -> recompute -> repeat
            # Assign every vector to its nearest centroid (squared L2 distance).
            # (N, 1, d) - (1, nlist, d) -> (N, nlist, d) -> (N, nlist) distances
            dists = np.linalg.norm(
                self.vectors[:, None, :] - centroids[None, :, :], axis=2
            )
            assignments = np.argmin(dists, axis=1)

            # Recompute each centroid as the mean of its members.
            new_centroids = centroids.copy()
            for c in range(nlist):
                members = self.vectors[assignments == c]
                if len(members) > 0:
                    new_centroids[c] = members.mean(axis=0)
            # Converged when centroids stop moving.
            if np.allclose(new_centroids, centroids):
                centroids = new_centroids
                break
            centroids = new_centroids

        self.centroids = centroids
        # Final assignment with the settled centroids.
        dists = np.linalg.norm(
            self.vectors[:, None, :] - centroids[None, :, :], axis=2
        )
        self.assignments = np.argmin(dists, axis=1)
        self._trained = True

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if len(self.vectors) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        if not self._trained:
            self.train()

        q = np.asarray(query, dtype=np.float32).ravel()
        # Step 1: find the nprobe centroids closest to the query.
        cdist = np.linalg.norm(self.centroids - q, axis=1)
        nprobe = min(self.nprobe, len(self.centroids))
        probe_cells = np.argpartition(cdist, nprobe - 1)[:nprobe]

        # Step 2: gather only the vectors filed under those cells (the shortlist).
        mask = np.isin(self.assignments, probe_cells)
        candidate_ids = np.nonzero(mask)[0]
        if len(candidate_ids) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)

        # Step 3: exact search, but only over the shortlist.
        scores = self._score(q, self.vectors[candidate_ids])
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return candidate_ids[top], scores[top]


# ---------------------------------------------------------------------------
# 4. HNSW index (Hierarchical Navigable Small World — graph-based ANN)
# ---------------------------------------------------------------------------
# IVF carves the space into flat cells. HNSW takes a different route: it builds
# a multi-layer graph where each vector is a node linked to its nearest
# neighbors. The layers form a hierarchy of "zoom levels":
#
#   - Every node lives in layer 0 (dense — links to close neighbors).
#   - Each node is *also* promoted to a few higher layers with exponentially
#     decreasing probability, so upper layers are sparse with long-range links.
#     They act like the express lanes of a highway.
#
# A search enters at the single top node and greedily walks toward the query,
# dropping down a layer each time it can't get closer — coarse hops up high,
# fine steps down low. Layer 0 then does a wider beam search (controlled by
# `ef`) to polish the result. This gives ~log(N) hops with very high recall,
# and the graph is built incrementally — no separate train() step like IVF.
#
# Knobs:  M  = neighbors per node (graph degree; higher = better recall, more memory)
#         ef_construction = beam width while building (higher = better graph, slower build)
#         ef_search       = beam width while querying (higher = better recall, slower query)
#
# This is the algorithm behind FAISS-HNSW, Qdrant, Weaviate, and pgvector.


class HNSWIndex:
    def __init__(self, dim: int, metric: str = "cosine", M: int = 16,
                 ef_construction: int = 200, ef_search: int = 50, seed: int = 0):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {list(METRICS)}")
        self.dim = dim
        self.metric = metric
        self._score = METRICS[metric]
        self.M = M                       # max neighbors on layers >= 1
        self.M0 = 2 * M                  # max neighbors on layer 0 (denser)
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        # Level-assignment normalization: levels follow an exponential decay
        # with this scale, giving the classic skip-list-like layer populations.
        self._mL = 1.0 / math.log(M) if M > 1 else 1.0
        self._rng = np.random.default_rng(seed)

        self.vectors = np.empty((0, dim), dtype=np.float32)
        # graph[level] maps node_id -> list of neighbor node_ids.
        self.graph: List[Dict[int, List[int]]] = []
        self.node_levels: Dict[int, int] = {}
        self.entry_point: Optional[int] = None
        self.max_level = -1

    # --- distance: HNSW navigates by *distance* (smaller == closer), the
    # inverse of our similarity convention. We derive one from the chosen metric.
    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.metric == "euclidean":
            return float(np.linalg.norm(a - b))
        if self.metric == "dot":
            return float(-(a @ b))               # larger dot -> smaller distance
        # cosine: 1 - cos similarity, so identical -> 0
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return float(1.0 - (a @ b) / denom)

    def _random_level(self) -> int:
        # level = floor(-ln(U) * mL): mostly 0, occasionally higher.
        return int(math.floor(-math.log(self._rng.random() + 1e-12) * self._mL))

    def add(self, vectors: np.ndarray) -> None:
        vectors = _as_2d(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        for v in vectors:
            self._insert(v.astype(np.float32))

    def _insert(self, vec: np.ndarray) -> None:
        node = len(self.vectors)
        self.vectors = np.vstack([self.vectors, vec[None, :]])
        level = self._random_level()
        self.node_levels[node] = level

        # Make sure we have graph dicts up to this node's level.
        while len(self.graph) <= level:
            self.graph.append({})
        for lc in range(level + 1):
            self.graph[lc][node] = []

        # Very first node becomes the entry point and we're done.
        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return

        # Phase 1: from the top down to just above our level, greedily descend
        # with a beam of 1 to find a good entry point near the new node.
        ep = [self.entry_point]
        for lc in range(self.max_level, level, -1):
            ep = [self._search_layer(vec, ep, ef=1, level=lc)[0][1]]

        # Phase 2: from our level down to 0, find neighbors and wire them up.
        for lc in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vec, ep, self.ef_construction, lc)
            m = self.M0 if lc == 0 else self.M
            neighbors = self._select_neighbors(vec, candidates, m)

            self.graph[lc][node] = list(neighbors)
            for nb in neighbors:                       # links are bidirectional
                self.graph[lc][nb].append(node)
                # If a neighbor now exceeds its degree budget, re-prune it.
                if len(self.graph[lc][nb]) > m:
                    nb_vec = self.vectors[nb]
                    conn = [(self._distance(nb_vec, self.vectors[x]), x)
                            for x in self.graph[lc][nb]]
                    self.graph[lc][nb] = self._select_neighbors(nb_vec, conn, m)

            ep = [c[1] for c in candidates]            # entry points for next layer down

        if level > self.max_level:
            self.max_level = level
            self.entry_point = node

    def _search_layer(self, query: np.ndarray, entry_points: List[int],
                      ef: int, level: int) -> List[Tuple[float, int]]:
        """Beam search within a single layer. Returns up to `ef` nearest nodes
        as (distance, node_id), nearest first."""
        visited = set(entry_points)
        # candidates: min-heap by distance (explore nearest-first).
        candidates: List[Tuple[float, int]] = []
        # result: max-heap, stored as (-distance, node) so the *farthest* kept
        # node sits at the top and is cheap to evict.
        result: List[Tuple[float, int]] = []
        for ep in entry_points:
            d = self._distance(query, self.vectors[ep])
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(result, (-d, ep))

        while candidates:
            dist_c, c = heapq.heappop(candidates)
            farthest = -result[0][0]
            if dist_c > farthest:
                break                                  # nothing closer remains
            for e in self.graph[level].get(c, ()):
                if e in visited:
                    continue
                visited.add(e)
                d = self._distance(query, self.vectors[e])
                farthest = -result[0][0]
                if d < farthest or len(result) < ef:
                    heapq.heappush(candidates, (d, e))
                    heapq.heappush(result, (-d, e))
                    if len(result) > ef:
                        heapq.heappop(result)          # drop the farthest
        return sorted((-nd, n) for nd, n in result)

    def _select_neighbors(self, query: np.ndarray,
                          candidates: List[Tuple[float, int]], m: int) -> List[int]:
        """Heuristic neighbor selection (paper's Algorithm 4): prefer a diverse
        spread over simply the m closest. Keep candidate e only if it is closer
        to the query than to any neighbor already chosen — this avoids clumping
        all links in one direction and keeps the graph well-connected."""
        chosen: List[int] = []
        for dist_e, e in sorted(candidates):           # nearest candidate first
            if len(chosen) >= m:
                break
            e_vec = self.vectors[e]
            if all(self._distance(e_vec, self.vectors[r]) >= dist_e for r in chosen):
                chosen.append(e)
        return chosen

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.entry_point is None:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        q = np.asarray(query, dtype=np.float32).ravel()

        # Descend the express lanes with beam 1...
        ep = [self.entry_point]
        for lc in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, ef=1, level=lc)[0][1]]
        # ...then a wide beam search on the dense bottom layer.
        found = self._search_layer(q, ep, max(self.ef_search, k), level=0)

        ids = np.array([n for _, n in found[:k]], dtype=int)
        # Report scores in the shared similarity convention (higher == closer).
        scores = self._score(q, self.vectors[ids]) if len(ids) else \
            np.array([], dtype=np.float32)
        order = np.argsort(-scores)
        return ids[order], scores[order]


# ---------------------------------------------------------------------------
# 5. The VectorDB facade
# ---------------------------------------------------------------------------
# A usable database is more than a search index. It maps each vector to a stable
# id and a metadata payload (the text it came from, tags, timestamps, ...),
# supports metadata filtering, and can be saved to / loaded from disk. This
# class wires the index together with that bookkeeping.


@dataclass
class Record:
    id: str
    vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorDB:
    def __init__(self, dim: int, metric: str = "cosine", index: str = "bruteforce",
                 **index_kwargs):
        self.dim = dim
        self.metric = metric
        self.index_kind = index
        self._index_kwargs = index_kwargs
        self.records: List[Record] = []
        self._id_to_pos: Dict[str, int] = {}
        self._index = self._make_index()

    def _make_index(self):
        if self.index_kind == "bruteforce":
            return BruteForceIndex(self.dim, self.metric)
        if self.index_kind == "ivf":
            return IVFIndex(self.dim, self.metric, **self._index_kwargs)
        if self.index_kind == "hnsw":
            return HNSWIndex(self.dim, self.metric, **self._index_kwargs)
        raise ValueError(f"unknown index {self.index_kind!r}")

    def add(self, id: str, vector: np.ndarray, metadata: Optional[Dict] = None) -> None:
        if id in self._id_to_pos:
            raise ValueError(f"id {id!r} already exists")
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if vector.shape[0] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vector.shape[0]}")
        self._id_to_pos[id] = len(self.records)
        self.records.append(Record(id=id, vector=vector, metadata=metadata or {}))
        self._index.add(vector)

    def query(self, vector: np.ndarray, k: int = 5,
              where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Return the k nearest records, each as {id, score, metadata}.

        `where` is an optional exact-match metadata filter, e.g.
        {"category": "fruit"}. We over-fetch from the index then filter, so the
        filter never silently drops you below k when matches exist further down.
        """
        if not self.records:
            return []
        # If filtering, pull a larger candidate set so post-filtering still
        # leaves us with up to k results.
        fetch_k = k if where is None else min(len(self.records), max(k * 5, k + 20))
        ids, scores = self._index.search(vector, fetch_k)

        results = []
        for pos, score in zip(ids, scores):
            rec = self.records[pos]
            if where and not all(rec.metadata.get(key) == val for key, val in where.items()):
                continue
            results.append({"id": rec.id, "score": float(score), "metadata": rec.metadata})
            if len(results) == k:
                break
        return results

    def get(self, id: str) -> Optional[Record]:
        pos = self._id_to_pos.get(id)
        return self.records[pos] if pos is not None else None

    def __len__(self) -> int:
        return len(self.records)

    # --- Persistence ------------------------------------------------------
    # Vectors save as a compact .npy binary; metadata + config save as JSON.
    # Splitting them keeps the vectors efficient and the metadata human-readable.

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        vectors = np.vstack([r.vector for r in self.records]) if self.records \
            else np.empty((0, self.dim), dtype=np.float32)
        np.save(os.path.join(path, "vectors.npy"), vectors)
        manifest = {
            "dim": self.dim,
            "metric": self.metric,
            "index": self.index_kind,
            "index_kwargs": self._index_kwargs,
            "records": [{"id": r.id, "metadata": r.metadata} for r in self.records],
        }
        with open(os.path.join(path, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "VectorDB":
        with open(os.path.join(path, "manifest.json")) as f:
            manifest = json.load(f)
        db = cls(
            dim=manifest["dim"],
            metric=manifest["metric"],
            index=manifest["index"],
            **manifest.get("index_kwargs", {}),
        )
        vectors = np.load(os.path.join(path, "vectors.npy"))
        for row, meta in zip(vectors, manifest["records"]):
            db.add(meta["id"], row, meta["metadata"])
        return db
