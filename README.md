# vectorDBApp — a vector database from scratch

A minimal, dependency-light (numpy only) vector database built to show how
real ones (FAISS, Pinecone, Chroma, ...) work under the hood.

## Files
- `vectordb.py` — the engine: metrics → exact index → IVF → HNSW → DB facade
- `test_vectordb.py` — 25 unit tests pinning down each engine layer
- `demo.py` — runnable walkthrough: semantic search + brute-force/IVF/HNSW benchmark
- `vectordb_cli.py` — command-line interface (stdlib argparse), stateless per command
- `vectordb_server.py` — REST API (stdlib http.server), DB held in memory + persisted
- `ui.html` — web console served at `GET /`: form UI over the REST endpoints
- `test_integration.py` — 17 tests driving the CLI (subprocess) and REST (real HTTP)
- `walkthrough.sh` — guided tour: runs the demo, CLI lifecycle, and REST API end-to-end

## Run it
```bash
pip3 install numpy pytest
python3 -m pytest -v     # run the tests
python3 demo.py          # see it in action
```

## Guided tour
`walkthrough.sh` runs the whole repo end-to-end: the demo, the full CLI
lifecycle, then the REST API (it spins up the server, hits every endpoint, and
shuts it down). It uses a throwaway store, so it never touches your data.
```bash
./walkthrough.sh         # the full tour (demo + cli + rest)
./walkthrough.sh demo    # just the demo
./walkthrough.sh cli     # just the CLI walkthrough
./walkthrough.sh rest    # just the REST walkthrough
PORT=8091 ./walkthrough.sh   # use a different port for the server
```

## The concepts
1. **Metrics** — cosine (direction only), dot (direction + magnitude),
   euclidean (raw distance). The metric defines what "similar" means.
2. **Brute-force index** — score the query against every vector. Always exact,
   O(N·d) per query. The ground truth.
3. **IVF index (ANN)** — k-means clusters the space; queries only scan the
   `nprobe` nearest clusters. Approximate but much faster. `nprobe` trades
   recall for speed. Relies on data being *clustered* (real embeddings are).
4. **HNSW index (graph ANN)** — a multi-layer "small world" graph. Search
   enters at a sparse top layer (express lanes) and descends to the dense
   bottom layer, greedily hopping toward the query. Built incrementally (no
   `train()`). `M` sets graph degree; `ef_construction`/`ef_search` trade build
   and query cost for recall. This is what FAISS-HNSW, Qdrant, Weaviate, and
   pgvector use. (Note: a *pure-Python* HNSW only out-runs vectorized-numpy
   brute force at large N — its win is algorithmic; production engines are C++.)
5. **VectorDB** — ids + metadata + filtering + save/load on top of any index.

## Usage
```python
from vectordb import VectorDB

db = VectorDB(dim=3, metric="cosine")            # exact (default)
# db = VectorDB(dim=3, index="ivf", nlist=100, nprobe=8)
# db = VectorDB(dim=3, index="hnsw", M=16, ef_construction=200, ef_search=50)
db.add("cat", [0.9, 0.1, 0.2], {"topic": "animal"})
db.add("laptop", [0.1, 0.95, 0.1], {"topic": "tech"})

db.query([0.85, 0.15, 0.15], k=2)                # nearest neighbors
db.query([0.85, 0.15, 0.15], k=2, where={"topic": "tech"})  # with metadata filter

db.save("./store"); VectorDB.load("./store")     # persistence
```

## CLI (stdlib only)
Each command loads the on-disk store, does one operation, saves it back.
```bash
python3 vectordb_cli.py create --store ./store --dim 3 --metric cosine
python3 vectordb_cli.py add    --store ./store cat --vector 0.9,0.1,0.2 --meta topic=animal
python3 vectordb_cli.py query  --store ./store --vector 0.85,0.15,0.15 -k 2
python3 vectordb_cli.py query  --store ./store --vector 0.85,0.15,0.15 --where topic=tech
python3 vectordb_cli.py get    --store ./store cat
python3 vectordb_cli.py stats  --store ./store
```

## REST API (stdlib only)
Long-lived service: loads the DB into memory once, persists after each write.
```bash
python3 vectordb_server.py --store ./store --dim 3 --metric cosine --index hnsw
```
| Method & route   | Body / result |
|------------------|---------------|
| `GET /`          | the web console (HTML, see below) |
| `GET /health`    | `{"status":"ok"}` |
| `GET /stats`     | `{count, dim, metric, index}` |
| `POST /add`      | `{"id","vector":[...],"metadata":{...}}` → `201` |
| `POST /query`    | `{"vector":[...],"k":5,"where":{...}}` → `{results}` |
| `GET /get/<id>`  | record, or `404` |
```bash
curl -s -X POST localhost:8080/add   -d '{"id":"cat","vector":[0.9,0.1,0.2],"metadata":{"topic":"animal"}}'
curl -s -X POST localhost:8080/query -d '{"vector":[0.85,0.15,0.15],"k":3}'
```

### Web console
With the server running, open <http://localhost:8080/> in a browser for a
form-based UI (`ui.html`) over the endpoints — add and query vectors, fetch a
record by id, and check health/stats, without touching `curl`. The server
serves the page itself, so it's same-origin and needs no CORS setup. The form
placeholders assume `dim=3`; enter the right number of components if you started
the server with a different `--dim`.
