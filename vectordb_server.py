"""
REST API for the vector database.  Stdlib only (http.server).

Unlike the CLI, an HTTP server is long-lived: it loads the DB into memory once
at startup, serves many requests against it, and persists to disk after writes.
This mirrors how real vector databases (Pinecone, Qdrant, Weaviate) are deployed
— as a network service speaking JSON over HTTP.

Endpoints
---------
  GET  /health          -> {"status": "ok"}
  GET  /stats           -> {count, dim, metric, index}
  POST /add             body {"id", "vector": [...], "metadata": {...}}  -> 201
  POST /query           body {"vector": [...], "k": 5, "where": {...}}   -> 200 {results}
  GET  /get/<id>        -> 200 record | 404

Run
---
  # fresh in-memory DB (created if the store doesn't exist)
  python3 vectordb_server.py --store ./store --dim 3 --metric cosine --index hnsw

  # then, in another terminal:
  curl -s localhost:8080/health
  curl -s -X POST localhost:8080/add   -d '{"id":"cat","vector":[0.9,0.1,0.2],"metadata":{"topic":"animal"}}'
  curl -s -X POST localhost:8080/query -d '{"vector":[0.85,0.15,0.15],"k":3}'
  curl -s localhost:8080/get/cat
  curl -s localhost:8080/stats
"""

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vectordb import VectorDB


class VectorDBState:
    """Holds the single shared DB plus a lock. The lock serializes writes so two
    concurrent /add requests can't corrupt the index or the on-disk files."""

    def __init__(self, db: VectorDB, store: str):
        self.db = db
        self.store = store
        self.lock = threading.Lock()

    def persist(self):
        self.db.save(self.store)


def make_handler(state: VectorDBState):
    """Build a request-handler class closed over the shared DB state."""

    class Handler(BaseHTTPRequestHandler):
        # --- helpers ------------------------------------------------------
        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self):
            # serve the static console page that sits next to this script
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")
            try:
                with open(path, "rb") as f:
                    body = f.read()
            except FileNotFoundError:
                return self._send(404, {"error": "ui.html not found"})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", 0))
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode())

        def log_message(self, fmt, *args):  # quieter, single-line logging
            print(f"  {self.command} {self.path} -> {args[1]}")

        # --- routing ------------------------------------------------------
        def do_GET(self):
            try:
                if self.path == "/" or self.path == "/ui":
                    return self._send_html()
                if self.path == "/health":
                    return self._send(200, {"status": "ok"})
                if self.path == "/stats":
                    db = state.db
                    return self._send(200, {"count": len(db), "dim": db.dim,
                                            "metric": db.metric, "index": db.index_kind})
                if self.path.startswith("/get/"):
                    rec = state.db.get(self.path[len("/get/"):])
                    if rec is None:
                        return self._send(404, {"error": "not found"})
                    return self._send(200, {"id": rec.id, "vector": rec.vector.tolist(),
                                            "metadata": rec.metadata})
                return self._send(404, {"error": f"unknown route {self.path}"})
            except Exception as e:  # never leak a stack trace to the client
                return self._send(500, {"error": str(e)})

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/add":
                    if "id" not in body or "vector" not in body:
                        return self._send(400, {"error": "need 'id' and 'vector'"})
                    with state.lock:  # writes are serialized + persisted
                        state.db.add(body["id"], body["vector"], body.get("metadata"))
                        state.persist()
                    return self._send(201, {"status": "ok", "count": len(state.db)})
                if self.path == "/query":
                    if "vector" not in body:
                        return self._send(400, {"error": "need 'vector'"})
                    results = state.db.query(body["vector"], k=body.get("k", 5),
                                             where=body.get("where"))
                    return self._send(200, {"results": results})
                return self._send(404, {"error": f"unknown route {self.path}"})
            except ValueError as e:  # bad dim, duplicate id, bad JSON, ...
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})

    return Handler


def load_or_create(args) -> VectorDB:
    if os.path.exists(os.path.join(args.store, "manifest.json")):
        db = VectorDB.load(args.store)
        print(f"loaded db from {args.store} ({len(db)} vectors)")
        return db
    if args.dim is None:
        raise SystemExit("error: no db at --store; pass --dim to create one")
    index_kwargs = {}
    for pair in args.index_opt or []:
        key, _, val = pair.partition("=")
        try:
            index_kwargs[key] = json.loads(val)
        except ValueError:
            index_kwargs[key] = val
    db = VectorDB(dim=args.dim, metric=args.metric, index=args.index, **index_kwargs)
    db.save(args.store)
    print(f"created new {args.index}/{args.metric} db (dim={args.dim}) at {args.store}")
    return db


def main(argv=None):
    p = argparse.ArgumentParser(prog="vectordb_server", description="REST API for the vector DB.")
    p.add_argument("--store", required=True, help="directory holding the database")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--dim", type=int, help="dim for a new db (if store is empty)")
    p.add_argument("--metric", default="cosine", choices=["cosine", "dot", "euclidean"])
    p.add_argument("--index", default="bruteforce", choices=["bruteforce", "ivf", "hnsw"])
    p.add_argument("--index-opt", dest="index_opt", action="append", metavar="KEY=VAL")
    args = p.parse_args(argv)

    state = VectorDBState(load_or_create(args), args.store)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"serving on http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
