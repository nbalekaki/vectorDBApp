"""
Command-line interface for the vector database.  Stdlib only (argparse).

The CLI is a thin, *stateless* adapter: each command loads the DB from a store
directory on disk, does one operation, and (for writes) saves it back. That's
simple and scriptable; a long-lived process that holds the DB in memory is what
the REST server (vectordb_server.py) is for.

Examples
--------
  # create an empty 3-dim cosine DB on disk
  python3 vectordb_cli.py create --store ./store --dim 3 --metric cosine

  # add vectors (metadata as key=value, values parsed as JSON when possible)
  python3 vectordb_cli.py add --store ./store cat --vector 0.9,0.1,0.2 --meta topic=animal
  python3 vectordb_cli.py add --store ./store laptop --vector 0.1,0.95,0.1 --meta topic=tech

  # nearest neighbors, optionally filtered by metadata
  python3 vectordb_cli.py query --store ./store --vector 0.85,0.15,0.15 -k 2
  python3 vectordb_cli.py query --store ./store --vector 0.85,0.15,0.15 --where topic=tech

  python3 vectordb_cli.py get   --store ./store cat
  python3 vectordb_cli.py stats --store ./store
"""

import argparse
import json
import os
import sys

from vectordb import VectorDB


# --- small parsing helpers -------------------------------------------------

def parse_vector(text):
    """'0.1, 0.2,0.3' -> [0.1, 0.2, 0.3]."""
    try:
        return [float(x) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit(f"error: could not parse vector {text!r} as comma-separated floats")


def coerce(value):
    """Turn a CLI string into a typed value: try JSON (numbers, bools, null),
    fall back to the raw string. So topic=tech -> 'tech', n=3 -> 3, ok=true -> True."""
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def parse_kv(pairs):
    """['topic=tech', 'n=3'] -> {'topic': 'tech', 'n': 3}."""
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"error: expected key=value, got {pair!r}")
        key, _, val = pair.partition("=")
        out[key] = coerce(val)
    return out


def require_store(path):
    if not os.path.exists(os.path.join(path, "manifest.json")):
        raise SystemExit(f"error: no database at {path!r}; run `create` first")
    return VectorDB.load(path)


# --- subcommands -----------------------------------------------------------

def cmd_create(args):
    if os.path.exists(os.path.join(args.store, "manifest.json")) and not args.force:
        raise SystemExit(f"error: database already exists at {args.store!r} (use --force)")
    index_kwargs = parse_kv(args.index_opt)
    db = VectorDB(dim=args.dim, metric=args.metric, index=args.index, **index_kwargs)
    db.save(args.store)
    print(f"created {args.index}/{args.metric} db (dim={args.dim}) at {args.store}")


def cmd_add(args):
    db = require_store(args.store)
    vector = parse_vector(args.vector)
    db.add(args.id, vector, parse_kv(args.meta))
    db.save(args.store)
    print(f"added {args.id!r} ({len(db)} vectors total)")


def cmd_query(args):
    db = require_store(args.store)
    results = db.query(parse_vector(args.vector), k=args.k, where=parse_kv(args.where) or None)
    print(json.dumps(results, indent=2))


def cmd_get(args):
    db = require_store(args.store)
    rec = db.get(args.id)
    if rec is None:
        raise SystemExit(f"error: id {args.id!r} not found")
    print(json.dumps({"id": rec.id,
                      "vector": rec.vector.tolist(),
                      "metadata": rec.metadata}, indent=2))


def cmd_stats(args):
    db = require_store(args.store)
    print(json.dumps({"count": len(db), "dim": db.dim,
                      "metric": db.metric, "index": db.index_kind}, indent=2))


# --- argument wiring -------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(prog="vectordb_cli", description="A from-scratch vector DB CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("create", help="initialize an empty database")
    c.add_argument("--store", required=True, help="directory to hold the database")
    c.add_argument("--dim", type=int, required=True, help="vector dimensionality")
    c.add_argument("--metric", default="cosine", choices=["cosine", "dot", "euclidean"])
    c.add_argument("--index", default="bruteforce", choices=["bruteforce", "ivf", "hnsw"])
    c.add_argument("--index-opt", dest="index_opt", action="append", metavar="KEY=VAL",
                   help="index parameter, e.g. --index-opt nprobe=8 (repeatable)")
    c.add_argument("--force", action="store_true", help="overwrite an existing database")
    c.set_defaults(func=cmd_create)

    a = sub.add_parser("add", help="add one vector")
    a.add_argument("--store", required=True)
    a.add_argument("id", help="unique id for the vector")
    a.add_argument("--vector", required=True, help="comma-separated floats")
    a.add_argument("--meta", action="append", metavar="KEY=VAL",
                   help="metadata pair (repeatable)")
    a.set_defaults(func=cmd_add)

    q = sub.add_parser("query", help="find nearest neighbors")
    q.add_argument("--store", required=True)
    q.add_argument("--vector", required=True, help="comma-separated floats")
    q.add_argument("-k", type=int, default=5, help="number of neighbors")
    q.add_argument("--where", action="append", metavar="KEY=VAL",
                   help="metadata filter (repeatable)")
    q.set_defaults(func=cmd_query)

    g = sub.add_parser("get", help="fetch one record by id")
    g.add_argument("--store", required=True)
    g.add_argument("id")
    g.set_defaults(func=cmd_get)

    s = sub.add_parser("stats", help="show database summary")
    s.add_argument("--store", required=True)
    s.set_defaults(func=cmd_stats)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
