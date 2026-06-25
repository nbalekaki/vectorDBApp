#!/usr/bin/env bash
#
# walkthrough.sh — a guided tour of vectorDBApp.
# Runs the demo, the CLI lifecycle, and the REST API end-to-end.
#
# Usage:
#   ./walkthrough.sh           # run everything
#   ./walkthrough.sh demo      # just the demo
#   ./walkthrough.sh cli       # just the CLI walkthrough
#   ./walkthrough.sh rest      # just the REST walkthrough
#
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-8080}"
STORE="$(mktemp -d)/store"          # throwaway store, auto-created by the tools
trap 'rm -rf "$(dirname "$STORE")"' EXIT

hr()  { printf '\n================================================================\n'; }
say() { hr; printf '  %s\n' "$1"; hr; }

# --- 0. prerequisites ------------------------------------------------------
check_deps() {
  python3 -c 'import numpy' 2>/dev/null || {
    echo "numpy is required:  pip3 install numpy pytest" >&2
    exit 1
  }
}

# --- 1. demo ---------------------------------------------------------------
run_demo() {
  say "Part 1/3: demo.py — semantic search + index benchmark"
  python3 demo.py
}

# --- 2. CLI lifecycle ------------------------------------------------------
run_cli() {
  say "Part 2/3: CLI — create / add / query / filter / get / stats"
  echo ">> create the store (dim=3, cosine)"
  python3 vectordb_cli.py create --store "$STORE" --dim 3 --metric cosine

  echo; echo ">> add three records with metadata"
  python3 vectordb_cli.py add --store "$STORE" cat    --vector 0.9,0.1,0.2  --meta topic=animal
  python3 vectordb_cli.py add --store "$STORE" dog    --vector 0.85,0.2,0.1 --meta topic=animal
  python3 vectordb_cli.py add --store "$STORE" laptop --vector 0.1,0.95,0.1 --meta topic=tech

  echo; echo ">> query: nearest 2 to an 'animal-leaning' vector"
  python3 vectordb_cli.py query --store "$STORE" --vector 0.85,0.15,0.15 -k 2

  echo; echo ">> same query, filtered to topic=tech"
  python3 vectordb_cli.py query --store "$STORE" --vector 0.85,0.15,0.15 --where topic=tech

  echo; echo ">> fetch one record by id"
  python3 vectordb_cli.py get --store "$STORE" cat

  echo; echo ">> stats"
  python3 vectordb_cli.py stats --store "$STORE"
}

# --- 3. REST API -----------------------------------------------------------
run_rest() {
  say "Part 3/3: REST API — start server, exercise endpoints, stop"
  local rstore="$(dirname "$STORE")/srvstore"

  python3 vectordb_server.py --store "$rstore" --dim 3 --metric cosine \
    --index hnsw --port "$PORT" >/tmp/vdb_walkthrough_srv.log 2>&1 &
  local srv=$!
  trap 'kill "$srv" 2>/dev/null; rm -rf "$(dirname "$STORE")"' EXIT

  # wait for the server to come up
  local i
  for i in $(seq 1 25); do
    curl -s "localhost:$PORT/health" >/dev/null 2>&1 && break
    sleep 0.2
  done

  echo ">> GET /health";  curl -s "localhost:$PORT/health"; echo
  echo ">> POST /add cat";    curl -s -X POST "localhost:$PORT/add" \
    -d '{"id":"cat","vector":[0.9,0.1,0.2],"metadata":{"topic":"animal"}}'; echo
  echo ">> POST /add laptop"; curl -s -X POST "localhost:$PORT/add" \
    -d '{"id":"laptop","vector":[0.1,0.95,0.1],"metadata":{"topic":"tech"}}'; echo
  echo ">> POST /query";  curl -s -X POST "localhost:$PORT/query" \
    -d '{"vector":[0.85,0.15,0.15],"k":2}'; echo
  echo ">> GET /get/cat"; curl -s "localhost:$PORT/get/cat"; echo
  echo ">> GET /stats";   curl -s "localhost:$PORT/stats"; echo

  kill "$srv" 2>/dev/null
  wait "$srv" 2>/dev/null || true   # reap quietly so the shell skips "Terminated: 15"
  trap 'rm -rf "$(dirname "$STORE")"' EXIT
}

# --- dispatch --------------------------------------------------------------
check_deps
case "${1:-all}" in
  demo) run_demo ;;
  cli)  run_cli ;;
  rest) run_rest ;;
  all)  run_demo; run_cli; run_rest
        hr; echo "  Done. All three interfaces exercised."; hr ;;
  *)    echo "usage: $0 [demo|cli|rest|all]" >&2; exit 2 ;;
esac
