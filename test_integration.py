"""
Integration tests for the two adapters around the engine.

These differ from test_vectordb.py: instead of calling Python functions, they
drive the *interfaces* the way a user would.

  - CLI    : run `vectordb_cli.py` as a real subprocess, parse its stdout/exit code.
  - Server : boot the real HTTP handler on an ephemeral port (0 = OS picks a
             free one) in a background thread, then make actual HTTP requests.

Run with:  python3 -m pytest test_integration.py -v
"""

import http.client
import json
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

import pytest

from vectordb import VectorDB
from vectordb_server import VectorDBState, make_handler

HERE = os.path.dirname(os.path.abspath(__file__))


# ===========================================================================
# CLI integration — drive the real command-line entrypoint via subprocess
# ===========================================================================

def run_cli(*args):
    """Invoke the CLI as a separate process, exactly as a shell would."""
    return subprocess.run(
        [sys.executable, "vectordb_cli.py", *args],
        cwd=HERE, capture_output=True, text=True,
    )


@pytest.fixture
def store(tmp_path):
    """A freshly created on-disk DB the CLI tests operate on."""
    path = str(tmp_path / "store")
    res = run_cli("create", "--store", path, "--dim", "3", "--metric", "cosine")
    assert res.returncode == 0, res.stderr
    return path


def test_cli_create_then_stats(store):
    res = run_cli("stats", "--store", store)
    assert res.returncode == 0
    stats = json.loads(res.stdout)
    assert stats == {"count": 0, "dim": 3, "metric": "cosine", "index": "bruteforce"}


def test_cli_add_and_query_roundtrip(store):
    assert run_cli("add", "--store", store, "cat",
                   "--vector", "0.9,0.1,0.2", "--meta", "topic=animal").returncode == 0
    assert run_cli("add", "--store", store, "laptop",
                   "--vector", "0.1,0.95,0.1", "--meta", "topic=tech").returncode == 0

    res = run_cli("query", "--store", store, "--vector", "0.85,0.15,0.15", "-k", "1")
    assert res.returncode == 0
    results = json.loads(res.stdout)
    assert results[0]["id"] == "cat"
    assert results[0]["metadata"]["topic"] == "animal"


def test_cli_metadata_filter(store):
    run_cli("add", "--store", store, "cat", "--vector", "0.9,0.1,0.2", "--meta", "topic=animal")
    run_cli("add", "--store", store, "laptop", "--vector", "0.1,0.95,0.1", "--meta", "topic=tech")
    # Query leans 'animal', but we force topic=tech.
    res = run_cli("query", "--store", store, "--vector", "0.85,0.15,0.15", "--where", "topic=tech")
    results = json.loads(res.stdout)
    assert len(results) == 1 and results[0]["id"] == "laptop"


def test_cli_get_returns_vector(store):
    run_cli("add", "--store", store, "cat", "--vector", "0.9,0.1,0.2")
    res = run_cli("get", "--store", store, "cat")
    rec = json.loads(res.stdout)
    assert rec["id"] == "cat"
    assert rec["vector"] == pytest.approx([0.9, 0.1, 0.2], abs=1e-5)


def test_cli_get_missing_id_fails(store):
    res = run_cli("get", "--store", store, "ghost")
    assert res.returncode != 0
    assert "not found" in res.stderr.lower()


def test_cli_duplicate_id_fails(store):
    run_cli("add", "--store", store, "cat", "--vector", "0.9,0.1,0.2")
    res = run_cli("add", "--store", store, "cat", "--vector", "0.1,0.1,0.1")
    assert res.returncode != 0
    assert "already exists" in res.stderr.lower()


def test_cli_create_without_force_refuses_overwrite(store):
    res = run_cli("create", "--store", store, "--dim", "3")
    assert res.returncode != 0
    assert "already exists" in res.stderr.lower()


def test_cli_persists_across_invocations(store):
    """Each command is a separate process, so a successful query later proves
    the data really hit disk and was reloaded — not just held in memory."""
    run_cli("add", "--store", store, "a", "--vector", "1,0,0")
    run_cli("add", "--store", store, "b", "--vector", "0,1,0")
    stats = json.loads(run_cli("stats", "--store", store).stdout)
    assert stats["count"] == 2


# ===========================================================================
# REST integration — boot the real handler, make real HTTP requests
# ===========================================================================

@pytest.fixture
def server(tmp_path):
    """Start the actual HTTP handler on an OS-chosen free port in a thread."""
    db = VectorDB(dim=3, metric="cosine")
    state = VectorDBState(db, str(tmp_path / "srv"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, state
    finally:
        httpd.shutdown()


def http_request(port, method, path, body=None):
    """Make one HTTP request and return (status_code, parsed_json)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data)
    resp = conn.getresponse()
    raw = resp.read().decode()
    conn.close()
    return resp.status, (json.loads(raw) if raw else None)


def test_server_health(server):
    port, _ = server
    status, body = http_request(port, "GET", "/health")
    assert status == 200 and body == {"status": "ok"}


def test_server_add_then_stats(server):
    port, _ = server
    status, body = http_request(port, "POST", "/add",
                                {"id": "cat", "vector": [0.9, 0.1, 0.2],
                                 "metadata": {"topic": "animal"}})
    assert status == 201 and body["count"] == 1

    status, body = http_request(port, "GET", "/stats")
    assert status == 200 and body["count"] == 1 and body["dim"] == 3


def test_server_query_returns_nearest(server):
    port, _ = server
    http_request(port, "POST", "/add", {"id": "cat", "vector": [0.9, 0.1, 0.2]})
    http_request(port, "POST", "/add", {"id": "laptop", "vector": [0.1, 0.95, 0.1]})
    status, body = http_request(port, "POST", "/query",
                                {"vector": [0.85, 0.15, 0.15], "k": 1})
    assert status == 200
    assert body["results"][0]["id"] == "cat"


def test_server_query_with_filter(server):
    port, _ = server
    http_request(port, "POST", "/add",
                 {"id": "cat", "vector": [0.9, 0.1, 0.2], "metadata": {"topic": "animal"}})
    http_request(port, "POST", "/add",
                 {"id": "laptop", "vector": [0.1, 0.95, 0.1], "metadata": {"topic": "tech"}})
    status, body = http_request(port, "POST", "/query",
                                {"vector": [0.85, 0.15, 0.15], "k": 5,
                                 "where": {"topic": "tech"}})
    assert status == 200
    assert len(body["results"]) == 1 and body["results"][0]["id"] == "laptop"


def test_server_get_and_404(server):
    port, _ = server
    http_request(port, "POST", "/add", {"id": "cat", "vector": [0.9, 0.1, 0.2]})
    status, body = http_request(port, "GET", "/get/cat")
    assert status == 200 and body["id"] == "cat"

    status, body = http_request(port, "GET", "/get/ghost")
    assert status == 404 and "error" in body


def test_server_duplicate_id_returns_400(server):
    port, _ = server
    http_request(port, "POST", "/add", {"id": "cat", "vector": [0.9, 0.1, 0.2]})
    status, body = http_request(port, "POST", "/add", {"id": "cat", "vector": [0.1, 0.1, 0.1]})
    assert status == 400 and "already exists" in body["error"].lower()


def test_server_missing_fields_returns_400(server):
    port, _ = server
    status, body = http_request(port, "POST", "/add", {"vector": [0.1, 0.2, 0.3]})  # no id
    assert status == 400
    status, body = http_request(port, "POST", "/query", {"k": 3})  # no vector
    assert status == 400


def test_server_unknown_route_returns_404(server):
    port, _ = server
    status, _ = http_request(port, "GET", "/nope")
    assert status == 404


def test_server_persists_writes_to_disk(server):
    """An /add must be durable: load the store fresh from disk and find it."""
    port, state = server
    http_request(port, "POST", "/add",
                 {"id": "cat", "vector": [0.9, 0.1, 0.2], "metadata": {"n": 1}})
    reloaded = VectorDB.load(state.store)
    assert len(reloaded) == 1
    assert reloaded.get("cat").metadata["n"] == 1
