#!/usr/bin/env python3
"""End-to-end integration tests for REST API and WebSocket /ws/search."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import socket
import struct
import sys
import urllib.parse
from typing import Any


def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    headers: dict[str, str] = {}
    payload: bytes | None = None
    if isinstance(body, dict):
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif isinstance(body, str):
        payload = body.encode("utf-8")
        headers["Content-Type"] = "application/json"

    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {"_raw": raw}
        return resp.status, data
    finally:
        conn.close()


class SimpleWebSocketClient:
    """Minimal RFC 6455 text WebSocket client using only Python stdlib."""

    GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, host: str, port: int, path: str, timeout: float = 20.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = bytearray()

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))

        header_bytes = self._recv_until(b"\r\n\r\n")
        header_text = header_bytes.decode("iso-8859-1")
        status_line = header_text.splitlines()[0]
        if "101" not in status_line:
            raise AssertionError(f"WebSocket handshake failed: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + self.GUID).encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in header_text:
            raise AssertionError("WebSocket Sec-WebSocket-Accept mismatch")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("Unexpected EOF on WebSocket")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _recv_until(self, delimiter: bytes) -> bytes:
        while True:
            idx = self._buf.find(delimiter)
            if idx != -1:
                end = idx + len(delimiter)
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("Unexpected EOF during WebSocket handshake")
            self._buf.extend(chunk)

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask_key = os.urandom(4)
        header = bytearray([0x81])  # FIN + text frame
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
            if opcode == 0x1:  # text frame
                return payload.decode("utf-8")
            if opcode == 0x9:  # ping -> send pong
                self._send_pong(payload)
            elif opcode == 0x8:  # close
                raise EOFError("WebSocket closed by peer")

    def _send_pong(self, payload: bytes) -> None:
        mask_key = os.urandom(4)
        header = bytearray([0x8A, 0x80 | len(payload)])
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def close(self) -> None:
        try:
            mask_key = os.urandom(4)
            self.sock.sendall(bytes([0x88, 0x80]) + mask_key)
        except OSError:
            pass
        self.sock.close()


def validate_results_list(results: Any) -> None:
    assert isinstance(results, list), f"results must be list, got {type(results)}"
    for item in results:
        assert isinstance(item, dict), f"result item must be dict, got {type(item)}"
        assert isinstance(item.get("doc_id"), str) and item["doc_id"], "invalid doc_id"
        assert isinstance(item.get("score"), (int, float)), "invalid score type"
        assert 0.0 < float(item["score"]) <= 1.0001, f"score out of (0,1]: {item['score']}"
        assert isinstance(item.get("snippet"), str), "invalid snippet"


def run_ws_search(host: str, port: int, query: str) -> list[dict[str, Any]]:
    ws = SimpleWebSocketClient(host, port, "/ws/search")
    try:
        ws.send_text(json.dumps({"query": query}))
        frames = [json.loads(ws.recv_text()) for _ in range(3)]
    finally:
        ws.close()

    assert frames[0].get("stage") == "query_expansion", f"bad stage 1: {frames[0]}"
    s1 = frames[0].get("data", {})
    assert s1.get("original") == query, f"bad original: {s1}"
    assert isinstance(s1.get("expanded_terms"), list) and len(s1["expanded_terms"]) > 0, (
        f"bad expanded_terms: {s1}"
    )

    assert frames[1].get("stage") == "keyword_search", f"bad stage 2: {frames[1]}"
    s2 = frames[1].get("data", {})
    validate_results_list(s2.get("results"))
    assert isinstance(s2.get("time_ms"), (int, float)) and s2["time_ms"] >= 0.0

    assert frames[2] == {"stage": "done"}, f"bad stage 3: {frames[2]}"
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="REST + WebSocket integration tests")
    parser.add_argument("--url", default="http://localhost:8080", help="Base server URL")
    args = parser.parse_args()

    parsed = urllib.parse.urlparse(args.url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    # 1. GET /api/health
    status, data = http_request(host, port, "GET", "/api/health")
    assert status == 200, f"/api/health status={status}, data={data}"
    assert data.get("status") == "ok", f"/api/health bad status field: {data}"
    assert isinstance(data.get("ollama"), bool), f"/api/health bad ollama field: {data}"
    print(f"[PASS] GET /api/health -> {data}")

    # 2. GET /api/stats
    status, data = http_request(host, port, "GET", "/api/stats")
    assert status == 200, f"/api/stats status={status}, data={data}"
    assert isinstance(data.get("documents"), int) and data["documents"] > 0
    assert isinstance(data.get("index_build_time_ms"), (int, float))
    assert isinstance(data.get("threads_used"), int) and data["threads_used"] >= 1
    print(f"[PASS] GET /api/stats -> {data}")

    # 3. POST /api/index
    status, data = http_request(host, port, "POST", "/api/index", {"threads": 4})
    assert status == 200, f"/api/index status={status}, data={data}"
    assert data.get("status") == "ok"
    assert isinstance(data.get("documents_indexed"), int) and data["documents_indexed"] > 0
    assert isinstance(data.get("time_ms"), (int, float)) and data["time_ms"] >= 0.0
    indexed_docs = data["documents_indexed"]
    print(f"[PASS] POST /api/index -> {data}")

    status, stats = http_request(host, port, "GET", "/api/stats")
    assert status == 200
    assert stats["documents"] == indexed_docs
    assert stats["threads_used"] == 4
    print(f"[PASS] GET /api/stats after reindex -> {stats}")

    # 4. POST /api/search
    status, data = http_request(
        host, port, "POST", "/api/search", {"query": "multithreading lock", "mode": "keyword"}
    )
    assert status == 200, f"/api/search status={status}, data={data}"
    validate_results_list(data.get("results"))
    assert len(data["results"]) > 0, "Expected non-empty search results"
    assert isinstance(data.get("time_ms"), (int, float)) and data["time_ms"] >= 0.0
    print(f"[PASS] POST /api/search -> {len(data['results'])} results in {data['time_ms']:.3f} ms")

    # 5. Error handling (400 / 404 / path traversal)
    status, _ = http_request(host, port, "POST", "/api/index", {"threads": 0})
    assert status == 400, f"Expected 400 for threads=0, got {status}"

    status, _ = http_request(host, port, "POST", "/api/index", "not-json")
    assert status == 400, f"Expected 400 for invalid JSON, got {status}"

    status, _ = http_request(host, port, "POST", "/api/search", {"mode": "keyword"})
    assert status == 400, f"Expected 400 for missing query, got {status}"

    status, _ = http_request(
        host, port, "POST", "/api/search", {"query": "test", "mode": "semantic"}
    )
    assert status == 400, f"Expected 400 for unsupported mode, got {status}"

    status, _ = http_request(host, port, "GET", "/api/nonexistent")
    assert status == 404, f"Expected 404 for unknown API endpoint, got {status}"

    status, _ = http_request(host, port, "GET", "/../CMakeLists.txt")
    assert status in (400, 403, 404), f"Path traversal must be rejected, got {status}"
    print("[PASS] Error handling (400/404/path traversal)")

    # 6. WebSocket /ws/search 3-stage pipeline
    frames = run_ws_search(host, port, "multithreading mutex")
    print(
        f"[PASS] WS /ws/search -> expanded={frames[0]['data']['expanded_terms']}, "
        f"results={len(frames[1]['data']['results'])}"
    )

    # 7. Concurrent REST + WS clients
    queries = [
        "multithreading lock",
        "distributed consensus raft",
        "database btree index",
        "linux kernel scheduler",
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        rest_futs = [
            pool.submit(
                http_request,
                host,
                port,
                "POST",
                "/api/search",
                {"query": queries[i % len(queries)], "mode": "keyword"},
            )
            for i in range(16)
        ]
        ws_futs = [
            pool.submit(run_ws_search, host, port, queries[i % len(queries)]) for i in range(4)
        ]

        for fut in rest_futs:
            st, payload = fut.result()
            assert st == 200
            validate_results_list(payload.get("results"))

        for fut in ws_futs:
            fut.result()

    print("[PASS] Concurrent 16 REST + 4 WS clients")
    print("ALL INTEGRATION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
