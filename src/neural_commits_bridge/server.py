"""Loopback service for explicit claim reads and unapproved proposals."""

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from .protocol import (BridgeError, MAX_BODY, PROTOCOL, canonical, fields_of, object_fields, require)


def handler_for(store, token):
    admitted = BoundedSemaphore(4)
    host = urlsplit(store.config["origin"]).netloc

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *_):
            # Prompts, model output and credentials stay out of request logs.
            return

        def reply(self, status, value):
            payload = canonical(value)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def invoke(self, method):
            require(self.headers.get("Host") == host, "invalid host header", 421)
            if self.path == "/health" and method == "GET":
                return dict(protocol=PROTOCOL, adapter=store.backend.kind, model=store.backend.model)
            require(compare_digest(self.headers.get("Authorization", "").encode(),
                                   ("Bearer " + token).encode()), "authentication required", 401)
            require(method == "POST" and self.path in ("/v1/claims/read", "/v1/claims/propose"),
                    "unknown endpoint", 404)
            length = self.headers.get("Content-Length", "")
            require(length.isascii() and length.isdecimal() and len(length) < 8 and 0 < int(length) <= MAX_BODY,
                    "invalid or oversized request body", 413)
            require(self.headers.get_content_type() == "application/json", "expected JSON", 415)
            try:
                raw = json.loads(self.rfile.read(int(length)))
            except (ValueError, OSError) as error:
                raise BridgeError(400, "invalid request JSON") from error
            if self.path.endswith("/propose"):
                require(isinstance(raw, dict) and "projector" not in raw, "projector import is a local operation")
                return store.stage(raw)
            object_fields(raw, ("scope", "fields"), ("question",))
            fields = fields_of(raw["fields"])
            ref, record = store.resolve(raw["scope"])
            require(admitted.acquire(blocking=False), "memory read capacity is busy", 503)
            try:
                result = store.backend.read(record, fields, question=raw.get("question"))
            finally:
                admitted.release()
            return dict(scope=record["scope"], revision=ref["head"], epoch=ref["epoch"], result=result)

        def dispatch(self, method):
            try:
                value = self.invoke(method)
                self.reply(200, value)
            except BridgeError as error:
                self.reply(error.status, dict(error=str(error)))
            except (OSError, ValueError, KeyError, sqlite3.Error):
                self.reply(500, dict(error="local companion failed to complete the request"))

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

    return Handler


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True


def serve(store):
    connection = json.loads((store.home / "client.json").read_bytes())
    require(connection["protocol"] == PROTOCOL and connection["url"] == store.config["origin"],
            "connection pin differs from the service configuration", 409)
    origin = urlsplit(connection["url"])
    require(origin.hostname == "127.0.0.1", "service uses the IPv4 loopback address")
    with LocalServer((origin.hostname, origin.port), handler_for(store, connection["token"])) as server:
        print(f"Neural Commits Bridge listening on {connection['url']}", flush=True)
        server.serve_forever()
