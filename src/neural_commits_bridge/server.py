"""Loopback inference gateway and typed claim companion."""

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from .gateway import Gateway
from .transfer import Observations, PROTOCOL as TRANSFER_PROTOCOL
from .protocol import (BridgeError, MAX_BODY, PROTOCOL, canonical, fields_of, object_fields, require)


def handler_for(store, token, gateway=None):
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
            path = urlsplit(self.path)
            if method == "GET" and path.path == "/v1/transfer/observations":
                query = parse_qs(path.query, max_num_fields=4)
                require(set(query) <= {"session", "scope", "kind"} and all(len(pair) == 1 for pair in query.values()),
                        "invalid observation filters")
                try:
                    observations = Observations(store.home / "transfer", create=False)
                    rows = observations.recent(**{key: values[0] for key, values in query.items()})
                except FileNotFoundError:
                    rows = []
                return dict(protocol=TRANSFER_PROTOCOL, observations=rows)
            require(method == "POST" and self.path in ("/v1/claims/read", "/v1/claims/propose", "/v1/transfer/observe"),
                    "unknown endpoint", 404)
            length = self.headers.get("Content-Length", "")
            require(length.isascii() and length.isdecimal() and len(length) < 8 and 0 < int(length) <= MAX_BODY,
                    "invalid or oversized request body", 413)
            require(self.headers.get_content_type() == "application/json", "expected JSON", 415)
            try:
                raw = json.loads(self.rfile.read(int(length)))
            except (ValueError, OSError) as error:
                raise BridgeError(400, "invalid request JSON") from error
            if self.path == "/v1/transfer/observe":
                return dict(protocol=TRANSFER_PROTOCOL, observation=Observations(store.home / "transfer").record(raw))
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
            inference = gateway is not None and gateway.handles(method, self.path)
            try:
                if inference:
                    require(self.headers.get_all("Host") == [host], "invalid host header", 421)
                    gateway.forward(self, method)
                    return
                value = self.invoke(method)
                self.reply(200, value)
            except BridgeError as error:
                try:
                    self.reply(error.status, dict(error=dict(message=str(error))) if inference else dict(error=str(error)))
                except (BrokenPipeError, ConnectionResetError):
                    return
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return
            except (OSError, ValueError, KeyError, sqlite3.Error):
                self.reply(500, dict(error="local companion failed to complete the request"))

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

    return Handler


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True


def serve(store, routes=None):
    connection = json.loads((store.home / "client.json").read_bytes())
    require(connection["protocol"] == PROTOCOL and connection["url"] == store.config["origin"],
            "connection pin differs from the service configuration", 409)
    origin = urlsplit(connection["url"])
    require(origin.hostname == "127.0.0.1", "service uses the IPv4 loopback address")
    gateway = Gateway(store.backend.origin, connection["url"], {} if routes is None else routes)
    try:
        with LocalServer((origin.hostname, origin.port), handler_for(store, connection["token"], gateway)) as server:
            print(f"Neural Commits Bridge listening on {connection['url']}", flush=True)
            server.serve_forever()
    finally:
        gateway.close()
