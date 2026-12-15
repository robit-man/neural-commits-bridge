from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neural_commits_bridge.gateway import CHAT, SCOPE_HEADER, Gateway, Runner
from neural_commits_bridge.protocol import BridgeError
from neural_commits_bridge.server import LocalServer, handler_for


@contextmanager
def listening(handler=None):
    with LocalServer(("127.0.0.1", 0), handler) as server:
        yield server


def start(server):
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    return thread


def origin(server):
    return f"http://127.0.0.1:{server.server_port}"


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.ordinary = []
        self.scoped = []
        self.stream_continue = Event()
        self.prefill_entered = Event()
        self.prefill_cancelled = Event()

        def upstream(calls):
            test = self

            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *_):
                    pass

                def json_reply(self, status, value):
                    data = json.dumps(value).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    if status == 503:
                        self.send_header("Retry-After", "2")
                        self.send_header("X-Ollama-Unify-Retryable", "true")
                    self.end_headers()
                    self.wfile.write(data)

                def do_GET(self):
                    calls.append((self.path, dict(self.headers), None))
                    self.json_reply(200, {"data": [{"id": "qwen4"}]})

                def do_POST(self):
                    raw = self.rfile.read(int(self.headers["Content-Length"]))
                    calls.append((self.path, dict(self.headers), raw))
                    payload = json.loads(raw)
                    if payload.get("test") == "unavailable":
                        self.json_reply(503, {"error": {"message": "capacity is busy"}})
                    elif payload.get("test") == "prefill":
                        test.prefill_entered.set()
                        self.connection.settimeout(3)
                        try:
                            if not self.connection.recv(1):
                                test.prefill_cancelled.set()
                        except OSError:
                            pass
                        self.close_connection = True
                    elif payload.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()

                        def chunk(value):
                            self.wfile.write(f"{len(value):x}\r\n".encode() + value + b"\r\n")
                            self.wfile.flush()

                        chunk(b'data: {"prefill":1}\n\n')
                        test.stream_continue.wait(3)
                        chunk(b"data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                    else:
                        self.json_reply(200, {"model": payload["model"], "choices": []})

            return Handler

        self.stock = self.enterContext(listening(upstream(self.ordinary)))
        self.native = self.enterContext(listening(upstream(self.scoped)))
        self.server = self.enterContext(listening())
        self.addCleanup(self.stock.shutdown)
        self.addCleanup(self.native.shutdown)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.stream_continue.set)
        self.gateway = Gateway(origin(self.stock), origin(self.server), {
            "scopes": {"lab/routing": {"origin": origin(self.native), "model": "qwen4", "runner_model": "procedure"}}
        })
        self.server.RequestHandlerClass = handler_for(SimpleNamespace(config={"origin": origin(self.server)}),
                                                       "claim-token", self.gateway)
        start(self.stock)
        start(self.native)
        start(self.server)

    def post(self, value, **extra):
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        return urlopen(Request(origin(self.server) + CHAT, data=raw,
                               headers={"Content-Type": "application/json", **extra}), timeout=3)

    def test_routes_an_exact_scope_and_keeps_ordinary_requests_opaque(self):
        raw = b'{ "model": "qwen4", "messages": [], "return_progress": true }'
        with self.post(raw, Authorization="Bearer claim-token", **{"X-Ollama-Unify-Client": "freehand"}) as response:
            self.assertEqual(json.load(response)["model"], "qwen4")
        path, headers, body = self.ordinary[0]
        self.assertEqual(path, CHAT)
        self.assertEqual(body, raw)
        self.assertEqual(headers["X-Ollama-Unify-Client"], "freehand")
        self.assertNotIn("Authorization", headers)
        with self.post(raw, **{SCOPE_HEADER: "lab/routing"}) as response:
            self.assertEqual(json.load(response)["model"], "procedure")
        self.assertEqual(json.loads(self.scoped[0][2])["model"], "procedure")
        self.assertEqual(self.scoped[0][1][SCOPE_HEADER], "lab/routing")
        self.assertEqual(len(self.ordinary), 1)
        with urlopen(origin(self.server) + "/v1/models?limit=10", timeout=3) as response:
            self.assertEqual(json.load(response)["data"][0]["id"], "qwen4")
        self.assertEqual(self.ordinary[-1][0], "/v1/models?limit=10")

    def test_unregistered_scope_and_wrong_model_fail_closed(self):
        for scope, model, status in (("lab/other", "qwen4", 404), ("lab/routing", "other", 409)):
            with self.assertRaises(HTTPError) as caught:
                self.post({"model": model}, **{SCOPE_HEADER: scope})
            self.assertEqual(caught.exception.code, status)
            caught.exception.close()
        self.assertEqual(self.ordinary, [])
        self.assertEqual(self.scoped, [])
        self.native.shutdown()
        self.native.server_close()
        with self.assertRaises(HTTPError) as caught:
            self.post({"model": "qwen4"}, **{SCOPE_HEADER: "lab/routing"})
        self.assertEqual(caught.exception.code, 502)
        caught.exception.close()
        self.assertEqual(self.ordinary, [])

    def test_streaming_flushes_prefill_before_upstream_finishes(self):
        with self.post({"model": "qwen4", "stream": True}) as response:
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            self.assertEqual(response.readline(), b'data: {"prefill":1}\n')
            self.assertFalse(self.stream_continue.is_set())
            self.stream_continue.set()
            self.assertEqual(response.read(), b"\ndata: [DONE]\n\n")

    def test_cancelled_prefill_closes_the_upstream_socket(self):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        body = json.dumps({"model": "qwen4", "test": "prefill"})
        try:
            client.request("POST", CHAT, body, {"Content-Type": "application/json"})
            self.assertTrue(self.prefill_entered.wait(3))
        finally:
            client.close()
        self.assertTrue(self.prefill_cancelled.wait(3))

    def test_broker_retry_status_and_headers_are_preserved(self):
        with self.assertRaises(HTTPError) as caught:
            self.post({"model": "qwen4", "test": "unavailable"})
        with caught.exception as response:
            self.assertEqual(response.code, 503)
            self.assertEqual(response.headers["Retry-After"], "2")
            self.assertEqual(response.headers["X-Ollama-Unify-Retryable"], "true")
            self.assertEqual(json.load(response)["error"]["message"], "capacity is busy")

    def test_local_routes_and_managed_runner_residency(self):
        with self.assertRaises(BridgeError):
            Gateway(origin(self.stock), origin(self.server),
                    {"scopes": {"lab/test": {"origin": "https://example.com", "model": "qwen4"}}})
        with self.assertRaises(BridgeError):
            Gateway(origin(self.stock), origin(self.server),
                    {"scopes": {"lab/test": {"origin": f"http://127.0.0.1:0{self.server.server_port}",
                                             "model": "qwen4"}}})
        gateway = Gateway(origin(self.stock), origin(self.server), {
            "scopes": {"lab/test": {"origin": origin(self.native), "model": "qwen4",
                                   "command": ["/usr/bin/runner"]}}
        })
        runner = gateway.routes["lab/test"].runner
        child = Mock()
        child.poll.return_value = None
        with patch("neural_commits_bridge.gateway.socket.create_connection", side_effect=ConnectionRefusedError), \
             patch("neural_commits_bridge.gateway.subprocess.Popen", return_value=child) as start_runner, \
             patch("neural_commits_bridge.gateway.peer_closed", return_value=False), \
             patch.object(runner, "probe_models", return_value=frozenset(("qwen4",))) as probe:
            runner.wait_for_start("qwen4", Mock())
            runner.wait_for_start("qwen4", Mock())
            start_runner.assert_called_once()
            probe.assert_called_once()
            gateway.close()
            child.terminate.assert_called_once()

    def test_readiness_uses_one_request_during_model_loading(self):
        entered, ready = Event(), Event()
        paths = []

        class Loading(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                paths.append(self.path)
                entered.set()
                ready.wait(3)
                payload = b'{"data":[{"id":"procedure"}]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with listening(Loading) as server:
            start(server)
            runner = Runner(origin(server), None, Event())
            runner.process = Mock()
            runner.process.poll.return_value = None
            thread = Thread(target=runner.discover)
            thread.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(runner.discovered.wait(1.1))
                self.assertEqual(paths, ["/v1/models"])
                ready.set()
                self.assertTrue(runner.discovered.wait(2))
                self.assertEqual(runner.models, {"procedure"})
            finally:
                ready.set()
                thread.join(timeout=3)
                server.shutdown()
