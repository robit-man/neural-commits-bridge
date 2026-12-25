"""Private discovery and authenticated standalone-engine observations."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from neural_commits_bridge.engine import PROTOCOL, RUNS, EngineClient, discover
from neural_commits_bridge.protocol import BridgeError
from neural_commits_bridge.transfer import CAPABILITIES, PROTOCOL as TRANSFER


BINDING, TOKEN = "0" * 64, "x" * 43
SOURCE = "http://127.0.0.1:11434/v1"


@contextmanager
def endpoint(reply):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.reply(reply) if self.path == CAPABILITIES else self.send_error(404)

        def do_POST(self):
            if self.path != RUNS or self.headers.get("Authorization") != "Bearer " + TOKEN:
                self.send_error(401)
                return
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(data, 202)

        def reply(self, data, code=200):
            encoded = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class EngineTest(unittest.TestCase):
    def test_checks_optional_native_phase_directions(self):
        phases = [
            {"feature": "a" * 64, "site": "gguf.l_last.26", "width": 64, "peaks": [{"channel": 3, "delta": 0.01}]},
            {"feature": "b" * 64, "site": "gguf.l_last.39", "width": 64, "peaks": [{"channel": 9, "delta": -0.02}]},
        ]
        row = {"revision": "c" * 64, "slot": "d" * 64, "scope": "e" * 64, "site": phases[0]["site"], "width": 64,
               "requires": [[item["feature"] for item in phases]], "phases": phases}
        edit = {"feature": phases[1]["feature"], "count": 4, "peaks": [{"position": 2, "channel": 9, "delta": -0.02}]}
        row["position_edits"] = [edit]
        caps = {"protocol": TRANSFER, "model": "model", "binding": BINDING, "context": 262144, "tools": True,
                "approved": 1, "lessons": [row]}
        with endpoint(caps) as origin:
            client = EngineClient({"protocol": PROTOCOL, "source": SOURCE, "origin": origin, "model": "model",
                                   "binding": BINDING, "token": TOKEN})
            self.assertEqual(client.capabilities(), caps)
            edit["peaks"][0]["position"] = 4
            with self.assertRaisesRegex(BridgeError, "activation coordinate"):
                client.capabilities()
            edit["peaks"][0]["position"] = 2
            edit["feature"] = None
            with self.assertRaisesRegex(BridgeError, "applicability"):
                client.capabilities()
            row.pop("position_edits")
            phases[1]["feature"] = phases[0]["feature"]
            with self.assertRaisesRegex(BridgeError, "applicability"):
                client.capabilities()

    def test_discovery_and_reference_submission(self):
        caps = {"protocol": TRANSFER, "model": "model", "binding": BINDING, "context": 262144, "tools": True,
                "approved": 0, "lessons": [], "max_output_tokens": 32768, "request_options": ["temperature"]}
        with TemporaryDirectory() as root, endpoint(caps) as origin:
            descriptor = {"protocol": PROTOCOL, "source": SOURCE, "origin": origin, "model": "model",
                          "binding": BINDING, "token": TOKEN}
            manifest = Path(root) / (BINDING + "-" + "b" * 16 + "-engine.json")
            manifest.write_text(json.dumps(descriptor))
            manifest.chmod(0o600)
            client = discover(SOURCE, "model", root=root)
            self.assertEqual(client.origin, origin)
            self.assertEqual(client.capabilities(), caps)
            self.assertEqual(client.observe(session="run-one"), {"protocol": PROTOCOL, "session": "run-one"})
            self.assertIsNone(discover(SOURCE, "other-model", root=root))
            self.assertIsNone(discover("http://127.0.0.1:11435/v1", "model", root=root))
            path = Path(root) / (BINDING + "-" + "c" * 16 + "-engine.json")
            path.symlink_to(manifest)
            self.assertIsNotNone(discover(SOURCE, "model", root=root))
            path.unlink()
            path.write_text(manifest.read_text())
            path.chmod(0o600)
            self.assertIsNone(discover(SOURCE, "model", root=root))
            path.unlink()
            manifest.chmod(0o644)
            self.assertIsNone(discover(SOURCE, "model", root=root))

    def test_invalid_capability_is_rejected(self):
        caps = {"protocol": TRANSFER, "model": "model", "binding": BINDING, "context": 262144, "tools": True,
                "approved": 0, "lessons": [], "max_output_tokens": 9999999}
        with endpoint(caps) as origin:
            client = EngineClient({"protocol": PROTOCOL, "source": SOURCE, "origin": origin, "model": "model",
                                   "binding": BINDING, "token": TOKEN})
            with self.assertRaises(BridgeError):
                client.capabilities()

    def test_history_uses_the_private_engine_credential(self):
        from unittest.mock import patch

        row = {"session": "run-one", "status": "queued"}
        with endpoint({}) as origin, patch("neural_commits_bridge.engine.request_json") as request:
            client = EngineClient({"protocol": PROTOCOL, "source": SOURCE, "origin": origin, "model": "model",
                                   "binding": BINDING, "token": TOKEN})
            request.return_value = {"runs": [row]}
            self.assertEqual(client.history(BINDING), [row])
            request.assert_called_once_with(origin, f"{RUNS}?scope={BINDING}",
                                            headers={"Authorization": "Bearer " + TOKEN}, timeout=0.75)
            request.return_value = {"runs": ["broken"]}
            with self.assertRaises(BridgeError):
                client.history(BINDING)
