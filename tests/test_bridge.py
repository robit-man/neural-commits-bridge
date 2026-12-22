import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neural_commits_bridge.backend import OllamaBackend
from neural_commits_bridge.protocol import BridgeError, digest, loopback_origin
from neural_commits_bridge.server import LocalServer, handler_for
from neural_commits_bridge.store import Store

PIN = "sha256:" + "a" * 64
MODEL = "test:q4"


def fact(value="37 volts", status="reported", scope="lab/voltage"):
    return dict(scope=scope, value=value, status=status, evidence_digest=digest({"witness": value}),
                source="synthetic authority")


def admitted(row, fields):
    return {field: row[field] for field in fields}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        with patch.object(OllamaBackend, "model_digest", return_value=PIN):
            self.store = Store.init(Path(self.root.name) / "state", ollama="http://127.0.0.1:12345",
                                    model=MODEL, port=8765)

    def write(self, value):
        proposal = self.store.stage(value)
        return self.store.approve(proposal["candidate"], value, admit=admitted)

    def test_explicit_native_adapter_binding_survives_restart(self):
        class NativeAdapter:
            kind = "native-test-v1"
            origin = "http://127.0.0.1:18215"
            model = "phosphor"

            def model_digest(self):
                return PIN

            def read(self, claim, fields):
                return admitted(claim, fields)

        backend = NativeAdapter()
        native = Store.init_backend(Path(self.root.name) / "native", backend=backend, port=8766)
        claim = fact(status="verified")
        staged = native.stage(claim)
        committed = native.approve(staged["candidate"], claim)
        assert Store(native.home, backend=backend).resolve(claim["scope"]) == (committed, claim)
        with self.assertRaisesRegex(BridgeError, "unsupported serving adapter"):
            Store(native.home)
        with patch.object(NativeAdapter, "model_digest", return_value="sha256:" + "b" * 64):
            with self.assertRaisesRegex(BridgeError, "model digest differs"):
                Store(native.home, backend=backend)

    def test_revisions_survive_restart_and_cas(self):
        original, correction = fact(), fact("41 volts", "verified")
        old = self.write(original)
        draft = self.store.stage(fact("38 volts"))
        new = self.write(correction)
        fresh = Store(self.store.home)
        self.assertEqual(fresh.resolve("lab/voltage"), (new, correction))
        with self.assertRaisesRegex(BridgeError, "stale"):
            fresh.approve(draft["candidate"], fact("38 volts"), admit=admitted)
        with self.assertRaisesRegex(BridgeError, "reported"):
            pending = fresh.stage(fact("38 volts"))
            fresh.approve(pending["candidate"], fact("38 volts"), admit=admitted)
        with self.assertRaisesRegex(BridgeError, "stale"):
            fresh.rollback("lab/voltage", old["head"], epoch=old["epoch"])
        restored = fresh.rollback("lab/voltage", old["head"], epoch=new["epoch"])
        self.assertEqual(Store(fresh.home).resolve("lab/voltage"), (restored, original))

    def test_admission_independence_and_scope(self):
        row = fact()
        staged = self.store.stage(row)
        with self.assertRaisesRegex(BridgeError, "scope has no active"):
            self.store.resolve(row["scope"])
        with self.assertRaisesRegex(BridgeError, "receipt differs"):
            self.store.approve(staged["candidate"], fact("99"), admit=admitted)
        with self.assertRaisesRegex(BridgeError, "readback"):
            self.store.approve(staged["candidate"], row, admit=lambda *_: {})
        self.write(row)
        off_scope = self.write(fact("aux only", scope="lab/aux"))
        with self.assertRaisesRegex(BridgeError, "outside"):
            self.store.rollback(row["scope"], off_scope["head"], epoch=1)

    def test_http_reader_and_unapproved_proposals(self):
        approved = fact()
        self.write(approved)
        self.store.backend.read = lambda row, fields, **_: admitted(row, fields)
        token = "private-read-test-token"
        with LocalServer(("127.0.0.1", 0), handler_for(self.store, token)) as server:
            self.store.config["origin"] = f"http://127.0.0.1:{server.server_port}"
            server.RequestHandlerClass = handler_for(self.store, token)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                def call(endpoint, payload, authorized=True):
                    headers = {"Content-Type": "application/json"}
                    if authorized:
                        headers["Authorization"] = "Bearer " + token
                    req = Request(self.store.config["origin"] + endpoint, data=json.dumps(payload).encode(),
                                  headers=headers)
                    with urlopen(req, timeout=5) as response:
                        return json.load(response)

                with self.assertRaises(HTTPError) as error:
                    call("/v1/claims/read", {"scope": approved["scope"], "fields": ["value"]}, False)
                self.assertEqual(error.exception.code, 401)
                proposal = call("/v1/claims/propose", fact("pending"))
                self.assertIn("candidate", proposal)
                read = call("/v1/claims/read", {"scope": approved["scope"], "fields": ["status"]})
                self.assertEqual(read["result"], {"status": "reported"})
                with self.assertRaises(HTTPError) as error:
                    call("/v1/claims/read", {"question": "Which device?", "fields": ["value"]})
                self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                worker.join(timeout=5)


class BackendTests(unittest.TestCase):
    def test_schema_keeps_values_out_of_prompt_and_validates_completion(self):
        backend = OllamaBackend("http://127.0.0.1:11434", MODEL, PIN)
        model_record = {"models": [{"name": MODEL, "digest": PIN[7:]}]}

        def request(_, path, value=None, **options):
            if path == "/api/tags":
                return model_record
            self.assertEqual(path, "/api/generate")
            self.assertNotIn("secret-claim-37", value["prompt"])
            self.assertIs(value["raw"], True)
            self.assertEqual(value["format"]["properties"]["value"]["enum"], ["secret-claim-37"])
            self.assertNotIn("num_ctx", value["options"])
            return dict(model=MODEL, done=True, done_reason="stop", response='{"value":"secret-claim-37"}')

        with patch("neural_commits_bridge.backend.request_json", side_effect=request):
            record = fact("secret-claim-37")
            self.assertEqual(backend.read(record, ["value"]), {"value": "secret-claim-37"})
        with patch("neural_commits_bridge.backend.request_json", side_effect=[
                model_record, dict(model=MODEL, done=True, done_reason="stop", response='{"value":"wrong"}')]):
            with self.assertRaisesRegex(BridgeError, "scoped"):
                backend.read(record, ["value"])

    def test_model_pin_and_loopback(self):
        for invalid in ("http://example.com:11434", "http://127.0.0.1:123/evil",
                        "http://token@127.0.0.1:11434", "http://127.0.0.1:11434?x=1", "https://127.0.0.1:11434"):
            with self.assertRaises(BridgeError):
                loopback_origin(invalid)
        backend = OllamaBackend("http://127.0.0.1:11434", MODEL, PIN)
        with patch("neural_commits_bridge.backend.request_json",
                   return_value={"models": [{"name": MODEL, "digest": digest("replacement")}]}):
            with self.assertRaisesRegex(BridgeError, "digest changed"):
                backend.model_digest()


if __name__ == "__main__":
    os.umask(0o077)
    unittest.main()
