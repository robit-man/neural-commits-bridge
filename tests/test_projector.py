from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from neural_commits_bridge.projector import FORMAT, import_claim
from neural_commits_bridge.protocol import BridgeError

try:
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:
    save_file = None


@unittest.skipUnless(save_file, "install the projector extra")
class ProjectorTests(unittest.TestCase):
    def test_exact_gguf_pin_and_tensor_consensus(self):
        def digest(data):
            return "sha256:" + sha256(data).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            gguf = bundle / "synthetic.gguf"
            gguf.write_bytes(b"fixture vocabulary")
            model_digest = digest(gguf.read_bytes())
            evidence = digest(b"reviewed fixture")
            scope = digest(b"synthetic subject")
            fixture = bundle / "memory.safetensors"
            keys = np.eye(16, dtype=np.float32)[:2].copy()
            tensors = {
                "keys": keys,
                "coefficients": np.array([[8, 0], [0, 8]], dtype=np.float32),
                "positions": np.array([0, 1], dtype=np.int64),
                "tokens": np.array([4, 19], dtype=np.int64),
            }
            save_file({scope[7:] + "." + name: tensor for name, tensor in tensors.items()}, fixture)
            tensor_digest = digest(fixture.read_bytes())
            (bundle / "manifest.json").write_text(json.dumps(dict(
                format=FORMAT, gguf=model_digest, tensor_sha256=tensor_digest,
                entries={scope: {"status": "reported"}},
            )))
            backend = Mock(origin="http://127.0.0.1:11434", model="test:q4")
            backend.model_digest.return_value = digest(b"model manifest")
            show = {"modelfile": "FROM /local/blobs/sha256-" + model_digest[7:]}
            args = (backend, bundle, scope, gguf, bundle / "decode", bundle / "cpu.so", evidence, "fixture")
            with patch("neural_commits_bridge.projector.request_json", return_value=show), patch(
                "neural_commits_bridge.projector.subprocess.run",
                return_value=Mock(stdout=b"UNVERIFIED 37 volts"),
            ) as decode:
                self.assertEqual(import_claim(*args), dict(scope=scope, status="reported", value="37 volts",
                                  evidence_digest=evidence, source="fixture", projector=tensor_digest))
                self.assertEqual(decode.call_args.args[0][-2:], ["4", "19"])
                gguf.write_bytes(b"different vocabulary")
                with self.assertRaisesRegex(BridgeError, "GGUF digest differs"):
                    import_claim(*args)
                self.assertEqual(decode.call_count, 1)
