from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neural_commits_bridge.protocol import BridgeError
from neural_commits_bridge.transfer import Observations, applicability, features, matches


class TransferTest(unittest.TestCase):
    def test_idempotent_private_observation_and_search(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "observations"
            store = Observations(root)
            row = dict(kind="decision", session="session-1", turn=1, request=2, provider="openai-chat",
                       model="any-model", scope="a" * 64, status="observed",
                       features=list(features("Build production dashboard")), revision=None)
            with ThreadPoolExecutor(max_workers=4) as pool:
                ids = list(pool.map(store.record, [row] * 12))
            self.assertEqual(len(set(ids)), 1)
            self.assertEqual(Observations(root, create=False).recent(session="session-1"), [{"id": ids[0], **row}])
            self.assertEqual(store.recent(kind="application"), [])
            with self.assertRaises(BridgeError):
                store.record(dict(row, revision="b" * 64))
            with self.assertRaises(BridgeError):
                store.record(dict(row, content="raw private transcript"))
            with self.assertRaises(BridgeError):
                store.record(dict(row, session="../other"))

    def test_scope_features_and_exclusions(self):
        scope = "a" * 64
        target = {"scope": scope, "requires": [list(features("dashboard")), list(features("build"))],
                  "excludes": list(features("mock"))}
        keys = features("Build build interactive Dashboard")
        self.assertTrue(matches(target, scope, frozenset(keys)))
        self.assertFalse(matches(target, scope, frozenset(features("Build dashboard with mock data"))))
        self.assertFalse(matches(target, "b" * 64, frozenset(keys)))
        self.assertEqual(applicability(scope, keys).split(",")[0], scope)
        with self.assertRaises(BridgeError):
            applicability(scope, keys + keys)
