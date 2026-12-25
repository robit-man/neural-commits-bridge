"""Discover and send run references to a standalone Neural Commits engine."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit

from .protocol import BridgeError, canonical, loopback_origin, request_json, require
from .transfer import RuntimeClient, is_id

PROTOCOL = "neural-commits-engine/v1"
RUNS = "/v1/neural-commits/runs"
MANIFEST = re.compile(r"[a-f0-9]{64}-[a-f0-9]{16}-engine\.json", re.ASCII)


def local_source(value):
    require(isinstance(value, str) and len(value) <= 512, "invalid engine source")
    parsed = urlsplit(value)
    require(parsed.path in ("", "/", "/v1", "/v1/"), "invalid engine source path")
    numeric = value.replace("http://localhost:", "http://127.0.0.1:", 1)
    loopback_origin(numeric.rstrip("/").removesuffix("/v1"))
    return value.rstrip("/")


class EngineClient(RuntimeClient):
    def __init__(self, descriptor):
        require(isinstance(descriptor, dict)
                and set(descriptor) == {"protocol", "source", "origin", "model", "binding", "token"}
                and descriptor["protocol"] == PROTOCOL, "invalid Neural Commits engine descriptor")
        self.source = local_source(descriptor["source"])
        token = descriptor["token"]
        require(isinstance(token, str) and re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token), "invalid engine token")
        self._headers = {"Authorization": "Bearer " + token}
        super().__init__(descriptor["origin"], descriptor["model"], descriptor["binding"])

    def observe(self, **metadata):
        envelope = {"protocol": PROTOCOL, **metadata}
        require(len(canonical(envelope)) <= 16384, "engine run exceeded its metadata budget")
        return request_json(self.origin, RUNS, envelope, headers=self._headers, timeout=0.75)

    def history(self, scope):
        require(is_id(scope), "invalid verification scope")
        result = request_json(self.origin, f"{RUNS}?scope={scope}", headers=self._headers, timeout=0.75)
        require(isinstance(result, dict), "invalid engine verification history", 502)
        runs = result.get("runs")
        require(isinstance(runs, list) and len(runs) <= 8 and all(isinstance(row, dict) for row in runs),
                "invalid engine verification history", 502)
        return runs


def discover(source, model, *, root=None):
    """Return one private, matching engine descriptor. An ambiguous or unavailable endpoint abstains."""
    if not isinstance(source, str) or not isinstance(model, str) or not hasattr(os, "getuid"):
        return None
    root = Path(root) if root is not None else Path(os.environ.get("NEURAL_COMMITS_HOME") or
                                                   Path.home() / ".neural-commits")
    clients = []
    probes = 0
    try:
        directory = root.lstat()
        if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid() or directory.st_mode & 0o077:
            return None
        with os.scandir(root) as entries:
            for index, entry in enumerate(entries):
                if index >= 512:
                    return None
                if not MANIFEST.fullmatch(entry.name):
                    continue
                try:
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                    with os.fdopen(os.open(entry.path, flags), "rb") as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                            continue
                        raw = stream.read(8193)
                    if len(raw) > 8192:
                        continue
                    descriptor = json.loads(raw)
                    if descriptor.get("source") != source.rstrip("/") or descriptor.get("model") != model:
                        continue
                    client = EngineClient(descriptor)
                    probes += 1
                    if probes > 8:
                        return None
                    client.capabilities()
                    clients.append(client)
                    if len(clients) > 1:
                        return None
                except (OSError, TypeError, ValueError, KeyError, AttributeError, BridgeError):
                    continue
    except OSError:
        return None
    return clients[0] if clients else None


class RunOutbox:
    """Retry completed run references on a later turn after an engine reconnects."""

    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS engine_outbox (
                seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, source TEXT NOT NULL, model TEXT NOT NULL,
                body TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS engine_outbox_route ON engine_outbox (source, model, seq)")

    def queue(self, source, **run):
        try:
            source = local_source(source)
        except (ValueError, TypeError, BridgeError):
            return
        body = canonical(run)
        require(len(body) <= 16000, "engine run exceeded its metadata budget")
        key = sha256(canonical([source, run])).hexdigest()
        with self.store.connect() as db:
            db.execute("INSERT OR IGNORE INTO engine_outbox (id, source, model, body) VALUES (?, ?, ?, ?)",
                       (key, source, run["model"], body.decode("utf-8")))

    def flush(self, client, *, limit=4):
        require(type(limit) is int and 1 <= limit <= 32, "invalid outbox delivery limit")
        with self.store.connect() as db:
            rows = db.execute("SELECT id, body FROM engine_outbox WHERE source=? AND model=? ORDER BY seq LIMIT ?",
                              (client.source, client.model, limit)).fetchall()
        for key, body in rows:
            receipt = client.observe(**json.loads(body))
            require(isinstance(receipt, dict) and is_id(receipt.get("id")), "engine did not acknowledge the run", 502)
            with self.store.connect() as db:
                db.execute("DELETE FROM engine_outbox WHERE id=?", (key,))
