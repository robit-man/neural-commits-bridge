"""Immutable revisions with transactional, scope-specific publication."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time

from .backend import OllamaBackend
from .protocol import (PROTOCOL, canonical, claim, digest, hash_id, loopback_origin, require, scope_id)


def private_json(path, data):
    with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class Store:
    def __init__(self, home, *, backend=None):
        self.home = Path(home).expanduser().absolute()
        require(self.home.is_dir() and not self.home.is_symlink(), "run init to create the local store", 404)
        self.config = json.loads((self.home / "config.json").read_bytes())
        self.binding = self.config["binding"]
        if backend is None:
            require(self.binding["kind"] == OllamaBackend.kind, "unsupported serving adapter", 409)
            backend = OllamaBackend(self.binding["origin"], self.binding["model"], self.binding["digest"])
        require(backend.kind == self.binding["kind"] and backend.origin == self.binding["origin"]
                and backend.model == self.binding["model"], "serving adapter binding differs", 409)
        self.backend = backend
        if backend.kind != OllamaBackend.kind:
            require(hash_id(backend.model_digest()) == self.binding["digest"], "serving model digest differs", 409)

    @classmethod
    def init(cls, home, *, ollama, model, port, expected_digest=None):
        backend = OllamaBackend(ollama, model, expected_digest)
        return cls.init_backend(home, backend=backend, port=port)

    @classmethod
    def init_backend(cls, home, *, backend, port):
        """Bind the transactional catalog to an explicitly supplied native adapter."""
        home = Path(home).expanduser().absolute()
        require(not home.exists() and not home.is_symlink(), "state directory already exists", 409)
        binding = dict(kind=backend.kind, origin=loopback_origin(backend.origin), model=backend.model,
                       digest=hash_id(backend.model_digest()))
        origin = loopback_origin(f"http://127.0.0.1:{port}")
        home.mkdir(mode=0o700, parents=True)
        private_json(home / "config.json", dict(protocol=PROTOCOL, binding=binding, origin=origin))
        private_json(home / "client.json", dict(protocol=PROTOCOL, url=origin, token=secrets.token_urlsafe(32)))
        store = cls(home, backend=backend)
        with store.connection() as db:
            db.executescript("""
                CREATE TABLE revisions(id TEXT PRIMARY KEY, scope TEXT NOT NULL, body TEXT NOT NULL,
                    created_ns INTEGER NOT NULL);
                CREATE TABLE approvals(id TEXT PRIMARY KEY REFERENCES revisions(id), receipt TEXT NOT NULL);
                CREATE TABLE refs(scope TEXT PRIMARY KEY, head TEXT NOT NULL REFERENCES approvals(id),
                    epoch INTEGER NOT NULL);
            """)
        return store

    @contextmanager
    def connection(self, *, write=False):
        db = sqlite3.connect(self.home / "claims.sqlite3", isolation_level=None, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _ref(db, scope):
        row = db.execute("SELECT head,epoch FROM refs WHERE scope=?", (scope,)).fetchone()
        return dict(row) if row else {"head": None, "epoch": 0}

    def _revision(self, db, identifier, *, approved=False):
        identifier = hash_id(identifier)
        row = db.execute("SELECT body FROM revisions WHERE id=?", (identifier,)).fetchone()
        require(row is not None, "unknown revision", 404)
        body = json.loads(row["body"])
        require(digest(body) == identifier and body["binding"] == self.binding,
                "revision or model binding failed verification", 409)
        if approved:
            receipt = db.execute("SELECT receipt FROM approvals WHERE id=?", (identifier,)).fetchone()
            require(receipt is not None, "revision has no independent approval", 409)
            receipt = json.loads(receipt["receipt"])
            require(receipt["candidate"] == identifier and self._matches(body["claim"], receipt["authority"]),
                    "approval receipt failed verification", 409)
        return body

    @staticmethod
    def _matches(proposal, authority):
        candidate = {key:value for key,value in proposal.items() if key != "projector"}
        return candidate == authority

    def stage(self, proposal):
        proposal = claim(proposal)
        with self.connection(write=True) as db:
            expected = self._ref(db, proposal["scope"])
            body = dict(format=PROTOCOL, binding=self.binding, expected=expected, claim=proposal)
            identifier = digest(body)
            db.execute("INSERT OR IGNORE INTO revisions VALUES (?,?,?,?)",
                       (identifier, proposal["scope"], canonical(body).decode(), time.time_ns()))
        return dict(candidate=identifier, scope=proposal["scope"], expected=expected)

    def approve(self, identifier, authority, *, admit=None):
        identifier = hash_id(identifier)
        authority = claim(authority)
        require("projector" not in authority, "the independent receipt covers claim content")
        with self.connection() as db:
            body = self._revision(db, identifier)
            proposed = body["claim"]
            require(self._matches(proposed, authority), "independent receipt differs from the proposed claim", 422)
            require(self._ref(db, proposed["scope"]) == body["expected"], "staged revision is stale", 409)
            previous = body["expected"]["head"]
            if previous:
                former = self._revision(db, previous, approved=True)["claim"]
                require(former["status"] != "verified" or proposed["status"] == "verified",
                        "reported claims cannot replace verified claims", 422)
        if admit is None:
            admit = self.backend.read
        expect = {"value": proposed["value"], "status": proposed["status"]}
        require(admit(proposed, ["value", "status"]) == expect, "independent readback failed", 422)
        with self.connection(write=True) as db:
            require(self._ref(db, proposed["scope"]) == body["expected"], "staged revision is stale", 409)
            receipt = dict(format=PROTOCOL, candidate=identifier, authority=authority, adapter=self.backend.kind)
            db.execute("INSERT INTO approvals VALUES (?,?)", (identifier, canonical(receipt).decode()))
            updated = dict(head=identifier, epoch=body["expected"]["epoch"] + 1)
            db.execute("INSERT OR REPLACE INTO refs VALUES (?,?,?)",
                       (proposed["scope"], identifier, updated["epoch"]))
        return updated

    def resolve(self, scope):
        scope = scope_id(scope)
        with self.connection() as db:
            ref = self._ref(db, scope)
            require(ref["head"] is not None, "scope has no active revision", 404)
            body = self._revision(db, ref["head"], approved=True)
            require(body["claim"]["scope"] == scope, "scope binding differs", 409)
            return ref, body["claim"]

    def rollback(self, scope, target, *, epoch):
        scope, target = scope_id(scope), hash_id(target)
        require(type(epoch) is int and epoch > 0, "expected a positive epoch")
        with self.connection(write=True) as db:
            ref = self._ref(db, scope)
            require(ref["head"] and ref["epoch"] == epoch, "rollback epoch is stale", 409)
            cursor = self._revision(db, ref["head"], approved=True)["expected"]["head"]
            for _ in range(4096):
                if cursor is None:
                    break
                parent = self._revision(db, cursor, approved=True)
                require(parent["claim"]["scope"] == scope, "scope lineage differs", 409)
                if cursor == target:
                    new = dict(head=target, epoch=epoch+1)
                    db.execute("UPDATE refs SET head=?,epoch=? WHERE scope=?", (target, new["epoch"], scope))
                    return new
                cursor = parent["expected"]["head"]
            require(False, "rollback target is outside the active ancestry", 409)
