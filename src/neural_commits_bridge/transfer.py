"""Host-owned observations and a narrow client for compatible native runtimes."""

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from urllib.parse import urlsplit

from .protocol import canonical, loopback_origin, request_json, require, text_field

PROTOCOL = "neural-commits-transfer/v1"
CAPABILITIES = "/v1/neural-commits/capabilities"
CONTEXT_HEADER = "X-Neural-Transfer-Context"
APPLIED_HEADER = "X-Neural-Transfer-Applied"
ID = re.compile(r"[a-f0-9]{64}", re.ASCII)
FEATURE = re.compile(r"(?<![a-z0-9_-])[a-z][a-z0-9_-]{2,39}(?![a-z0-9_-])", re.ASCII)
EXECUTABLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,47}", re.ASCII)
SESSION = re.compile(r"[A-Za-z0-9_-]{1,100}", re.ASCII)
MAX_FEATURES = 96
MAX_EXECUTABLES = 64
KINDS = ("decision", "outcome", "application")


def is_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def executable_feature(name):
    require(isinstance(name, str) and EXECUTABLE.fullmatch(name), "invalid executable prerequisite")
    return sha256(("host:executable:" + name).encode("ascii")).hexdigest()


def executable_groups(profile):
    groups = profile.get("executables", [])
    require(isinstance(groups, list) and len(groups) <= 8
            and all(isinstance(group, list) and 1 <= len(group) <= 8
                    and all(isinstance(name, str) and EXECUTABLE.fullmatch(name) for name in group)
                    and len(set(group)) == len(group) for group in groups), "invalid executable prerequisite groups")
    return groups


def features(text, *, facts=(), available=()):
    """Keep task applicability local, with a bounded stable word fingerprint."""
    require(isinstance(text, str), "expected person-authored task text")
    require(isinstance(facts, (list, tuple)) and len(facts) <= 16
            and all(isinstance(fact, str) and FEATURE.fullmatch(fact) for fact in facts), "invalid local context facts")
    local = tuple(f"host:{fact}" for fact in dict.fromkeys(facts))
    words = sorted(set(FEATURE.findall(text[:32768].lower())))
    require(isinstance(available, (list, tuple)) and len(available) <= MAX_EXECUTABLES,
            "invalid executable availability")
    executables = tuple(executable_feature(name) for name in dict.fromkeys(available))
    terms = (*local, *words[:MAX_FEATURES - len(local) - len(executables)])
    return tuple(sorted((*executables, *(sha256(term.encode("ascii")).hexdigest() for term in terms))))


def applicability(scope, keys):
    require(is_id(scope) and isinstance(keys, (tuple, list)) and len(keys) <= MAX_FEATURES
            and all(map(is_id, keys)) and len(set(keys)) == len(keys), "invalid transfer context")
    return ",".join((scope, *keys))


def matches(profile, scope, keys):
    groups, excluded = profile.get("requires"), profile.get("excludes")
    if not (isinstance(groups, list) and 1 <= len(groups) <= 12 and isinstance(excluded, list)
            and len(excluded) <= 32 and all(map(is_id, excluded))
            and all(isinstance(group, list) and 1 <= len(group) <= 12 and all(map(is_id, group))
                    for group in groups)):
        return False
    need = executable_groups(profile)
    return (profile.get("scope") == scope and all(keys.intersection(group) for group in groups)
            and not keys.intersection(excluded)
            and all(any(executable_feature(name) in keys for name in alternatives) for alternatives in need))


def specificity(profile):
    return len(profile["requires"]) + len(executable_groups(profile))


class RuntimeClient:
    def __init__(self, origin, model, binding):
        parsed = urlsplit(loopback_origin(origin))
        self.origin = f"http://{parsed.netloc}"
        self.model = text_field(model, "native runtime model", 240)
        require(is_id(binding), "invalid native runtime binding")
        self.binding = binding

    def capabilities(self):
        value = request_json(self.origin, CAPABILITIES, timeout=0.75)
        require(isinstance(value, dict) and value.get("protocol") == PROTOCOL and value.get("model") == self.model
                and value.get("binding") == self.binding and type(value.get("context")) is int
                and 256 <= value["context"] <= 2**24 and type(value.get("tools")) is bool
                and type(value.get("approved")) is int and 0 <= value["approved"] <= 256,
                "native runtime differs from the expected capability or binding", 409)
        if "max_output_tokens" in value:
            require(type(value["max_output_tokens"]) is int
                    and 1 <= value["max_output_tokens"] <= value["context"], "invalid native output limit", 502)
        if "request_options" in value:
            options = value["request_options"]
            require(isinstance(options, list) and len(options) <= 32
                    and all(isinstance(key, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key) for key in options)
                    and len(set(options)) == len(options), "invalid native request options", 502)
        lessons = value.get("lessons")
        require(isinstance(lessons, list) and len(lessons) == value["approved"]
                and all(isinstance(row, dict) and all(is_id(row.get(key)) for key in ("revision", "slot", "scope"))
                        and type(row.get("width")) is int and 0 < row["width"] <= 32768
                        and isinstance(row.get("site"), str) and len(row["site"]) <= 180 for row in lessons),
                "invalid admitted native revision list", 502)
        for row in lessons:
            executable_groups(row)
            widths = {None: row["width"]}
            if "phases" in row:
                phases = row["phases"]
                require(isinstance(phases, list) and 2 <= len(phases) <= 4 and all(
                    isinstance(phase, dict) and set(phase) == {"feature", "site", "width", "peaks"}
                    and is_id(phase["feature"]) for phase in phases), "invalid native phase directions", 502)
                features = [phase["feature"] for phase in phases]
                required = row.get("requires", [])
                require(features == sorted(set(features)) and isinstance(required, list) and features in required,
                        "native phase directions differ from applicability", 502)
                for phase in phases:
                    activation_fields({key: phase[key] for key in ("site", "width", "peaks")})
                widths = {phase["feature"]: phase["width"] for phase in phases}
            if "position_edits" in row:
                edits = row["position_edits"]
                require(isinstance(edits, list) and 1 <= len(edits) <= len(widths)
                        and all(isinstance(edit, dict) and set(edit) == {"feature", "count", "peaks"}
                                and (edit["feature"] is None or is_id(edit["feature"])) for edit in edits),
                        "invalid native position edits", 502)
                covered = {edit["feature"] for edit in edits}
                require(covered <= widths.keys() and len(covered) == len(edits),
                        "native position edits differ from applicability", 502)
                for edit in edits:
                    position_edit_fields({"count": edit["count"], "peaks": edit["peaks"]}, widths[edit["feature"]])
        return value


def _check_peaks(peaks, width, positions=None):
    fields = {"channel", "delta"} | ({"position"} if positions is not None else set())
    require(isinstance(peaks, list) and len(peaks) <= 8, "invalid activation summary")
    for entry in peaks:
        require(isinstance(entry, dict) and set(entry) == fields
                and type(entry["channel"]) is int and 0 <= entry["channel"] < width
                and type(entry["delta"]) in (int, float) and abs(entry["delta"]) <= 1000
                and math.isfinite(entry["delta"])
                and (positions is None or (type(entry["position"]) is int and 0 <= entry["position"] < positions)),
                "invalid activation coordinate")
    require(len({(entry.get("position"), entry["channel"]) for entry in peaks}) == len(peaks),
            "duplicate activation coordinates")


def position_edit_fields(value, width):
    require(isinstance(value, dict) and set(value) == {"count", "peaks"}
            and type(value["count"]) is int and 2 <= value["count"] <= 32, "invalid native position count")
    _check_peaks(value["peaks"], width, value["count"])
    return value


def activation_fields(value):
    required = {"site", "width", "peaks"}
    require(isinstance(value, dict) and required <= set(value) <= required | {"position_edit"}
            and isinstance(value["site"], str) and re.fullmatch(r"[A-Za-z0-9_.]{1,180}", value["site"])
            and type(value["width"]) is int and 0 < value["width"] <= 32768, "invalid activation summary")
    _check_peaks(value["peaks"], value["width"])
    if "position_edit" in value:
        position_edit_fields(value["position_edit"], value["width"])
    return value


def event(value):
    keys = {"kind", "session", "turn", "request", "provider", "model", "scope", "status", "features", "revision"}
    require(isinstance(value, dict) and keys <= set(value) <= keys | {"activation"},
            "unexpected observation fields")
    require(value["kind"] in KINDS and isinstance(value["session"], str) and SESSION.fullmatch(value["session"])
            and type(value["turn"]) is int and 0 <= value["turn"] < 2**31
            and type(value["request"]) is int and 0 <= value["request"] < 2**31
            and is_id(value["scope"]), "invalid observation identity")
    for field in ("provider", "model", "status"):
        text_field(value[field], field, 240)
    applicability(value["scope"], value["features"])
    require(is_id(value["revision"]) if value["kind"] == "application" else value["revision"] is None,
            "invalid reported native application")
    if "activation" in value:
        require(value["kind"] == "application", "activation summary requires a runtime application")
        activation_fields(value["activation"])
    return json.loads(canonical(value))


class Observations:
    def __init__(self, root, *, create=True):
        root = Path(root)
        if not create and not root.exists() and not root.is_symlink():
            raise FileNotFoundError(root)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                "observation directory must be private")
        self.path = root / "activity.sqlite"
        fd = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if create else 0), 0o600)
        try:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                    "observation database must be a private file")
        finally:
            os.close(fd)
        if create:
            with self.connect() as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS activity (
                        seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, session TEXT NOT NULL, kind TEXT NOT NULL,
                        scope TEXT NOT NULL, body TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS activity_by_session ON activity (session, seq);
                    CREATE INDEX IF NOT EXISTS activity_by_kind ON activity (kind, seq);
                    CREATE INDEX IF NOT EXISTS activity_by_scope ON activity (scope, seq);
                """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=0.25)
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, value):
        row = event(value)
        data = canonical(row)
        identifier = sha256(data).hexdigest()
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO activity (id, session, kind, scope, body) VALUES (?, ?, ?, ?, ?)",
                       (identifier, row["session"], row["kind"], row["scope"], data.decode("utf-8")))
        return identifier

    def decision(self, session, request):
        require(isinstance(session, str) and SESSION.fullmatch(session)
                and type(request) is int and 0 < request < 2**31, "invalid host decision reference")
        with self.connect() as db:
            rows = db.execute("SELECT id, body FROM activity WHERE session=? AND kind='decision' "
                              "AND json_extract(body, '$.request')=? ORDER BY seq DESC LIMIT 1",
                              (session, request)).fetchone()
        if rows is None:
            return None
        identifier, body = rows
        return {"id": identifier, **event(json.loads(body))}

    def recent(self, *, session=None, kind=None, scope=None, limit=20):
        require(session is None or isinstance(session, str) and SESSION.fullmatch(session), "invalid session filter")
        require(kind is None or kind in KINDS, "invalid observation filter")
        require(scope is None or is_id(scope), "invalid scope filter")
        require(type(limit) is int and 1 <= limit <= 100, "invalid observation limit")
        fields, args = [], []
        for name, value in (("session", session), ("kind", kind), ("scope", scope)):
            if value is not None:
                fields.append(f"{name}=?")
                args.append(value)
        where = " WHERE " + " AND ".join(fields) if fields else ""
        with self.connect() as db:
            rows = db.execute(f"SELECT id, body FROM activity{where} ORDER BY seq DESC LIMIT ?", (*args, limit))
            return [{"id": identifier, **event(json.loads(body))} for identifier, body in rows]
