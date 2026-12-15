"""Shape checks and loopback transport shared by the command and server."""

import hashlib
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import PROTOCOL

FIELDS = ("value", "status")
STATUSES = ("reported", "verified")
MAX_BODY = 64 * 1024
MAX_RESPONSE = 1024 * 1024
SCOPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}", re.ASCII)
HASH = re.compile(r"(?:sha256:)?[0-9a-f]{64}", re.ASCII)


class BridgeError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def require(condition, message, status=400):
    if not condition:
        raise BridgeError(status, message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value)).hexdigest()


def hash_id(value):
    require(isinstance(value, str) and HASH.fullmatch(value), "expected a SHA-256 digest")
    return "sha256:" + value.removeprefix("sha256:")


def scope_id(value):
    require(isinstance(value, str) and SCOPE.fullmatch(value), "invalid explicit scope ID")
    return value


def fields_of(value):
    require(isinstance(value, list) and value and
            all(isinstance(field, str) and field in FIELDS for field in value) and
            len(set(value)) == len(value), "fields must explicitly name value and/or status")
    return value


def object_fields(value, required, optional=()):
    require(isinstance(value, dict) and set(required) <= value.keys() <= set(required) | set(optional),
            "invalid request fields")
    return value


def text_field(value, name, max_bytes):
    require(isinstance(value, str) and value.strip() and len(value.encode("utf-8")) <= max_bytes,
            f"invalid {name}")
    return value


def claim(value):
    object_fields(value, ("scope", "value", "status", "evidence_digest", "source"), ("projector",))
    require(value["status"] in STATUSES, "status must be reported or verified")
    result = dict(scope=scope_id(value["scope"]), value=text_field(value["value"], "value", 1024),
                  status=value["status"], evidence_digest=hash_id(value["evidence_digest"]),
                  source=text_field(value["source"], "source", 512))
    if "projector" in value:
        result["projector"] = hash_id(value["projector"])
    return result


def loopback_origin(value):
    try:
        parsed = urlsplit(value)
        valid = (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1")
                 and 1 <= (parsed.port or 0) <= 65535
                 and parsed.username is None and parsed.password is None
                 and parsed.path in ("", "/") and not parsed.query and not parsed.fragment)
    except (ValueError, TypeError):
        valid = False
    require(valid, "endpoint must be an explicit loopback HTTP origin with a port")
    return urlunsplit(("http", parsed.netloc, "", "", ""))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def request_json(origin, path, value=None, *, headers=None, timeout=90):
    origin = loopback_origin(origin)
    require(path.startswith("/") and not path.startswith("//"), "invalid endpoint path")
    request = Request(origin + path, data=canonical(value) if value is not None else None,
                      headers={"Accept": "application/json", "Content-Type": "application/json",
                               **(headers or {})})
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            data = response.read(MAX_RESPONSE + 1)
            require(len(data) <= MAX_RESPONSE, "upstream response exceeded its limit", 502)
            return json.loads(data)
    except HTTPError as error:
        # Claim values can occur in upstream payloads. Never echo the body.
        raise BridgeError(503 if error.code in (429, 503) else 502,
                          f"local endpoint returned HTTP {error.code}") from error
    except TimeoutError as error:
        raise BridgeError(504, "local endpoint timed out") from error
    except (URLError, OSError, ValueError) as error:
        raise BridgeError(502, "local endpoint is unavailable or returned invalid JSON") from error
