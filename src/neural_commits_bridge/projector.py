"""Compile exact claims from the research rank-16/32/64/128 bundle format."""

import hashlib
import json
from pathlib import Path
import subprocess

from .protocol import BridgeError, hash_id, request_json, require

FORMAT = "experimental-q4-claim-projector-v1"
MAX_BUNDLE_BYTES = 64 * 1024 * 1024


def sha_file(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return "sha256:" + value.hexdigest()


def consensus(keys, coefficients, positions, tokens):
    import numpy as np

    size, rank = keys.shape if keys.ndim == 2 else (0, 0)
    require(1 <= size <= 256 and rank in (16, 32, 64, 128), "unsupported projected key layout")
    require(positions.shape == (size,) and positions.dtype.kind in "iu" and
            tokens.ndim == 1 and tokens.dtype.kind in "iu" and 0 < len(tokens) <= 64 and
            coefficients.shape == (size, len(tokens)), "unsupported projector index layout")
    require((positions < 64).all() and (positions >= 0).all() and
            (tokens < 2**31).all() and (tokens >= 0).all() and len(np.unique(tokens)) == len(tokens),
            "invalid projector indices")
    require(keys.dtype == coefficients.dtype == np.float32 and np.isfinite(keys).all()
            and np.isfinite(coefficients).all(), "invalid projector coefficients")
    norms = np.linalg.norm(keys, axis=1)
    require(np.allclose(norms, 1, rtol=1e-4, atol=1e-4), "projected anchors must be normalized")
    positions = positions.astype(np.int64)
    values = np.unique(positions)
    require(np.array_equal(values, np.arange(len(values))), "projector positions must be contiguous")
    weights = 4 * (keys @ keys.T) - 4 * (positions[:, None] - positions[None, :])**2
    weights = np.exp(weights - weights.max(axis=1, keepdims=True))
    scores = np.clip(weights / weights.sum(axis=1, keepdims=True) @ coefficients, -64, 64)
    winners = scores.argmax(axis=1)
    require((scores == scores.max(axis=1, keepdims=True)).sum(axis=1).max() == 1,
            "projected anchors have tied token preferences", 422)
    sequence = []
    for position in values:
        votes = np.unique(tokens[winners[positions == position]])
        require(len(votes) == 1, "projected anchors disagree on the token sequence", 422)
        sequence.append(int(votes[0]))
    return sequence


def import_claim(backend, bundle, scope, gguf, detokenizer, cpu_plugin, evidence, source):
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise BridgeError(400, "install neural-commits-bridge[projector] for bundle import") from error

    manifest = bundle / "manifest.json"
    weights = bundle / "memory.safetensors"
    require(manifest.stat().st_size <= 1024 * 1024 and weights.stat().st_size <= MAX_BUNDLE_BYTES,
            "projector bundle exceeds import limits")
    document = json.loads(manifest.read_bytes())
    require(document["format"] == FORMAT, "unsupported projector bundle format")
    require(sha_file(weights) == hash_id(document["tensor_sha256"]), "projector tensor digest differs", 409)
    require(hash_id(document["gguf"]) == sha_file(gguf), "GGUF digest differs from the learned bundle", 409)
    digest = backend.model_digest()
    show = request_json(backend.origin, "/api/show", {"model": backend.model}, timeout=10)
    model_lines = show.get("modelfile", "").splitlines() if isinstance(show, dict) else []
    pins = [line.removeprefix("FROM ").strip() for line in model_lines if line.startswith("FROM ")]
    require(pins and Path(pins[0]).name == "sha256-" + hash_id(document["gguf"])[7:]
            and backend.model_digest() == digest, "Ollama's model does not serve the bundle's GGUF", 409)

    key = hash_id(scope)
    entry = document["entries"].get(key)
    require(isinstance(entry, dict) and entry.get("status") in ("reported", "verified"),
            "scope is absent from the source snapshot", 404)
    prefix = key[7:]
    with safe_open(str(weights), framework="np") as handle:
        keys, coefficients, positions, tokens = (
            handle.get_tensor(prefix + "." + name) for name in ("keys", "coefficients", "positions", "tokens")
        )
        sequence = consensus(keys, coefficients, positions, tokens)

    try:
        response = subprocess.run([str(detokenizer.resolve()), str(gguf.resolve()), str(cpu_plugin.resolve()),
                                   *map(str, sequence)], check=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=40)
        marker, separator, value = response.stdout.decode("utf-8").strip().partition(" ")
    except (OSError, UnicodeError, subprocess.SubprocessError) as error:
        raise BridgeError(422, "could not decode the projected tokens using the exact GGUF vocabulary") from error
    expected = {"reported": "UNVERIFIED", "verified": "VERIFIED"}[entry["status"]]
    require(marker == expected and separator and bool(value.strip()),
            "head output differs from its published verification status", 422)
    return dict(scope=key, value=value, status=entry["status"], source=source,
                evidence_digest=evidence, projector=hash_id(document["tensor_sha256"]))
