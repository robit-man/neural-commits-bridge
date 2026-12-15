"""Manage a local companion and its approved revisions."""

import argparse
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys

from . import VERSION
from .protocol import BridgeError, MAX_BODY, require
from .server import serve
from .store import Store


def json_file(path):
    if path == "-":
        data = sys.stdin.buffer.read(MAX_BODY + 1)
    else:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_BODY + 1)
    require(len(data) <= MAX_BODY, "JSON input exceeded its limit", 413)
    return json.loads(data)


def stage_projector(store, args):
    from .projector import import_claim

    return store.stage(import_claim(store.backend, args.bundle, args.scope, args.gguf,
                                    args.detokenizer, args.cpu_plugin, args.evidence_digest, args.source))


def stop_service(*_):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neural-commits-bridge", description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--state", type=Path, default=Path(os.environ.get(
        "NEURAL_COMMITS_STATE", str(Path.home() / ".local/state/neural-commits-bridge"))))
    actions = parser.add_subparsers(dest="command", required=True)
    init = actions.add_parser("init", help="pin a local Ollama model and create a private store")
    init.add_argument("--ollama", default="http://127.0.0.1:11434")
    init.add_argument("--model", required=True)
    init.add_argument("--digest")
    init.add_argument("--port", type=int, default=8765)
    service = actions.add_parser("serve", help="serve the local inference gateway and claim API")
    service.add_argument("--routes", type=Path, help="trusted workflow routes (defaults to STATE/routing.json)")
    actions.add_parser("probe", help="check structured output on the pinned model")
    stage = actions.add_parser("stage", help="stage a claim from a JSON file or stdin")
    stage.add_argument("file")
    projected = actions.add_parser("stage-projector", help="compile an explicit scope from a projected claim bundle")
    projected.add_argument("--bundle", type=Path, required=True)
    projected.add_argument("--scope", required=True)
    projected.add_argument("--gguf", type=Path, required=True)
    projected.add_argument("--detokenizer", type=Path, required=True)
    projected.add_argument("--cpu-plugin", type=Path, required=True)
    projected.add_argument("--evidence-digest", required=True)
    projected.add_argument("--source", required=True)
    approval = actions.add_parser("approve", help="independently admit a staged revision")
    approval.add_argument("candidate")
    approval.add_argument("--receipt", required=True, help="reviewed claim JSON from a separate authority, or -")
    inspect = actions.add_parser("inspect", help="print the active reference and status for an explicit scope")
    inspect.add_argument("scope")
    rollback = actions.add_parser("rollback", help="restore an approved ancestor using compare-and-swap")
    rollback.add_argument("scope")
    rollback.add_argument("target")
    rollback.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "init":
            store = Store.init(args.state, ollama=args.ollama, model=args.model, port=args.port,
                               expected_digest=args.digest)
            result = dict(connection=str(store.home / "client.json"), binding=store.binding)
        else:
            store = Store(args.state)
            if args.command == "serve":
                default = store.home / "routing.json"
                source = args.routes or (default if default.is_file() else None)
                routes = json_file(source) if source is not None else None
                previous = signal.signal(signal.SIGTERM, stop_service)
                try:
                    serve(store, routes)
                finally:
                    signal.signal(signal.SIGTERM, previous)
                return 0
            if args.command == "probe":
                output = store.backend.read({"value": "companion-check-173", "status": "reported"},
                                            ["value", "status"])
                result = dict(binding=store.binding, structured_output=output)
            elif args.command == "stage":
                data = json_file(args.file)
                require(isinstance(data, dict) and "projector" not in data,
                        "use stage-projector to attach a projected head")
                result = store.stage(data)
            elif args.command == "stage-projector":
                result = stage_projector(store, args)
            elif args.command == "approve":
                result = store.approve(args.candidate, json_file(args.receipt))
            elif args.command == "rollback":
                result = store.rollback(args.scope, args.target, epoch=args.epoch)
            else:
                ref, active = store.resolve(args.scope)
                result = dict(scope=active["scope"], status=active["status"], **ref)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        return 0
    except BridgeError as error:
        print(str(error), file=sys.stderr)
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
        print("Could not read the local configuration or input", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
