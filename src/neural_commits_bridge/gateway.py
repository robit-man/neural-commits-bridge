"""Local inference routing for ordinary Ollama and registered procedures."""

from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import select
import socket
import subprocess
from threading import Event, Lock, Thread
from urllib.parse import urlsplit

from .protocol import BridgeError, MAX_RESPONSE, canonical, loopback_origin, object_fields, require, scope_id, text_field


SCOPE_HEADER = "X-FreeHand-Workflow-Scope"
CHAT = "/v1/chat/completions"
GET_PATHS = frozenset(("/v1/models", "/api/tags", "/api/ps", "/api/version"))
POST_PATHS = frozenset((CHAT, "/v1/responses", "/api/chat", "/api/generate", "/api/show"))
BLOCK = 64 * 1024
MAX_SCOPED_BODY = 128 * 1024 * 1024


def normalized_origin(value):
    address = urlsplit(loopback_origin(value))
    host = "[::1]" if address.hostname == "::1" else address.hostname
    return f"http://{host}:{address.port}"


def body_blocks(stream, length):
    while length:
        block = stream.read(min(length, BLOCK))
        if not block:
            raise ConnectionAbortedError("request body ended early")
        length -= len(block)
        yield block


def peer_closed(peer):
    try:
        return bool(select.select([peer], [], [], 0)[0]) and not peer.recv(1, socket.MSG_PEEK)
    except OSError:
        return True


def watch_disconnect(peer, upstream, finished):
    while not finished.wait(0.25):
        if peer_closed(peer):
            try:
                upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return


class Runner:
    """A lazily started, resident local process or a separately owned endpoint."""

    def __init__(self, origin, command, stopping):
        self.origin = origin
        self.command = command
        self.stopping = stopping
        self.process = None
        self.models = frozenset()
        self.discovery_error = None
        self.discovered = Event()
        self.lock = Lock()

    def start(self):
        with self.lock:
            require(not self.stopping.is_set(), "inference gateway is stopping", 503)
            if self.command and self.process is None:
                address = urlsplit(self.origin)
                try:
                    with socket.create_connection((address.hostname, address.port), timeout=1):
                        raise BridgeError(409, "managed procedure endpoint is already in use")
                except ConnectionRefusedError:
                    pass
                except OSError as error:
                    raise BridgeError(503, "could not check the managed procedure endpoint") from error
                try:
                    self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, start_new_session=True)
                except OSError as error:
                    raise BridgeError(503, "could not start the managed procedure runner") from error
                Thread(target=self.discover, daemon=True).start()

    def probe_models(self):
        address = urlsplit(self.origin)
        while not self.stopping.is_set():
            require(self.process.poll() is None, "managed procedure runner exited", 503)
            http = HTTPConnection(address.hostname, address.port, timeout=1)
            try:
                http.connect()
            except OSError:
                http.close()
                self.stopping.wait(0.25)
                continue
            try:
                # Some runners open the listener before loading weights. Keep
                # one readiness request pending instead of queuing timed-out probes.
                http.request("GET", "/v1/models")
                while not self.stopping.is_set():
                    require(self.process.poll() is None, "managed procedure runner exited", 503)
                    if not select.select([http.sock], [], [], 0.25)[0]:
                        continue
                    http.sock.settimeout(5)
                    with http.getresponse() as response:
                        require(response.status == 200, "procedure runner model discovery failed", 502)
                        data = response.read(MAX_RESPONSE + 1)
                    require(len(data) <= MAX_RESPONSE, "procedure runner model list exceeded its limit", 502)
                    models = json.loads(data)
                    require(isinstance(models, dict) and isinstance(models.get("data"), list),
                             "invalid procedure runner model list", 502)
                    return frozenset(row["id"] for row in models["data"]
                                     if isinstance(row, dict) and isinstance(row.get("id"), str))
            finally:
                http.close()
        raise BridgeError(503, "inference gateway is stopping")

    def discover(self):
        try:
            self.models = self.probe_models()
        except BridgeError as error:
            self.discovery_error = (error.status, str(error))
        except (OSError, HTTPException, ValueError, RecursionError):
            self.discovery_error = (502, "local procedure runner model discovery failed")
        finally:
            self.discovered.set()

    def wait_for_start(self, model, peer):
        if self.command is None:
            return
        self.start()
        while not self.discovered.wait(0.25):
            if self.stopping.is_set() or peer_closed(peer):
                raise ConnectionAbortedError("request closed before the runner became ready")
        if self.discovery_error:
            status, message = self.discovery_error
            raise BridgeError(status, message)
        require(self.process.poll() is None, "managed procedure runner exited", 503)
        require(model in self.models, "procedure runner model differs", 409)

    def stop(self):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@dataclass(frozen=True)
class Route:
    model: str
    runner_model: str
    runner: Runner


class Gateway:
    def __init__(self, ollama, listen, config):
        self.ollama = normalized_origin(ollama)
        listen = normalized_origin(listen)
        require(self.ollama != listen, "Ollama endpoint points back to the bridge")
        self.stopping = Event()
        self.runners = {}
        self.routes = {}
        object_fields(config, (), ("scopes",))
        scopes = config.get("scopes", {})
        require(isinstance(scopes, dict), "expected a map of workflow scopes")
        for scope, item in scopes.items():
            self.register(scope_id(scope), item, listen)

    def register(self, scope, item, listen):
        object_fields(item, ("origin", "model"), ("runner_model", "command"))
        origin = normalized_origin(item["origin"])
        require(origin not in (self.ollama, listen), "procedure runner must be a separate local endpoint")
        model = text_field(item["model"], "model", 240)
        runner_model = text_field(item.get("runner_model", model), "runner_model", 240)
        command = item.get("command")
        if command is not None:
            require(isinstance(command, list) and command and all(isinstance(arg, str) and "\0" not in arg
                                                                  for arg in command)
                    and Path(command[0]).is_absolute(), "runner command needs an absolute executable and arguments")
        runner = self.runners.get(origin)
        if runner is None:
            runner = self.runners[origin] = Runner(origin, command, self.stopping)
        require(runner.command == command, "routes sharing a runner must use the same command")
        self.routes[scope] = Route(model, runner_model, runner)

    def close(self):
        self.stopping.set()
        for runner in self.runners.values():
            runner.stop()

    @staticmethod
    def handles(method, path):
        try:
            target = urlsplit(path)
        except ValueError:
            return False
        return not (target.scheme or target.netloc or target.fragment) and target.path in (
            GET_PATHS if method == "GET" else POST_PATHS)

    def forward(self, request, method):
        scope_headers = request.headers.get_all(SCOPE_HEADER, [])
        scope = scope_id(scope_headers[0]) if scope_headers else None
        require(len(scope_headers) <= 1, "multiple workflow scopes")
        require(scope is None or urlsplit(request.path).path == CHAT, "workflow scopes require Chat Completions")
        headers = {}
        origin = self.ollama
        body = None
        if method == "POST":
            length = request.headers.get_all("Content-Length", [])
            require(len(length) == 1 and length[0].isascii() and length[0].isdecimal() and len(length[0]) < 20
                    and int(length[0]) > 0 and not request.headers.get("Transfer-Encoding"),
                    "expected a request body with Content-Length", 411)
            length = int(length[0])
            require(request.headers.get_content_type() == "application/json", "expected JSON", 415)
            body = body_blocks(request.rfile, length)
            headers.update({"Content-Type": "application/json", "Content-Length": str(length)})
        for key in ("Accept", "User-Agent"):
            value = request.headers.get(key)
            if value:
                headers[key] = value
        if scope is not None:
            route = self.routes.get(scope)
            require(route is not None, "workflow scope is not registered", 404)
            require(length <= MAX_SCOPED_BODY, "scoped request exceeded its limit", 413)
            try:
                payload = json.loads(b"".join(body))
            except (ValueError, RecursionError) as error:
                raise BridgeError(400, "invalid scoped request JSON") from error
            require(isinstance(payload, dict) and payload.get("model") == route.model,
                    "request model differs from the registered workflow model", 409)
            payload["model"] = route.runner_model
            try:
                body = canonical(payload)
            except (ValueError, UnicodeError, RecursionError) as error:
                raise BridgeError(400, "invalid scoped request JSON") from error
            headers["Content-Length"] = str(len(body))
            headers[SCOPE_HEADER] = scope
            route.runner.wait_for_start(route.runner_model, request.connection)
            origin = route.runner.origin
        else:
            headers.update((key, value) for key, value in request.headers.items()
                           if key.lower().startswith("x-ollama-unify-"))
            if request.headers.get("Content-Encoding"):
                headers["Content-Encoding"] = request.headers["Content-Encoding"]
        self.relay(request, method, origin, body, headers, ollama=scope is None)

    @staticmethod
    def relay(request, method, origin, body, headers, *, ollama):
        address = urlsplit(origin)
        http = HTTPConnection(address.hostname, address.port, timeout=5)
        finished = Event()
        watcher = None
        response_started = False
        request.close_connection = True
        try:
            http.connect()
            upstream = http.sock
            upstream.settimeout(None)
            http.request(method, request.path, body=body, headers=headers)
            watcher = Thread(target=watch_disconnect, args=(request.connection, upstream, finished), daemon=True)
            watcher.start()
            with http.getresponse() as reply:
                require(reply.status < 300 or reply.status >= 400, "local inference endpoint redirected", 502)
                response_started = True
                request.send_response(reply.status)
                for key, value in reply.getheaders():
                    name = key.lower()
                    if name in ("content-type", "content-encoding", "retry-after") or (
                            ollama and name.startswith("x-ollama-unify-")):
                        request.send_header(key, value)
                if not reply.chunked and reply.length is not None:
                    request.send_header("Content-Length", str(reply.length))
                request.send_header("Cache-Control", "no-store")
                request.send_header("Connection", "close")
                request.end_headers()
                while block := reply.read1(BLOCK):
                    request.wfile.write(block)
                    request.wfile.flush()
        except (OSError, HTTPException, ValueError) as error:
            if not response_started and not peer_closed(request.connection):
                raise BridgeError(502, "local inference endpoint is unavailable") from error
        finally:
            finished.set()
            http.close()
            if watcher is not None:
                watcher.join()
