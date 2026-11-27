"""HTTP server and OpenAI-compatible chat completion handling."""

from __future__ import annotations

import fnmatch
import json
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import Config, MockError, Rule, load_fixture_rules
from .version import __version__

MAX_BODY_BYTES = 1_048_576
PREVIEW_CHARS = 160


class RequestError(Exception):
    """A client-facing 4xx error with an OpenAI-style payload."""

    def __init__(
        self,
        status: int,
        message: str,
        error_type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = error_type
        self.code = code


@dataclass
class ResponseSpec:
    reply: str
    chunks: list[str] | None
    chunk_size: int
    delay_ms: int
    chunk_delay_ms: int
    usage: dict[str, int] | None
    error: MockError | None


class ServerState:
    """Mutable per-server state: request IDs and JSONL logging."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._id_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._counter = 0

    def next_request_id(self) -> str:
        with self._id_lock:
            self._counter += 1
            return f"mock-{self._counter:06d}"

    def write_log(self, record: dict[str, Any]) -> None:
        log_file = self.config.log_file
        if log_file is None:
            return
        path = Path(log_file)
        try:
            with self._log_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(
                f"llm-mock: could not write request log {path}: {exc}",
                file=sys.stderr,
            )


class MockHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying its own config and mutable state."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], config: Config) -> None:
        self.config = config
        self.state = ServerState(config)
        host = str(address[0])
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__(address, MockRequestHandler)


class MockRequestHandler(BaseHTTPRequestHandler):
    """Serves health, model listing, and chat completions."""

    protocol_version = "HTTP/1.1"
    server_version = f"llm-mock/{__version__}"
    sys_version = ""

    @property
    def mock_server(self) -> MockHTTPServer:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def version_string(self) -> str:
        return self.server_version

    def do_GET(self) -> None:
        started = time.perf_counter()
        request_id = self.mock_server.state.next_request_id()
        path = urlsplit(self.path).path
        self._response_started = False
        try:
            if path in ("/health", "/healthz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "llm-mock",
                        "version": __version__,
                    },
                    request_id,
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="GET",
                    path=path,
                    status=200,
                    response="ok",
                )
                return
            if path == "/v1/models":
                created = int(time.time())
                models = [
                    {
                        "id": model,
                        "object": "model",
                        "created": created,
                        "owned_by": "asdale-dynamics",
                    }
                    for model in self.mock_server.config.models
                ]
                self._send_json(
                    200, {"object": "list", "data": models}, request_id
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="GET",
                    path=path,
                    status=200,
                    response="models",
                )
                return
            if path == "/":
                self._send_json(
                    200,
                    {
                        "name": "llm-mock",
                        "version": __version__,
                        "endpoints": [
                            "GET /health",
                            "GET /v1/models",
                            "POST /v1/chat/completions",
                        ],
                    },
                    request_id,
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="GET",
                    path=path,
                    status=200,
                    response="index",
                )
                return
            self._send_error(
                404,
                f"Unknown path: {path}",
                "invalid_request_error",
                "unknown_path",
                request_id,
            )
            self._log_request(
                started=started,
                request_id=request_id,
                method="GET",
                path=path,
                status=404,
                error=f"Unknown path: {path}",
            )
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self) -> None:
        started = time.perf_counter()
        state = self.mock_server.state
        config = self.mock_server.config
        request_id = state.next_request_id()
        response_id = f"chatcmpl-{request_id}"
        path = urlsplit(self.path).path
        self._response_started = False
        model: str | None = None
        stream = False
        prompt = ""

        try:
            if path != "/v1/chat/completions":
                message = f"Unknown path: {path}"
                self._send_error(
                    404,
                    message,
                    "invalid_request_error",
                    "unknown_path",
                    request_id,
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="POST",
                    path=path,
                    status=404,
                    error=message,
                )
                return

            try:
                body = self._read_json_body()
                model, messages, stream, include_usage = _parse_chat_request(
                    body, config.default_model
                )
            except RequestError as exc:
                self._send_error(
                    exc.status, exc.message, exc.type, exc.code, request_id
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="POST",
                    path=path,
                    status=exc.status,
                    error=exc.message,
                )
                return

            prompt = _all_message_text(messages)
            last_user_text = _last_user_text(messages)
            rule = _select_rule(config.all_rules(), model, last_user_text)
            spec = _resolve_response(config, rule)
            usage = _resolve_usage(spec.usage, prompt, spec.reply)

            if spec.delay_ms:
                time.sleep(spec.delay_ms / 1000)

            if spec.error is not None:
                self._send_error(
                    spec.error.status,
                    spec.error.message,
                    spec.error.type,
                    spec.error.code,
                    request_id,
                    retry_after=spec.error.retry_after,
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="POST",
                    path=path,
                    status=spec.error.status,
                    model=model,
                    stream=stream,
                    prompt=prompt,
                    error=spec.error.message,
                )
                return

            if stream:
                disconnected = self._send_stream(
                    request_id, response_id, model, spec, usage, include_usage
                )
                self._log_request(
                    started=started,
                    request_id=request_id,
                    method="POST",
                    path=path,
                    status=200,
                    model=model,
                    stream=True,
                    prompt=prompt,
                    response=spec.reply,
                    error="client disconnected" if disconnected else None,
                )
                return

            payload = {
                "id": response_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "system_fingerprint": "mock",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": spec.reply,
                        },
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": usage,
            }
            self._send_json(200, payload, request_id)
            self._log_request(
                started=started,
                request_id=request_id,
                method="POST",
                path=path,
                status=200,
                model=model,
                stream=False,
                prompt=prompt,
                response=spec.reply,
            )
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            if not self._response_started:
                try:
                    self._send_error(
                        500,
                        "Mock server internal error",
                        "server_error",
                        "internal_error",
                        request_id,
                    )
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
            self._log_request(
                started=started,
                request_id=request_id,
                method="POST",
                path=path,
                status=500,
                model=model,
                stream=stream,
                prompt=prompt,
                error=f"internal error: {exc}",
            )
            if not config.quiet:
                print(f"llm-mock: internal error: {exc}", file=sys.stderr)

    def _read_json_body(self) -> dict[str, Any]:
        transfer_encoding = self.headers.get("Transfer-Encoding", "")
        if transfer_encoding and transfer_encoding.lower() != "identity":
            raise RequestError(
                400,
                "Chunked request bodies are not supported; send Content-Length.",
                code="unsupported_transfer_encoding",
            )

        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise RequestError(
                411,
                "Content-Length header is required.",
                code="missing_content_length",
            )
        try:
            length = int(length_header)
        except ValueError as exc:
            raise RequestError(
                400, "Content-Length must be an integer.", code="invalid_content_length"
            ) from exc
        if length < 0:
            raise RequestError(
                400, "Content-Length must be non-negative.", code="invalid_content_length"
            )
        if length > MAX_BODY_BYTES:
            raise RequestError(
                413,
                f"Request body exceeds {MAX_BODY_BYTES} bytes.",
                code="request_too_large",
            )
        if length == 0:
            raise RequestError(400, "Request body is empty.", code="empty_body")

        raw = self.rfile.read(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RequestError(
                400, "Request body must be UTF-8 encoded.", code="invalid_encoding"
            ) from exc
        try:
            body = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RequestError(
                400, f"Request body is not valid JSON: {exc.msg}.", code="invalid_json"
            ) from exc
        if not isinstance(body, dict):
            raise RequestError(
                400,
                "Request body must be a JSON object.",
                code="invalid_request_body",
            )
        return body

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        request_id: str,
        retry_after: int | None = None,
        close_connection: bool = False,
    ) -> None:
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        self._response_started = True
        self.send_response(status)
        self._send_header("Content-Type", "application/json; charset=utf-8")
        self._send_header("Content-Length", str(len(body)))
        self._send_header("X-Request-Id", request_id)
        self._send_header("Cache-Control", "no-store")
        if retry_after is not None:
            self._send_header("Retry-After", str(retry_after))
        if close_connection:
            self._send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_error(
        self,
        status: int,
        message: str,
        error_type: str,
        code: str | None,
        request_id: str,
        retry_after: int | None = None,
    ) -> None:
        self._send_json(
            status,
            {
                "error": {
                    "message": message,
                    "type": error_type,
                    "param": None,
                    "code": code,
                }
            },
            request_id,
            retry_after=retry_after,
            close_connection=True,
        )

    def _send_stream(
        self,
        request_id: str,
        response_id: str,
        model: str,
        spec: ResponseSpec,
        usage: dict[str, int],
        include_usage: bool,
    ) -> bool:
        created = int(time.time())
        parts = _split_reply(spec.reply, spec.chunks, spec.chunk_size)

        self._response_started = True
        self.send_response(200)
        self._send_header("Content-Type", "text/event-stream; charset=utf-8")
        self._send_header("Cache-Control", "no-cache")
        self._send_header("Connection", "close")
        self._send_header("Transfer-Encoding", "chunked")
        self._send_header("X-Request-Id", request_id)
        self.end_headers()
        self.close_connection = True

        def chunk(delta: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
            return {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "system_fingerprint": "mock",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                        "logprobs": None,
                    }
                ],
            }

        try:
            self._write_sse(
                chunk({"role": "assistant", "content": ""}, None)
            )
            for index, part in enumerate(parts):
                if index > 0 and spec.chunk_delay_ms:
                    time.sleep(spec.chunk_delay_ms / 1000)
                self._write_sse(chunk({"content": part}, None))
            self._write_sse(chunk({}, "stop"))
            if include_usage:
                self._write_sse(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "system_fingerprint": "mock",
                        "choices": [],
                        "usage": usage,
                    }
                )
            self._write_sse("[DONE]")
            self._write_chunk(b"")
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            return True
        return False

    def _write_sse(self, payload: dict[str, Any] | str) -> None:
        if isinstance(payload, str):
            text = payload
        else:
            text = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            )
        self._write_chunk(f"data: {text}\n\n".encode("utf-8"))

    def _write_chunk(self, data: bytes) -> None:
        if data:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_header(self, name: str, value: str) -> None:
        self.send_header(name, value)

    def _log_request(
        self,
        *,
        started: float,
        request_id: str,
        method: str,
        path: str,
        status: int,
        model: str | None = None,
        stream: bool = False,
        prompt: str = "",
        response: str = "",
        error: str | None = None,
    ) -> None:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record = {
            "timestamp": _utc_timestamp(),
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": duration_ms,
            "model": model,
            "stream": bool(stream),
            "prompt_preview": _preview(prompt),
            "response_preview": _preview(response),
            "error": error,
        }
        self.mock_server.state.write_log(record)
        if not self.mock_server.config.quiet:
            print(
                f"[llm-mock] {method} {path} -> {status} "
                f"({duration_ms:.1f} ms)",
                file=sys.stderr,
            )


def create_server(config: Config) -> MockHTTPServer:
    """Validate *config* and bind a localhost HTTP server."""

    config.validate()
    if config.fixtures_dir is not None and not config.fixture_rules:
        config.fixture_rules = load_fixture_rules(config.fixtures_dir)
        config.validate()
    return MockHTTPServer((config.host, config.port), config)


def _parse_chat_request(
    body: dict[str, Any], default_model: str
) -> tuple[str, list[dict[str, Any]], bool, bool]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError(
            400,
            "'messages' must be a non-empty JSON array.",
            code="invalid_messages",
        )
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RequestError(
                400,
                f"messages[{index}] must be a JSON object.",
                code="invalid_messages",
            )

    model_value = body.get("model", default_model)
    if model_value is None:
        model_value = default_model
    if not isinstance(model_value, str) or not model_value:
        raise RequestError(
            400, "'model' must be a non-empty string.", code="invalid_model"
        )

    stream_value = body.get("stream", False)
    if not isinstance(stream_value, bool):
        raise RequestError(
            400, "'stream' must be true or false.", code="invalid_stream"
        )

    stream_options = body.get("stream_options", {})
    if not isinstance(stream_options, dict):
        raise RequestError(
            400,
            "'stream_options' must be a JSON object.",
            code="invalid_stream_options",
        )
    include_usage = stream_options.get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise RequestError(
            400,
            "'stream_options.include_usage' must be true or false.",
            code="invalid_stream_options",
        )

    return model_value, messages, stream_value, include_usage


def _select_rule(
    rules: list[Rule], model: str, user_text: str
) -> Rule | None:
    for rule in rules:
        if rule.match_model is not None and not fnmatch.fnmatchcase(
            model, rule.match_model
        ):
            continue
        if (
            rule.message_contains is not None
            and rule.message_contains.casefold() not in user_text.casefold()
        ):
            continue
        if rule.message_regex is not None and not re.search(
            rule.message_regex, user_text, re.IGNORECASE
        ):
            continue
        return rule
    return None


def _resolve_response(config: Config, rule: Rule | None) -> ResponseSpec:
    reply = config.reply
    chunks = config.chunks
    chunk_size = config.chunk_size
    delay_ms = config.delay_ms
    chunk_delay_ms = config.chunk_delay_ms
    usage = config.usage
    error = config.error

    if rule is not None:
        custom_reply = rule.reply is not None
        if custom_reply:
            reply = rule.reply  # type: ignore[assignment]
        if rule.chunks is not None:
            chunks = rule.chunks
            chunk_size = config.chunk_size
        elif rule.chunk_size is not None:
            chunks = None
            chunk_size = rule.chunk_size
        elif custom_reply:
            chunks = None
            chunk_size = config.chunk_size
        if rule.delay_ms is not None:
            delay_ms = rule.delay_ms
        if rule.chunk_delay_ms is not None:
            chunk_delay_ms = rule.chunk_delay_ms
        if rule.usage is not None:
            usage = rule.usage
        if rule.error is not None:
            error = rule.error

    return ResponseSpec(
        reply=reply,
        chunks=chunks,
        chunk_size=chunk_size,
        delay_ms=delay_ms,
        chunk_delay_ms=chunk_delay_ms,
        usage=usage,
        error=error,
    )


def _split_reply(
    reply: str, chunks: list[str] | None, chunk_size: int
) -> list[str]:
    if chunks is not None:
        return list(chunks)
    if reply == "":
        return []
    return [reply[index : index + chunk_size] for index in range(0, len(reply), chunk_size)]


def _content_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def _all_message_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        text for text in (_content_text(message) for message in messages) if text
    )


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return _content_text(message)
    return ""


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _resolve_usage(
    configured: dict[str, int] | None, prompt: str, reply: str
) -> dict[str, int]:
    prompt_tokens = _estimate_tokens(prompt)
    completion_tokens = _estimate_tokens(reply)
    if configured is None:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    resolved_prompt = configured.get("prompt_tokens", prompt_tokens)
    resolved_completion = configured.get(
        "completion_tokens", completion_tokens
    )
    resolved_total = configured.get(
        "total_tokens", resolved_prompt + resolved_completion
    )
    return {
        "prompt_tokens": resolved_prompt,
        "completion_tokens": resolved_completion,
        "total_tokens": resolved_total,
    }


def _preview(value: str) -> str:
    text = " ".join(value.split())
    if len(text) > PREVIEW_CHARS:
        return text[: PREVIEW_CHARS - 3] + "..."
    return text


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
