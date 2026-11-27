from __future__ import annotations

import http.client
import json
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from llm_mock import Config, MockError, Rule, load_config

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    text: str

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "")

    def json(self) -> Any:
        return json.loads(self.text)


def request(
    method: str,
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5,
) -> HttpResponse:
    req = Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            return HttpResponse(
                status=response.status,
                headers={
                    key.lower(): value for key, value in response.headers.items()
                },
                text=raw.decode("utf-8"),
            )
    except HTTPError as exc:
        try:
            raw = exc.read()
            return HttpResponse(
                status=exc.code,
                headers={
                    key.lower(): value for key, value in exc.headers.items()
                },
                text=raw.decode("utf-8"),
            )
        finally:
            exc.close()


def get(url: str) -> HttpResponse:
    return request("GET", url)


def post_json(url: str, payload: dict[str, Any]) -> HttpResponse:
    return request(
        "POST",
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer local-test-key",
        },
    )


def post_raw(url: str, data: bytes) -> HttpResponse:
    return request(
        "POST",
        url,
        data=data,
        headers={"Content-Type": "application/json"},
    )


def parse_sse(text: str) -> list[Any]:
    events: list[Any] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def wait_for_log(path: Path, count: int, timeout: float = 3) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            lines = [
                line for line in path.read_text(encoding="utf-8").splitlines() if line
            ]
            if len(lines) >= count:
                try:
                    return [json.loads(line) for line in lines]
                except json.JSONDecodeError:
                    pass
        time.sleep(0.01)
    raise AssertionError(f"expected at least {count} log line(s) in {path}")


def test_health_models_and_index(run_mock):
    mock = run_mock(Config())
    health = get(mock.url("/health"))
    assert health.status == 200
    assert health.json()["status"] == "ok"
    assert health.json()["service"] == "llm-mock"

    models = get(mock.url("/v1/models"))
    assert models.status == 200
    assert models.json()["object"] == "list"
    model_ids = [item["id"] for item in models.json()["data"]]
    assert "mock-gpt-4o-mini" in model_ids
    assert "mock-gpt-4o" in model_ids

    index = get(mock.url("/"))
    assert index.status == 200
    assert "POST /v1/chat/completions" in index.json()["endpoints"]

    missing = get(mock.url("/nope"))
    assert missing.status == 404
    assert missing.json()["error"]["code"] == "unknown_path"


def test_http_connection_is_reused_for_two_requests(run_mock):
    mock = run_mock(Config(reply="kept alive"))
    connection = http.client.HTTPConnection(
        "127.0.0.1", mock.server.server_port, timeout=3
    )
    try:
        for prompt in ("first", "second"):
            body = json.dumps(
                {"messages": [{"role": "user", "content": prompt}]}
            )
            connection.request(
                "POST",
                "/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            payload = json.loads(response.read())
            assert response.status == 200
            assert payload["choices"][0]["message"]["content"] == "kept alive"
    finally:
        connection.close()


@pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 is not available")
def test_ipv6_loopback_binding(run_mock):
    probe = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback is not available")
    finally:
        probe.close()

    mock = run_mock(Config(host="::1", reply="ipv6 reply"))
    connection = http.client.HTTPConnection(
        "::1", mock.server.server_port, timeout=3
    )
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["choices"][0]["message"]["content"] == "ipv6 reply"
    finally:
        connection.close()


def test_chat_completion_uses_canned_reply_and_usage(run_mock):
    config = Config(
        reply="Canned answer.",
        usage={
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
        },
    )
    mock = run_mock(config)
    response = post_json(
        mock.url("/v1/chat/completions"),
        {
            "model": "mock-gpt-4o",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
            ],
        },
    )
    assert response.status == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-mock-")
    assert body["model"] == "mock-gpt-4o"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "Canned answer."
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }
    assert response.headers["x-request-id"].startswith("mock-")

    second = post_json(
        mock.url("/v1/chat/completions"),
        {"messages": [{"role": "user", "content": "Again"}]},
    )
    assert second.json()["id"] != body["id"]
    assert second.json()["model"] == "mock-gpt-4o-mini"


def test_rules_match_message_model_and_regex(run_mock):
    config = Config(
        reply="default reply",
        rules=[
            Rule(
                name="magic",
                match_model="mock-gpt-*",
                message_contains="MAGIC",
                reply="magic reply",
            ),
            Rule(
                name="answer",
                message_regex=r"\b42\b",
                reply="regex reply",
            ),
        ],
    )
    mock = run_mock(config)
    url = mock.url("/v1/chat/completions")

    magic = post_json(
        url,
        {
            "model": "mock-gpt-4o",
            "messages": [{"role": "user", "content": "say the magic word"}],
        },
    )
    assert magic.json()["choices"][0]["message"]["content"] == "magic reply"

    wrong_model = post_json(
        url,
        {
            "model": "other-model",
            "messages": [{"role": "user", "content": "say the magic word"}],
        },
    )
    assert wrong_model.json()["choices"][0]["message"]["content"] == "default reply"

    regex = post_json(
        url,
        {
            "model": "other-model",
            "messages": [{"role": "user", "content": "the answer is 42"}],
        },
    )
    assert regex.json()["choices"][0]["message"]["content"] == "regex reply"

    first_rule_wins = post_json(
        url,
        {
            "model": "mock-gpt-4o",
            "messages": [{"role": "user", "content": "magic and 42"}],
        },
    )
    assert first_rule_wins.json()["choices"][0]["message"]["content"] == "magic reply"


def test_streaming_chunks_finish_and_usage(run_mock):
    config = Config(
        chunks=["Alpha", " ", "Beta"],
        usage={
            "prompt_tokens": 4,
            "completion_tokens": 2,
            "total_tokens": 6,
        },
    )
    mock = run_mock(config)
    response = post_json(
        mock.url("/v1/chat/completions"),
        {
            "messages": [{"role": "user", "content": "stream it"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status == 200
    assert response.content_type.startswith("text/event-stream")
    events = parse_sse(response.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(
        item["choices"][0]["delta"].get("content", "")
        for item in chunks
        if item.get("choices")
    )
    assert content == "Alpha Beta"
    finish_reasons = [
        item["choices"][0]["finish_reason"]
        for item in chunks
        if item.get("choices")
    ]
    assert finish_reasons[-1] == "stop"
    usage_events = [item for item in chunks if item.get("usage")]
    assert len(usage_events) == 1
    assert usage_events[0]["choices"] == []
    assert usage_events[0]["usage"] == {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "total_tokens": 6,
    }


def test_streaming_uses_chunk_size_when_chunks_are_not_explicit(run_mock):
    mock = run_mock(Config(reply="abcdefg", chunk_size=3))
    response = post_json(
        mock.url("/v1/chat/completions"),
        {
            "messages": [{"role": "user", "content": "split"}],
            "stream": True,
        },
    )
    events = parse_sse(response.text)
    chunks = [item for item in events[:-1] if item.get("choices")]
    content_parts = [
        item["choices"][0]["delta"]["content"]
        for item in chunks
        if item["choices"][0]["delta"].get("content")
    ]
    assert content_parts == ["abc", "def", "g"]
    assert not any(item.get("usage") for item in events[:-1])


def test_delay_and_chunk_delay(run_mock):
    config = Config(
        reply="slow",
        delay_ms=40,
        chunks=["s", "low"],
        chunk_delay_ms=30,
    )
    mock = run_mock(config)
    started = time.perf_counter()
    non_stream = post_json(
        mock.url("/v1/chat/completions"),
        {"messages": [{"role": "user", "content": "wait"}]},
    )
    non_stream_elapsed = time.perf_counter() - started
    assert non_stream.status == 200
    assert non_stream.json()["choices"][0]["message"]["content"] == "slow"
    assert non_stream_elapsed >= 0.03

    started = time.perf_counter()
    stream = post_json(
        mock.url("/v1/chat/completions"),
        {
            "messages": [{"role": "user", "content": "wait"}],
            "stream": True,
        },
    )
    stream_elapsed = time.perf_counter() - started
    assert stream.status == 200
    assert stream_elapsed >= 0.06
    events = parse_sse(stream.text)
    content = "".join(
        item["choices"][0]["delta"].get("content", "")
        for item in events[:-1]
        if item.get("choices")
    )
    assert content == "slow"


def test_error_rule_returns_openai_error_and_retry_after(run_mock):
    config = Config(
        rules=[
            Rule(
                name="limited",
                message_contains="limit",
                error=MockError(
                    status=429,
                    message="Slow down for the test.",
                    type="rate_limit_error",
                    code="rate_limit_exceeded",
                    retry_after=2,
                ),
            )
        ]
    )
    mock = run_mock(config)
    url = mock.url("/v1/chat/completions")
    response = post_json(
        url, {"messages": [{"role": "user", "content": "limit me"}]}
    )
    assert response.status == 429
    assert response.headers["retry-after"] == "2"
    assert response.content_type.startswith("application/json")
    error = response.json()["error"]
    assert error["message"] == "Slow down for the test."
    assert error["type"] == "rate_limit_error"
    assert error["code"] == "rate_limit_exceeded"

    stream_response = post_json(
        url,
        {
            "messages": [{"role": "user", "content": "limit me"}],
            "stream": True,
        },
    )
    assert stream_response.status == 429
    assert "[DONE]" not in stream_response.text


def test_global_error_config(run_mock):
    mock = run_mock(
        Config(
            error=MockError(
                status=503,
                message="Mock is in maintenance.",
                type="server_error",
                code="maintenance",
                retry_after=5,
            )
        )
    )
    response = post_json(
        mock.url("/v1/chat/completions"),
        {"messages": [{"role": "user", "content": "any request"}]},
    )
    assert response.status == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"] == {
        "message": "Mock is in maintenance.",
        "type": "server_error",
        "param": None,
        "code": "maintenance",
    }


def test_fixture_files_load_in_filename_order(run_mock, tmp_path):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "a-first.json").write_text(
        json.dumps(
            {
                "match": {"message_contains": "fixture order"},
                "reply": "first fixture",
            }
        ),
        encoding="utf-8",
    )
    (fixtures / "b-second.json").write_text(
        json.dumps(
            {
                "match": {"message_contains": "fixture order"},
                "reply": "second fixture",
            }
        ),
        encoding="utf-8",
    )
    mock = run_mock(Config(fixtures_dir=str(fixtures)))
    response = post_json(
        mock.url("/v1/chat/completions"),
        {"messages": [{"role": "user", "content": "fixture order please"}]},
    )
    assert response.json()["choices"][0]["message"]["content"] == "first fixture"


def test_example_config_loads_fixtures(run_mock):
    config = load_config(ROOT / "examples" / "mock_config.json")
    config.log_file = None
    mock = run_mock(config)
    url = mock.url("/v1/chat/completions")

    greeting = post_json(
        url, {"messages": [{"role": "user", "content": "Hello there"}]}
    )
    greeting_body = greeting.json()
    assert "examples/mock_config.json" in greeting_body["choices"][0]["message"]["content"]
    assert greeting_body["usage"]["total_tokens"] == 32

    quote_text = (
        ROOT / "examples" / "fixtures" / "replies" / "quote.txt"
    ).read_text(encoding="utf-8")
    quote = post_json(
        url, {"messages": [{"role": "user", "content": "give me a quote"}]}
    )
    assert quote.json()["choices"][0]["message"]["content"] == quote_text

    limited = post_json(
        url,
        {"messages": [{"role": "user", "content": "please rate limit now"}]},
    )
    assert limited.status == 429
    assert limited.headers["retry-after"] == "1"

    slow = post_json(
        url,
        {
            "messages": [{"role": "user", "content": "stream slowly please"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert slow.status == 200
    events = parse_sse(slow.text)
    content = "".join(
        item["choices"][0]["delta"].get("content", "")
        for item in events[:-1]
        if item.get("choices")
    )
    assert content == (
        "This sentence arrives in small pieces so a streaming client "
        "can be exercised without waiting on a real model."
    )
    assert any(item.get("usage") for item in events[:-1])


def test_request_logging_writes_jsonl(run_mock, tmp_path):
    log_path = tmp_path / "requests.jsonl"
    config = Config(
        reply="x" * 200,
        log_file=str(log_path),
        rules=[
            Rule(
                name="logged-error",
                message_contains="limit",
                error=MockError(
                    status=429,
                    message="Logged rate limit.",
                    type="rate_limit_error",
                    code="rate_limit_exceeded",
                ),
            )
        ],
    )
    mock = run_mock(config)
    url = mock.url("/v1/chat/completions")
    response = post_json(
        url,
        {
            "model": "mock-gpt-4o-mini",
            "messages": [{"role": "user", "content": "log this prompt"}],
        },
    )
    assert response.status == 200
    records = wait_for_log(log_path, 1)
    record = records[0]
    assert record["method"] == "POST"
    assert record["path"] == "/v1/chat/completions"
    assert record["status"] == 200
    assert record["model"] == "mock-gpt-4o-mini"
    assert record["stream"] is False
    assert record["prompt_preview"] == "log this prompt"
    assert record["response_preview"].endswith("...")
    assert len(record["response_preview"]) <= 160
    assert record["error"] is None
    assert record["request_id"].startswith("mock-")
    assert record["timestamp"].endswith("Z")

    stream_response = post_json(
        url,
        {
            "messages": [{"role": "user", "content": "log the stream"}],
            "stream": True,
        },
    )
    assert stream_response.status == 200
    records = wait_for_log(log_path, 2)
    assert records[1]["stream"] is True
    assert records[1]["status"] == 200

    error_response = post_json(
        url,
        {"messages": [{"role": "user", "content": "limit this"}]},
    )
    assert error_response.status == 429
    records = wait_for_log(log_path, 3)
    assert records[2]["status"] == 429
    assert records[2]["error"] == "Logged rate limit."


def test_health_requests_are_logged(run_mock, tmp_path):
    log_path = tmp_path / "health.jsonl"
    mock = run_mock(Config(log_file=str(log_path)))
    response = get(mock.url("/health"))
    assert response.status == 200
    records = wait_for_log(log_path, 1)
    record = records[0]
    assert record["method"] == "GET"
    assert record["path"] == "/health"
    assert record["status"] == 200
    assert record["model"] is None
    assert record["stream"] is False
    assert record["response_preview"] == "ok"


def test_invalid_requests_return_openai_errors(run_mock):
    mock = run_mock(Config())
    url = mock.url("/v1/chat/completions")

    bad_json = post_raw(url, b"{not json")
    assert bad_json.status == 400
    assert bad_json.json()["error"]["code"] == "invalid_json"

    missing_messages = post_json(url, {"model": "mock-gpt-4o-mini"})
    assert missing_messages.status == 400
    assert missing_messages.json()["error"]["code"] == "invalid_messages"

    bad_stream = post_json(
        url,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "stream": "yes",
        },
    )
    assert bad_stream.status == 400
    assert bad_stream.json()["error"]["code"] == "invalid_stream"

    bad_body = post_raw(url, json.dumps([]).encode("utf-8"))
    assert bad_body.status == 400
    assert bad_body.json()["error"]["code"] == "invalid_request_body"

    bad_encoding = post_raw(url, b"\xff")
    assert bad_encoding.status == 400
    assert bad_encoding.json()["error"]["code"] == "invalid_encoding"

    unknown = post_json(mock.url("/v1/other"), {})
    assert unknown.status == 404
    assert unknown.json()["error"]["code"] == "unknown_path"


def test_usage_is_estimated_when_not_configured(run_mock):
    mock = run_mock(Config(reply="abcdefgh"))
    response = post_json(
        mock.url("/v1/chat/completions"),
        {"messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.json()["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "total_tokens": 4,
    }


def test_multimodal_text_parts_are_used_for_matching(run_mock):
    config = Config(
        rules=[
            Rule(
                name="image-question",
                message_contains="describe",
                reply="matched text part",
            )
        ]
    )
    mock = run_mock(config)
    response = post_json(
        mock.url("/v1/chat/completions"),
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Please describe this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.invalid/x.png"},
                        },
                    ],
                }
            ]
        },
    )
    assert response.json()["choices"][0]["message"]["content"] == "matched text part"
