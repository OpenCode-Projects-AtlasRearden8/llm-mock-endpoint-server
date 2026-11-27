# llm-mock endpoint server

A deterministic, localhost-only mock of the OpenAI chat completions API, built with the Python standard library. It lets you test LLM code without a model, an API key, or network access.

Send a request, get the same canned reply every time. You can also make it stream token-sized chunks, wait between chunks, return a 429 or 500, report exact token usage, write a JSONL request log, and load response rules from fixture files.

Built by [Asdale Dynamics, LLC](https://dylanasdale.github.io) as a small, local-first tool for people learning and shipping AI software.

## In plain English

A mock server is a stand-in for a real API. It does not generate new text; it returns replies you planned in advance. Because the reply is planned, a test can compare against exact text without paying for a model or waiting on a network call. You can also tell the mock to act tired: send a chunk slowly, return a rate limit, or report a specific token count.

## Why this exists

Tests for LLM features often need a paid API key and a live model. That makes CI slow, flaky, and unavailable to contributors without credentials. Recording HTTP cassettes helps, but cassettes do not explain how to simulate a token stream, a rate limit, or a delay.

This server gives you one predictable process that speaks the same request and response shapes as OpenAI's chat endpoint. Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1` and assert on known output.

## Requirements

- Python 3.10 or newer.
- No runtime dependencies. Only the standard library is used.
- `pytest` is needed to run the test suite.

## Project layout

```text
llm_mock/              Server, config parser, and CLI
examples/              Runnable config, fixtures, and a text reply
tests/                 Pytest suite, all offline
README.md              Usage and configuration reference
STATUS.md              Build and verification notes
LICENSE                MIT license
```

## Usage

Run these commands from the repository root.

### 1. Start the server with the example config

```bash
python3 -m llm_mock --config examples/mock_config.json
```

You should see output like this:

```text
llm-mock 0.1.0 listening on http://127.0.0.1:8080
OpenAI base URL: http://127.0.0.1:8080/v1
Default model: mock-gpt-4o-mini
Press Ctrl+C to stop.
```

The server binds only to a loopback address. It refuses `0.0.0.0` and other non-local hosts.

### 2. Make a non-streaming request

Open a second terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-gpt-4o-mini","messages":[{"role":"user","content":"Hello there"}]}' \
  | python3 -m json.tool
```

The example config matches the word "hello" and returns its greeting rule, including the fixed usage counts from that rule.

### 3. Stream a reply

```bash
curl -sSN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"stream slowly"}],"stream":true,"stream_options":{"include_usage":true}}'
```

You will see SSE `data:` lines made of small chunks, a final `finish_reason: "stop"` chunk, a usage chunk, and `data: [DONE]`.

### 4. Trigger a configured error

```bash
curl -sS -i http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"please rate limit"}]}'
```

The example fixture returns HTTP 429 with an OpenAI-style error body and a `Retry-After: 1` header.

### 5. Use the OpenAI Python SDK

The SDK is optional and is not installed by this project:

```bash
python3 -m pip install openai
```

Then run:

```bash
python3 - <<'PY'
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-mock-only")

reply = client.chat.completions.create(
    model="mock-gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello there"}],
)
print(reply.choices[0].message.content)

stream = client.chat.completions.create(
    model="mock-gpt-4o-mini",
    messages=[{"role": "user", "content": "stream slowly"}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
print()
PY
```

The API key is ignored; any non-empty value works.

### 6. Run the tests

```bash
python3 -m pip install pytest
python3 -m pytest -q
```

The suite starts its own servers on free loopback ports. It uses no external network, no model, and no real credentials.

### 7. Run without a config file

Every setting has a default, so this also works:

```bash
python3 -m llm_mock --reply "Everything is fine." --chunk-size 5 --port 8080
```

Use `python3 -m llm_mock --help` to see all command-line overrides.

### 8. Point an existing app at the mock

Many OpenAI clients read these environment variables:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="local-mock-only"
```

Run your app's tests in that same shell. The key is ignored by the mock; it only needs to be non-empty for clients that require one.

## What the example config demonstrates

The server checks the last user message. With `examples/mock_config.json` running, these requests show the included behaviors:

| Message contains | Result |
| --- | --- |
| `hello` | Greeting rule from `examples/mock_config.json` |
| `quote` | Reply loaded from `examples/fixtures/replies/quote.txt` |
| `please rate limit` | HTTP 429 error with `Retry-After: 1` |
| `stream slowly` | SSE chunks with a 40 ms delay between chunks |

Rules are checked in order, so a message that matches two rules uses the earlier one.

## Supported endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Small JSON index of endpoints |
| `GET` | `/health` | Health check: `{"status":"ok"}` |
| `GET` | `/v1/models` | OpenAI-style model list |
| `POST` | `/v1/chat/completions` | Chat completions, streaming or not |

`POST /v1/chat/completions` accepts the usual `model`, `messages`, `stream`, and `stream_options.include_usage` fields. Other OpenAI fields such as temperature and max tokens are accepted and ignored because there is no model behind the endpoint.

The response `id` uses a deterministic counter, for example `chatcmpl-mock-000001`. If `usage` is not configured, the server estimates it as `ceil(characters / 4)` for the prompt and the reply.

## Configuration

Start from [examples/mock_config.json](examples/mock_config.json). Unknown keys are rejected so typos do not silently change behavior. Relative paths in a config file are resolved from that file's directory.

The config below is self-contained. Save it as `my_mock.json` in the repository root, then run `python3 -m llm_mock --config my_mock.json`.

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "default_model": "mock-gpt-4o-mini",
  "models": ["mock-gpt-4o-mini", "mock-gpt-4o"],
  "reply": "Default canned reply.",
  "delay_ms": 0,
  "chunk_delay_ms": 15,
  "chunk_size": 12,
  "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
  "log_file": "requests.jsonl",
  "rules": [
    {
      "name": "billing-question",
      "match": {"message_contains": "refund"},
      "reply": "Mock refund approved.",
      "delay_ms": 250
    },
    {
      "name": "quota-error",
      "match": {"message_regex": "quota|rate limit"},
      "error": {
        "status": 429,
        "type": "rate_limit_error",
        "message": "Mock quota exhausted.",
        "code": "insufficient_quota",
        "retry_after": 2
      }
    }
  ]
}
```

To keep rules in separate files instead, add `"fixtures_dir": "my-fixtures"` and create that directory. See [Fixture files](#fixture-files).

### Top-level fields

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `host` | string | `"127.0.0.1"` | Must be `127.0.0.1`, `localhost`, or `::1` |
| `port` | integer | `8080` | `0` chooses a free port |
| `default_model` | string | `"mock-gpt-4o-mini"` | Used when a request omits `model` |
| `models` | string array | two mock models | Returned by `/v1/models` |
| `reply` | string | built-in greeting | Default assistant content |
| `delay_ms` | integer | `0` | Delay before any response |
| `chunk_delay_ms` | integer | `0` | Delay between streamed chunks |
| `chunk_size` | integer | `16` | Characters per streamed chunk |
| `chunks` | string array | none | Explicit stream chunks; cannot be combined with `chunk_size` |
| `usage` | object | estimated | Fixed `prompt_tokens`, `completion_tokens`, `total_tokens` |
| `error` | object | none | Return this error for every chat request |
| `log_file` | string | none | Append one JSON object per request to this JSONL file |
| `quiet` | boolean | `false` | Suppress per-request console summaries |
| `fixtures_dir` | string | none | Load `*.json` rules from this directory |
| `rules` | array | empty | First-match-wins response rules |

### Rule fields

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | string | Label used in errors and debugging |
| `match.model` | string | Exact model or shell-style wildcard such as `mock-gpt-*` |
| `match.message_contains` | string | Case-insensitive substring of the last user message |
| `match.message_regex` | string | Case-insensitive regular expression search on the last user message |
| `reply` | string | Canned assistant content for this rule |
| `reply_file` | string | UTF-8 text file with the canned content |
| `delay_ms` | integer | Override the response delay |
| `chunk_delay_ms` | integer | Override the delay between streamed chunks |
| `chunk_size` | integer | Override the stream chunk size |
| `chunks` | string array | Explicit stream chunks |
| `usage` | object | Override token counts |
| `error` | object | Return this error instead of a reply |

All fields in a rule's `match` object must pass. If a rule has no `match`, it matches every chat request. Config `rules` are checked before fixture rules. A rule that supplies its own `reply` uses its own chunk settings or the top-level `chunk_size`; it does not inherit a top-level `chunks` list.

### Error object

```json
{
  "status": 429,
  "type": "rate_limit_error",
  "message": "Mock quota exhausted.",
  "code": "insufficient_quota",
  "retry_after": 2
}
```

`status` must be 400-599. `retry_after` is optional and becomes a `Retry-After` header.

## Fixture files

A fixture is a single rule stored in its own JSON file. Put fixtures in `fixtures_dir`; files are loaded in filename order after config rules. This is useful for scenarios that several tests or team members share.

Example: `examples/fixtures/rate_limit.json`

```json
{
  "name": "rate-limit",
  "match": {"message_contains": "please rate limit"},
  "delay_ms": 10,
  "error": {
    "status": 429,
    "type": "rate_limit_error",
    "message": "Mock rate limit reached. Retry after one second.",
    "code": "rate_limit_exceeded",
    "retry_after": 1
  }
}
```

A fixture can also point at a text reply:

```json
{
  "name": "quote-from-file",
  "match": {"message_contains": "quote"},
  "reply_file": "replies/quote.txt"
}
```

That path is relative to the fixture file, so `reply.txt` can live in a subdirectory next to the rule. The included examples demonstrate a greeting rule, a rate-limit fixture, a slow-stream fixture, and a reply loaded from `examples/fixtures/replies/quote.txt`.

## Request logs

Set `log_file` to get one JSON line per request, including health checks:

```json
{"timestamp":"2026-11-26T21:14:26.831Z","request_id":"mock-000001","method":"POST","path":"/v1/chat/completions","status":200,"duration_ms":33.15,"model":"mock-gpt-4o-mini","stream":false,"prompt_preview":"Hello there","response_preview":"Hi! This greeting came from a rule.","error":null}
```

Prompts and replies in the log are shortened to 160 characters. Streaming requests are logged after the stream finishes, with `stream` set to `true` and the full reply used for the preview.

## Troubleshooting

- **Address already in use:** another process owns port 8080. Start with `--port 8081` or stop the other server.
- **`fixtures directory does not exist`:** `fixtures_dir` is resolved relative to the config file. Create the directory or use an absolute path.
- **The client gets 404:** the SDK base URL must include `/v1`; for this server that is `http://127.0.0.1:8080/v1`.
- **A stream looks stuck in curl:** use `curl -N` so curl does not buffer the SSE lines.
- **`No module named pytest`:** install the test runner with `python3 -m pip install pytest`.
- **The example config created a log file:** that is `examples/requests.jsonl`. It is ignored by git and safe to delete.

## Compatibility notes

- Only chat completions are implemented. Legacy `/v1/completions`, embeddings, images, audio, files, and tool calls are not part of this mock.
- Authorization headers are ignored. This is a local testing tool, not an authentication service.
- Model names are echoed back and can be any non-empty string; `/v1/models` lists the configured catalog.
- The request counter resets when the process restarts.
- Streaming uses `Transfer-Encoding: chunked` and closes the connection after `[DONE]`.

## Security

The server enforces a loopback bind and has no authentication. Do not place it behind a public proxy or bind it to a LAN address. Request logs may contain prompt text, so keep log files out of source control and avoid sending production data to this mock.

## License

MIT. See [LICENSE](LICENSE).

Copyright (c) 2026 Asdale Dynamics, LLC.

Built and maintained by Asdale Dynamics, LLC. Learn more at [dylanasdale.github.io](https://dylanasdale.github.io).
