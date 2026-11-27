# STATUS

## What was built

`llm-mock` is a Python standard-library OpenAI-compatible mock chat server for offline LLM application tests.

- `POST /v1/chat/completions` with canned replies, optional SSE streaming, explicit chunks or character chunking, per-response and per-chunk delays, OpenAI-style errors, and configurable token usage.
- `GET /v1/models`, `GET /health`, and a small `GET /` index.
- First-match-wins response rules matched on model wildcard, case-insensitive message substring, and case-insensitive regular expression.
- JSON config files plus fixture directories; fixture rules load in filename order after config rules.
- Canned replies can be inline strings or UTF-8 text files resolved relative to the config or fixture file.
- JSONL request logging with request IDs, status, duration, model, stream flag, prompt/reply previews, and error text.
- CLI overrides for host, port, reply, delays, chunk size, log file, fixture directory, and quiet mode.
- Loopback-only bind enforcement for `127.0.0.1`, `localhost`, and `::1`.
- Example config and three fixture rules, including a rate limit, a slow stream, and a reply loaded from a text file.
- README usage commands, MIT LICENSE with the required Asdale Dynamics, LLC copyright line, and test suite.

## How to run

From this folder:

```bash
python3 -m llm_mock --config examples/mock_config.json
```

Then, in another terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-gpt-4o-mini","messages":[{"role":"user","content":"Hello there"}]}'
```

Run tests:

```bash
python3 -m pytest -q
```

## Verification

- `python3 -m pytest -q -W error` -> **25 passed** in under 10 seconds on the final run. Tests use only loopback sockets and temporary directories; no network, model, or API key. The IPv6 test skips only when the host lacks IPv6 loopback support.
- Coverage includes canned replies, SSE chunks and usage, delays, rule errors, global errors, fixture loading and filename order, reply files, JSONL logging for POST and GET, request validation, HTTP keep-alive reuse, IPv4/IPv6 loopback binding, and rejection of non-loopback hosts.
- `python3 -m compileall -q llm_mock tests` -> passed with no syntax errors.
- All four example JSON files parse as valid JSON.
- Manual CLI smoke test against `examples/mock_config.json` on port 18080:
  - Non-stream greeting returned HTTP 200 with the greeting rule and usage `11/21/32`.
  - Streamed slow reply returned 18 SSE `data:` events, a `finish_reason: "stop"` chunk, usage `9/22/31`, and `data: [DONE]`.
  - Rate-limit request returned HTTP 429 with `Retry-After: 1` and the configured OpenAI-style error body.
  - JSONL log contained all three requests with expected status, model, stream flag, previews, and error text.
- `python3 -m llm_mock --help` and `python3 -m llm_mock --version` both work.
- `::1` binding was previously broken by the default IPv4 socket family; `MockHTTPServer` now selects `AF_INET6` for colon-containing hosts, and a passing IPv6 test verifies it.

## Known gaps

- Only chat completions are mocked. Legacy completions, embeddings, images, audio, files, and tool-call payloads are not implemented.
- Authentication is intentionally ignored; this is a local test double, not a secure gateway.
- There is no CORS support, so browser pages on another origin need a proxy or server-side test client.
- Token usage is exact when configured and approximate (`ceil(characters / 4)`) otherwise.
- Request IDs reset when the process restarts.
- The project runs from the repository root with `python3 -m llm_mock`; it does not include packaging or an installed console script.
