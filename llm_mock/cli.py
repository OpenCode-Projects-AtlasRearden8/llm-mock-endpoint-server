"""Command-line entry point for llm-mock."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, ConfigError, load_config, set_fixtures_dir
from .server import create_server
from .version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-mock",
        description=(
            "Run a localhost-only OpenAI-compatible mock chat endpoint for "
            "offline tests. No model, API key, or third-party package needed."
        ),
        epilog=(
            "Example: python -m llm_mock --config examples/mock_config.json"
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"llm-mock {__version__}"
    )
    parser.add_argument(
        "--config", metavar="FILE", help="JSON config file to load."
    )
    parser.add_argument(
        "--host",
        help="Loopback host to bind: 127.0.0.1, localhost, or ::1.",
    )
    parser.add_argument(
        "--port", type=int, help="Port to bind (0 chooses a free port)."
    )
    parser.add_argument(
        "--reply",
        help="Canned assistant reply. Use an empty string for no content.",
    )
    parser.add_argument(
        "--delay-ms",
        type=int,
        help="Delay before every response, in milliseconds.",
    )
    parser.add_argument(
        "--chunk-delay-ms",
        type=int,
        help="Delay between streamed chunks, in milliseconds.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Characters per streamed chunk when chunks are not explicit.",
    )
    parser.add_argument(
        "--log-file",
        help="Write one JSON object per request to this JSONL file.",
    )
    parser.add_argument(
        "--fixtures-dir",
        help="Directory of *.json response rules, loaded in filename order.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=None,
        help="Suppress per-request console summaries.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config) if args.config else Config()
        if args.host is not None:
            config.host = args.host
        if args.port is not None:
            config.port = args.port
        if args.reply is not None:
            config.reply = args.reply
        if args.delay_ms is not None:
            config.delay_ms = args.delay_ms
        if args.chunk_delay_ms is not None:
            config.chunk_delay_ms = args.chunk_delay_ms
        if args.chunk_size is not None:
            config.chunk_size = args.chunk_size
            config.chunks = None
        if args.log_file is not None:
            config.log_file = str(Path(args.log_file).resolve())
        if args.fixtures_dir is not None:
            set_fixtures_dir(config, args.fixtures_dir)
        if args.quiet is not None:
            config.quiet = args.quiet
        config.validate()
        server = create_server(config)
    except (ConfigError, OSError) as exc:
        print(f"llm-mock: {exc}", file=sys.stderr)
        return 2

    host, port = server.server_address[0], server.server_address[1]
    host_for_url = f"[{host}]" if ":" in str(host) else str(host)
    base_url = f"http://{host_for_url}:{port}"
    print(f"llm-mock {__version__} listening on {base_url}", flush=True)
    print(f"OpenAI base URL: {base_url}/v1", flush=True)
    print(f"Default model: {config.default_model}", flush=True)
    if config.fixtures_dir:
        print(f"Fixtures: {config.fixtures_dir}", flush=True)
    if config.log_file:
        print(f"Request log: {config.log_file}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nllm-mock: stopped", file=sys.stderr)
    finally:
        server.server_close()
    return 0
