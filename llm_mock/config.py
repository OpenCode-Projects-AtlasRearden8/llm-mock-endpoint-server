"""Configuration, rule, and fixture parsing for the mock server."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_REPLY = (
    "Hello from the local mock server. This canned reply was produced "
    "without a model or an API key."
)
DEFAULT_MODEL = "mock-gpt-4o-mini"
DEFAULT_MODELS = ("mock-gpt-4o-mini", "mock-gpt-4o")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "host",
        "port",
        "default_model",
        "models",
        "reply",
        "delay_ms",
        "chunk_delay_ms",
        "chunk_size",
        "chunks",
        "usage",
        "error",
        "log_file",
        "quiet",
        "fixtures_dir",
        "rules",
    }
)
_ALLOWED_RULE_KEYS = frozenset(
    {
        "name",
        "match",
        "reply",
        "reply_file",
        "delay_ms",
        "chunk_delay_ms",
        "chunk_size",
        "chunks",
        "usage",
        "error",
    }
)
_ALLOWED_MATCH_KEYS = frozenset({"model", "message_contains", "message_regex"})
_ALLOWED_ERROR_KEYS = frozenset(
    {"status", "message", "type", "code", "retry_after"}
)
_ALLOWED_USAGE_KEYS = frozenset(
    {"prompt_tokens", "completion_tokens", "total_tokens"}
)


class ConfigError(ValueError):
    """Raised when a config or fixture file is invalid."""


@dataclass
class MockError:
    """An OpenAI-style error returned instead of a completion."""

    status: int = 500
    message: str = "Mock server error"
    type: str = "server_error"
    code: str | None = None
    retry_after: int | None = None


@dataclass
class Rule:
    """A first-match-wins response rule."""

    name: str
    match_model: str | None = None
    message_contains: str | None = None
    message_regex: str | None = None
    reply: str | None = None
    delay_ms: int | None = None
    chunk_delay_ms: int | None = None
    chunk_size: int | None = None
    chunks: list[str] | None = None
    usage: dict[str, int] | None = None
    error: MockError | None = None


@dataclass
class Config:
    """Runtime configuration for a mock server instance."""

    host: str = "127.0.0.1"
    port: int = 8080
    default_model: str = DEFAULT_MODEL
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    reply: str = DEFAULT_REPLY
    delay_ms: int = 0
    chunk_delay_ms: int = 0
    chunk_size: int = 16
    chunks: list[str] | None = None
    usage: dict[str, int] | None = None
    error: MockError | None = None
    log_file: str | None = None
    quiet: bool = False
    fixtures_dir: str | None = None
    rules: list[Rule] = field(default_factory=list)
    fixture_rules: list[Rule] = field(default_factory=list)

    def all_rules(self) -> list[Rule]:
        """Return config rules followed by fixture rules."""

        return [*self.rules, *self.fixture_rules]

    def validate(self) -> None:
        """Raise ConfigError if this configuration cannot be served safely."""

        _validate_host(self.host, "host")
        _validate_int(self.port, "port", minimum=0, maximum=65535)
        _validate_string(self.default_model, "default_model")
        _validate_string_list(self.models, "models", allow_empty=False)
        _validate_string(self.reply, "reply", allow_empty=True)
        _validate_int(self.delay_ms, "delay_ms", minimum=0)
        _validate_int(self.chunk_delay_ms, "chunk_delay_ms", minimum=0)
        _validate_int(self.chunk_size, "chunk_size", minimum=1)
        if self.chunks is not None:
            _validate_chunks(self.chunks, "chunks")
        if self.usage is not None:
            _validate_usage(self.usage, "usage")
        if self.error is not None:
            _validate_error(self.error, "error")
        if self.log_file is not None:
            _validate_string(self.log_file, "log_file")
        if not isinstance(self.quiet, bool):
            raise ConfigError("quiet must be true or false")
        if self.fixtures_dir is not None:
            _validate_string(self.fixtures_dir, "fixtures_dir")
            if not Path(self.fixtures_dir).is_dir():
                raise ConfigError(
                    f"fixtures_dir is not a directory: {self.fixtures_dir}"
                )
        for index, rule in enumerate(self.rules, start=1):
            _validate_rule(rule, f"rules[{index}]")
        for index, rule in enumerate(self.fixture_rules, start=1):
            _validate_rule(rule, f"fixture_rules[{index}]")


def load_config(path: str | Path) -> Config:
    """Load a JSON config file and any fixture rules it references."""

    config_path = Path(path).resolve()
    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{config_path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{config_path}: top-level value must be a JSON object")

    config = _parse_config(data, config_path.parent, str(config_path))
    config.validate()
    return config


def load_fixture_rules(directory: str | Path) -> list[Rule]:
    """Load every ``*.json`` file in *directory* as a response rule."""

    fixture_dir = Path(directory)
    if not fixture_dir.is_dir():
        raise ConfigError(f"fixtures directory does not exist: {fixture_dir}")

    rules: list[Rule] = []
    for fixture_path in sorted(fixture_dir.glob("*.json"), key=lambda p: p.name):
        try:
            raw = fixture_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read fixture {fixture_path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{fixture_path}: invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(
                f"{fixture_path}: top-level value must be a JSON object"
            )
        rules.append(
            _parse_rule(
                data,
                f"fixture {fixture_path.name}",
                fixture_path.parent,
                fixture_path.stem,
            )
        )
    return rules


def set_fixtures_dir(config: Config, directory: str | Path) -> None:
    """Replace fixture rules on *config* using *directory*."""

    resolved = Path(directory).resolve()
    rules = load_fixture_rules(resolved)
    config.fixtures_dir = str(resolved)
    config.fixture_rules = rules


def _parse_config(data: dict[str, Any], base_dir: Path, where: str) -> Config:
    _check_keys(data, _ALLOWED_CONFIG_KEYS, where)
    if "chunks" in data and "chunk_size" in data:
        raise ConfigError(
            f"{where}: use either 'chunks' or 'chunk_size', not both"
        )

    config = Config()
    if "host" in data:
        config.host = _string(data["host"], f"{where}.host")
    if "port" in data:
        config.port = _int(data["port"], f"{where}.port", 0, 65535)
    if "default_model" in data:
        config.default_model = _string(
            data["default_model"], f"{where}.default_model"
        )
    if "models" in data:
        config.models = _string_list(
            data["models"], f"{where}.models", allow_empty=False
        )
    if "reply" in data:
        config.reply = _string(data["reply"], f"{where}.reply", allow_empty=True)
    if "delay_ms" in data:
        config.delay_ms = _int(
            data["delay_ms"], f"{where}.delay_ms", minimum=0
        )
    if "chunk_delay_ms" in data:
        config.chunk_delay_ms = _int(
            data["chunk_delay_ms"], f"{where}.chunk_delay_ms", minimum=0
        )
    if "chunk_size" in data:
        config.chunk_size = _int(
            data["chunk_size"], f"{where}.chunk_size", minimum=1
        )
    if "chunks" in data:
        config.chunks = _chunks(data["chunks"], f"{where}.chunks")
    if "usage" in data:
        config.usage = _usage(data["usage"], f"{where}.usage")
    if "error" in data:
        config.error = _error(data["error"], f"{where}.error")
    if "log_file" in data:
        log_path = _resolve_path(
            base_dir, _string(data["log_file"], f"{where}.log_file")
        )
        config.log_file = str(log_path)
    if "quiet" in data:
        config.quiet = _bool(data["quiet"], f"{where}.quiet")
    if "fixtures_dir" in data:
        fixture_dir = _resolve_path(
            base_dir, _string(data["fixtures_dir"], f"{where}.fixtures_dir")
        )
        config.fixtures_dir = str(fixture_dir)
        config.fixture_rules = load_fixture_rules(fixture_dir)
    if "rules" in data:
        raw_rules = data["rules"]
        if not isinstance(raw_rules, list):
            raise ConfigError(f"{where}.rules must be a JSON array")
        config.rules = [
            _parse_rule(
                item,
                f"{where}.rules[{index}]",
                base_dir,
                f"rule-{index}",
            )
            for index, item in enumerate(raw_rules, start=1)
        ]

    return config


def _parse_rule(
    data: dict[str, Any], where: str, base_dir: Path, default_name: str
) -> Rule:
    _check_keys(data, _ALLOWED_RULE_KEYS, where)
    if "reply" in data and "reply_file" in data:
        raise ConfigError(
            f"{where}: use either 'reply' or 'reply_file', not both"
        )
    if "chunks" in data and "chunk_size" in data:
        raise ConfigError(
            f"{where}: use either 'chunks' or 'chunk_size', not both"
        )

    name = default_name
    if "name" in data:
        name = _string(data["name"], f"{where}.name")

    match_model = None
    message_contains = None
    message_regex = None
    if "match" in data:
        match = data["match"]
        if not isinstance(match, dict):
            raise ConfigError(f"{where}.match must be a JSON object")
        _check_keys(match, _ALLOWED_MATCH_KEYS, f"{where}.match")
        if "model" in match:
            match_model = _string(
                match["model"], f"{where}.match.model"
            )
        if "message_contains" in match:
            message_contains = _string(
                match["message_contains"],
                f"{where}.match.message_contains",
            )
        if "message_regex" in match:
            message_regex = _string(
                match["message_regex"], f"{where}.match.message_regex"
            )
            try:
                re.compile(message_regex)
            except re.error as exc:
                raise ConfigError(
                    f"{where}.match.message_regex is not a valid regex: {exc}"
                ) from exc

    reply: str | None = None
    if "reply" in data:
        reply = _string(data["reply"], f"{where}.reply", allow_empty=True)
    if "reply_file" in data:
        reply_path = _resolve_path(
            base_dir, _string(data["reply_file"], f"{where}.reply_file")
        )
        try:
            reply = reply_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(
                f"{where}.reply_file cannot be read ({reply_path}): {exc}"
            ) from exc

    delay_ms = None
    if "delay_ms" in data:
        delay_ms = _int(data["delay_ms"], f"{where}.delay_ms", minimum=0)
    chunk_delay_ms = None
    if "chunk_delay_ms" in data:
        chunk_delay_ms = _int(
            data["chunk_delay_ms"], f"{where}.chunk_delay_ms", minimum=0
        )
    chunk_size = None
    if "chunk_size" in data:
        chunk_size = _int(
            data["chunk_size"], f"{where}.chunk_size", minimum=1
        )
    chunks = None
    if "chunks" in data:
        chunks = _chunks(data["chunks"], f"{where}.chunks")
    usage = None
    if "usage" in data:
        usage = _usage(data["usage"], f"{where}.usage")
    error = None
    if "error" in data:
        error = _error(data["error"], f"{where}.error")

    return Rule(
        name=name,
        match_model=match_model,
        message_contains=message_contains,
        message_regex=message_regex,
        reply=reply,
        delay_ms=delay_ms,
        chunk_delay_ms=chunk_delay_ms,
        chunk_size=chunk_size,
        chunks=chunks,
        usage=usage,
        error=error,
    )


def _error(value: Any, where: str) -> MockError:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a JSON object")
    _check_keys(value, _ALLOWED_ERROR_KEYS, where)
    return MockError(
        status=_int(
            value.get("status", 500), f"{where}.status", 400, 599
        ),
        message=_string(
            value.get("message", "Mock server error"),
            f"{where}.message",
            allow_empty=True,
        ),
        type=_string(
            value.get("type", "server_error"), f"{where}.type"
        ),
        code=(
            None
            if value.get("code") is None
            else _string(value["code"], f"{where}.code")
        ),
        retry_after=(
            None
            if value.get("retry_after") is None
            else _int(
                value["retry_after"],
                f"{where}.retry_after",
                minimum=0,
            )
        ),
    )


def _usage(value: Any, where: str) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a JSON object")
    _check_keys(value, _ALLOWED_USAGE_KEYS, where)
    return {
        key: _int(value[key], f"{where}.{key}", minimum=0)
        for key in value
    }


def _chunks(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty JSON array")
    chunks: list[str] = []
    for index, item in enumerate(value, start=1):
        text = _string(item, f"{where}[{index}]", allow_empty=False)
        chunks.append(text)
    return chunks


def _validate_rule(rule: Rule, where: str) -> None:
    if not isinstance(rule, Rule):
        raise ConfigError(f"{where} must be a Rule instance")
    _validate_string(rule.name, f"{where}.name")
    for field_name in ("match_model", "message_contains", "message_regex"):
        value = getattr(rule, field_name)
        if value is not None:
            _validate_string(value, f"{where}.{field_name}")
    if rule.message_regex is not None:
        try:
            re.compile(rule.message_regex)
        except re.error as exc:
            raise ConfigError(
                f"{where}.message_regex is not a valid regex: {exc}"
            ) from exc
    if rule.reply is not None and not isinstance(rule.reply, str):
        raise ConfigError(f"{where}.reply must be a string")
    for field_name in ("delay_ms", "chunk_delay_ms"):
        value = getattr(rule, field_name)
        if value is not None:
            _validate_int(value, f"{where}.{field_name}", minimum=0)
    if rule.chunk_size is not None:
        _validate_int(rule.chunk_size, f"{where}.chunk_size", minimum=1)
    if rule.chunks is not None:
        _validate_chunks(rule.chunks, f"{where}.chunks")
    if rule.usage is not None:
        _validate_usage(rule.usage, f"{where}.usage")
    if rule.error is not None:
        _validate_error(rule.error, f"{where}.error")


def _validate_error(error: MockError, where: str) -> None:
    if not isinstance(error, MockError):
        raise ConfigError(f"{where} must be a MockError instance")
    _validate_int(error.status, f"{where}.status", 400, 599)
    _validate_string(error.message, f"{where}.message", allow_empty=True)
    _validate_string(error.type, f"{where}.type")
    if error.code is not None:
        _validate_string(error.code, f"{where}.code")
    if error.retry_after is not None:
        _validate_int(error.retry_after, f"{where}.retry_after", minimum=0)


def _validate_usage(usage: dict[str, int], where: str) -> None:
    if not isinstance(usage, dict):
        raise ConfigError(f"{where} must be an object of token counts")
    unknown = sorted(set(usage) - _ALLOWED_USAGE_KEYS)
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s): {', '.join(unknown)}"
        )
    for key, value in usage.items():
        _validate_int(value, f"{where}.{key}", minimum=0)


def _validate_chunks(chunks: list[str], where: str) -> None:
    if not isinstance(chunks, list) or not chunks:
        raise ConfigError(f"{where} must be a non-empty list")
    for index, chunk in enumerate(chunks, start=1):
        _validate_string(chunk, f"{where}[{index}]")


def _validate_host(host: str, where: str) -> None:
    _validate_string(host, where)
    if host not in LOOPBACK_HOSTS:
        allowed = ", ".join(sorted(LOOPBACK_HOSTS))
        raise ConfigError(
            f"{where} must be a loopback address ({allowed}); "
            f"refusing to bind {host!r}"
        )


def _validate_int(
    value: Any, where: str, minimum: int | None = None, maximum: int | None = None
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{where} must be <= {maximum}")


def _validate_string(value: Any, where: str, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")
    if not allow_empty and not value:
        raise ConfigError(f"{where} must not be empty")


def _validate_string_list(
    value: Any, where: str, allow_empty: bool
) -> None:
    if not isinstance(value, list) or (not allow_empty and not value):
        suffix = "" if allow_empty else "non-empty "
        raise ConfigError(f"{where} must be a {suffix}JSON array")
    for index, item in enumerate(value, start=1):
        _validate_string(item, f"{where}[{index}]")


def _string(value: Any, where: str, allow_empty: bool = False) -> str:
    _validate_string(value, where, allow_empty)
    return value


def _string_list(value: Any, where: str, allow_empty: bool) -> list[str]:
    _validate_string_list(value, where, allow_empty)
    return list(value)


def _int(
    value: Any, where: str, minimum: int | None = None, maximum: int | None = None
) -> int:
    _validate_int(value, where, minimum, maximum)
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be true or false")
    return value


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _check_keys(data: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s): {', '.join(unknown)}")
