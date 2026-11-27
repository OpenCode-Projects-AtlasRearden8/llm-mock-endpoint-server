from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_mock import Config, ConfigError, create_server, load_config
from llm_mock.cli import main


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_load_config_resolves_relative_paths_and_fixtures(tmp_path):
    fixtures = tmp_path / "fixtures"
    replies = fixtures / "replies"
    replies.mkdir(parents=True)
    (fixtures / "from_file.json").write_text(
        json.dumps(
            {
                "name": "file-reply",
                "match": {"message_contains": "file"},
                "reply_file": "replies/answer.txt",
            }
        ),
        encoding="utf-8",
    )
    (replies / "answer.txt").write_text("loaded from a fixture file\n", encoding="utf-8")
    (tmp_path / "default.txt").write_text("loaded from config dir", encoding="utf-8")
    config_path = tmp_path / "config.json"
    write_json(
        config_path,
        {
            "fixtures_dir": "fixtures",
            "log_file": "logs/requests.jsonl",
            "rules": [
                {
                    "name": "config-file-reply",
                    "match": {"message_contains": "default"},
                    "reply_file": "default.txt",
                }
            ],
        },
    )

    config = load_config(config_path)

    assert Path(config.log_file or "").is_absolute()
    assert config.log_file == str((tmp_path / "logs" / "requests.jsonl").resolve())
    assert config.fixtures_dir == str(fixtures.resolve())
    assert len(config.fixture_rules) == 1
    fixture_rule = config.fixture_rules[0]
    assert fixture_rule.name == "file-reply"
    assert fixture_rule.reply == "loaded from a fixture file\n"
    assert config.rules[0].reply == "loaded from config dir"


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    write_json(path, {"port": 9000, "bogus": True})
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_reply_and_reply_file_together_are_rejected(tmp_path):
    (tmp_path / "reply.txt").write_text("hello", encoding="utf-8")
    path = tmp_path / "config.json"
    write_json(
        path,
        {
            "rules": [
                {
                    "reply": "inline",
                    "reply_file": "reply.txt",
                }
            ]
        },
    )
    with pytest.raises(ConfigError, match="not both"):
        load_config(path)


def test_invalid_regex_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    write_json(
        path,
        {"rules": [{"match": {"message_regex": "("}, "reply": "x"}]},
    )
    with pytest.raises(ConfigError, match="not a valid regex"):
        load_config(path)


def test_invalid_usage_key_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    write_json(path, {"usage": {"prompt_tokens": 1, "bogus_tokens": 2}})
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_non_loopback_host_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    write_json(path, {"host": "0.0.0.0"})
    with pytest.raises(ConfigError, match="loopback"):
        load_config(path)

    with pytest.raises(ConfigError, match="loopback"):
        Config(host="192.168.1.10").validate()

    with pytest.raises(ConfigError, match="loopback"):
        create_server(Config(host="0.0.0.0"))


def test_missing_fixtures_directory_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    write_json(path, {"fixtures_dir": "does-not-exist"})
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(path)


def test_cli_refuses_non_loopback_host(capsys):
    exit_code = main(["--host", "0.0.0.0"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "loopback" in captured.err
