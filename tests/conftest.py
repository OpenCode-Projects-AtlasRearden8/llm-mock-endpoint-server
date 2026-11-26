from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest

from llm_mock import Config, MockHTTPServer, create_server


@dataclass
class RunningMock:
    server: MockHTTPServer
    thread: threading.Thread
    base_url: str

    def url(self, path: str) -> str:
        return self.base_url + path

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def run_mock():
    running: list[RunningMock] = []

    def _run(config: Config) -> RunningMock:
        config.port = 0
        config.quiet = True
        server = create_server(config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address[0], server.server_address[1]
        host_text = f"[{host}]" if ":" in str(host) else str(host)
        instance = RunningMock(
            server=server,
            thread=thread,
            base_url=f"http://{host_text}:{port}",
        )
        running.append(instance)
        return instance

    yield _run

    for instance in running:
        instance.close()
