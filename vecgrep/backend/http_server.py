"""Run private and public ingress with one lifespan and OAuth token store."""
from __future__ import annotations

import asyncio
import contextlib
import os
import socket

import uvicorn
from uvicorn.supervisors.multiprocess import Multiprocess as _UvicornMultiprocess
from uvicorn.supervisors.multiprocess import Process as _UvicornWorkerProcess


class _Server(uvicorn.Server):
    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # Uvicorn waits for connections before ASGI lifespan teardown. A
        # subscriptions/listen POST otherwise keeps both waiting forever.
        lifespan = getattr(self, "lifespan", None)
        state = getattr(lifespan, "state", None)
        close = state.get("close_subscriptions") if isinstance(state, dict) else None
        if close is None:
            await super().shutdown(sockets)
            return

        loop = asyncio.get_running_loop()

        def drain() -> None:
            nonlocal timer
            close()
            # An accepted request may still be reading its body or checking
            # authorization when shutdown begins. Cover late registrations too.
            timer = loop.call_later(0.25, drain)

        # Schedule on the serving loop. Even a callback failure must not
        # prevent Uvicorn from closing sockets and finishing other work.
        timer = loop.call_soon(drain)
        try:
            await super().shutdown(sockets)
        finally:
            timer.cancel()


class _WorkerProcess(_UvicornWorkerProcess):
    """Worker subprocess that runs `_Server` so multi-worker shutdown drains subscriptions."""

    @property
    def server(self) -> uvicorn.Server:
        if self._server is None:
            self._server = _Server(config=self.config)
        return self._server


class _Multiprocess(_UvicornMultiprocess):
    """Uvicorn multiprocess supervisor that spawns `_WorkerProcess` children."""

    def init_processes(self) -> None:
        for _ in range(self.processes_num):
            process = _WorkerProcess(self.config, self.sockets)
            process.start()
            self.processes.append(process)

    def restart_all(self) -> None:
        for idx, old_process in enumerate(self.processes):
            if self.should_exit.is_set():
                return
            new_process = _WorkerProcess(self.config, self.sockets)
            new_process.start()
            if not new_process.wait_until_ready(
                self.config.timeout_worker_healthcheck, self.should_exit
            ):
                new_process.kill()
                new_process.join()
                return
            old_process.terminate()
            old_process.join()
            self.processes[idx] = new_process

    def keep_subprocess_alive(self) -> None:
        if self.should_exit.is_set():
            return
        from uvicorn.config import STARTUP_FAILURE

        for idx, process in enumerate(self.processes):
            if process.is_alive(timeout=self.config.timeout_worker_healthcheck):
                continue
            process.kill()
            process.join()
            if process.exitcode == STARTUP_FAILURE:
                self.should_exit.set()
                return
            if self.should_exit.is_set():
                return
            process = _WorkerProcess(self.config, self.sockets)
            process.start()
            self.processes[idx] = process

    def handle_ttin(self) -> None:
        self.processes_num += 1
        process = _WorkerProcess(self.config, self.sockets)
        process.start()
        self.processes.append(process)


def serve_http(
    *,
    host: str,
    port: int,
    public_port: int | None,
    reload: bool,
    access_log: bool = False,
) -> None:
    if port == public_port:
        raise ValueError("OAuth public and private listeners must use different ports")
    # CLI --port must agree with the socket classification in the app, also
    # after a reload child imports it in a fresh interpreter.
    os.environ["VECGREP_API_PORT"] = str(port)
    from .config import reset_settings

    settings = reset_settings()
    if public_port is not None:
        if not settings.oauth_enabled:
            raise ValueError("Public ingress requires OAuth")
        from ..mcp.server import _require_mcp

        _require_mcp()
    # Keep the long-running index client's existing 15 minute keep-alive.
    config = uvicorn.Config("vecgrep.backend.main:app", host=host, port=port,
                            reload=reload, timeout_keep_alive=900,
                            access_log=access_log)
    server = _Server(config)
    # Bind both before serving either. A failed bind must not leave a partially
    # initialized deployment; ExitStack also closes sockets on reload/shutdown.
    with contextlib.ExitStack() as stack:
        sockets = [stack.enter_context(config.bind_socket())]
        if public_port is not None:
            public_config = uvicorn.Config("vecgrep.backend.main:app", host="127.0.0.1",
                                           port=public_port, access_log=access_log)
            sockets.append(stack.enter_context(public_config.bind_socket()))
        if config.should_reload:
            from uvicorn.supervisors import ChangeReload

            ChangeReload(config, target=server.run, sockets=sockets).run()
        elif public_port is None and config.workers > 1:
            _Multiprocess(config, sockets=sockets).run()
        else:
            server.run(sockets=sockets)
            if not server.started:
                raise RuntimeError("vecgrep HTTP startup failed")
