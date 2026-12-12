"""Stop a single query, including a blocking read from its own HTTP connection."""

import socket
from contextlib import suppress
from threading import Event, Lock


class Stopped(Exception):
    pass


class QueryStop:
    def __init__(self):
        self._done = Event()
        self._lock = Lock()
        self._socket = None

    def check(self):
        if self._done.is_set():
            raise Stopped

    def _interrupt(self):
        if self._socket is not None:
            with suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)

    def cancel(self):
        with self._lock:
            self._done.set()
            self._interrupt()

    def trace(self, event, info):
        # HTTPX exposes the connection via httpcore's trace extension even
        # before response headers arrive. Each generation owns its client.
        if event.endswith((".connect_tcp.complete", ".start_tls.complete")):
            with self._lock:
                self._socket = info["return_value"].get_extra_info("socket")
                if self._done.is_set():
                    self._interrupt()


def extensions(stop: QueryStop | None):
    if stop is None:
        return {}
    stop.check()
    return {"trace": stop.trace}
