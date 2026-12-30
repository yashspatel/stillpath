"""Run the slow ends of the pipeline, reading and writing, beside the main thread."""
from __future__ import annotations

import queue
import threading
from typing import Callable, Iterable, Iterator

_END = object()


def read_ahead(items: Iterable, depth: int = 4) -> Iterator:
    """Yield `items`, produced by another thread. At most `depth` wait in memory."""
    waiting: queue.Queue = queue.Queue(depth)
    stopped = threading.Event()

    def put(x) -> bool:
        while not stopped.is_set():
            try:
                waiting.put(x, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work() -> None:
        try:
            for x in items:
                if not put((x, None)):
                    return
            put((_END, None))
        except BaseException as e:  # handed to the consumer
            put((_END, e))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            x, error = waiting.get()
            if error:
                raise error
            if x is _END:
                return
            yield x
    finally:
        stopped.set()
        thread.join()


class WriteBehind:
    """Call `write(*args)` on another thread, in order. Errors surface in the caller."""

    def __init__(self, write: Callable, depth: int = 4):
        self._write = write
        self._waiting: queue.Queue = queue.Queue(depth)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while (args := self._waiting.get()) is not _END:
            if self._error is None:  # after an error, only empty the queue
                try:
                    self._write(*args)
                except BaseException as e:
                    self._error = e

    def __call__(self, *args) -> None:
        if self._error:
            raise self._error
        self._waiting.put(args)

    def __enter__(self) -> "WriteBehind":
        return self

    def __exit__(self, kind, *_) -> None:
        self._waiting.put(_END)
        self._thread.join()
        if self._error and kind is None:
            raise self._error
