"""Slows password guessing without letting a stranger lock someone else out.

Wrong passwords are counted per username from one address, so guessing at `admin` from elsewhere does not stop
the real administrator signing in, and per address, so one address cannot try many accounts.
State lives in RAM like the other per-process chat state; a restart simply clears it.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

MAX_FAILURES = 8
MAX_ADDRESS_FAILURES = 30
WINDOW_SECONDS = 15 * 60
MAX_TRACKED_KEYS = 10_000


class LoginThrottle:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._accounts: dict[tuple[str, str], deque[float]] = {}
        self._addresses: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _username(username: str) -> str:
        return username.strip().casefold()

    def _wait(self, store: dict, key, limit: int, now: float) -> int:
        failures = store.get(key)
        while failures and now - failures[0] >= WINDOW_SECONDS:
            failures.popleft()
        if failures is not None and not failures:
            del store[key]
            return 0
        if failures is None or len(failures) < limit:
            return 0
        return max(1, math.ceil(WINDOW_SECONDS - (now - failures[0])))

    def retry_after(self, username: str, address: str = "") -> int:
        """Seconds this attempt must wait, 0 when it may try now."""
        with self._lock:
            now = self._clock()
            return max(self._wait(self._accounts, (address, self._username(username)), MAX_FAILURES, now),
                       self._wait(self._addresses, address, MAX_ADDRESS_FAILURES, now))

    @staticmethod
    def _record(store: dict, key, limit: int, now: float) -> None:
        if key not in store and len(store) >= MAX_TRACKED_KEYS:
            # Random usernames must not grow memory without bound: forget the stalest entry.
            del store[min(store, key=lambda item: store[item][-1])]
        store.setdefault(key, deque(maxlen=limit)).append(now)

    def record_failure(self, username: str, address: str = "") -> None:
        with self._lock:
            now = self._clock()
            self._record(self._accounts, (address, self._username(username)), MAX_FAILURES, now)
            self._record(self._addresses, address, MAX_ADDRESS_FAILURES, now)

    def clear(self, username: str | None = None, address: str | None = None) -> None:
        """A correct sign-in clears that account's count only: the address count keeps limiting guesses at others."""
        with self._lock:
            if username is None:
                self._accounts.clear()
                self._addresses.clear()
                return
            name = self._username(username)
            for key in [key for key in self._accounts if key[1] == name and address in (None, key[0])]:
                del self._accounts[key]


login_throttle = LoginThrottle()
