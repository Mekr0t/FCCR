"""Abuse protection of the public demo: per-client rate limit, global concurrency cap, security headers.

Everything is in memory and per process (one uvicorn worker). Limits are approximate: a restart of the
Space resets them, and the client key is only as trustworthy as the proxy in front. Neither query text
nor IP addresses are ever logged; client keys are kept only as short salted hashes inside the limiter.

Environment (read when the app is created):
  DEMO_MAX_CONCURRENT  searches running at the same time (default 2)
  DEMO_MAX_QUEUE       searches allowed to wait for a free slot (default 8); more -> 503 + Retry-After
  DEMO_RATE_PER_MIN    requests per client per 60 s to /api/search (default 20); more -> 429 + Retry-After
  DEMO_TRUST_PROXY     "1": client = right-most X-Forwarded-For entry (the one the trusted proxy appended)
                       otherwise: the TCP peer (request.client.host)
"""

from __future__ import annotations

import hashlib
import math
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from fastapi import HTTPException, Request

QUEUE_TIMEOUT_S = 30.0  # a queued search that gets no slot within this time is answered with 503

# HF embeds Spaces in an iframe on huggingface.co, so X-Frame-Options: DENY would blank the page there.
# frame-ancestors is the modern replacement and lets us name the allowed embedders explicitly.
# style-src-attr: React sets inline style attributes (score bars). No inline <script> is allowed.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'self' https://huggingface.co https://*.hf.space"
)
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": CSP,
}


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


@dataclass
class GuardConfig:
    max_concurrent: int = 2
    max_queue: int = 8
    rate_per_min: int = 20
    trust_proxy: bool = False

    @classmethod
    def from_env(cls) -> "GuardConfig":
        return cls(
            max_concurrent=_env_int("DEMO_MAX_CONCURRENT", 2, minimum=1),
            max_queue=_env_int("DEMO_MAX_QUEUE", 8),
            rate_per_min=_env_int("DEMO_RATE_PER_MIN", 20, minimum=1),
            trust_proxy=os.environ.get("DEMO_TRUST_PROXY", "") == "1",
        )


class RateLimiter:
    """Sliding-window log per client; memory bounded by max_keys (stale keys evicted, then oldest)."""

    def __init__(self, limit: int, window: float = 60.0, max_keys: int = 10_000, clock=time.monotonic):
        self.limit, self.window, self.max_keys, self.clock = limit, window, max_keys, clock
        self._hits: "OrderedDict[bytes, deque]" = OrderedDict()  # least recently used first
        self._salt = secrets.token_bytes(16)
        self._lock = threading.Lock()

    def _key(self, client: str) -> bytes:
        return hashlib.blake2b(client.encode("utf-8", "replace"), key=self._salt, digest_size=8).digest()

    def check(self, client: str):
        """Returns None if allowed (and records the hit), else the number of seconds to wait."""
        now, k = self.clock(), self._key(client)
        with self._lock:
            q = self._hits.get(k)
            if q is None:
                if len(self._hits) >= self.max_keys:
                    self._evict(now)
                q = self._hits[k] = deque()
            else:
                self._hits.move_to_end(k)
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, math.ceil(q[0] + self.window - now))
            q.append(now)
            return None

    def _evict(self, now):
        for key in [key for key, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[key]
        while len(self._hits) >= self.max_keys:
            self._hits.popitem(last=False)

    def __len__(self):
        return len(self._hits)


class ConcurrencyGate:
    """At most `max_concurrent` holders; at most `max_queue` callers waiting for a slot."""

    def __init__(self, max_concurrent: int, max_queue: int, timeout: float = QUEUE_TIMEOUT_S):
        self._sem = threading.Semaphore(max_concurrent)
        self.max_queue, self.timeout = max_queue, timeout
        self._waiting = 0
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        if self._sem.acquire(blocking=False):
            return True
        with self._lock:
            if self._waiting >= self.max_queue:
                return False
            self._waiting += 1
        try:
            return self._sem.acquire(timeout=self.timeout)
        finally:
            with self._lock:
                self._waiting -= 1

    def release(self):
        self._sem.release()


def client_key(request: Request, trust_proxy: bool) -> str:
    """Right-most X-Forwarded-For entry (appended by our own proxy; earlier ones are client-controlled)."""
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.client.host if request.client else "unknown"


class Guard:
    def __init__(self, config: GuardConfig):
        self.config = config
        self.limiter = RateLimiter(config.rate_per_min)
        self.gate = ConcurrencyGate(config.max_concurrent, config.max_queue)

    def check_rate(self, request: Request):
        wait = self.limiter.check(client_key(request, self.config.trust_proxy))
        if wait is not None:
            raise HTTPException(status_code=429, detail="Too many requests, try again later.",
                                headers={"Retry-After": str(wait)})

    def enter(self):
        if not self.gate.acquire():
            raise HTTPException(status_code=503, detail="Server is busy, try again shortly.",
                                headers={"Retry-After": "5"})
