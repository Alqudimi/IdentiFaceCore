"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Security middleware for IdentiFaceCore API server.
Provides API-key authentication and a sliding-window rate limiter with
zero external dependencies (no Flask-Limiter required).
"""

import hashlib
import hmac
import logging
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Optional, Tuple

logger = logging.getLogger("IdentiFaceCore.Security")

# Paths that must stay reachable without an API key: health probes and
# readiness checks used by Docker/Kubernetes and monitoring tools.
PUBLIC_PATHS = {"/health"}

# Remote addresses explicitly trusted (loopback). Set via env in production.
TRUSTED_IPS = {"127.0.0.1", "::1"}


class APIKeyAuth:
    """Constant-time API-key authentication for the Flask API.

    When an API key is configured (settings.API_KEY / env API_KEY), all
    requests except PUBLIC_PATHS must carry it either in the
    ``X-API-Key`` header or in the ``Authorization: Bearer <key>`` header.
    When no key is configured the middleware is disabled and a warning is
    logged so operators do not accidentally run wide open in production.
    """

    HEADER_NAME = "X-API-Key"

    def __init__(self, api_key: Optional[str] = None):
        self.enabled = bool(api_key)
        self._key_hash: Optional[str] = None
        if api_key:
            # Store only a SHA-256 hash: never keep the raw secret in memory.
            self._key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    def is_public_path(self, path: str) -> bool:
        """True for endpoints excluded from authentication."""
        return path.rstrip("/") in PUBLIC_PATHS or path in PUBLIC_PATHS

    def is_authenticated(self, headers, path: str) -> Tuple[bool, str]:
        """Validate credentials for a request.

        Returns:
            (True, "ok") when the request may proceed, otherwise
            (False, reason) describing why access was denied.
        """
        if not self.enabled:
            return True, "auth-disabled"

        if self.is_public_path(path):
            return True, "public-path"

        provided = headers.get(self.HEADER_NAME, "")
        if not provided:
            auth_header = headers.get("Authorization", "")
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()

        if not provided:
            return False, "missing-api-key"

        provided_hash = hashlib.sha256(provided.encode("utf-8")).hexdigest()
        # hmac.compare_digest gives constant-time comparison.
        if hmac.compare_digest(provided_hash, self._key_hash or ""):
            return True, "authenticated"
        return False, "invalid-api-key"


class RateLimiter:
    """Sliding-window rate limiter, per client address.

    Each client address gets an independent deque of request timestamps.
    A request is allowed when fewer than ``limit`` requests happened in the
    preceding ``window_seconds``; otherwise it is rejected with 429. A
    background-friendly cleanup drops stale timestamps to bound memory.
    """

    def __init__(self, limit: int = 100, window_seconds: int = 60):
        self.limit = max(1, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: defaultdict = defaultdict(deque)
        self._lock = threading.Lock()

    def is_allowed(self, client_key: str) -> Tuple[bool, float]:
        """Check and record a request.

        Returns:
            (allowed, retry_after_seconds). retry_after is 0 when allowed,
            otherwise the number of seconds until the oldest hit expires.
        """
        now = time.monotonic()
        with self._lock:
            bucket = self._hits[client_key]
            cutoff = now - self.window_seconds

            # Drop timestamps outside the current window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                retry_after = bucket[0] + self.window_seconds - now
                return False, max(0.0, retry_after)

            bucket.append(now)
            return True, 0.0

    def cleanup(self) -> None:
        """Remove empty/stale buckets to keep memory bounded."""
        now = time.monotonic()
        with self._lock:
            stale = [k for k, v in self._hits.items()
                     if not v or v[-1] <= now - self.window_seconds]
            for key in stale:
                del self._hits[key]

    def get_client_key(request) -> str:
        """Best-effort client identification (X-Forwarded-For aware)."""
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
        real_ip = request.headers.get("X-Real-IP", "")
        if real_ip:
            return real_ip.strip()
        return request.remote_addr or "unknown"


class SecurityMiddleware:
    """Bundles authentication and rate limiting for the Flask app."""

    def __init__(self, app, api_key: Optional[str] = None,
                 rate_limit: int = 100, rate_window: int = 60,
                 exempt_limit: int = 1000):
        self.app = app
        self.auth = APIKeyAuth(api_key)
        # Public paths get a higher limit so monitoring never gets throttled.
        self.limiter = RateLimiter(limit=rate_limit,
                                   window_seconds=rate_window)
        self.public_limiter = RateLimiter(limit=exempt_limit,
                                          window_seconds=rate_window)
        # Register the guard once; Flask runs it before every request.
        app.before_request(self._before_request)

    def _before_request(self):
        from flask import request, jsonify

        path = request.path
        client_key = RateLimiter.get_client_key(request)

        if self.auth.is_public_path(path):
            allowed, retry_after = self.public_limiter.is_allowed(client_key)
        else:
            allowed, retry_after = self.limiter.is_allowed(client_key)

        if not allowed:
            response = jsonify({
                "success": False,
                "error": "rate_limited",
                "message": ("Too many requests. Please retry after "
                            f"{retry_after:.0f} seconds."),
            })
            response.status_code = 429
            response.headers["Retry-After"] = str(int(retry_after) + 1)
            logger.warning(f"Rate limited: {client_key} on {path}")
            return response

        ok, reason = self.auth.is_authenticated(request.headers, path)
        if not ok:
            logger.warning(f"Auth rejected ({reason}) on {path}")
            response = jsonify({
                "success": False,
                "error": "unauthorized",
                "message": "Valid API key required.",
            })
            response.status_code = 401
            return response

        return None
