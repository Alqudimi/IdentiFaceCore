"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for the security module: API-key authentication and rate limiting.
"""

import unittest
import sys
import os
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from security import APIKeyAuth, RateLimiter


class TestAPIKeyAuth(unittest.TestCase):
    """Test cases for API key authentication."""

    def test_auth_disabled_when_no_key(self):
        """Without a configured key, everything is allowed."""
        auth = APIKeyAuth(None)
        self.assertFalse(auth.enabled)
        ok, reason = auth.is_authenticated({}, "/face/register")
        self.assertTrue(ok)
        self.assertEqual(reason, "auth-disabled")

    def test_valid_key_header(self):
        auth = APIKeyAuth("secret123")
        ok, reason = auth.is_authenticated(
            {"X-API-Key": "secret123"}, "/face/register")
        self.assertTrue(ok)
        self.assertEqual(reason, "authenticated")

    def test_valid_bearer_token(self):
        auth = APIKeyAuth("secret123")
        ok, _ = auth.is_authenticated(
            {"Authorization": "Bearer secret123"}, "/face/register")
        self.assertTrue(ok)

    def test_invalid_key_rejected(self):
        auth = APIKeyAuth("secret123")
        ok, reason = auth.is_authenticated(
            {"X-API-Key": "wrong"}, "/face/register")
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid-api-key")

    def test_missing_key_rejected(self):
        auth = APIKeyAuth("secret123")
        ok, reason = auth.is_authenticated({}, "/face/register")
        self.assertFalse(ok)
        self.assertEqual(reason, "missing-api-key")

    def test_health_is_public(self):
        """/health must never require authentication (probes depend on it)."""
        auth = APIKeyAuth("secret123")
        ok, reason = auth.is_authenticated({}, "/health")
        self.assertTrue(ok)
        self.assertEqual(reason, "public-path")

    def test_case_insensitive_bearer(self):
        auth = APIKeyAuth("secret123")
        ok, _ = auth.is_authenticated(
            {"Authorization": "bearer secret123"}, "/face/register")
        self.assertTrue(ok)

    def test_key_not_stored_in_plaintext(self):
        """Only a SHA-256 digest of the key may be stored."""
        auth = APIKeyAuth("secret123")
        self.assertIsNone(getattr(auth, "_key", None))
        self.assertTrue(auth._key_hash)
        self.assertNotIn("secret123", auth._key_hash)


class TestRateLimiter(unittest.TestCase):
    """Test cases for the sliding-window rate limiter."""

    def test_allows_under_limit(self):
        limiter = RateLimiter(limit=5, window_seconds=60)
        for _ in range(5):
            allowed, retry = limiter.is_allowed("client-a")
            self.assertTrue(allowed)
            self.assertEqual(retry, 0.0)

    def test_blocks_over_limit(self):
        limiter = RateLimiter(limit=3, window_seconds=60)
        for _ in range(3):
            limiter.is_allowed("client-b")
        allowed, retry = limiter.is_allowed("client-b")
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry, 0.0)

    def test_clients_are_isolated(self):
        """One client hitting the limit must not affect another."""
        limiter = RateLimiter(limit=2, window_seconds=60)
        limiter.is_allowed("x")
        limiter.is_allowed("x")
        allowed, _ = limiter.is_allowed("y")
        self.assertTrue(allowed)

    def test_window_recovery(self):
        """After the window passes, the client is allowed again."""
        limiter = RateLimiter(limit=1, window_seconds=60)
        allowed, _ = limiter.is_allowed("z")
        self.assertTrue(allowed)
        allowed, _ = limiter.is_allowed("z")
        self.assertFalse(allowed)
        # Simulate window expiry by rewinding the recorded timestamps
        with limiter._lock:
            limiter._hits["z"] = deque(
                [t - limiter.window_seconds - 1 for t in limiter._hits["z"]])
        allowed, _ = limiter.is_allowed("z")
        self.assertTrue(allowed)

    def test_cleanup_removes_stale_buckets(self):
        limiter = RateLimiter(limit=5, window_seconds=60)
        limiter.is_allowed("old-client")
        limiter.cleanup()
        # Nothing stale yet (recent hit), bucket must survive
        self.assertIn("old-client", limiter._hits)


if __name__ == '__main__':
    unittest.main()
