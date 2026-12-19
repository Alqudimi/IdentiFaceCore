"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Integration tests for the full REST API using the offline HaarFace
backend and the local vector store. Runs entirely offline via Flask's
test client — no server, no external services.
"""

import base64
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from config import Config


def make_synthetic_face_image(variant: int = 0) -> np.ndarray:
    """Crude face-like image; variant shifts gray levels."""
    img = np.full((400, 400, 3), 80 + variant * 25, dtype=np.uint8)
    cv2.ellipse(img, (200, 200), (90, 120), 0, 0, 360,
                (200, 190, 180), -1)
    cv2.circle(img, (160, 170), 14, (30, 30, 30), -1)
    cv2.circle(img, (240, 170), 14, (30, 30, 30), -1)
    cv2.ellipse(img, (200, 260), (45, 22), 0, 0, 180, (40, 40, 40), -1)
    return img


def image_to_b64(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode('.jpg', image)
    assert ok
    return base64.b64encode(buffer).decode('utf-8')


class TestAPIEndpoints(unittest.TestCase):
    """End-to-end API tests on the offline stack."""

    @classmethod
    def setUpClass(cls):
        """Configure the offline stack before importing the app."""
        os.environ["FACE_RECOGNITION_LIBRARY"] = "HaarFace"
        os.environ["VECTOR_STORE_BACKEND"] = "local"
        cls.tmpdir = tempfile.TemporaryDirectory()
        os.environ["LOCAL_DB_PATH"] = os.path.join(
            cls.tmpdir.name, "api_test.db")
        os.environ["LOG_FILE"] = os.path.join(cls.tmpdir.name, "test.log")
        os.environ["API_KEY"] = "test-secret-key"
        os.environ["RATE_LIMIT_REQUESTS"] = "1000"
        os.environ["RATE_LIMIT_WINDOW"] = "60"

        import importlib
        import config
        importlib.reload(config)
        import app as app_module
        importlib.reload(app_module)
        cls.app_module = app_module

        assert app_module.initialize_system(), "system init failed"
        cls.client = app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'app_module') and cls.app_module.vector_store:
            cls.app_module.vector_store.disconnect()
        cls.tmpdir.cleanup()

    def auth_headers(self):
        return {"X-API-Key": "test-secret-key",
                "Content-Type": "application/json"}

    # -------------------------------------------------- health & system
    def test_01_health_public_without_key(self):
        """/health must work without an API key."""
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("backend", data)

    def test_02_health_not_rate_limited_hard(self):
        """A few consecutive health probes stay allowed."""
        for _ in range(5):
            response = self.client.get('/health')
            self.assertEqual(response.status_code, 200)

    def test_03_requires_auth(self):
        """Protected endpoints reject requests without a key."""
        response = self.client.get('/face/count')
        self.assertEqual(response.status_code, 401)

    def test_04_wrong_key_rejected(self):
        response = self.client.get(
            '/face/count', headers={"X-API-Key": "nope"})
        self.assertEqual(response.status_code, 401)

    def test_05_bearer_token_accepted(self):
        response = self.client.get(
            '/face/count',
            headers={"Authorization": "Bearer test-secret-key"})
        self.assertEqual(response.status_code, 200)

    # -------------------------------------------------- system info
    def test_06_system_stats(self):
        response = self.client.get('/system/stats',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["face_recognition_library"], "HaarFace")
        self.assertEqual(data["storage_backend"], "local")
        self.assertTrue(data["authentication_enabled"])

    def test_07_system_config_redacts_secret(self):
        """/system/config must never expose the API key itself."""
        response = self.client.get('/system/config',
                                    headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        raw = response.get_data(as_text=True)
        self.assertNotIn("test-secret-key", raw)
        data = response.get_json()["config"]
        self.assertTrue(data["api_key_configured"])

    def test_08_metrics_endpoint(self):
        response = self.client.get('/metrics',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        self.assertIn("identifacecore_registered_faces",
                      response.get_data(as_text=True))

    # -------------------------------------------------- face CRUD
    def test_09_register_face(self):
        payload = {
            "image_data": image_to_b64(make_synthetic_face_image()),
            "metadata": {"name": "Test Person", "role": "user"},
        }
        response = self.client.post('/face/register',
                                    data=json.dumps(payload),
                                    headers=self.auth_headers())
        self.assertIn(response.status_code, (200, 201))
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("embedding_id", data)
        TestAPIEndpoints.registered_id = data["embedding_id"]

    def test_10_register_rejects_invalid_base64(self):
        response = self.client.post(
            '/face/register',
            data=json.dumps({"image_data": "!!!not-base64!!!"}),
            headers=self.auth_headers())
        self.assertIn(response.status_code, (400, 500))

    def test_11_register_rejects_missing_body(self):
        response = self.client.post('/face/register',
                                    headers=self.auth_headers())
        self.assertIn(response.status_code, (400, 415))

    def test_12_recognize_returns_matches(self):
        payload = {
            "image_data": image_to_b64(make_synthetic_face_image()),
            "top_k": 3,
        }
        response = self.client.post('/face/recognize',
                                    data=json.dumps(payload),
                                    headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIsInstance(data["matches"], list)

    def test_13_get_face_by_id(self):
        face_id = getattr(TestAPIEndpoints, "registered_id", None)
        if not face_id:
            self.skipTest("no face registered (synthetic detection off)")
        response = self.client.get(f'/face/{face_id}',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["embedding_id"], face_id)
        self.assertEqual(len(data["embedding"]), 512)

    def test_14_get_face_404(self):
        response = self.client.get('/face/does-not-exist',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 404)

    def test_15_count_faces(self):
        response = self.client.get('/face/count',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertGreaterEqual(data["count"], 0)

    def test_16_list_faces(self):
        response = self.client.get('/face/list?limit=5&offset=0',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("items", data)
        self.assertIn("total", data)
        self.assertLessEqual(len(data["items"]), 5)

    def test_17_delete_face(self):
        face_id = getattr(TestAPIEndpoints, "registered_id", None)
        if not face_id:
            self.skipTest("no face registered")
        response = self.client.delete(f'/face/delete/{face_id}',
                                      headers=self.auth_headers())
        self.assertEqual(response.status_code, 200)
        # deleting again -> 404
        response = self.client.delete(f'/face/delete/{face_id}',
                                      headers=self.auth_headers())
        self.assertEqual(response.status_code, 404)

    # -------------------------------------------------- error handling
    def test_18_unknown_endpoint_404_json(self):
        response = self.client.get('/nope',
                                   headers=self.auth_headers())
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error"], "Endpoint not found")

    def test_19_method_not_allowed(self):
        response = self.client.delete('/health')
        self.assertEqual(response.status_code, 405)

    def test_20_no_internal_exception_leak(self):
        """Error responses must not contain stack traces."""
        response = self.client.post(
            '/face/recognize',
            data=json.dumps({"image_data": "garbage!!"}),
            headers=self.auth_headers())
        body = response.get_data(as_text=True)
        self.assertNotIn("Traceback", body)
        self.assertNotIn("File \"", body)

    def test_21_rate_limiting(self):
        """A tight limiter must eventually respond 429."""
        from security import RateLimiter
        limiter = RateLimiter(limit=2, window_seconds=60)
        results = [limiter.is_allowed("rl-client")[0] for _ in range(4)]
        self.assertEqual(results, [True, True, False, False])


if __name__ == '__main__':
    unittest.main()
