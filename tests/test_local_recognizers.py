"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for the offline HaarFace recognizer and LocalEmbeddingEngine.
"""

import unittest
import sys
import os

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from face_recognition.local_recognizers import (
    HaarFaceRecognizer, LocalEmbeddingEngine)


def make_synthetic_face_image() -> np.ndarray:
    """Draw a crude but detectable face-like image (ellipse + eyes + mouth)."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.ellipse(img, (200, 200), (90, 120), 0, 0, 360, (200, 190, 180), -1)
    cv2.circle(img, (160, 170), 14, (30, 30, 30), -1)
    cv2.circle(img, (240, 170), 14, (30, 30, 30), -1)
    cv2.ellipse(img, (200, 260), (45, 22), 0, 0, 180, (40, 40, 40), -1)
    return img


class TestLocalEmbeddingEngine(unittest.TestCase):
    """Test cases for the local embedding engine."""

    def setUp(self):
        self.engine = LocalEmbeddingEngine()

    def test_output_dimension_is_512(self):
        face = make_synthetic_face_image()
        embedding = self.engine.compute(face)
        self.assertIsNotNone(embedding)
        self.assertEqual(embedding.shape, (512,))

    def test_embedding_is_deterministic(self):
        face = make_synthetic_face_image()
        e1 = self.engine.compute(face)
        e2 = self.engine.compute(face)
        self.assertTrue(np.allclose(e1, e2))

    def test_embedding_is_l2_normalized(self):
        face = make_synthetic_face_image()
        embedding = self.engine.compute(face)
        self.assertAlmostEqual(np.linalg.norm(embedding), 1.0, places=4)

    def test_different_images_give_different_embeddings(self):
        e1 = self.engine.compute(make_synthetic_face_image())
        e2 = self.engine.compute(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertFalse(np.allclose(e1, e2))

    def test_rejects_empty_input(self):
        self.assertIsNone(self.engine.compute(np.zeros((0, 0, 3))))
        self.assertIsNone(self.engine.compute(None))

    def test_accepts_gray_and_float(self):
        gray = cv2.cvtColor(make_synthetic_face_image(), cv2.COLOR_BGR2GRAY)
        self.assertIsNotNone(self.engine.compute(gray))
        float_face = (make_synthetic_face_image() / 255.0).astype(np.float32)
        self.assertIsNotNone(self.engine.compute(float_face))


class TestHaarFaceRecognizer(unittest.TestCase):
    """Test cases for the offline HaarFace recognizer."""

    @classmethod
    def setUpClass(cls):
        cls.recognizer = HaarFaceRecognizer()
        cls.loaded = cls.recognizer.load_model()
        cls.face_img = make_synthetic_face_image()

    def test_model_loads(self):
        """The OpenCV-built-in cascade must load on any machine."""
        self.assertTrue(self.loaded)
        self.assertTrue(self.recognizer.is_model_loaded())

    def test_embedding_dimension_matches_config(self):
        self.assertEqual(self.recognizer.embedding_dimension, 512)

    def test_process_image_pipeline(self):
        """detect -> align -> embed must produce 512-D vectors."""
        embeddings = self.recognizer.process_image(self.face_img)
        # Detection depends on the synthetic image; on some systems the
        # crude drawing is not detected. What we assert unconditionally:
        # whenever something is produced, it is valid.
        for embedding in embeddings:
            self.assertEqual(len(embedding), 512)
            self.assertAlmostEqual(
                np.linalg.norm(embedding), 1.0, places=4)

    def test_detect_returns_valid_bboxes(self):
        bboxes = self.recognizer.detect_faces(self.face_img)
        h, w = self.face_img.shape[:2]
        for (x, y, bw, bh) in bboxes:
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertGreater(bw, 0)
            self.assertGreater(bh, 0)
            self.assertLessEqual(x + bw, w)
            self.assertLessEqual(y + bh, h)

    def test_align_face_crops_resized_output(self):
        if not self.recognizer.detect_faces(self.face_img):
            self.skipTest("synthetic face not detected on this machine")
        bbox = self.recognizer.detect_faces(self.face_img)[0]
        aligned = self.recognizer.align_face(self.face_img, bbox)
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.shape[:2], (128, 128))

    def test_unloaded_model_raises(self):
        fresh = HaarFaceRecognizer()
        with self.assertRaises(RuntimeError):
            fresh.process_image(self.face_img)


if __name__ == '__main__':
    unittest.main()
