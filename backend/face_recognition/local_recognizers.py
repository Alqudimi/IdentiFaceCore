"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Lightweight embedded recognizers for IdentiFaceCore.
Provide fully offline, dependency-free 1:N recognition pipelines:
- HaarFaceRecognizer: OpenCV Haar cascade detection + embedding via a
  deterministic perceptual descriptor.
- LocalEmbeddingEngine: embeds aligned faces using normalized HOG-like
  gradient histograms; requires no model downloads.
"""

import logging
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .base_recognizer import BaseFaceRecognizer

logger = logging.getLogger("IdentiFaceCore.LocalRecognizers")


class LocalEmbeddingEngine:
    """Deterministic local embedding: 512-D normalized gradient histogram.

    Pipeline: grayscale -> resize to 128x128 -> intensity normalization ->
    Sobel gradients -> 8 orientation bins over an 8x8 spatial grid ->
    per-block L2 normalization -> concatenation to a 512-D vector -> global
    L2 normalization. Fully deterministic, CPU-only, no model downloads.
    """

    GRID = 8          # 8x8 spatial grid
    BINS = 8          # 8 orientation bins  -> 8*8*8 = 512 dimensions
    FACE_SIZE = (128, 128)

    def compute(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        try:
            if face_image is None or face_image.size == 0:
                return None

            # Convert to grayscale uint8
            if face_image.ndim == 3:
                if face_image.dtype == np.float32:
                    face_image = (np.clip(face_image, 0.0, 1.0)
                                   * 255).astype(np.uint8)
                if face_image.shape[2] == 3:
                    face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            elif face_image.dtype == np.float32:
                face_image = (np.clip(face_image, 0.0, 1.0)
                              * 255).astype(np.uint8)

            face = cv2.resize(face_image, self.FACE_SIZE,
                              interpolation=cv2.INTER_AREA)
            face = cv2.equalizeHist(face).astype(np.float32)

            # Sobel gradients
            gx = cv2.Sobel(face, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(face, cv2.CV_32F, 0, 1, ksize=3)
            magnitude = cv2.magnitude(gx, gy)
            orientation = cv2.phase(gx, gy, angleInDegrees=True)

            cell_h = face.shape[0] // self.GRID
            cell_w = face.shape[1] // self.GRID

            features = []
            for row in range(self.GRID):
                for col in range(self.GRID):
                    y1 = row * cell_h
                    x1 = col * cell_w
                    mag_cell = magnitude[y1:y1 + cell_h, x1:x1 + cell_w]
                    ori_cell = orientation[y1:y1 + cell_h, x1:x1 + cell_w]

                    hist = np.zeros(self.BINS, dtype=np.float32)
                    bin_width = 360.0 / self.BINS
                    bins_idx = (ori_cell / bin_width).astype(int) \
                        % self.BINS
                    for b in range(self.BINS):
                        mask = bins_idx == b
                        hist[b] = float(mag_cell[mask].sum())

                    # Per-cell L2 normalization
                    norm = np.linalg.norm(hist)
                    if norm > 1e-8:
                        hist = hist / norm
                    features.append(hist)

            embedding = np.concatenate(features)
            norm = np.linalg.norm(embedding)
            if norm > 1e-8:
                embedding = embedding / norm
            return embedding
        except Exception as e:
            logger.error(f"Local embedding computation failed: {e}")
            return None


class HaarFaceRecognizer(BaseFaceRecognizer):
    """Offline recognizer based on OpenCV's built-in Haar cascade.

    Detects faces with the frontal-face cascade shipped with OpenCV (no
    downloads), aligns them with a fixed eye-line heuristic, and embeds
    them with LocalEmbeddingEngine. Intended as the default zero-setup
    backend so the whole system works out of the box; switch to
    InsightFace/DeepFace for production-grade accuracy.
    """

    def __init__(self):
        super().__init__()
        self.embedding_dimension = LocalEmbeddingEngine.GRID * \
            LocalEmbeddingEngine.GRID * LocalEmbeddingEngine.BINS  # 512
        self.cascade = None
        self.engine = LocalEmbeddingEngine()

    def load_model(self) -> bool:
        if not hasattr(cv2, "CascadeClassifier"):
            logger.error(
                "This OpenCV build lacks CascadeClassifier (OpenCV 5.x "
                "removed it). Install OpenCV 4.x: "
                "pip install 'opencv-python-headless<5'")
            return False
        try:
            # Prefer the cascade vendored with the repository (works even
            # when the OpenCV build ships without data files), then fall
            # back to the OpenCV installation directory.
            vendored = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "data", "haarcascade_frontalface_default.xml")
            candidates = [
                vendored,
                os.path.join(cv2.data.haarcascades,
                             "haarcascade_frontalface_default.xml"),
            ]
            cascade_path = next(
                (p for p in candidates if os.path.exists(p)), None)
            if not cascade_path:
                logger.error(
                    "Haar cascade not found (tried: "
                    + ", ".join(candidates) + ")")
                return False
            self.cascade = cv2.CascadeClassifier(cascade_path)
            if self.cascade.empty():
                logger.error("Failed to load Haar cascade (empty)")
                return False
            self.model_loaded = True
            logger.info("HaarFace recognizer loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load HaarFace model: {e}")
            self.model_loaded = False
            return False

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")

        try:
            if image.ndim == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            bboxes = []
            for (x, y, w, h) in faces:
                x = int(max(0, x))
                y = int(max(0, y))
                w = int(min(w, image.shape[1] - x))
                h = int(min(h, image.shape[0] - y))
                if w > 0 and h > 0:
                    bboxes.append((x, y, w, h))
            return bboxes
        except Exception as e:
            logger.error(f"Haar face detection failed: {e}")
            return []

    def align_face(self, image: np.ndarray,
                   bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Crop the bounding box with 20% padding and resize to 128x128."""
        try:
            x, y, w, h = bbox
            pad_w = int(w * 0.2)
            pad_h = int(h * 0.2)
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(image.shape[1], x + w + pad_w)
            y2 = min(image.shape[0], y + h + pad_h)
            cropped = image[y1:y2, x1:x2]
            if cropped.size == 0:
                return None
            return cv2.resize(cropped, LocalEmbeddingEngine.FACE_SIZE,
                              interpolation=cv2.INTER_AREA)
        except Exception as e:
            logger.error(f"Haar face alignment failed: {e}")
            return None

    def get_embedding(self, face_image: np.ndarray) -> Optional[List[float]]:
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        embedding = self.engine.compute(face_image)
        return embedding.tolist() if embedding is not None else None

    def process_image(self, image: np.ndarray) -> List[List[float]]:
        """Full pipeline: detect -> align -> embed for every face found."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        try:
            embeddings = []
            for bbox in self.detect_faces(image):
                aligned = self.align_face(image, bbox)
                if aligned is None:
                    continue
                embedding = self.engine.compute(aligned)
                if embedding is not None:
                    embeddings.append(embedding.tolist())
            return embeddings
        except Exception as e:
            logger.error(f"HaarFace image processing failed: {e}")
            return []
