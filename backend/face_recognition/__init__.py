"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Face recognition module initialization.
"""

from .base_recognizer import BaseFaceRecognizer
from .insightface_recognizer import InsightFaceRecognizer
from .deepface_recognizer import DeepFaceRecognizer

__all__ = [
    'BaseFaceRecognizer',
    'InsightFaceRecognizer', 
    'DeepFaceRecognizer'
]

