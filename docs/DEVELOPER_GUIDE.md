# دليل المطور - IdentiFaceCore

## مقدمة

هذا الدليل مخصص للمطورين الذين يرغبون في فهم البنية الداخلية لنظام IdentiFaceCore والمساهمة في تطويره. يغطي الدليل التفاصيل التقنية العميقة، أنماط التصميم المستخدمة، وإرشادات التطوير.

## البنية المعمارية

### نظرة عامة على النظام

IdentiFaceCore مبني على بنية معيارية تتكون من عدة طبقات:

1. **طبقة API**: Flask REST API (11 نقطة نهاية) + وسيط الأمان (مصادقة وحدود معدل)
2. **طبقة المنطق**: System Manager وإدارة المكونات والتبديل الديناميكي
3. **طبقة المعالجة**: Face Recognition (InsightFace / DeepFace / HaarFace) وFace Processing (MTCNN / RetinaFace)
4. **طبقة البيانات**: Milvus Vector Database أو المخزن المحلي (SQLite + NumPy) — كلاهما خلف عقد موحد (BaseVectorStore)

### أنماط التصميم المستخدمة

#### 1. Strategy Pattern
يستخدم النظام Strategy Pattern للتبديل بين مكتبات التعرف على الوجوه:

```python
class BaseFaceRecognizer(ABC):
    @abstractmethod
    def load_model(self) -> bool:
        pass
    
    @abstractmethod
    def extract_embedding(self, face_image: np.ndarray) -> List[float]:
        pass

class InsightFaceRecognizer(BaseFaceRecognizer):
    # تنفيذ محدد لـ InsightFace
    pass

class DeepFaceRecognizer(BaseFaceRecognizer):
    # تنفيذ محدد لـ DeepFace
    pass
```

#### 2. Factory Pattern
يستخدم لإنشاء كاشفات الوجوه المختلفة:

```python
def create_detector(detector_type: str) -> FaceDetector:
    if detector_type == "MTCNN":
        return MTCNNDetector()
    elif detector_type == "RetinaFace":
        return RetinaFaceDetector()
    else:
        raise ValueError(f"Unsupported detector: {detector_type}")
```

#### 3. Singleton Pattern
يستخدم في SystemManager لضمان وجود مثيل واحد فقط:

```python
class SystemManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
```

## المكونات الأساسية

### 1. Face Recognition Module

#### BaseFaceRecognizer
الطبقة الأساسية لجميع مكتبات التعرف على الوجوه:

```python
class BaseFaceRecognizer(ABC):
    def __init__(self):
        self.model = None
        self.model_loaded = False
        
    @abstractmethod
    def load_model(self) -> bool:
        """تحميل نموذج التعرف على الوجوه"""
        pass
        
    @abstractmethod
    def extract_embedding(self, face_image: np.ndarray) -> List[float]:
        """استخراج متجه الميزات من صورة الوجه"""
        pass
        
    def process_image(self, image: np.ndarray) -> List[List[float]]:
        """معالجة صورة كاملة واستخراج جميع الوجوه"""
        # 1. كشف الوجوه
        # 2. معالجة كل وجه
        # 3. استخراج الميزات
        # 4. إرجاع قائمة المتجهات
        pass
```

#### InsightFaceRecognizer
تنفيذ محدد لمكتبة InsightFace:

```python
class InsightFaceRecognizer(BaseFaceRecognizer):
    def __init__(self):
        super().__init__()
        self.app = None
        
    def load_model(self) -> bool:
        try:
            import insightface
            self.app = insightface.app.FaceAnalysis()
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            self.model_loaded = True
            return True
        except Exception as e:
            logger.error(f"Failed to load InsightFace: {e}")
            return False
            
    def extract_embedding(self, face_image: np.ndarray) -> List[float]:
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
            
        faces = self.app.get(face_image)
        if faces:
            return faces[0].embedding.tolist()
        return []
```

### 2. Face Processing Module

#### FacePreprocessor
معالج الوجوه الرئيسي:

```python
class FacePreprocessor:
    def __init__(self, detector_type: str):
        self.detector_type = detector_type
        self.detector = self._create_detector()
        
    def _create_detector(self):
        if self.detector_type == "MTCNN":
            return MTCNNDetector()
        elif self.detector_type == "RetinaFace":
            return RetinaFaceDetector()
            
    def detect_faces(self, image: np.ndarray) -> List[BoundingBox]:
        """كشف الوجوه في الصورة"""
        return self.detector.detect(image)
        
    def align_face(self, image: np.ndarray, landmarks: dict) -> np.ndarray:
        """محاذاة الوجه باستخدام النقاط المرجعية"""
        # تنفيذ محاذاة الوجه
        pass
        
    def preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """معالجة صورة الوجه للتحضير لاستخراج الميزات"""
        # تطبيع الألوان
        # تغيير الحجم
        # تحسين الجودة
        pass
```

### 3. طبقة التخزين (Milvus Client + المخزن المحلي)

النظام منذ الإصدار 1.1.0 يدعم خلفيتي تخزين خلف عقد واحد (انظر `backend/vector_store.py`):

- **MilvusClient** (`backend/milvus_client.py`): الإنتاج — فهرس HNSW، مقاييس COSINE، توافق كامل مع `get_embedding` و`list_embeddings` و`count`.
- **LocalVectorStore** (`backend/local_vector_store.py`): SQLite (WAL) + مصفوفة NumPy في الذاكرة — بلا أي خدمة خارجية، مثالي للتطوير والاختبار وCI؛ يدعم `VECTOR_STORE_BACKEND=local/auto`.

كلا الخلفيتين يرجعان نتائج البحث كقائمة `(id, score, metadata)` مرتبة تنازليًا مع تطبيق العتبة داخل المخزن، لذا لا يفرّق بقية النظام بينهما إطلاقًا.

#### Milvus Client (تفاصيل)

#### MilvusClient
عميل قاعدة بيانات المتجهات:

```python
class MilvusClient:
    def __init__(self, host: str, port: int, collection_name: str):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.connection = None
        
    def connect(self) -> bool:
        """الاتصال بقاعدة البيانات"""
        try:
            from pymilvus import connections
            connections.connect(host=self.host, port=self.port)
            return True
        except Exception as e:
            logger.error(f"Milvus connection failed: {e}")
            return False
            
    def create_collection(self) -> bool:
        """إنشاء مجموعة جديدة"""
        # تعريف المخطط
        # إنشاء المجموعة
        # إنشاء الفهرس
        pass
        
    def insert_embedding(self, embedding_id: str, 
                        embedding: List[float], 
                        metadata: dict) -> bool:
        """إدراج متجه جديد"""
        # تحضير البيانات
        # الإدراج في قاعدة البيانات
        # التحقق من النجاح
        pass
        
    def search_similar(self, query_embedding: List[float], 
                      top_k: int, 
                      threshold: float) -> List[Tuple]:
        """البحث عن المتجهات المشابهة"""
        # تنفيذ البحث
        # تطبيق العتبة
        # إرجاع النتائج
        pass
```

### 4. System Manager

#### SystemManager
مدير النظام المركزي:

```python
class SystemManager:
    def __init__(self):
        self.face_recognizer = None
        self.face_preprocessor = None
        self.milvus_client = None
        self.initialized = False
        
    def initialize(self) -> bool:
        """تهيئة جميع مكونات النظام"""
        try:
            # تحميل مكتبة التعرف على الوجوه
            self._load_face_recognizer()
            
            # تحميل معالج الوجوه
            self._load_face_preprocessor()
            
            # الاتصال بقاعدة البيانات
            self._connect_milvus()
            
            self.initialized = True
            return True
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            return False
            
    def switch_face_recognizer(self, library_name: str) -> bool:
        """التبديل بين مكتبات التعرف على الوجوه"""
        # إنشاء مكتبة جديدة
        # تحميل النموذج
        # استبدال المكتبة الحالية
        pass
        
    def register_face(self, image_data: str, metadata: dict) -> str:
        """تسجيل وجه جديد"""
        # تحويل البيانات
        # استخراج الميزات
        # حفظ في قاعدة البيانات
        # إرجاع المعرف
        pass
        
    def recognize_faces(self, image_data: str, top_k: int) -> List[dict]:
        """التعرف على الوجوه"""
        # استخراج الميزات
        # البحث في قاعدة البيانات
        # إرجاع النتائج
        pass
```

## الأمان (جديد في 1.1.0)

- **المصادقة** (`backend/security.py → APIKeyAuth`): مفتاح API من متغير البيئة `API_KEY`، يُرسل عبر `X-API-Key` أو `Authorization: Bearer`؛ يُخزَّن كتجزئة SHA-256 فقط وتتم المقارنة بزمن ثابت (`hmac.compare_digest`). `/health` عام دائمًا.
- **حدود المعدل** (`RateLimiter`): نافذة منزلقة لكل عميل (افتراضي 100 طلب/60 ث)، `/health` بنافذة أوسع؛ التجاوز يعيد `429` مع `Retry-After`.
- **قاعدة الأخطاء**: `ValueError` → 400 برسالة آمنة للعميل؛ ما عداه → 500 عام، والتفاصيل في السجل فقط. ممنوع تمرير نص الاستثناء للعميل.

## الاختبارات (98 اختبارًا)

```bash
# الحزمة كاملة — تعمل بلا إنترنت
FACE_RECOGNITION_LIBRARY=HaarFace VECTOR_STORE_BACKEND=local \
python -m unittest discover -s tests -p "test_*.py" -v
```

الوحدات الجديدة: `test_security.py` (المصادقة والحدود)، `test_local_vector_store.py` (CRUD والبحث والترقيم)، `test_local_recognizers.py` (المحرك المحلي)، `test_api_integration.py` (كل نقاط النهاية عبر Flask test client مع مصادقة فعلية).

## إدارة التكوين

### نظام التكوين المتقدم

```python
class Config:
    # تحميل من متغيرات البيئة
    FACE_RECOGNITION_LIBRARY = os.getenv('FACE_RECOGNITION_LIBRARY', 'InsightFace')
    FACE_DETECTOR = os.getenv('FACE_DETECTOR', 'MTCNN')
    
    # التحقق من صحة التكوين
    @classmethod
    def validate_config(cls) -> bool:
        valid_libraries = ['InsightFace', 'DeepFace']
        valid_detectors = ['MTCNN', 'RetinaFace']
        
        if cls.FACE_RECOGNITION_LIBRARY not in valid_libraries:
            raise ValueError(f"Invalid face recognition library")
            
        if cls.FACE_DETECTOR not in valid_detectors:
            raise ValueError(f"Invalid face detector")
            
        return True
```

## معالجة الأخطاء

### استراتيجية معالجة الأخطاء

```python
class IdentiFaceCoreException(Exception):
    """استثناء أساسي للنظام"""
    pass

class ModelLoadingException(IdentiFaceCoreException):
    """خطأ في تحميل النموذج"""
    pass

class DatabaseConnectionException(IdentiFaceCoreException):
    """خطأ في الاتصال بقاعدة البيانات"""
    pass

# استخدام معالج الأخطاء المركزي
def handle_exception(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except IdentiFaceCoreException as e:
            logger.error(f"System error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise IdentiFaceCoreException(f"Unexpected error: {e}")
    return wrapper
```

## التسجيل والمراقبة

### نظام التسجيل المتقدم

```python
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(level: str, log_file: str):
    # إعداد التنسيق
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # معالج الملف مع التدوير
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10*1024*1024, backupCount=5
    )
    file_handler.setFormatter(formatter)
    
    # معالج وحدة التحكم
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # إعداد المسجل الجذر
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return root_logger
```

## الاختبارات

### استراتيجية الاختبار

#### 1. اختبارات الوحدة (Unit Tests)
```python
class TestFaceRecognizer(unittest.TestCase):
    def setUp(self):
        self.recognizer = InsightFaceRecognizer()
        
    def test_model_loading(self):
        # اختبار تحميل النموذج
        pass
        
    def test_embedding_extraction(self):
        # اختبار استخراج الميزات
        pass
```

#### 2. اختبارات التكامل (Integration Tests)
```python
class TestSystemIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        # اختبار المسار الكامل من الصورة إلى النتيجة
        pass
        
    def test_database_integration(self):
        # اختبار التكامل مع قاعدة البيانات
        pass
```

#### 3. اختبارات الأداء (Performance Tests)
```python
class TestPerformance(unittest.TestCase):
    def test_embedding_speed(self):
        # قياس سرعة استخراج الميزات
        pass
        
    def test_search_speed(self):
        # قياس سرعة البحث
        pass
```

## التحسين والأداء

### تحسين الذاكرة

```python
class MemoryOptimizer:
    @staticmethod
    def optimize_image_processing():
        # تحسين معالجة الصور
        # استخدام lazy loading
        # تنظيف الذاكرة
        pass
        
    @staticmethod
    def optimize_model_loading():
        # تحميل النماذج عند الحاجة فقط
        # مشاركة النماذج بين العمليات
        pass
```

### تحسين الأداء

```python
class PerformanceOptimizer:
    @staticmethod
    def enable_gpu_acceleration():
        # تفعيل تسريع GPU
        pass
        
    @staticmethod
    def optimize_batch_processing():
        # معالجة دفعية للصور
        pass
        
    @staticmethod
    def enable_caching():
        # تفعيل التخزين المؤقت
        pass
```

## إرشادات المساهمة

### معايير الكود

1. **PEP 8 Compliance**: اتبع معايير PEP 8
2. **Type Hints**: استخدم type hints في جميع الوظائف
3. **Docstrings**: وثق جميع الوظائف والفئات
4. **Error Handling**: تعامل مع الأخطاء بشكل مناسب

### عملية المراجعة

1. **Code Review**: جميع التغييرات تحتاج مراجعة
2. **Testing**: اكتب اختبارات للميزات الجديدة
3. **Documentation**: حدث التوثيق عند الحاجة
4. **Performance**: تأكد من عدم تأثير التغييرات على الأداء

### أدوات التطوير

```bash
# تثبيت أدوات التطوير
pip install black flake8 mypy pytest

# تنسيق الكود
black backend/

# فحص جودة الكود
flake8 backend/

# فحص الأنواع
mypy backend/

# تشغيل الاختبارات
pytest tests/
```

## النشر والإنتاج

### إعداد الإنتاج

```python
# إعدادات الإنتاج
class ProductionConfig(Config):
    FLASK_DEBUG = False
    LOG_LEVEL = 'INFO'
    
    # إعدادات الأمان
    SECRET_KEY = os.getenv('SECRET_KEY')
    
    # إعدادات الأداء
    WORKERS = os.cpu_count() * 2
    TIMEOUT = 30
```

### مراقبة النظام

```python
class SystemMonitor:
    def __init__(self):
        self.metrics = {}
        
    def track_performance(self, operation: str, duration: float):
        # تتبع أداء العمليات
        pass
        
    def track_errors(self, error: Exception):
        # تتبع الأخطاء
        pass
        
    def generate_report(self) -> dict:
        # إنتاج تقرير الأداء
        pass
```

## الخلاصة

هذا الدليل يوفر فهماً عميقاً لبنية IdentiFaceCore وكيفية المساهمة في تطويره. للمزيد من التفاصيل، راجع الكود المصدري والتوثيق الإضافي.

---

**Alqudimi Technology**  
*جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا*

