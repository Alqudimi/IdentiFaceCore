# IdentiFaceCore

**نظام متقدم للتعرف على الوجوه مع التبديل الديناميكي بين مكتبات الذكاء الاصطناعي**

---

## نظرة عامة

IdentiFaceCore هو نظام شامل ومتقدم للتعرف على الوجوه مصمم خصيصاً للتطبيقات عالية الأداء والدقة. يوفر النظام إمكانية التبديل السلس بين مكتبات الذكاء الاصطناعي المختلفة (InsightFace و DeepFace) مع دعم قواعد بيانات المتجهات المتقدمة باستخدام Milvus.

### الميزات الرئيسية

- **التبديل الديناميكي**: إمكانية التبديل بين InsightFace و DeepFace دون إعادة تشغيل النظام
- **كشف متقدم للوجوه**: دعم MTCNN و RetinaFace للكشف الدقيق عن الوجوه
- **استخراج الميزات**: استخدام ArcFace و FaceNet لاستخراج الميزات عالية الجودة
- **قاعدة بيانات متجهات**: تكامل مع Milvus لتخزين واسترجاع المتجهات بكفاءة عالية
- **مقاييس التشابه**: دعم Cosine Similarity و Euclidean Distance
- **ضبط العتبة**: أدوات متقدمة لضبط العتبة باستخدام ROC و DET curves
- **API RESTful**: واجهة برمجة تطبيقات شاملة وسهلة الاستخدام
- **نشر سهل**: دعم Docker و docker-compose للنشر السريع

## متطلبات النظام

### الحد الأدنى
- Python 3.8+
- RAM: 4GB
- مساحة التخزين: 10GB
- معالج: Intel i5 أو AMD Ryzen 5

### الموصى به
- Python 3.9+
- RAM: 16GB+
- مساحة التخزين: 50GB+ SSD
- معالج: Intel i7 أو AMD Ryzen 7
- GPU: NVIDIA GTX 1060+ (اختياري للأداء المحسن)

## التثبيت السريع

### باستخدام Docker (الطريقة الموصى بها)

```bash
# استنساخ المشروع
git clone https://github.com/Alqudimi/IdentiFaceCore.git
cd IdentiFaceCore

# تشغيل النظام باستخدام Docker Compose
docker-compose up -d

# التحقق من حالة النظام
curl http://localhost:5000/health
```

### التثبيت اليدوي

```bash
# استنساخ المشروع
git clone https://github.com/Alqudimi/IdentiFaceCore.git
cd IdentiFaceCore

# إنشاء بيئة افتراضية
python -m venv venv
source venv/bin/activate  # Linux/Mac
# أو
venv\Scripts\activate  # Windows

# تثبيت التبعيات
pip install -r requirements.txt

# إعداد متغيرات البيئة
cp .env.example .env
# قم بتحرير ملف .env حسب احتياجاتك

# تشغيل النظام
python run.py server
```

## الاستخدام السريع

### تسجيل وجه جديد

```bash
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" \
  -d '{
    "image_data": "base64_encoded_image_data",
    "metadata": {
      "user_id": "123",
      "name": "أحمد محمد"
    }
  }'
```

### التعرف على الوجوه

```bash
curl -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" \
  -d '{
    "image_data": "base64_encoded_image_data",
    "top_k": 5
  }'
```

### التحقق من حالة النظام

```bash
curl http://localhost:5000/health
```

## هيكل المشروع

```
IdentiFaceCore/
├── backend/                    # الكود الخلفي للنظام
│   ├── face_recognition/       # وحدات التعرف على الوجوه
│   │   ├── base_recognizer.py  # الطبقة الأساسية
│   │   ├── insightface_recognizer.py
│   │   └── deepface_recognizer.py
│   ├── face_processing/        # معالجة الوجوه
│   │   ├── mtcnn_detector.py   # كاشف MTCNN
│   │   ├── retinaface_detector.py
│   │   └── preprocessor.py     # معالج الوجوه
│   ├── app.py                  # تطبيق Flask الرئيسي
│   ├── config.py               # إعدادات النظام
│   ├── models.py               # نماذج البيانات
│   ├── utils.py                # وظائف مساعدة
│   ├── milvus_client.py        # عميل قاعدة البيانات
│   ├── system_manager.py       # مدير النظام
│   ├── threshold_tuning.py     # ضبط العتبة
│   └── evaluation_metrics.py   # مقاييس التقييم
├── tests/                      # اختبارات النظام
├── docs/                       # التوثيق
├── docker-compose.yml          # إعداد Docker
├── Dockerfile                  # ملف Docker
├── requirements.txt            # التبعيات
├── .env                        # متغيرات البيئة
└── run.py                      # نقطة الدخول الرئيسية
```

## الإعدادات

يمكن تخصيص النظام من خلال ملف `.env`:

```env
# إعدادات مكتبة التعرف على الوجوه
FACE_RECOGNITION_LIBRARY=InsightFace  # أو DeepFace
FACE_DETECTOR=MTCNN                   # أو RetinaFace

# إعدادات Milvus
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=face_embeddings

# إعدادات Flask
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=False

# إعدادات التعرف
SIMILARITY_METRIC=cosine              # أو euclidean
RECOGNITION_THRESHOLD=0.6
EMBEDDING_DIMENSION=512
```

## API المرجع

### نقاط النهاية الرئيسية

| النهاية | الطريقة | الوصف |
|---------|---------|--------|
| `/health` | GET | فحص حالة النظام |
| `/face/register` | POST | تسجيل وجه جديد |
| `/face/recognize` | POST | التعرف على الوجوه |
| `/face/delete/<id>` | DELETE | حذف وجه مسجل |
| `/system/stats` | GET | إحصائيات النظام |

### أمثلة مفصلة

#### تسجيل وجه مع بيانات وصفية

```json
{
  "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
  "metadata": {
    "user_id": "emp_001",
    "name": "سارة أحمد",
    "department": "تقنية المعلومات",
    "access_level": "admin"
  }
}
```

#### استجابة التعرف على الوجوه

```json
{
  "success": true,
  "matches": [
    {
      "embedding_id": "uuid-1234-5678",
      "similarity_score": 0.95,
      "metadata": {
        "user_id": "emp_001",
        "name": "سارة أحمد",
        "department": "تقنية المعلومات"
      }
    }
  ],
  "message": "تم العثور على تطابق واحد"
}
```

## الأداء والتحسين

### معايير الأداء

- **سرعة الاستخراج**: ~50ms لكل وجه (CPU)
- **سرعة البحث**: ~10ms لقاعدة بيانات تحتوي على 100K وجه
- **دقة التعرف**: >99% على مجموعات البيانات المعيارية
- **الذاكرة**: ~2GB لتحميل النماذج الأساسية

### نصائح التحسين

1. **استخدم GPU**: لتسريع استخراج الميزات
2. **ضبط العتبة**: استخدم أدوات ضبط العتبة المدمجة
3. **تحسين Milvus**: اضبط معاملات الفهرسة حسب حجم البيانات
4. **التخزين المؤقت**: فعل التخزين المؤقت للنماذج المحملة

## استكشاف الأخطاء

### المشاكل الشائعة

#### خطأ في الاتصال بـ Milvus
```bash
# تحقق من حالة Milvus
docker-compose ps milvus

# إعادة تشغيل Milvus
docker-compose restart milvus
```

#### نفاد الذاكرة
```bash
# تحقق من استخدام الذاكرة
docker stats

# زيادة حد الذاكرة في docker-compose.yml
```

#### بطء في الأداء
```bash
# تحقق من استخدام المعالج
htop

# تحسين عدد العمليات المتوازية
export OMP_NUM_THREADS=4
```

## التطوير والمساهمة

### إعداد بيئة التطوير

```bash
# استنساخ المشروع
git clone https://github.com/Alqudimi/IdentiFaceCore.git
cd IdentiFaceCore

# إنشاء بيئة التطوير
python -m venv dev-env
source dev-env/bin/activate

# تثبيت تبعيات التطوير
pip install -r requirements-dev.txt

# تشغيل الاختبارات
python tests/run_tests.py

# تشغيل النظام في وضع التطوير
python run.py server --debug
```

### إرشادات المساهمة

1. Fork المشروع
2. إنشاء فرع للميزة الجديدة (`git checkout -b feature/amazing-feature`)
3. Commit التغييرات (`git commit -m 'Add amazing feature'`)
4. Push إلى الفرع (`git push origin feature/amazing-feature`)
5. فتح Pull Request

### معايير الكود

- اتبع PEP 8 لتنسيق Python
- اكتب اختبارات للميزات الجديدة
- وثق الكود باستخدام docstrings
- استخدم type hints حيثما أمكن

## الترخيص

هذا المشروع مرخص تحت رخصة MIT - راجع ملف [LICENSE](LICENSE) للتفاصيل.

## الدعم

للحصول على الدعم والمساعدة:



## الشكر والتقدير

نشكر المجتمعات مفتوحة المصدر التالية:

- [InsightFace](https://github.com/deepinsight/insightface) - مكتبة التعرف على الوجوه
- [DeepFace](https://github.com/serengil/deepface) - إطار عمل تحليل الوجوه
- [Milvus](https://milvus.io/) - قاعدة بيانات المتجهات
- [Flask](https://flask.palletsprojects.com/) - إطار عمل الويب

---

**Alqudimi Technology**  
*جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا*

**الإصدار**: 1.0.0  


