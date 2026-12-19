<div dir="rtl">

<div align="center">

# 🔎 IdentiFaceCore

**نظام متقدم للتعرف على الوجوه مع التبديل الديناميكي بين مكتبات الذكاء الاصطناعي**
**Advanced Face Recognition System with Dynamic AI Library Switching**

[![CI](https://github.com/Alqudimi/IdentiFaceCore/actions/workflows/ci.yml/badge.svg)](https://github.com/Alqudimi/IdentiFaceCore/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

*محرك تعرف على الوجوه بواجهة REST يعمل في **أي مكان** — بلا أي إعداد على حاسوبك الشخصي، أو على نطاق كامل مع Milvus في الإنتاج.*

[البداية السريعة](#-البداية-السريعة) · [مرجع API](docs/API_REFERENCE.md) · [English](README.md) · [الوثائق](docs/)

</div>

---

## 📖 المحتويات

- [لماذا IdentiFaceCore؟](#-لماذا-identifacecore)
- [الميزات الرئيسية](#-الميزات-الرئيسية)
- [كيف يعمل النظام؟](#-كيف-يعمل-النظام)
- [متطلبات النظام](#-متطلبات-النظام)
- [البداية السريعة](#-البداية-السريعة)
- [الإعدادات](#-الإعدادات)
- [نظرة على واجهة API](#-نظرة-على-واجهة-api)
- [أوضاع سطر الأوامر](#-أوضاع-سطر-الأوامر)
- [النشر](#-النشر-docker--milvus)
- [الاختبارات](#-الاختبارات)
- [هيكل المشروع](#-هيكل-المشروع)
- [خريطة التوثيق](#-خريطة-التوثيق)
- [المساهمة](#-المساهمة)
- [الأمان](#-الأمان)
- [الترخيص](#-الترخيص)

---

## 💡 لماذا IdentiFaceCore؟

معظم مشاريع التعرف على الوجوه تحبسك في **مكتبة ذكاء اصطناعي واحدة** و**محرك تخزين واحد**. عندما تتوقف المكتبة عن تلبية احتياجاتك — تغيّر الترخيص، ترقية نموذج، دقة أفضل على بياناتك — تجد نفسك تعيد كتابة تطبيقك من الصفر.

يحل IdentiFaceCore ذلك بثلاث أفكار:

1. **محركات تعرف قابلة للتبديل.** مكتبات InsightFace (نموذج ArcFace بأعلى دقة)، وDeepFace (عائلة FaceNet)، ومحرك **HaarFace** المدمج الذي يعمل بلا إنترنت — كلها خلف واجهة واحدة متطابقة. بدّل بينها بمتغير بيئة واحد أو أثناء التشغيل — دون تغيير أي سطر برمجي.
2. **تخزين قابل للتبديل.** استخدم **Milvus** لقواعد بيانات الإنتاج بملايين السجلات، أو مخزن **SQLite + NumPy** المحلي المدمج الذي لا يحتاج أي خادم. النظام يكتشف المتاح تلقائيًا ويتراجع بأناقة عند الفشل.
3. **جودة قابلة للقياس.** أدوات قياس أداء مدمجة، وضبط عتبة عبر EER/ROC/DET، ومقاييس تقييم (FAR/FRR/TAR/TRR/الدقة/الاستدعاء/F1) لتستطيع **إثبات** دقة نشرك بدلًا من التخمين.

> **أول مرة تستخدم التعرف على الوجوه؟** ابدأ بالبداية السريعة أدناه — الإعداد الافتراضي يعمل بلا إنترنت تمامًا، دون تنزيل نماذج ودون خادم قواعد بيانات.

## ✨ الميزات الرئيسية

| الميزة | ما تحصل عليه |
|---|---|
| 🔄 **تبديل ديناميكي للمحركات** | بدّل InsightFace ↔ DeepFace ↔ HaarFace أثناء التشغيل، بطلب واحد، ودون توقف الخدمة |
| 🗄️ **خلفيتا تخزين** | Milvus (فهرس HNSW لنطاق الإنتاج) أو SQLite/NumPy محلي (بلا إعداد) مع تراجع تلقائي |
| 🕵️ **كشف متقدم** | كاشفات MTCNN وRetinaFace المعتمدة على نقاط المعالم + كاشف OpenCV المتاح دائمًا |
| 📐 **متجهات 512-بعد** | متجهات ArcFace مطبّعة L2؛ تشابه جيب التمام أو الإقليدي |
| 🔐 **أمان API** | مصادقة بمفتاح API (مقارنة زمنية ثابتة) + حدود معدل منزلقة لكل عميل |
| 🧪 **حزمة قياس أداء** | سرعة الاستخراج، دقة التعرف، وقابلية التوسع مع تقارير JSON |
| 🎚️ **ضبط العتبة** | اعثر على نقطة التشغيل المثلى **لبياناتك** عبر EER / الدقة / F1 ومنحنيات ROC |
| 📊 **نقطة مقاييس** | عدادات بأسلوب Prometheus للوحات المراقبة |
| 🌐 **واجهة REST** | 11 نقطة نهاية تغطي التسجيل والتعرف والاستعلام والسرد والحذف والإحصاءات |
| 🐳 **Docker Compose** | أمر واحد يشغّل Milvus + MinIO + etcd + خادم API |
| 🧩 **بنية نظيفة** | أصناف أساسية مجردة تجعل كل خلفية قابلة للاستبدال |
| ✅ **98 اختبارًا آليًا** | تغطية وحدات + تكامل + HTTP حي للإعدادات والنماذج والأمان والتخزين وكل نقاط النهاية |

## ⚙️ كيف يعمل النظام؟

```
                       ┌──────────────────────────────────┐
   صورة base64   ───►  │  الكشف                           │
   (POST /face/*)      │  MTCNN / RetinaFace / HaarCascade│
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  المحاذاة والمعالجة المسبقة       │
                       │  محاذاة المعالم → 112/128 بكسل    │
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  الاستدماج (512 بعد، مطبّع L2)    │
                       │  ArcFace / FaceNet / Local HOG   │
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  البحث المتجهي                    │
                       │  Milvus HNSW  |  SQLite + NumPy   │
                       └───────────────┬──────────────────┘
                                       ▼
                       مطابقات ≥ العتبة  ──►  استجابة JSON
```

**مسار التعرف في فقرة واحدة:** يرسل العميل صورة بصيغة base64. يفك النظام ترميزها، ويكشف عن كل وجه فيها، ويحاذي كل وجه باستخدام نقاط معالمه، ويحوّله إلى متجه استدماج من 512 بعدًا. التسجيل يخزّن هذا المتجه (مع أي بيانات وصفية JSON) في قاعدة بيانات المتجهات؛ أما التعرف فيبحث عن أقرب المتجهات المخزنة ويعيد فقط ما تجاوز تشابهه عتبتك، مرتبًا من الأفضل.

## 🖥️ متطلبات النظام

| | الحد الأدنى | الموصى به |
|---|---|---|
| **Python** | 3.10 | 3.11 – 3.12 |
| **المعالج** | نواتان | 4+ أنوية (تُسرّع AVX2 استدلال ONNX) |
| **الذاكرة** | 512 MB (الخلفية المحلية) | 4 GB+ (InsightFace/Milvus) |
| **القرص** | 200 MB | 2 GB+ (النماذج + بيانات Milvus) |
| **GPU** | غير مطلوب | كرت CUDA يسرّع InsightFace |
| **نظام التشغيل** | Linux / macOS / Windows | Linux (النشر عبر Docker) |

## 🚀 البداية السريعة

### ثلاثة أسطر فقط (يعمل بلا إنترنت وبلا تنزيلات)

```bash
git clone https://github.com/Alqudimi/IdentiFaceCore.git && cd IdentiFaceCore
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn
python run.py server
```

يبدأ الخادم على `http://0.0.0.0:5000` باستخدام محرك HaarFace المحلي ومخزن SQLite. تحقق:

```bash
curl http://localhost:5000/health
# {"status":"healthy","backend":"local","recognizer":"HaarFace",...}
```

> وضع `Auto` الافتراضي يجرب InsightFace ثم DeepFace ثم HaarFace بالترتيب. المكتبات الثقيلة غير المثبتة تُتجاوز تلقائيًا، لذا نفس الأمر يعمل على الحاسوب الشخصي وعلى خادم GPU.

### مع بيئة افتراضية (موصى به)

```bash
python -m venv .venv
source .venv/bin/activate        # ويندوز: .venv\Scripts\activate
pip install -r requirements.txt
python run.py server
```

### نشر كامل (Docker + Milvus)

```bash
docker compose up -d          # يشغّل Milvus + MinIO + etcd + الـAPI
curl http://localhost:5000/health
```

انظر [دليل النشر](docs/DEPLOYMENT_GUIDE.md) لتقوية الإنتاج وTLS والتوسع والنسخ الاحتياطي.

### سجّل وتعرف على أول وجه

```bash
# 1) التسجيل (image_data = صورة JPEG/PNG بترميز base64 تحتوي وجهًا واحدًا)
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 photo.jpg)"'",
       "metadata": {"name": "أحمد", "role": "موظف"}}'
# → {"success": true, "embedding_id": "78b2aae2-...", ...}

# 2) التعرف (نفس الصورة أو صورة أخرى لنفس الشخص)
curl -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 another_photo.jpg)"'", "top_k": 5}'
# → {"success": true, "matches": [{"embedding_id": "...", "similarity_score": 0.93, ...}]}
```

## 🔧 الإعدادات

كل الإعدادات تأتي من متغيرات البيئة أو ملف `.env`. انسخ القالب وعدّله:

```bash
cp .env.example .env
```

### أهم المتغيرات

| المتغير | الافتراضي | الغرض |
|---|---|---|
| `FACE_RECOGNITION_LIBRARY` | `Auto` | `InsightFace` · `DeepFace` · `HaarFace` · `Auto` (الأفضل المتاح) |
| `VECTOR_STORE_BACKEND` | `auto` | `milvus` · `local` · `auto` (يفضل Milvus ويرتد للمحلي) |
| `RECOGNITION_THRESHOLD` | `0.6` | الحد الأدنى للتشابه (0-1). الأعلى = قبولات خاطئة أقل |
| `SIMILARITY_METRIC` | `cosine` | دالة التشابه المستخدمة في المطابقة |
| `API_KEY` | *(فارغ)* | عند ضبطه، كل نقاط النهاية عدا `/health` تتطلب المفتاح |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW` | `100` / `60` | أقصى طلبات لكل عميل لكل نافذة |
| `EMBEDDING_DIMENSION` | `512` | حجم المتجه (يجب مطابقة مخرجات المحرك) |
| `MILVUS_HOST` / `MILVUS_PORT` | `localhost:19530` | اتصال Milvus (backend=milvus) |
| `LOCAL_DB_PATH` | `data/identifacecore.db` | ملف SQLite (backend=local) |

المرجع الكامل المشروح — عتبات الكشف وحدود الحجم والسجلات — في [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## 🌐 نظرة على واجهة API

| الطريقة | نقطة النهاية | المصادقة | الغرض |
|---|---|---|---|
| GET | `/health` | عامة | فحص حيوية النظام مع إحصاءات المخزن |
| POST | `/face/register` | مفتاح | تسجيل وجه واحد (صور بوجه واحد فقط) |
| POST | `/face/recognize` | مفتاح | إيجاد أفضل المطابقات لصورة استعلام |
| GET | `/face/count` | مفتاح | عدد المتجهات المسجلة |
| GET | `/face/list` | مفتاح | سرد مُصفّح مع البيانات الوصفية |
| GET | `/face/{id}` | مفتاح | جلب سجل متجه واحد |
| DELETE | `/face/delete/{id}` | مفتاح | حذف متجه |
| GET | `/system/stats` | مفتاح | حالة التشغيل والعدادات |
| GET | `/system/config` | مفتاح | الإعدادات الفعلية (الأسرار مخفية) |
| GET | `/metrics` | مفتاح | مقاييس بأسلوب Prometheus |

مخططات الطلبات والاستجابات الكاملة ورموز الأخطاء وأمثلة جاهزة للنسخ — في [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

<details>
<summary><b>مثال المصادقة (اضغط للعرض)</b></summary>

```bash
# عند ضبط مفتاح (API_KEY=secret)، أرسله بأي صيغة:
curl http://localhost:5000/face/count -H "X-API-Key: secret"
curl http://localhost:5000/face/count -H "Authorization: Bearer secret"

# مفتاح مفقود/خاطئ → 401 {"error": "unauthorized", ...}
# طلبات كثيرة → 429 مع ترويسة Retry-After
```
</details>

## 🖱️ أوضاع سطر الأوامر

```bash
python run.py server          # خادم REST API
python run.py benchmark       # قياس أداء → benchmark_report.json
python run.py benchmark data.json   # مع بيانات: {"images":[...]} و/أو {"pairs":[...]}
python run.py threshold pairs.json # ضبط عتبة: {"genuine":[[e1,e2],...], "impostor":[[e1,e2],...]}
python run.py interactive     # وضع تفاعلي: status / switch / detector / stats / help / quit
```

## 🐳 النشر (Docker + Milvus)

```bash
# تطوير / نطاق صغير: الـAPI وحده مع التخزين المحلي
docker build -t identifacecore . && docker run -p 5000:5000 identifacecore

# إنتاج: حزمة كاملة عبر compose (Milvus + MinIO + etcd + الـAPI)
docker compose up -d
docker compose logs -f identifacecore
```

## 🧪 الاختبارات

```bash
# الحزمة الكاملة (98 اختبارًا) — تعمل بلا إنترنت بالكامل
python -m unittest discover -s tests -p "test_*.py" -v

# وحدة واحدة
python -m unittest tests.test_security -v
```

تشغّل CI الحزمة كاملة على Python 3.10/3.11/3.12 مع كل دفعة وطلب دمج — انظر [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## 🗂 هيكل المشروع

```
IdentiFaceCore/
├── run.py                     # نقطة دخول CLI (server/benchmark/threshold/interactive)
├── requirements.txt           # نطاقات الاعتماديات المثبتة
├── .env.example               # قالب إعدادات مشروح
├── Dockerfile                 # صورة الإنتاج
├── docker-compose.yml         # حزمة Milvus + MinIO + etcd + API
├── backend/
│   ├── app.py                 # واجهة REST بـFlask (11 نقطة نهاية)
│   ├── config.py              # إعدادات مركزية مع تحقق
│   ├── models.py              # نماذج Pydantic للطلبات/الاستجابات
│   ├── security.py            # مصادقة API + حدود معدل منزلقة
│   ├── system_manager.py      # تنسيق المحركات/المخزن والتبديل أثناء التشغيل
│   ├── milvus_client.py       # خلفية Milvus (فهرس HNSW)
│   ├── local_vector_store.py  # خلفية SQLite + NumPy (بلا إعداد)
│   ├── vector_store.py        # عقد التخزين المجرد
│   ├── evaluation_metrics.py  # FAR/FRR/TAR/TRR/F1 + حزمة القياس
│   ├── threshold_tuning.py    # ضبط العتبة عبر EER/ROC/DET
│   ├── utils.py               # أدوات base64/تشابه
│   ├── face_processing/       # كاشفات MTCNN وRetinaFace + المحاذاة
│   └── face_recognition/      # محركات InsightFace وDeepFace وHaarFace
└── tests/                     # 98 اختبار وحدة وتكامل
```

## 📚 خريطة التوثيق

| الوثيقة | لمن | المحتوى |
|---|---|---|
| [README.md](README.md) | الناطقين بالإنجليزية | النسخة الإنجليزية الكاملة |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | الجميع | إعداد خلال 5 دقائق خطوة بخطوة |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | المستخدمون النهائيون | الاستخدام اليومي والوصفات وأفضل الممارسات |
| [docs/API_REFERENCE.md](docs/API_REFERENCE.md) | المدمجون | كل نقطة نهاية ومخطط وخطأ ومثال |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | المشغلون | كل متغير وقيمة افتراضية ونصيحة ضبط |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | المهندسون | تصميم الوحدات وتدفق البيانات ونقاط التوسعة |
| [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | المساهمون | بيئة التطوير ومعايير الكود وإضافة محركات |
| [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | DevOps | Docker وMilvus وTLS والتوسع والنسخ الاحتياطي |
| [docs/BENCHMARKING.md](docs/BENCHMARKING.md) | علماء البيانات | سير عمل القياس وضبط العتبة |
| [docs/SECURITY_GUIDE.md](docs/SECURITY_GUIDE.md) | مراجعو الأمان | نموذج التهديد وقائمة التقوية |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | الجميع | عرض المشكلة ← حلها لكل خطأ شائع |
| [docs/FAQ.md](docs/FAQ.md) | الجميع | +25 سؤالًا مجابًا |
| [docs/AI_GUIDE.md](docs/AI_GUIDE.md) | نماذج الذكاء الاصطناعي | خريطة المشروع الموجهة للآلات |
| [AGENTS.md](AGENTS.md) | وكلاء البرمجة بالذكاء الاصطناعي | قواعد المستودع للوكلاء |
| [llms.txt](llms.txt) | نماذج اللغة | ملخص مشروع مهيكل |

## 🤝 المساهمة

القضايا وطلبات الدمج مرحب بها! اقرأ [CONTRIBUTING.md](CONTRIBUTING.md) لسير العمل (التفرع، أسلوب الالتزامات، متطلبات الاختبار) و[docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) للإعداد التقني. كل طلب دمج يجب أن يبقي الاختبارات خضراء — تفرض CI ذلك على ثلاث إصدارات Python.

## 🔒 الأمان

وجدت ثغرة؟ أبلغ عنها سرًا كما هو موصوف في [SECURITY.md](SECURITY.md) — لا تفتح قضية عامة. إرشادات تقوية النشر: [docs/SECURITY_GUIDE.md](docs/SECURITY_GUIDE.md).

## 📄 الترخيص

منشور برخصة [MIT](LICENSE) © 2024-2026 **عبدالعزيز محمد القديمي (Abdulaziz Mohammed Alqudimi)** · تقنية القديمي. مكونات الأطراف الخارجية (InsightFace وDeepFace وMilvus وOpenCV...) تبقى تحت تراخيصها المذكورة في ملف LICENSE.

---

<div align="center">

**يشرف على المشروع** [**Abdulaziz Mohammed Alqudimi**](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology

⭐ **إن أفادك هذا المشروع فامنحه نجمة** ⭐

</div>

</div>
