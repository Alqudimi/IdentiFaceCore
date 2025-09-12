# توثيق API - IdentiFaceCore

## مقدمة

يوفر IdentiFaceCore واجهة برمجة تطبيقات RESTful شاملة للتعرف على الوجوه وإدارتها. هذا الدليل يوضح جميع نقاط النهاية المتاحة مع أمثلة تفصيلية.

## معلومات عامة

### عنوان الخادم الأساسي
```
https://api.identifacecore.com
```

### تنسيق الاستجابة
جميع الاستجابات بتنسيق JSON مع الهيكل التالي:

```json
{
  "success": true,
  "data": {},
  "message": "رسالة وصفية",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### رموز الحالة
- `200` - نجح الطلب
- `201` - تم إنشاء المورد بنجاح
- `400` - خطأ في البيانات المرسلة
- `401` - غير مخول
- `404` - المورد غير موجود
- `429` - تم تجاوز حد الطلبات
- `500` - خطأ داخلي في الخادم

### المصادقة
يتطلب النظام مفتاح API في رأس الطلب:

```http
X-API-Key: your-api-key-here
```

## نقاط النهاية

### 1. فحص حالة النظام

#### `GET /health`

فحص حالة النظام والخدمات المرتبطة.

**المعاملات**: لا توجد

**مثال على الطلب**:
```bash
curl -X GET "https://api.identifacecore.com/health"
```

**مثال على الاستجابة**:
```json
{
  "status": "healthy",
  "timestamp": "2024-12-12T10:30:00Z",
  "version": "1.0.0",
  "services": {
    "milvus": "connected",
    "face_recognizer": "loaded",
    "face_detector": "loaded"
  },
  "database_stats": {
    "total_embeddings": 15420,
    "collection_size": "2.3GB"
  }
}
```

### 2. تسجيل وجه جديد

#### `POST /face/register`

تسجيل وجه جديد في النظام.

**رؤوس الطلب**:
```http
Content-Type: application/json
X-API-Key: your-api-key-here
```

**معاملات الطلب**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `image_data` | string | نعم | بيانات الصورة مُرمزة بـ base64 |
| `metadata` | object | لا | بيانات وصفية إضافية |

**مثال على الطلب**:
```bash
curl -X POST "https://api.identifacecore.com/face/register" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key-here" \
  -d '{
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
    "metadata": {
      "user_id": "emp_001",
      "name": "أحمد محمد",
      "department": "تقنية المعلومات",
      "access_level": "admin",
      "registration_date": "2024-12-12"
    }
  }'
```

**مثال على الاستجابة الناجحة**:
```json
{
  "success": true,
  "embedding_id": "uuid-1234-5678-9abc-def0",
  "message": "تم تسجيل الوجه بنجاح",
  "metadata": {
    "user_id": "emp_001",
    "name": "أحمد محمد",
    "department": "تقنية المعلومات"
  },
  "timestamp": "2024-12-12T10:30:00Z"
}
```

**أخطاء محتملة**:
```json
{
  "success": false,
  "message": "لم يتم العثور على وجوه في الصورة",
  "error_code": "NO_FACES_DETECTED",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

```json
{
  "success": false,
  "message": "تم اكتشاف عدة وجوه. يرجى تقديم صورة تحتوي على وجه واحد فقط",
  "error_code": "MULTIPLE_FACES_DETECTED",
  "faces_count": 3,
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### 3. التعرف على الوجوه

#### `POST /face/recognize`

التعرف على الوجوه في صورة والبحث عن تطابقات.

**رؤوس الطلب**:
```http
Content-Type: application/json
X-API-Key: your-api-key-here
```

**معاملات الطلب**:
| المعامل | النوع | مطلوب | الوصف | القيمة الافتراضية |
|---------|------|--------|-------|------------------|
| `image_data` | string | نعم | بيانات الصورة مُرمزة بـ base64 | - |
| `top_k` | integer | لا | عدد أفضل النتائج المطلوبة | 5 |
| `similarity_threshold` | float | لا | عتبة التشابه المطلوبة | 0.6 |

**مثال على الطلب**:
```bash
curl -X POST "https://api.identifacecore.com/face/recognize" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key-here" \
  -d '{
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
    "top_k": 10,
    "similarity_threshold": 0.7
  }'
```

**مثال على الاستجابة الناجحة**:
```json
{
  "success": true,
  "matches": [
    {
      "embedding_id": "uuid-1234-5678-9abc-def0",
      "similarity_score": 0.95,
      "metadata": {
        "user_id": "emp_001",
        "name": "أحمد محمد",
        "department": "تقنية المعلومات",
        "access_level": "admin"
      }
    },
    {
      "embedding_id": "uuid-2345-6789-abcd-ef01",
      "similarity_score": 0.87,
      "metadata": {
        "user_id": "emp_002",
        "name": "فاطمة علي",
        "department": "الموارد البشرية",
        "access_level": "user"
      }
    }
  ],
  "faces_detected": 1,
  "processing_time_ms": 45,
  "message": "تم العثور على 2 تطابق",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

**استجابة عدم وجود تطابقات**:
```json
{
  "success": true,
  "matches": [],
  "faces_detected": 1,
  "processing_time_ms": 32,
  "message": "لم يتم العثور على تطابقات",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### 4. حذف وجه مسجل

#### `DELETE /face/delete/{embedding_id}`

حذف وجه مسجل من النظام.

**معاملات المسار**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `embedding_id` | string | نعم | معرف الوجه المراد حذفه |

**مثال على الطلب**:
```bash
curl -X DELETE "https://api.identifacecore.com/face/delete/uuid-1234-5678-9abc-def0" \
  -H "X-API-Key: your-api-key-here"
```

**مثال على الاستجابة الناجحة**:
```json
{
  "success": true,
  "message": "تم حذف الوجه بنجاح",
  "embedding_id": "uuid-1234-5678-9abc-def0",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

**خطأ عدم وجود الوجه**:
```json
{
  "success": false,
  "message": "الوجه المطلوب غير موجود",
  "error_code": "EMBEDDING_NOT_FOUND",
  "embedding_id": "uuid-1234-5678-9abc-def0",
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### 5. إحصائيات النظام

#### `GET /system/stats`

الحصول على إحصائيات مفصلة عن النظام.

**مثال على الطلب**:
```bash
curl -X GET "https://api.identifacecore.com/system/stats" \
  -H "X-API-Key: your-api-key-here"
```

**مثال على الاستجابة**:
```json
{
  "system_status": "running",
  "face_recognition_library": "InsightFace",
  "face_detector": "MTCNN",
  "embedding_dimension": 512,
  "similarity_metric": "cosine",
  "recognition_threshold": 0.6,
  "database_stats": {
    "total_embeddings": 15420,
    "collection_size_mb": 2340,
    "index_type": "IVF_FLAT",
    "last_backup": "2024-12-11T22:00:00Z"
  },
  "performance_stats": {
    "avg_registration_time_ms": 120,
    "avg_recognition_time_ms": 45,
    "requests_per_minute": 150,
    "success_rate": 99.2
  },
  "system_resources": {
    "cpu_usage_percent": 35,
    "memory_usage_mb": 3840,
    "disk_usage_percent": 45
  },
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### 6. تحديث إعدادات النظام

#### `PUT /system/config`

تحديث إعدادات النظام (يتطلب صلاحيات إدارية).

**رؤوس الطلب**:
```http
Content-Type: application/json
X-API-Key: admin-api-key-here
```

**معاملات الطلب**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `face_recognition_library` | string | لا | مكتبة التعرف ("InsightFace" أو "DeepFace") |
| `face_detector` | string | لا | كاشف الوجوه ("MTCNN" أو "RetinaFace") |
| `recognition_threshold` | float | لا | عتبة التعرف (0.0 - 1.0) |
| `similarity_metric` | string | لا | مقياس التشابه ("cosine" أو "euclidean") |

**مثال على الطلب**:
```bash
curl -X PUT "https://api.identifacecore.com/system/config" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: admin-api-key-here" \
  -d '{
    "face_recognition_library": "DeepFace",
    "recognition_threshold": 0.7
  }'
```

**مثال على الاستجابة**:
```json
{
  "success": true,
  "message": "تم تحديث إعدادات النظام بنجاح",
  "updated_config": {
    "face_recognition_library": "DeepFace",
    "recognition_threshold": 0.7
  },
  "restart_required": false,
  "timestamp": "2024-12-12T10:30:00Z"
}
```

### 7. البحث المتقدم

#### `POST /face/search`

بحث متقدم في قاعدة البيانات مع فلاتر.

**معاملات الطلب**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `image_data` | string | نعم | بيانات الصورة مُرمزة بـ base64 |
| `filters` | object | لا | فلاتر البحث |
| `top_k` | integer | لا | عدد النتائج المطلوبة |

**مثال على الطلب**:
```bash
curl -X POST "https://api.identifacecore.com/face/search" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key-here" \
  -d '{
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
    "filters": {
      "department": "تقنية المعلومات",
      "access_level": ["admin", "manager"],
      "registration_date": {
        "from": "2024-01-01",
        "to": "2024-12-31"
      }
    },
    "top_k": 5
  }'
```

### 8. تصدير البيانات

#### `GET /data/export`

تصدير بيانات الوجوه المسجلة (يتطلب صلاحيات إدارية).

**معاملات الاستعلام**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `format` | string | لا | تنسيق التصدير ("json" أو "csv") |
| `include_embeddings` | boolean | لا | تضمين المتجهات في التصدير |

**مثال على الطلب**:
```bash
curl -X GET "https://api.identifacecore.com/data/export?format=json&include_embeddings=false" \
  -H "X-API-Key: admin-api-key-here"
```

### 9. استيراد البيانات

#### `POST /data/import`

استيراد بيانات الوجوه (يتطلب صلاحيات إدارية).

**معاملات الطلب**:
| المعامل | النوع | مطلوب | الوصف |
|---------|------|--------|-------|
| `data` | array | نعم | مصفوفة بيانات الوجوه |
| `overwrite_existing` | boolean | لا | استبدال البيانات الموجودة |

## أمثلة متقدمة

### تسجيل متعدد الوجوه

```python
import requests
import base64

def register_multiple_faces(api_key, faces_data):
    """تسجيل عدة وجوه دفعة واحدة"""
    url = "https://api.identifacecore.com/face/register"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key
    }
    
    results = []
    for face_data in faces_data:
        response = requests.post(url, json=face_data, headers=headers)
        results.append(response.json())
    
    return results

# مثال على الاستخدام
faces = [
    {
        "image_data": "data:image/jpeg;base64,...",
        "metadata": {"user_id": "001", "name": "أحمد"}
    },
    {
        "image_data": "data:image/jpeg;base64,...",
        "metadata": {"user_id": "002", "name": "فاطمة"}
    }
]

results = register_multiple_faces("your-api-key", faces)
```

### التعرف مع معالجة الأخطاء

```python
import requests
import time

def recognize_with_retry(api_key, image_data, max_retries=3):
    """التعرف على الوجوه مع إعادة المحاولة"""
    url = "https://api.identifacecore.com/face/recognize"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url, 
                json={"image_data": image_data},
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                # تجاوز حد الطلبات - انتظار وإعادة المحاولة
                time.sleep(2 ** attempt)
                continue
            else:
                response.raise_for_status()
                
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(1)
    
    return None
```

### مراقبة الأداء

```python
import requests
import time

def monitor_system_performance(api_key, interval=60):
    """مراقبة أداء النظام"""
    url = "https://api.identifacecore.com/system/stats"
    headers = {"X-API-Key": api_key}
    
    while True:
        try:
            response = requests.get(url, headers=headers)
            stats = response.json()
            
            print(f"CPU: {stats['system_resources']['cpu_usage_percent']}%")
            print(f"Memory: {stats['system_resources']['memory_usage_mb']}MB")
            print(f"Requests/min: {stats['performance_stats']['requests_per_minute']}")
            print(f"Success rate: {stats['performance_stats']['success_rate']}%")
            print("-" * 50)
            
            time.sleep(interval)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(interval)
```

## معالجة الأخطاء

### رموز الأخطاء الشائعة

| الرمز | الوصف | الحل المقترح |
|------|-------|--------------|
| `NO_FACES_DETECTED` | لم يتم اكتشاف وجوه | تحسين جودة الصورة أو الإضاءة |
| `MULTIPLE_FACES_DETECTED` | عدة وجوه في الصورة | استخدام صورة تحتوي على وجه واحد |
| `INVALID_IMAGE_FORMAT` | تنسيق صورة غير صالح | استخدام JPEG أو PNG |
| `IMAGE_TOO_LARGE` | حجم الصورة كبير جداً | تقليل حجم الصورة |
| `EMBEDDING_NOT_FOUND` | الوجه غير موجود | التحقق من معرف الوجه |
| `RATE_LIMIT_EXCEEDED` | تجاوز حد الطلبات | تقليل معدل الطلبات |
| `INSUFFICIENT_PERMISSIONS` | صلاحيات غير كافية | استخدام مفتاح API صحيح |

### أفضل الممارسات

1. **تحسين الصور**: استخدم صور عالية الجودة مع إضاءة جيدة
2. **معالجة الأخطاء**: تعامل مع جميع رموز الحالة المحتملة
3. **إعادة المحاولة**: نفذ آلية إعادة المحاولة للطلبات الفاشلة
4. **التخزين المؤقت**: احفظ النتائج محلياً عند الإمكان
5. **المراقبة**: راقب أداء النظام والأخطاء

## حدود النظام

| المورد | الحد الأقصى |
|---------|-------------|
| حجم الصورة | 16MB |
| عدد الطلبات/دقيقة | 100 |
| عدد الطلبات/ساعة | 5000 |
| عدد الوجوه/صورة | 10 |
| حجم البيانات الوصفية | 1KB |

## الدعم

للحصول على المساعدة:
- **البريد الإلكتروني**: api-support@alqudimi-tech.com
- **الوثائق**: https://docs.alqudimi-tech.com/identifacecore
- **المجتمع**: https://community.alqudimi-tech.com

---

**Alqudimi Technology**  
*جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا*

