# دليل النشر - IdentiFaceCore

## مقدمة

هذا الدليل يوضح كيفية نشر نظام IdentiFaceCore في بيئات الإنتاج المختلفة. يغطي الدليل خيارات النشر المتعددة، إعدادات الأمان، والمراقبة.

## خيارات النشر

### 1. النشر باستخدام Docker (الموصى به)

#### المتطلبات الأساسية
- Docker 20.10+
- Docker Compose 2.0+
- 8GB RAM كحد أدنى
- 50GB مساحة تخزين

#### خطوات النشر

```bash
# 1. استنساخ المشروع
git clone https://github.com/alqudimi-tech/identifacecore.git
cd identifacecore

# 2. إعداد متغيرات البيئة
cp .env.example .env
nano .env  # قم بتحرير الإعدادات

# 3. بناء وتشغيل النظام
docker-compose up -d

# 4. التحقق من الحالة
docker-compose ps
curl http://localhost:5000/health
```

#### إعداد متغيرات البيئة للإنتاج

```env
# إعدادات النظام
FLASK_DEBUG=False
LOG_LEVEL=INFO

# إعدادات الأمان (المتغيرات الفعلية التي يقرأها النظام)
# مفتاح API: عند ضبطه تتطلب كل نقاط النهاية عدا /health هذا المفتاح
# توليد مفتاح قوي: python -c "import secrets; print(secrets.token_urlsafe(32))"
API_KEY=<generated-strong-key>
RATE_LIMIT_REQUESTS=300
RATE_LIMIT_WINDOW=60
MAX_IMAGE_PAYLOAD_BYTES=10485760

# إعدادات التخزين
VECTOR_STORE_BACKEND=milvus
MILVUS_HOST=milvus
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=face_embeddings

# إعدادات التعرف
FACE_RECOGNITION_LIBRARY=InsightFace
FACE_DETECTOR=MTCNN
EMBEDDING_DIMENSION=512
SIMILARITY_METRIC=cosine
RECOGNITION_THRESHOLD=0.70
```

### 2. النشر على Kubernetes

#### ملف Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: identifacecore
  labels:
    app: identifacecore
spec:
  replicas: 3
  selector:
    matchLabels:
      app: identifacecore
  template:
    metadata:
      labels:
        app: identifacecore
    spec:
      containers:
      - name: identifacecore
        image: alqudimi/identifacecore:latest
        ports:
        - containerPort: 5000
        env:
        - name: MILVUS_HOST
          value: "milvus-service"
        - name: FLASK_HOST
          value: "0.0.0.0"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 5000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 5000
          initialDelaySeconds: 5
          periodSeconds: 5
```

#### ملف Service

```yaml
# k8s/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: identifacecore-service
spec:
  selector:
    app: identifacecore
  ports:
    - protocol: TCP
      port: 80
      targetPort: 5000
  type: LoadBalancer
```

#### نشر على Kubernetes

```bash
# إنشاء namespace
kubectl create namespace identifacecore

# نشر التطبيق
kubectl apply -f k8s/ -n identifacecore

# التحقق من الحالة
kubectl get pods -n identifacecore
kubectl get services -n identifacecore
```

### 3. النشر على AWS

#### استخدام ECS (Elastic Container Service)

```json
{
  "family": "identifacecore",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "2048",
  "memory": "4096",
  "executionRoleArn": "arn:aws:iam::account:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "identifacecore",
      "image": "alqudimi/identifacecore:latest",
      "portMappings": [
        {
          "containerPort": 5000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {
          "name": "MILVUS_HOST",
          "value": "milvus.cluster.local"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/identifacecore",
          "awslogs-region": "us-west-2",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

#### استخدام EC2

```bash
# تثبيت Docker على EC2
sudo yum update -y
sudo yum install -y docker
sudo service docker start
sudo usermod -a -G docker ec2-user

# تثبيت Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/download/1.29.2/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# نشر التطبيق
git clone https://github.com/alqudimi-tech/identifacecore.git
cd identifacecore
docker-compose up -d
```

### 4. النشر على Google Cloud Platform

#### استخدام Cloud Run

```yaml
# cloudbuild.yaml
steps:
- name: 'gcr.io/cloud-builders/docker'
  args: ['build', '-t', 'gcr.io/$PROJECT_ID/identifacecore', '.']
- name: 'gcr.io/cloud-builders/docker'
  args: ['push', 'gcr.io/$PROJECT_ID/identifacecore']
- name: 'gcr.io/cloud-builders/gcloud'
  args:
  - 'run'
  - 'deploy'
  - 'identifacecore'
  - '--image'
  - 'gcr.io/$PROJECT_ID/identifacecore'
  - '--region'
  - 'us-central1'
  - '--platform'
  - 'managed'
  - '--memory'
  - '4Gi'
  - '--cpu'
  - '2'
```

```bash
# النشر باستخدام gcloud
gcloud builds submit --config cloudbuild.yaml
```

## إعدادات الأمان

### 1. تشفير الاتصالات

#### إعداد HTTPS مع Let's Encrypt

```yaml
# docker-compose.prod.yml
version: '3.8'
services:
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - identifacecore

  certbot:
    image: certbot/certbot
    volumes:
      - ./ssl:/etc/letsencrypt
    command: certonly --webroot --webroot-path=/var/www/html --email admin@alqudimi-tech.com --agree-tos --no-eff-email -d api.identifacecore.com
```

#### إعداد Nginx

```nginx
# nginx.conf
events {
    worker_connections 1024;
}

http {
    upstream identifacecore {
        server identifacecore:5000;
    }

    server {
        listen 80;
        server_name api.identifacecore.com;
        return 301 https://$server_name$request_uri;
    }

    server {
        listen 443 ssl;
        server_name api.identifacecore.com;

        ssl_certificate /etc/nginx/ssl/live/api.identifacecore.com/fullchain.pem;
        ssl_certificate_key /etc/nginx/ssl/live/api.identifacecore.com/privkey.pem;

        location / {
            proxy_pass http://identifacecore;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
    }
}
```

### 2. المصادقة والتخويل

#### إعداد API Keys (مدمج في النظام)

المصادقة مدمجة عبر `backend/security.py` — لا حاجة لأي كود إضافي. اضبط متغير البيئة وأعد التشغيل:

```env
# .env — عند ضبطه، تتطلب كل نقاط النهاية عدا /health المفتاح
# X-API-Key: <key>  أو  Authorization: Bearer <key>
API_KEY=<python -c "import secrets; print(secrets.token_urlsafe(32))">
```

خيارات إضافية (كلها من `.env`، والقيم الافتراضية معقولة):
- `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW` — نافذة منزلقة لكل عميل (افتراضي 100 طلب/60 ثانية)
- `MAX_IMAGE_PAYLOAD_BYTES` — حد حجم الحمولة (افتراضي 10MB)

ملاحظات أمان التنفيذ:
- المفتاح يُخزَّن كتجزئة SHA-256 فقط؛ المقارنة زمنية ثابتة عبر `hmac.compare_digest`
- `/health` يبقى عامًا لفحوص Docker/Kubernetes دون انقطاع
- التجاوز يُرجع `401`، وتخطي حد المعدل يُرجع `429` مع ترويسة `Retry-After`
- لا يُسلّم أي تتبع استثناء للعميل — التفاصيل في سجل الخادم فقط

#### Rate Limiting (مدمج أيضًا)

`RateLimiter` في `backend/security.py` ينفذ نافذة منزلقة لكل عنوان عميل (يراعي `X-Forwarded-For` خلف البروكسي). حدّث القيم من البيئة:

```env
RATE_LIMIT_REQUESTS=300
RATE_LIMIT_WINDOW=60
```

### 3. أمان قاعدة البيانات

#### إعداد Milvus مع المصادقة

```yaml
# milvus.yaml
etcd:
  endpoints:
    - etcd:2379
  rootPath: by-dev

minio:
  address: minio
  port: 9000
  accessKeyID: minioadmin
  secretAccessKey: minioadmin
  useSSL: false
  bucketName: a-bucket

common:
  security:
    authorizationEnabled: true
    tlsMode: 1
```

## المراقبة والتسجيل

### 1. إعداد Prometheus

```yaml
# monitoring/prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'identifacecore'
    static_configs:
      - targets: ['identifacecore:5000']
    metrics_path: '/metrics'
```

### 2. إعداد Grafana

```yaml
# monitoring/grafana-dashboard.json
{
  "dashboard": {
    "title": "IdentiFaceCore Monitoring",
    "panels": [
      {
        "title": "Request Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "rate(flask_http_request_total[5m])"
          }
        ]
      },
      {
        "title": "Response Time",
        "type": "graph",
        "targets": [
          {
            "expr": "flask_http_request_duration_seconds"
          }
        ]
      }
    ]
  }
}
```

### 3. إعداد ELK Stack

```yaml
# monitoring/docker-compose.monitoring.yml
version: '3.8'
services:
  elasticsearch:
    image: docker.elastic.co/elasticsearch/elasticsearch:7.15.0
    environment:
      - discovery.type=single-node
    ports:
      - "9200:9200"

  logstash:
    image: docker.elastic.co/logstash/logstash:7.15.0
    volumes:
      - ./logstash.conf:/usr/share/logstash/pipeline/logstash.conf
    depends_on:
      - elasticsearch

  kibana:
    image: docker.elastic.co/kibana/kibana:7.15.0
    ports:
      - "5601:5601"
    depends_on:
      - elasticsearch
```

## النسخ الاحتياطي والاستعادة

### 1. نسخ احتياطي لقاعدة البيانات

```bash
#!/bin/bash
# backup-milvus.sh

BACKUP_DIR="/backups/milvus/$(date +%Y%m%d_%H%M%S)"
mkdir -p $BACKUP_DIR

# نسخ احتياطي لبيانات Milvus
docker exec milvus-standalone milvus-backup create \
  --collection-names face_embeddings \
  --backup-name backup_$(date +%Y%m%d_%H%M%S)

# ضغط النسخة الاحتياطية
tar -czf $BACKUP_DIR/milvus_backup.tar.gz /var/lib/milvus

echo "Backup completed: $BACKUP_DIR"
```

### 2. استعادة قاعدة البيانات

```bash
#!/bin/bash
# restore-milvus.sh

BACKUP_FILE=$1

if [ -z "$BACKUP_FILE" ]; then
    echo "Usage: $0 <backup_file>"
    exit 1
fi

# إيقاف النظام
docker-compose down

# استعادة البيانات
tar -xzf $BACKUP_FILE -C /

# إعادة تشغيل النظام
docker-compose up -d

echo "Restore completed"
```

## التحسين للإنتاج

### 1. تحسين الأداء

```python
# backend/performance_config.py
import multiprocessing

# إعدادات Gunicorn للإنتاج
bind = "0.0.0.0:5000"
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = "gevent"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 100
timeout = 60
keepalive = 5
```

### 2. تحسين الذاكرة

```yaml
# docker-compose.prod.yml
version: '3.8'
services:
  identifacecore:
    image: alqudimi/identifacecore:latest
    deploy:
      resources:
        limits:
          memory: 4G
        reservations:
          memory: 2G
    environment:
      - PYTHONUNBUFFERED=1
      - OMP_NUM_THREADS=4
```

### 3. تحسين قاعدة البيانات

```python
# backend/milvus_optimization.py
MILVUS_CONFIG = {
    "index_type": "IVF_FLAT",
    "metric_type": "L2",
    "params": {
        "nlist": 1024
    },
    "search_params": {
        "nprobe": 10
    }
}
```

## استكشاف الأخطاء

### 1. مشاكل الأداء

```bash
# مراقبة استخدام الموارد
docker stats

# فحص سجلات النظام
docker-compose logs -f identifacecore

# فحص حالة قاعدة البيانات
curl http://localhost:9091/healthz
```

### 2. مشاكل الاتصال

```bash
# فحص الشبكة
docker network ls
docker network inspect identifacecore_default

# فحص المنافذ
netstat -tulpn | grep :5000
```

### 3. مشاكل الذاكرة

```bash
# مراقبة استخدام الذاكرة
free -h
docker exec identifacecore ps aux --sort=-%mem

# تنظيف الذاكرة
docker system prune -f
```

## قائمة التحقق للنشر

### قبل النشر
- [ ] اختبار جميع وظائف النظام
- [ ] إعداد متغيرات البيئة للإنتاج
- [ ] تكوين النسخ الاحتياطية
- [ ] إعداد المراقبة والتنبيهات
- [ ] اختبار الأمان والمصادقة

### بعد النشر
- [ ] التحقق من حالة جميع الخدمات
- [ ] اختبار نقاط النهاية الرئيسية
- [ ] مراجعة السجلات للأخطاء
- [ ] التحقق من أداء النظام
- [ ] إعداد التنبيهات

## الخلاصة

هذا الدليل يوفر إرشادات شاملة لنشر IdentiFaceCore في بيئات الإنتاج المختلفة. اتبع الإرشادات بعناية وتأكد من اختبار النظام بدقة قبل النشر.

---

**Alqudimi Technology**  
*جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا*

