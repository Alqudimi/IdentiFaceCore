<div align="center">

# 🔎 IdentiFaceCore

**Advanced Face Recognition System with Dynamic AI Library Switching**

[![CI](https://github.com/Alqudimi/IdentiFaceCore/actions/workflows/ci.yml/badge.svg)](https://github.com/Alqudimi/IdentiFaceCore/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

*A production-grade, RESTful face-recognition engine that runs **anywhere** — with zero setup on your laptop, or at full scale with Milvus in production.*

[Getting Started](#-getting-started) · [API Reference](docs/API_REFERENCE.md) · [العربية](README_AR.md) · [Docs](docs/)

</div>

---

## 📖 Table of Contents

- [Why IdentiFaceCore?](#-why-identifacecore)
- [Key Features](#-key-features)
- [How It Works](#-how-it-works)
- [System Requirements](#-system-requirements)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [REST API Overview](#-rest-api-overview)
- [CLI Modes](#-cli-modes)
- [Deployment](#-deployment-docker--milvus)
- [Testing](#-testing)
- [Project Structure](#-project-structure)
- [Documentation Map](#-documentation-map)
- [Contributing](#-contributing)
- [Security](#-security)
- [License](#-license)

---

## 💡 Why IdentiFaceCore?

Most face-recognition projects lock you into **one** AI library and **one** storage engine. When the library stops fitting your needs — licensing changes, a model upgrade, better accuracy on your dataset — you are stuck rewriting your application.

IdentiFaceCore solves this with three ideas:

1. **Pluggable recognition engines.** InsightFace (ArcFace, top accuracy), DeepFace (FaceNet family), and a built-in offline **HaarFace** engine ship behind one identical interface. Switch them with one environment variable or at runtime — no code changes.
2. **Pluggable storage.** Use **Milvus** for million-scale production databases, or the built-in **local SQLite + NumPy store** that needs no server at all. The system even auto-detects what is available and falls back gracefully.
3. **Measurable quality.** Built-in benchmarking, threshold tuning (EER/ROC/DET), and evaluation metrics (FAR/FRR/TAR/TRR/precision/recall/F1) so you can *prove* your deployment's accuracy instead of guessing.

> **Never used face recognition before?** Start with the 3-line quick start below — the default configuration runs completely offline, no model downloads, no database server.

## ✨ Key Features

| Feature | What you get |
|---|---|
| 🔄 **Dynamic engine switching** | Swap InsightFace ↔ DeepFace ↔ HaarFace at runtime, in one request, with zero downtime |
| 🗄️ **Dual storage backends** | Milvus (HNSW index, production scale) or Local SQLite/NumPy (zero-setup) with automatic fallback |
| 🕵️ **Advanced detection** | MTCNN & RetinaFace landmark-based detectors plus the always-available OpenCV cascade |
| 📐 **512-D embeddings** | L2-normalized ArcFace-style vectors; cosine or euclidean similarity |
| 🔐 **API security** | API-key authentication (constant-time comparison) + per-client sliding-window rate limiting |
| 🧪 **Benchmark suite** | Extraction throughput, recognition accuracy, and database-scalability benchmarks with JSON reports |
| 🎚️ **Threshold tuning** | Find the optimal operating point for *your* data via EER / accuracy / F1 optimization and ROC curves |
| 📊 **Metrics endpoint** | Prometheus-style counters for monitoring dashboards |
| 🌐 **REST API** | 11 endpoints covering registration, recognition, lookup, listing, deletion, stats, config, metrics |
| 🐳 **Docker Compose** | One command brings up Milvus + MinIO + etcd + the API server |
| 🧩 **Clean architecture** | Abstract base classes (`BaseFaceRecognizer`, `FacePreprocessor`, vector-store contract) make every backend interchangeable |
| ✅ **98 automated tests** | Unit + integration + live-HTTP coverage across config, models, security, storage, recognizers, and every endpoint |

## ⚙️ How It Works

```
                       ┌──────────────────────────────────┐
   base64 image  ───►  │  Detection                       │
   (POST /face/*)      │  MTCNN / RetinaFace / HaarCascade│
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  Alignment & Preprocessing       │
                       │  landmark alignment → 112/128 px │
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  Embedding (512-D, L2-normalized)│
                       │  ArcFace / FaceNet / Local HOG  │
                       └───────────────┬──────────────────┘
                                       ▼
                       ┌──────────────────────────────────┐
                       │  Vector Search                   │
                       │  Milvus HNSW  |  SQLite + NumPy  │
                       └───────────────┬──────────────────┘
                                       ▼
                       matches ≥ threshold  ──►  JSON response
```

**The recognition flow in one paragraph:** a client sends a base64 image. The system decodes it, detects every face, aligns each face using its landmarks, and converts it into a 512-dimensional embedding vector. Registration stores that vector (plus arbitrary JSON metadata) in the vector database; recognition searches for the nearest stored vectors and returns only those whose similarity meets your threshold, sorted best-first.

## 🖥️ System Requirements

| | Minimum | Recommended |
|---|---|---|
| **Python** | 3.10 | 3.11 – 3.12 |
| **CPU** | 2 cores | 4+ cores (AVX2 speeds up ONNX inference) |
| **RAM** | 512 MB (local backend) | 4 GB+ (InsightFace/Milvus) |
| **Disk** | 200 MB | 2 GB+ (models + Milvus data) |
| **GPU** | none required | CUDA GPU accelerates InsightFace |
| **OS** | Linux / macOS / Windows | Linux (Docker deployment) |

## 🚀 Getting Started

### 3-Line Quick Start (offline, zero downloads)

```bash
git clone https://github.com/Alqudimi/IdentiFaceCore.git && cd IdentiFaceCore
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn
python run.py server
```

The server starts on `http://0.0.0.0:5000` using the offline HaarFace engine and the local SQLite store. Verify:

```bash
curl http://localhost:5000/health
# {"status":"healthy","backend":"local","recognizer":"HaarFace",...}
```

> The default `Auto` mode tries InsightFace → DeepFace → HaarFace in order. Missing heavy libraries are skipped automatically, so the same command works on a laptop and on a GPU server.

### With a Virtual Environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py server
```

### Full-Stack Deployment (Docker + Milvus)

```bash
docker compose up -d          # brings up Milvus + MinIO + etcd + API
curl http://localhost:5000/health
```

See the [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) for production hardening, TLS, scaling, and backups.

### Register and Recognize Your First Face

```bash
# 1) Register (image_data = base64-encoded JPEG/PNG containing ONE face)
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 photo.jpg)"'",
       "metadata": {"name": "Alice", "role": "employee"}}'
# → {"success": true, "embedding_id": "78b2aae2-...", ...}

# 2) Recognize (same photo or another photo of the same person)
curl -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 another_photo.jpg)"'", "top_k": 5}'
# → {"success": true, "matches": [{"embedding_id": "...", "similarity_score": 0.93, ...}]}
```

## 🔧 Configuration

All settings come from environment variables or a `.env` file. Copy the template and edit:

```bash
cp .env.example .env
```

### The Variables That Matter Most

| Variable | Default | Purpose |
|---|---|---|
| `FACE_RECOGNITION_LIBRARY` | `Auto` | `InsightFace` · `DeepFace` · `HaarFace` · `Auto` (best available) |
| `VECTOR_STORE_BACKEND` | `auto` | `milvus` · `local` · `auto` (prefer Milvus, fall back to local) |
| `RECOGNITION_THRESHOLD` | `0.6` | Minimum similarity (0-1) to count as a match. Higher = fewer false accepts |
| `SIMILARITY_METRIC` | `cosine` | Similarity function for matching |
| `API_KEY` | *(empty)* | When set, all endpoints except `/health` require the key |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW` | `100` / `60` | Max requests per client per window |
| `EMBEDDING_DIMENSION` | `512` | Vector size (must match the recognizer's output) |
| `MILVUS_HOST` / `MILVUS_PORT` | `localhost:19530` | Milvus connection (backend=milvus) |
| `LOCAL_DB_PATH` | `data/identifacecore.db` | SQLite file (backend=local) |

The complete annotated reference — including detection thresholds, payload limits, and logging — lives in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## 🌐 REST API Overview

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | public | Liveness/readiness probe with store stats |
| POST | `/face/register` | key | Store one face (single-face images only) |
| POST | `/face/recognize` | key | Find the best matches for a probe image |
| GET | `/face/count` | key | Number of registered embeddings |
| GET | `/face/list` | key | Paginated listing with metadata |
| GET | `/face/{id}` | key | Fetch one embedding record |
| DELETE | `/face/delete/{id}` | key | Remove an embedding |
| GET | `/system/stats` | key | Runtime status and counters |
| GET | `/system/config` | key | Effective configuration (secrets redacted) |
| GET | `/metrics` | key | Prometheus-style plain-text metrics |

Complete request/response schemas, error codes, and copy-paste examples in **every language of your choice** — Python, JavaScript, cURL, Java, C#, Go — are in [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

<details>
<summary><b>Authentication example (click to expand)</b></summary>

```bash
# With a key configured (API_KEY=secret), pass it in either form:
curl http://localhost:5000/face/count -H "X-API-Key: secret"
curl http://localhost:5000/face/count -H "Authorization: Bearer secret"

# Missing/invalid key → 401 {"error": "unauthorized", ...}
# Too many requests → 429 with a Retry-After header
```
</details>

## 🖱 CLI Modes

```bash
python run.py server          # REST API server
python run.py benchmark       # performance benchmarks → benchmark_report.json
python run.py benchmark data.json   # with a dataset: {"images":[...]} and/or {"pairs":[...]}
python run.py threshold pairs.json # threshold tuning: {"genuine":[[e1,e2],...], "impostor":[[e1,e2],...]}
python run.py interactive     # REPL: status / switch / detector / stats / help / quit
```

## 🐳 Deployment (Docker + Milvus)

```bash
# Development / small scale: the API alone, local storage
docker build -t identifacecore . && docker run -p 5000:5000 identifacecore

# Production: full stack via compose (Milvus + MinIO + etcd + API)
docker compose up -d
docker compose logs -f identifacecore
```

Environment for the container is set in `docker-compose.yml` (`MILVUS_HOST=milvus`, etc.). The compose stack also wires `depends_on` health checks so the API waits for Milvus readiness.

## 🧪 Testing

```bash
# Full suite (98 tests) — runs fully offline with the local stack
python -m unittest discover -s tests -p "test_*.py" -v

# Single module
python -m unittest tests.test_security -v
```

CI runs the whole suite on Python 3.10/3.11/3.12 for every push and pull request — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## 🗂 Project Structure

```
IdentiFaceCore/
├── run.py                     # CLI entry point (server/benchmark/threshold/interactive)
├── requirements.txt           # pinned dependency ranges
├── .env.example               # annotated configuration template
├── Dockerfile                 # production image
├── docker-compose.yml         # Milvus + MinIO + etcd + API stack
├── backend/
│   ├── app.py                 # Flask REST API (11 endpoints)
│   ├── config.py              # centralized, validated configuration
│   ├── models.py              # Pydantic request/response models
│   ├── security.py            # API-key auth + sliding-window rate limiter
│   ├── system_manager.py      # engine/store orchestration & runtime switching
│   ├── milvus_client.py       # Milvus backend (HNSW index)
│   ├── local_vector_store.py  # SQLite + NumPy backend (zero-setup)
│   ├── vector_store.py         # abstract storage contract
│   ├── evaluation_metrics.py   # FAR/FRR/TAR/TRR/F1 + BenchmarkSuite
│   ├── threshold_tuning.py    # EER/ROC/DET threshold optimization
│   ├── utils.py               # base64/IO/similarity helpers
│   ├── face_processing/       # MTCNN & RetinaFace detectors + alignment
│   └── face_recognition/      # InsightFace, DeepFace, HaarFace engines
└── tests/                     # 98 unit + integration tests
```

## 📚 Documentation Map

| Document | For whom | Contents |
|---|---|---|
| [README_AR.md](README_AR.md) | Arabic speakers | Full Arabic edition of this page |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | Everyone | 5-minute setup walkthrough |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | End users | Everyday usage, recipes, best practices |
| [docs/API_REFERENCE.md](docs/API_REFERENCE.md) | Integrators | Every endpoint, schema, error, and example |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Operators | Every variable, default, and tuning advice |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engineers | Module design, data flow, extension points |
| [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | Contributors | Dev setup, code standards, adding engines |
| [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | DevOps | Docker, Milvus, TLS, scaling, backups |
| [docs/BENCHMARKING.md](docs/BENCHMARKING.md) | Data scientists | Benchmark + threshold-tuning workflows |
| [docs/SECURITY_GUIDE.md](docs/SECURITY_GUIDE.md) | Security reviewers | Threat model, hardening checklist |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Everyone | Symptom → fix for every common error |
| [docs/FAQ.md](docs/FAQ.md) | Everyone | 25+ answered questions |
| [docs/AI_GUIDE.md](docs/AI_GUIDE.md) | AI models & agents | Machine-oriented project map |
| [AGENTS.md](AGENTS.md) | AI coding agents | Repository conventions for agents |
| [llms.txt](llms.txt) | AI models | Structured project summary |

## 🤝 Contributing

Issues and pull requests are welcome! Read [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow (branching, commit style, test requirements) and [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) for the technical setup. Every PR must keep the test suite green — CI enforces it on three Python versions.

## 🔒 Security

Found a vulnerability? Please report it privately as described in [SECURITY.md](SECURITY.md) — do not open a public issue. Hardening guidance for deployments: [docs/SECURITY_GUIDE.md](docs/SECURITY_GUIDE.md).

## 📄 License

Released under the [MIT License](LICENSE) © 2024-2026 **Abdulaziz Mohammed Alqudimi** · Alqudimi Technology. Third-party components (InsightFace, DeepFace, Milvus, OpenCV…) remain under their own licenses, listed in the LICENSE file.

---

<div align="center">

**Maintained by** [**Abdulaziz Mohammed Alqudimi**](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology

⭐ **Star this repository if it helped you** ⭐

</div>
