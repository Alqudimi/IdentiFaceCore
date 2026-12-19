# AI & Agent Guide — IdentiFaceCore

**A machine-oriented map of this repository: what it is, where everything lives, how to run and change it safely.** Written for LLMs (ChatGPT, Claude, Gemini, DeepSeek…), coding agents (Copilot, Cursor, ZCode…), and humans who prefer dense, structured context.

Companion files: [`AGENTS.md`](../AGENTS.md) (conventions for coding agents) · [`llms.txt`](../llms.txt) (one-page project summary).

---

## 1. Project fact sheet

| Key | Value |
|---|---|
| Purpose | RESTful face-recognition engine with pluggable AI libraries and pluggable vector storage |
| Language | Python 3.10–3.12 (no JS/frontend) |
| API framework | Flask (+ flask-cors), Pydantic v2 DTOs |
| Storage | Milvus 2.3+ via pymilvus **or** SQLite+NumPy local backend (auto-fallback) |
| Engines | InsightFace (ArcFace), DeepFace (FaceNet), built-in offline HaarFace (OpenCV cascade + HOG-style embedding) |
| Entry point | `run.py` → modes: `server` · `benchmark [data]` · `threshold pairs.json` · `interactive` |
| Tests | `python -m unittest discover -s tests -p "test_*.py"` — 98 tests, fully offline |
| CI | `.github/workflows/ci.yml` — Python 3.10/3.11/3.12 matrix |
| License | MIT © Abdulaziz Mohammed Alqudimi (see LICENSE) |
| Version | 1.1.0 (see CHANGELOG.md) |

## 2. File → responsibility index

```
run.py                          CLI dispatcher; sets sys.path for backend/
backend/app.py                  Flask app: 11 routes, init, SecurityMiddleware wiring
backend/config.py               ALL settings from env; Config.validate_config() fails fast
backend/models.py               Pydantic DTOs for every request/response
backend/security.py             APIKeyAuth (sha256+constant-time), RateLimiter (sliding window)
backend/system_manager.py       Engine/store orchestration, Auto fallback, safe switching
backend/vector_store.py         Abstract storage contract (BaseVectorStore)
backend/milvus_client.py         Milvus implementation (HNSW, COSINE)
backend/local_vector_store.py   SQLite + NumPy implementation (zero-setup)
backend/evaluation_metrics.py   EvaluationMetrics + BenchmarkSuite (accuracy/throughput/scalability)
backend/threshold_tuning.py     ThresholdTuner (EER/ROC/DET sweep)
backend/utils.py                base64↔image, similarity math, logging setup
backend/face_processing/        FacePreprocessor + MTCNN + RetinaFace detectors
backend/face_recognition/      BaseFaceRecognizer + InsightFace + DeepFace + HaarFace
tests/test_config.py …          unit + integration suites (98 tests)
docs/                           human documentation (see §7)
```

## 3. The three contracts to respect when extending

1. **Recognizer** (`backend/face_recognition/base_recognizer.py`): `load_model() -> bool`, `detect_faces(image)->[(x,y,w,h)]`, `align_face(image,bbox)`, `get_embedding(face)->[float]|None`, `process_image(image)->[[float]]`, `is_model_loaded()`. Register new engines in: `system_manager._make_recognizer`, `system_manager.LIBRARY_ORDER`, `app._select_recognizer`, `config` validation list, `docs`.
2. **Storage** (`backend/vector_store.py`): `initialize`, `insert_embedding(id, vector, metadata)`, `search_similar(vector, top_k, threshold) -> [(id, score, metadata)]` sorted best-first, `delete_embedding`, `get_embedding`, `list_embeddings`, `count`, `get_stats`, `shutdown`. Milvus keeps extra compat methods (`connect`, `create_collection`, `load_collection`) — mirror them if your backend plugs into existing code paths.
3. **Error discipline** (app.py): `ValueError` → 400 with message; everything else → log full traceback, return generic 500. Never echo exceptions to clients.

## 4. Configuration at a glance (defaults)

`FACE_RECOGNITION_LIBRARY=Auto` (InsightFace→DeepFace→HaarFace) · `VECTOR_STORE_BACKEND=auto` (milvus→local) · `EMBEDDING_DIMENSION=512` · `SIMILARITY_METRIC=cosine` · `RECOGNITION_THRESHOLD=0.6` · `FACE_DETECTOR=MTCNN` · `API_KEY=` (empty = auth off) · `RATE_LIMIT_REQUESTS=100` per `RATE_LIMIT_WINDOW=60`s · `FLASK_PORT=5000` · `LOCAL_DB_PATH=data/identifacecore.db` · full table in [docs/CONFIGURATION.md](CONFIGURATION.md).

## 5. API surface (v1.1.0)

`GET /health` (public) · `POST /face/register` · `POST /face/recognize` · `GET /face/count` · `GET /face/list?limit&offset` · `GET /face/{id}` · `DELETE /face/delete/{id}` · `GET /system/stats` · `GET /system/config` (redacted) · `GET /metrics` (Prometheus text).

Auth: `X-API-Key: <key>` or `Authorization: Bearer <key>` on all but `/health`. Limits: sliding window per client, `429` + `Retry-After`. Bodies: JSON with base64 `image_data` (raw or data-URL). Full schemas and 6-language client examples: [docs/API_REFERENCE.md](API_REFERENCE.md).

## 6. Safe change recipe (for agents)

1. **Reproduce** — run the full suite before touching anything; note failures (should be 0).
2. **Plan** — identify which contract (§3) your change touches; read that file completely first.
3. **Implement** — keep the diff minimal; no new dependencies without strong justification.
4. **Test** — add/extend tests in `tests/` mirroring existing style (unittest, no pytest fixtures needed); run the single module, then the whole suite.
5. **Lint** — `ruff check .` (non-blocking in CI, but keep it clean).
6. **Docs** — update the relevant `docs/*.md` and `CHANGELOG.md` (Unreleased section) in the same PR.
7. **Verify** — `python run.py server` boots; `curl /health` responds; live smoke: register→recognize round trip.

**Environment for offline tests** (mirrors CI):
```bash
export FACE_RECOGNITION_LIBRARY=HaarFace VECTOR_STORE_BACKEND=local LOCAL_DB_PATH=/tmp/t.db LOG_FILE=/tmp/t.log
python -m unittest discover -s tests -p "test_*.py"
```

**Never do:** commit `.env`; weaken auth defaults; echo exceptions to clients; hardcode credentials; write outside the repo; bypass `BaseFaceRecognizer`/`BaseVectorStore` contracts; use deprecated pydantic v1 API (`.json()`/`.dict()`) — use `.model_dump_json()`/`.model_dump()`.

## 7. Documentation index (what lives where)

| Path | Purpose |
|---|---|
| `README.md` / `README_AR.md` | Project overview (EN/AR), quick start |
| `docs/QUICKSTART.md` | 5-minute install-to-recognize |
| `docs/USER_GUIDE.md` | End-user workflows, best practices |
| `docs/API_REFERENCE.md` | Complete REST reference + client examples |
| `docs/CONFIGURATION.md` | Every env var and tuning advice |
| `docs/ARCHITECTURE.md` | Component design, data flow, extension points |
| `docs/DEVELOPER_GUIDE.md` | Dev setup, code standards, PR checklist |
| `docs/DEPLOYMENT_GUIDE.md` | Docker/Milvus/production |
| `docs/BENCHMARKING.md` | Accuracy & threshold-tuning workflows |
| `docs/SECURITY_GUIDE.md` | Threat model & hardening |
| `docs/TROUBLESHOOTING.md` | Symptom → fix table |
| `docs/FAQ.md` | Q&A |
| `docs/AI_GUIDE.md` | **This file** |
| `AGENTS.md` | Coding-agent conventions |
| `llms.txt` | Compact project summary for LLM ingestion |

## 8. Fast answers to likely questions

- **"How do I run this without the internet?"** `pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn` then `python run.py server` — Auto mode lands on the offline HaarFace engine.
- **"Why are vectors 512-D?"** All three engines emit 512-D, L2-normalized; the store is dimension-agnostic (config-driven).
- **"Cosine or euclidean?"** Cosine — embeddings are L2-normalized, so it's robust and well-understood; euclidean supported for legacy parity.
- **"Where is the web UI?"** There isn't one; this is a headless API (by design — integrate from any language, see API_REFERENCE examples).
- **"Why HaarFace when InsightFace is better?"** Portability and CI: always available, no downloads, deterministic — production deployments switch engines via env, not code.
- **"How is a person represented?"** N embeddings (one per enrollment photo) + your metadata; the API is id-agnostic, your app links ids to persons via metadata.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
