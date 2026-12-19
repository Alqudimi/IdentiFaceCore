# Architecture — IdentiFaceCore

**Module design, data flow, contracts, and extension points.** For the practical setup see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md); this page explains *why* the code is shaped the way it is.

---

## 1. Design Goals

1. **Swappable engines** — every face-recognition library hides behind one abstract interface, so adding a fourth engine never touches the API layer.
2. **Swappable storage** — Milvus and the local store implement the same contract; the rest of the system cannot tell them apart.
3. **Graceful degradation** — missing heavy dependencies and unreachable databases degrade to workable defaults instead of crashing (`Auto` modes).
4. **Fail fast on misconfiguration** — invalid env values raise at import with precise messages (`Config.validate_config`), while *runtime* uncertainty resolves to fallbacks.
5. **Testable offline** — the entire 98-test suite runs without network, GPU, models, or Docker.

## 2. Component Map

```
                        run.py (CLI)
                             │  server / benchmark / threshold / interactive
                             ▼
              ┌──────── backend/app.py (Flask) ────────┐
              │  routes, request validation, errors    │
              │  SecurityMiddleware (auth + rate limit) │
              └──────────────┬─────────────────────────┘
                             │ uses
             ┌───────────────┼───────────────────────┐
             ▼               ▼                       ▼
     SystemManager     models.py (Pydantic)    security.py
     (orchestrator)    request/response DTOs   APIKeyAuth · RateLimiter
             │
   ┌─────────┴──────────┬──────────────────────────────┐
   ▼                    ▼                              ▼
face_recognition/   face_processing/            vector store layer
 BaseFaceRecognizer  FacePreprocessor           vector_store.py (contract)
 InsightFaceRecognizer  MTCNNDetector            milvus_client.py
 DeepFaceRecognizer    RetinaFaceDetector        local_vector_store.py
 HaarFaceRecognizer  (local_recognizers.py)      (SQLite + NumPy)
                             │
                             ▼
                  evaluation_metrics.py · threshold_tuning.py
                  (BenchmarkSuite, ThresholdTuner, EvaluationMetrics)
```

## 3. Layer Responsibilities

### 3.1 API layer — `backend/app.py`

- 11 routes, all JSON in/out; images arrive base64 in `image_data`.
- `initialize_system()` builds the stack once at startup and parks components in module globals; routes read those globals.
- **Security middleware** is registered via `Flask.before_request`: it enforces rate limits first (public and protected paths have separate budgets), then API-key auth. `/health` is exempt so probes never fail during an incident.
- Error discipline: `ValueError` from decoding/validation echoes to the client as `400`; everything else becomes a generic `500` with details only in logs — stack traces never leave the server.

### 3.2 Orchestration — `backend/system_manager.py`

`SystemManager` mirrors the app layer without Flask: `initialize()`, `switch_face_recognizer()`, `switch_face_detector()`, `register_face()`, `recognize_faces()`, `get_system_status()`. Key decisions:

- **Auto resolution order** `InsightFace → DeepFace → HaarFace` for engines; `milvus → local` for storage.
- **Safe switching**: a new engine is fully constructed and loaded *before* the old reference is replaced — a failed switch leaves the running engine untouched.
- Used directly by the CLI (`benchmark`, `threshold`, `interactive`), so those modes share exactly the same wiring as the HTTP server.

### 3.3 Engine abstraction — `backend/face_recognition/`

`BaseFaceRecognizer` (ABC) defines the contract: `load_model()`, `detect_faces()`, `align_face()`, `get_embedding()`, `process_image()`, `is_model_loaded()`. Implementations:

| File | Engine | Notes |
|---|---|---|
| `insightface_recognizer.py` | InsightFace | FaceAnalysis pipeline (buffalo_l/ArcFace), 512-D, overrides `process_image` for the optimized built-in path |
| `deepface_recognizer.py` | DeepFace | FaceNet-family models via the DeepFace API |
| `local_recognizers.py` | **HaarFace** + `LocalEmbeddingEngine` | pure OpenCV: Haar cascade detection, alignment by padded crop, deterministic 8×8×8 gradient-orientation histogram embedding (512-D, L2-normalized) |

`LocalEmbeddingEngine` exists so the whole product works with **zero downloads** — and doubles as the CI engine and a template for new deterministic engines.

### 3.4 Detection — `backend/face_processing/`

`FacePreprocessor` fronts `MTCNNDetector` and `RetinaFaceDetector` (both implement `load_model`, `detect_faces`, `detect_faces_with_landmarks`, `align_face`). Both convert BGR→RGB internally since their libraries expect RGB. HaarFace bypasses this package entirely — its cascade *is* the detector.

### 3.5 Storage contract — `backend/vector_store.py` + implementations

`BaseVectorStore` (ABC) requires: `initialize`, `insert_embedding`, `search_similar`, `delete_embedding`, `get_embedding`, `list_embeddings`, `count`, `get_stats`, `shutdown`.

| | `MilvusClient` | `LocalVectorStore` |
|---|---|---|
| Persistence | Milvus collection (HNSW, COSINE metric) | SQLite file + WAL |
| Search | server-side ANN (`ef=64`) | vectorized NumPy cosine/euclidean over an in-memory float32 matrix |
| Thread safety | Milvus SDK handles it | one re-entrant lock around the connection; matrix rebuilt on delete |
| Extras | `create_collection`, `load_collection` kept for API compatibility | same method names so callers never branch on backend |

The similarity search returns `(id, score, metadata)` tuples sorted best-first, thresholds applied at the store level so both backends behave identically to callers.

### 3.6 Security — `backend/security.py`

- `APIKeyAuth` stores only `sha256(key)`; comparison via `hmac.compare_digest` (constant-time). Accepts `X-API-Key` or `Authorization: Bearer`.
- `RateLimiter` is a sliding window of `deque[timestamp]` per client key; `X-Forwarded-For` → `X-Real-IP` → socket address identifies clients behind proxies.
- Both are plain Python — no Flask-Limiter dependency, trivially unit-testable.

### 3.7 Measurement — `evaluation_metrics.py`, `threshold_tuning.py`

`EvaluationMetrics` accumulates TP/FP/TN/FN + timings → accuracy, precision, recall, F1, FAR, FRR, TAR, TRR, EER. `BenchmarkSuite` adds extraction/accuracy/scalability benchmarks plus `run_basic_checks()` (a self-test probe insert/search/delete round trip). `ThresholdTuner` sweeps 1000 candidate thresholds to minimize EER (or maximize accuracy/F1) and renders ROC/DET curves.

## 4. Request Lifecycle (recognize)

```
POST /face/recognize
  → before_request: rate limit (429?) → auth (401?)
  → route: system initialized? (503)
  → payload size guard (413) → JSON parse (400) → Pydantic validation (400)
  → base64 → image decode (400 on failure)
  → recognizer.process_image: detect → align → embed (per face)
  → store.search_similar(embedding, top_k, threshold) per face
  → merge, sort by score desc, cap top_k
  → FaceRecognitionResponse → 200 JSON
```

Failure at any stage is logged with the module's logger; clients receive only the status code and a safe message.

## 5. Data Model

**Registered face record** = `{ id (uuid4) · embedding [512 floats, L2-normalized] · metadata (JSON, ≤1 KB serialized) · created_at }`. Milvus stores metadata as a JSON VARCHAR column; SQLite as a TEXT column. Embeddings are opaque to the store — dimension comes from config, so an engine change that alters dimension requires re-enrollment.

**Important consequence:** recognition quality parameters (threshold, metric) belong to the *engine pair + dataset*, not to the system globally; that is why tuning tooling is first-class.

## 6. Threading & Concurrency

- Flask serves with threaded workers (gunicorn in production). All shared state is either immutable-after-init (recognizer, store) or lock-protected (`RateLimiter`, SQLite connection).
- The local store keeps the NumPy matrix in memory; inserts append, deletes rebuild from SQLite — O(n) on delete, O(1) amortized on insert, and search is a single BLAS-parallel dot product.
- Milvus flushes after insert/delete for durability; for bulk loads batch inserts before a single flush.

## 7. Extension Points

| To add… | Do this |
|---|---|
| A new engine | Subclass `BaseFaceRecognizer`, implement the 5 methods, add to `_make_recognizer` in `system_manager.py` and `_select_recognizer` in `app.py`, plus `LIBRARY_ORDER` for Auto mode |
| A new detector | Implement the detector interface in `face_processing/`, register in `FacePreprocessor.load_detector` |
| A new vector DB | Subclass `BaseVectorStore` (or mirror `MilvusClient`'s method names), add a branch in the two backend factories |
| New endpoints | Add route in `app.py`, Pydantic DTO in `models.py`; keep error discipline (ValueError→400, else→500) |
| Auth provider (JWT, OIDC) | Replace `APIKeyAuth.is_authenticated` — the middleware calls it, nothing else changes |

## 8. Known Trade-offs

- **Local backend scale** — the in-memory matrix is simple and fast but O(n) RAM; switch to Milvus beyond ~50k faces.
- **Local backend delete cost** — matrix rebuild per delete; acceptable for admin operations, not for high-churn pipelines (yet).
- **Metadata size** — 1 KB per face, encouraging you to keep the real records in your own database and only pointers here.
- **API-key auth, not mTLS/JWT** — right-sized for an internal service; put a TLS-terminating proxy in front for public exposure.
- **Runtime switching is process-local** — a switch affects one worker process; coordinate via config + restart for fleets.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
