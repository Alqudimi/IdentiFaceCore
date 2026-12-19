# Configuration Reference — IdentiFaceCore

**Every setting, its default, valid range, and tuning guidance.**

Settings are read from environment variables; a `.env` file in the project root is loaded automatically (`python-dotenv`). Real environment variables override `.env` values. Start from the annotated template:

```bash
cp .env.example .env
```

Changes take effect on restart (the file is read once at import). `GET /system/config` shows the live values (secrets redacted).

---

## Table of Contents

1. [Recognition](#recognition)
2. [Storage](#storage)
3. [Embedding & Matching](#embedding--matching)
4. [Detection](#detection)
5. [Server](#server)
6. [Security](#security)
7. [Logging](#logging)
8. [Validation Rules](#validation-rules)
9. [Preset Combos](#preset-combos)

---

## Recognition

### `FACE_RECOGNITION_LIBRARY` — default `Auto`

Which engine converts faces into embeddings.

| Value | Behavior |
|---|---|
| `InsightFace` | ArcFace buffalo_l model. Highest accuracy. Requires `pip install insightface onnxruntime` + first-run model download. |
| `DeepFace` | FaceNet family. Requires `pip install deepface tensorflow`. |
| `HaarFace` | Built-in offline engine: OpenCV cascade + deterministic HOG-style embedding. Zero downloads — always available. |
| `Auto` | Try InsightFace → DeepFace → HaarFace; use the first that loads. Best for portability. Logs which engine was chosen. |

**Guidance:** dev machines and CI → `HaarFace` (fast, offline, deterministic). Production → `InsightFace` or `Auto`. Educational projects → `DeepFace` to compare model families.

## Storage

### `VECTOR_STORE_BACKEND` — default `auto`

| Value | Behavior |
|---|---|
| `milvus` | Connect to the configured Milvus. Fails hard if unreachable. |
| `local` | SQLite + in-memory NumPy matrix. Single file, no server. |
| `auto` | Prefer Milvus; on failure log a warning and use local. |

### `MILVUS_HOST` / `MILVUS_PORT` — defaults `localhost` / `19530`

Milvus server address. With `docker-compose`, the service name `milvus` is used inside the compose network.

### `MILVUS_COLLECTION_NAME` — default `face_embeddings`

Milvus collection. Use separate collections per environment (e.g. `faces_prod`, `faces_staging`) on a shared Milvus instance.

### `LOCAL_DB_PATH` — default `data/identifacecore.db`

SQLite file for the local backend (directory is created automatically). Put it on a persistent volume in containers; back it up by copying the file (WAL mode: prefer `.backup` API or `sqlite3 .backup` while the server is stopped or lightly loaded).

## Embedding & Matching

### `EMBEDDING_DIMENSION` — default `512`

Vector size. Must equal the engine's output (512 for all three built-in engines). Changing it against a populated database makes old vectors invisible — drain/re-enroll when migrating engines whose dimensions differ.

### `SIMILARITY_METRIC` — default `cosine` · `cosine` | `euclidean`

- `cosine` — angle between vectors; robust to lighting/exposure. **Recommended** with L2-normalized embeddings.
- `euclidean` — straight-line distance; available for parity with legacy systems. Note: with euclidean, **lower = better**, and the local backend converts distances into pseudo-similarities internally.

### `RECOGNITION_THRESHOLD` — default `0.6` · range `0.0–1.0`

Minimum similarity to report a match. See [USER_GUIDE.md §1.4](USER_GUIDE.md) for how to choose, and run the tuner (`python run.py threshold pairs.json`) to measure the EER point for your data.

## Detection

### `FACE_DETECTOR` — default `MTCNN` · `MTCNN` | `RetinaFace`

External detector used with the InsightFace/DeepFace engines. HaarFace uses its built-in cascade and ignores this setting. RetinaFace finds more small/rotated faces; MTCNN is faster.

### `MIN_FACE_SIZE` — default `40` (pixels)

Faces smaller than this are ignored. Raise it on high-resolution cameras to cut false positives and processing time.

### `CONFIDENCE_THRESHOLD` — default `0.9` · range `0.0–1.0`

Minimum detector confidence. Higher = fewer spurious boxes.

## Server

### `FLASK_HOST` — default `0.0.0.0`

Bind address. `0.0.0.0` listens on all interfaces (needed in Docker); `127.0.0.1` for local-only access.

### `FLASK_PORT` — default `5000`

### `FLASK_DEBUG` — default `False`

**Never** enable in production: debug mode allows code execution from the debugger.

## Security

### `API_KEY` — default *(empty = disabled)*

When set, all endpoints except `/health` require the key (`X-API-Key` header or `Authorization: Bearer`). Generate one with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Store it in your secret manager (not in git). Rotate periodically; a restart is required to change it.

### `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW` — defaults `100` / `60`

Per-client sliding window (e.g. 100 requests / 60 s). `/health` gets a more generous budget automatically so monitoring is never starved. Exceeding returns `429` with `Retry-After`.

### `MAX_IMAGE_PAYLOAD_BYTES` — default `10485760` (10 MiB)

Bodies larger than 2× this are rejected with `413` before parsing. Typical base64 JPEGs of one face are 100–500 KB, so 10 MiB is generous; lower it (e.g. 2 MiB) if you want strict inputs.

## Logging

### `LOG_LEVEL` — default `INFO` · `DEBUG|INFO|WARNING|ERROR`

Use `DEBUG` to diagnose recognition issues (per-request engine/store decisions are logged).

### `LOG_FILE` — default `logs/identifacecore.log`

Directory is created as needed. Rotate with logrotate (sample in [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)); the file handler appends and reopens on rotation via copytruncate.

---

## Validation Rules

Invalid values fail fast at startup with a clear message (see `backend/config.py → Config.validate_config`):

| Rule | Error if violated |
|---|---|
| `FACE_RECOGNITION_LIBRARY` ∈ {InsightFace, DeepFace, HaarFace, Auto} | ValueError |
| `VECTOR_STORE_BACKEND` ∈ {milvus, local, auto} | ValueError |
| `SIMILARITY_METRIC` ∈ {cosine, euclidean} | ValueError |
| `FACE_DETECTOR` ∈ {MTCNN, RetinaFace} | ValueError |
| `0 ≤ RECOGNITION_THRESHOLD ≤ 1` | ValueError |
| `0 ≤ CONFIDENCE_THRESHOLD ≤ 1` | ValueError |
| `EMBEDDING_DIMENSION > 0` | ValueError |
| `RATE_LIMIT_REQUESTS > 0` and `RATE_LIMIT_WINDOW > 0` | ValueError |
| `MILVUS_PORT`, `FLASK_PORT` are valid ports (1–65535) | int conversion error |

## Preset Combos

Copy these `.env` blocks as starting points:

**Laptop demo (works anywhere, instantly)**
```bash
FACE_RECOGNITION_LIBRARY=HaarFace
VECTOR_STORE_BACKEND=local
API_KEY=
```

**Small team, one server, no Docker**
```bash
FACE_RECOGNITION_LIBRARY=InsightFace
VECTOR_STORE_BACKEND=local
RECOGNITION_THRESHOLD=0.65
API_KEY=<generated>
RATE_LIMIT_REQUESTS=200
```

**Production, docker-compose**
```bash
FACE_RECOGNITION_LIBRARY=InsightFace
VECTOR_STORE_BACKEND=milvus
MILVUS_HOST=milvus
RECOGNITION_THRESHOLD=0.70
API_KEY=<generated>
RATE_LIMIT_REQUESTS=300
RATE_LIMIT_WINDOW=60
FLASK_DEBUG=False
```

**CI / automated tests (as used in GitHub Actions)**
```bash
FACE_RECOGNITION_LIBRARY=HaarFace
VECTOR_STORE_BACKEND=local
LOCAL_DB_PATH=/tmp/identifacecore-test.db
LOG_FILE=/tmp/identifacecore-test.log
```

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
