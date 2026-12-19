# Changelog — IdentiFaceCore

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-19

### Added
- **Local vector store backend** (`backend/local_vector_store.py`): SQLite + NumPy similarity search with zero external services; `VECTOR_STORE_BACKEND` = `milvus` | `local` | `auto` (auto prefers Milvus and falls back to local).
- **Offline HaarFace engine** (`backend/face_recognition/local_recognizers.py`): OpenCV cascade detection + deterministic 512-D gradient-histogram embedding; `FACE_RECOGNITION_LIBRARY` gains `HaarFace` and `Auto` (InsightFace → DeepFace → HaarFace fallback).
- **API security** (`backend/security.py`): API-key authentication (`API_KEY`, `X-API-Key`/`Bearer`, SHA-256 + constant-time compare) and per-client sliding-window rate limiting (429 + `Retry-After`); `/health` stays public with a separate budget.
- **New endpoints**: `GET /face/count`, `GET /face/list` (paginated), `GET /face/{id}`, `GET /system/config` (secrets redacted), `GET /metrics` (Prometheus-style text).
- **Completed CLI modes**: `benchmark` now runs real checks (`run_basic_checks` probe round-trip, `run_with_dataset` for extraction/accuracy benchmarks) and `threshold` loads genuine/impostor pairs from JSON and reports the EER-optimal threshold.
- **Milvus client**: `get_embedding`, `list_embeddings`, `count` methods for parity with the local store.
- **Storage contract** (`backend/vector_store.py`): abstract `BaseVectorStore` documenting the backend interface.
- **AI-oriented docs**: `AGENTS.md`, `llms.txt`, `docs/AI_GUIDE.md` so LLMs and coding agents can navigate the project correctly.
- **New documentation**: `docs/QUICKSTART.md`, `docs/USER_GUIDE.md`, `docs/API_REFERENCE.md` (6-language client examples), `docs/CONFIGURATION.md`, `docs/BENCHMARKING.md`, `docs/SECURITY_GUIDE.md`; expanded `docs/ARCHITECTURE.md`, `docs/FAQ.md`, `docs/TROUBLESHOOTING.md`.
- **Tests**: 59 new tests (98 total) covering security, local store, offline recognizers, and full API integration via Flask's test client (`tests/test_security.py`, `tests/test_local_vector_store.py`, `tests/test_local_recognizers.py`, `tests/test_api_integration.py`).
- `.env.example` annotated template; `APP_NAME`/`APP_VERSION`/author metadata in `Config`.

### Changed
- `requirements.txt`: version ranges instead of hard pins; heavy ML extras gated behind `python_version < "3.13"` markers so the core installs everywhere.
- Pydantic v2 API everywhere (`.model_dump()` / `.model_dump_json()`), replacing deprecated `.dict()` / `.json()`.
- CI workflow: fixed invalid `${{{ hashFiles(...) }}}` expression; installs the core stack (offline engines) and runs the real test suite on 3.10/3.11/3.12 with smoke checks (CLI help, module imports).
- README (EN/AR) rewritten around the new capabilities with badges, diagrams, and complete doc map.
- Arabic API documentation now references real endpoints only (removed fictional `PUT /system/config`, `/face/search`, `/data/export`); local URLs instead of a placeholder host.

### Fixed
- `setup_logging` no longer duplicates handlers across re-invocations and no longer crashes when the log path has no directory component.
- Benchmark suite references the active vector store instead of hardcoding `milvus_client`.
- `/system/stats` reports the *effective* detector (built-in cascade when HaarFace is active).
- Error responses no longer leak exception details to clients; tracebacks go to the log file only.
- `.env` removed from version control (was tracked despite `.gitignore`).

### Security
- Oversized request bodies rejected with `413` before parsing (`MAX_IMAGE_PAYLOAD_BYTES`).
- Registration/recognition validate JSON bodies explicitly (`400` on malformed input).
- Server never echoes internal exception text back to HTTP clients.

## [1.0.0] - 2026-12-02

### Added
- Initial public release of the project structure and core functionality.
- Repository metadata: license (MIT), topics, and issue templates.

[1.1.0]: ../../releases/tag/v1.1.0
[1.0.0]: ../../releases/tag/v1.0.0
