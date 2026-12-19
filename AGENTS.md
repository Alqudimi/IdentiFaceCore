# AGENTS.md — IdentiFaceCore

Guidance for AI coding agents (and humans automating tasks) working in this repository. For a project overview read `README.md`; for the full machine map see `docs/AI_GUIDE.md`.

## Project summary

Python 3.10–3.12 REST face-recognition engine. Flask + Pydantic v2 API; pluggable engines (InsightFace / DeepFace / offline HaarFace) behind `BaseFaceRecognizer`; pluggable storage (Milvus / SQLite+NumPy local) behind a shared contract; API-key auth + sliding-window rate limiting; 98 offline unit/integration tests; CI matrix on 3.10/3.11/3.12.

## Environment setup (offline-safe)

```bash
python -m venv .venv && source .venv/bin/activate
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn pymilvus
export FACE_RECOGNITION_LIBRARY=HaarFace VECTOR_STORE_BACKEND=local LOCAL_DB_PATH=/tmp/t.db LOG_FILE=/tmp/t.log
python -m unittest discover -s tests -p "test_*.py"   # must end: OK (skipped=1)
```

Heavy ML libs (insightface/tensorflow) are optional — `Auto` mode falls back to the offline engine. Do not install them for routine work.

## Commands

| Task | Command |
|---|---|
| Full test suite | `python -m unittest discover -s tests -p "test_*.py"` |
| One module | `python -m unittest tests.test_security -v` |
| Boot the server | `python run.py server` (probe `curl localhost:5000/health`) |
| Benchmarks | `python run.py benchmark [dataset.json]` |
| Threshold tuning | `python run.py threshold pairs.json` |
| REPL | `python run.py interactive` |
| Lint (non-blocking) | `ruff check .` |

## Repository conventions

- **Layout**: everything server-side lives in `backend/`; `run.py` is the only top-level entry point; tests in `tests/` mirror module names.
- **Config**: all settings via environment/`.env`, centralized and validated in `backend/config.py`. Never hardcode tunables; never commit `.env` (git-ignored; template in `.env.example`).
- **Contracts**: engines implement `BaseFaceRecognizer`; storage implements the `backend/vector_store.py` contract (or mirrors `MilvusClient`'s method names). The app layer must not branch on which backend is active.
- **Errors**: `ValueError` → HTTP 400 with a client-safe message; all other exceptions → log the traceback, return a generic 500. Never leak exception text to clients.
- **Pydantic**: v2 API only — `.model_dump()` / `.model_dump_json()`, never `.dict()` / `.json()`.
- **Style**: type hints on public functions; Google-style docstrings with the project header (`Alqudimi Technology - IdentiFaceCore`); comments in English; match the existing formatting (no reformatting drives in PRs).
- **Tests**: unittest classes (no pytest fixtures needed); each new feature ships with tests; security-relevant changes must extend `tests/test_security.py` or `tests/test_api_integration.py`.
- **Docs**: user-visible changes update the relevant `docs/*.md` and `CHANGELOG.md` (Unreleased) in the same PR. README exists in EN + AR — keep both in sync.

## Definition of done for any change

1. Suite green: `python -m unittest discover -s tests -p "test_*.py"` → `OK`.
2. Server boots: `python run.py server` responds on `/health` within 10 s.
3. No new mandatory dependencies (optional extras with `python_version` markers are fine).
4. `ruff check .` no worse than before.
5. Relevant docs + CHANGELOG updated (EN; AR mirror when README content changed).
6. No secrets, tokens, or `.env` content in the diff.

## Common pitfalls

- Tests import `backend` modules via `sys.path` insertion — run them from the repo root.
- `python-dotenv` loads `.env` at import time: stale env vars from previous runs may leak into the next test run in the same shell. Export the offline vars (above) explicitly in CI/sandboxes.
- The local store keeps vectors in RAM: dimension changes vs. an existing DB file cause silent skips of mismatched rows — delete the DB or re-enroll.
- Recognition similarity scales differ per engine; re-tune thresholds after switching engines and re-enroll when dimension/engine changes.
- Milvus metadata is a 1 KB VARCHAR — validate metadata size client-side.
- `FACE_RECOGNITION_LIBRARY=Auto` logs the resolved engine — check logs before assuming which engine ran.

## Contact

Maintainer: Abdulaziz Mohammed Alqudimi (`abodx1234freey@gmail.com`) — security reports per `SECURITY.md`.
