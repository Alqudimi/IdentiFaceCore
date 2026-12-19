# Troubleshooting — IdentiFaceCore

**Symptom → diagnosis → fix, for every error you are likely to hit.** Ordered by how often each one occurs. If your case is missing, [open an issue](../../issues/new?template=bug_report.md) with the log excerpt.

## Before You Start

1. **Read the actual error** — the first and last lines of a traceback carry most of the signal.
2. **Reproduce minimally** — smallest `curl` that fails.
3. **Collect environment facts** — OS, `python --version`, engine in use (`curl localhost:5000/health` shows `recognizer`), git commit.
4. **Check the log file** — `logs/identifacecore.log` (or your `LOG_FILE`) has full tracebacks the API never shows clients.

---

## 1. Installation & Startup

### `ModuleNotFoundError: No module named 'pymilvus'` (or flask/pydantic/cv2/…)
**Diagnosis:** core dependency missing.
**Fix:**
```bash
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn pymilvus
```
The heavy engines (insightface/tensorflow) are *optional* — missing ones are skipped in `Auto` mode, not fatal.

### `ValueError: Invalid FACE_RECOGNITION_LIBRARY: ...` at startup
**Diagnosis:** a typo in `.env`.
**Fix:** allowed values are `InsightFace`, `DeepFace`, `HaarFace`, `Auto`; `VECTOR_STORE_BACKEND` must be `milvus`, `local`, or `auto`; check [CONFIGURATION.md](CONFIGURATION.md) for the full validation table.

### Server starts then exits with "Failed to initialize system"
**Diagnosis:** look one log line up — usually `VECTOR_STORE_BACKEND=milvus` but Milvus is down, or an engine failed to load its model.
**Fix:** start Milvus (`docker compose up -d milvus`) or set `VECTOR_STORE_BACKEND=auto` (falls back to local). For engine load failures, keep `FACE_RECOGNITION_LIBRARY=Auto` or use `HaarFace` which never needs downloads.

### `Address already in use` on port 5000
**Fix:** change `FLASK_PORT` in `.env`, or stop the old process (`pkill -f "run.py server"` / `docker compose down`).

### InsightFace model download fails / hangs on first run
**Diagnosis:** the buffalo_l model downloads from GitHub on first use; corporate proxies often block it.
**Fix:** set `HTTPS_PROXY`, or pre-download `~/.insightface/models/buffalo_l` on a connected machine and copy it, or run offline with `FACE_RECOGNITION_LIBRARY=HaarFace`.

### Log directory error: `FileNotFoundError: .../logs/`
**Fix:** this was fixed in 1.1.0 (directories auto-create); update, or set `LOG_FILE=/tmp/identifacecore.log` as a workaround.

## 2. API errors (HTTP status codes)

### `401 {"error":"unauthorized"}`
**Diagnosis:** `API_KEY` is set on the server but the request lacks a valid key.
**Fix:** send `-H "X-API-Key: YOUR-KEY"` or `-H "Authorization: Bearer YOUR-KEY"`. If you intended open access, unset `API_KEY`. `/health` never needs a key.

### `429 {"error":"rate_limited"}`
**Diagnosis:** sliding-window limit hit (default 100 req/60s per client).
**Fix:** respect `Retry-After`; batch your work client-side; raise `RATE_LIMIT_REQUESTS` for trusted internal networks. Behind a proxy, make sure it forwards `X-Forwarded-For` or all clients share one limit bucket.

### `400 "No faces detected in the image"`
**Diagnosis:** the image decoded but no face passed detection — too small/blurred/backlit, or engine mismatch with photo style.
**Fix:** face ≥ 100×100 px, even lighting, face fully visible. If using `HaarFace` (its cascade is stricter), try a frontal photo or switch to `InsightFace`.

### `400 "Multiple faces detected..."` at registration
**Fix:** crop the photo to the single person (registration is one-face-only by design; recognition accepts group photos).

### `400 "Failed to decode base64 image"` / `Invalid or missing JSON body`
**Fix:** send `Content-Type: application/json`; base64 without line breaks (`base64 -w0` on Linux); both raw base64 and `data:image/...;base64,` data-URLs are accepted.

### `413 "Payload too large"`
**Fix:** resize/compress the image, or raise `MAX_IMAGE_PAYLOAD_BYTES` (default 10 MiB).

### `404` on `/face/{id}`
**Diagnosis:** id doesn't exist (or was deleted).
**Fix:** list valid ids with `/face/list`.

### `503 "System not initialized"`
**Diagnosis:** request arrived before init finished, or init failed.
**Fix:** wait for the "initialized successfully" log line; check startup errors.

### `500 "Registration failed due to an internal error"`
**Diagnosis:** anything unexpected — the traceback is in the server log only (never shown to clients).
**Fix:** read the log at the matching timestamp; if it mentions Milvus, check the Milvus container (`docker compose logs milvus`); if SQLite, check disk space and file permissions on `LOCAL_DB_PATH`.

## 3. Recognition quality

### Recognitions always come back empty
Checklist in order:
1. Same engine for enrollment and probe? (mixing engines makes scores incomparable — re-enroll after switching)
2. Threshold too high for your photo quality? Try 0.5 as a test, then tune properly ([BENCHMARKING.md](BENCHMARKING.md))
3. `MIN_FACE_SIZE` larger than the faces in your images?
4. Photos: frontal, unobstructed, ≥ 100×100 px?
5. Health shows `recognizer: HaarFace` but you installed InsightFace? Install the engine deps; `Auto` falls back silently (with a log warning).

### Too many wrong matches (false accepts)
Raise `RECOGNITION_THRESHOLD` (e.g. 0.6 → 0.7), add more enrollment angles, and re-tune on genuine/impostor pairs.

### Too many rejections (false rejects)
Lower the threshold slightly, add enrollment photos (glasses/no-glasses, angles, lighting), or switch to a stronger engine.

### Similarity scores look "low" (e.g. 0.55 for the same person)
Different engines produce different score scales — 0.55 with one engine can be a solid match while 0.75 is borderline for another. Never copy thresholds between engines; tune per engine with `run.py threshold`.

## 4. Storage & data

### Milvus connection refused
```bash
docker compose ps          # milvus healthy?
docker compose logs milvus | tail -30
curl localhost:9091/healthz   # Milvus health endpoint
```
Also verify `MILVUS_HOST/PORT` — inside compose it's `milvus:19530`, not `localhost`.

### Changed `EMBEDDING_DIMENSION` and old faces vanished
**Diagnosis:** dimension mismatch — old vectors are skipped by the local store (logged as warnings) or rejected by Milvus searches.
**Fix:** dimensions are engine-fixed (512 for all built-ins). If you truly changed it, wipe or migrate: re-enroll everyone.

### Local SQLite store issues
- **Disk full:** `df -h` on the `LOCAL_DB_PATH` volume.
- **Locked database:** another process holds it — stop duplicate servers (`ps aux | grep run.py`).
- **Corruption after a crash:** the store uses WAL; if SQLite reports corruption, restore from backup (you have one, right?).

### Milvus metadata VARCHAR overflow
Metadata is stored as ≤1 KB JSON. Keep your metadata tiny — pointers (`person_id`), not records; put the real profile data in your own database.

## 5. Performance

### Recognition is slow
1. Which engine? HaarFace < InsightFace < DeepFace in speed; check `recognizer` in `/health`.
2. `det_size` (640) / `MIN_FACE_SIZE` — big images cost more; resize client-side to ≤ 1080 px before encoding.
3. Local store past ~50k faces? Each search is O(n) — switch to Milvus (`VECTOR_STORE_BACKEND=milvus`) for HNSW sub-linearity.
4. One worker? Put gunicorn in front (`gunicorn -w 4 backend.app:app` — call `initialize_system()` first; see [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)).

### Memory grows over time
The local store holds all vectors in RAM (512 × 4 bytes ≈ 2 KB per face). 50k faces ≈ 100 MB — fine; millions → use Milvus. Rate-limiter state is bounded (sliding window auto-prunes).

## 6. Docker specifics

### App container restarts with "Failed to connect to Milvus"
The compose file wires `depends_on: milvus: service_healthy`, but Milvus's first boot can take ~90s. Options: wait and it recovers (`restart: unless-stopped` retries), or start Milvus first (`docker compose up -d milvus etcd minio` then `docker compose up identifacecore`).

### `curl` from host can't reach the container
Check the port mapping (`-p 5000:5000`) and that you used the mapped host port; from another container use the service name `identifacecore-app:5000`.

---

## Still stuck?

1. Search [existing issues](../../issues) — the fix may be there.
2. Gather: log excerpt (matching timestamp), `/health` output, failing request with the status code, your `.env` **with secrets removed**.
3. Open a [bug report](../../issues/new?template=bug_report.md) or email abodx1234freey@gmail.com.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
