# User Guide — IdentiFaceCore

**Everything an end user needs: day-to-day usage, recipes, and best practices.** No prior face-recognition experience required.

Related pages: [QUICKSTART.md](QUICKSTART.md) (install) · [API_REFERENCE.md](API_REFERENCE.md) (endpoints) · [CONFIGURATION.md](CONFIGURATION.md) (settings) · [FAQ.md](FAQ.md) · [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

---

## 1. Core Concepts (5-minute read)

### 1.1 What "face recognition" does here

IdentiFaceCore answers two questions:

1. **Register:** "Remember this face." → the system converts the photo into a 512-number fingerprint (an *embedding*) and stores it with a unique id.
2. **Recognize:** "Who is this?" → the system fingerprints the new photo and searches every stored fingerprint for the most similar ones, returning those above your confidence threshold.

It never returns a name by itself — it returns the **metadata you attached at registration** (name, role, employee id…). That separation keeps you in control of personal data.

### 1.2 The three engine tiers

| Engine | Accuracy | Speed | Setup | Use when |
|---|---|---|---|---|
| **InsightFace** (ArcFace) | ★★★★★ | fast (ONNX) | needs pip install + model download | production accuracy |
| **DeepFace** (FaceNet etc.) | ★★★★ | slower (TF) | needs pip install + downloads | alternative model family |
| **HaarFace** (built-in) | ★★ | instant | **zero setup, offline** | development, demos, CI, air-gapped networks |

The default `Auto` mode picks the best available: it tries InsightFace → DeepFace → HaarFace and logs which one it chose. You never get a broken server just because a heavy library is missing.

### 1.3 The two storage tiers

| Backend | Scale | Setup | Persistence |
|---|---|---|---|
| **Local** (SQLite + NumPy) | ~10⁴ faces | none — a file on disk | yes, `data/identifacecore.db` |
| **Milvus** | 10⁶–10⁹ faces | Docker compose stack | yes, volume-mounted |

`auto` backend prefers Milvus and silently falls back to Local — so the same `.env` works on your laptop (no Milvus) and your server (Milvus running).

### 1.4 The threshold, explained once

`RECOGNITION_THRESHOLD` (default 0.6, cosine similarity) is the **minimum similarity to call something a match**:

- **Raise it** (0.7–0.85) → fewer false accepts, more "unknown person" answers. For door access, start here.
- **Lower it** (0.4–0.5) → friendlier matching in bad lighting, more false accepts. For photo organization, start here.

The correct value depends on your camera, lighting, and demographics. Measure it with your own photos — see [BENCHMARKING.md](BENCHMARKING.md); the built-in tuner finds the value where False-Accept-Rate equals False-Reject-Rate (EER).

---

## 2. Everyday Workflows

### 2.1 Register a person properly

**The photo matters most.** For best results:

- One face per photo (the API rejects multi-face images for registration).
- Face fills at least 1/3 of the frame; eyes clearly visible.
- Even lighting, no strong shadows across the face.
- Neutral or mild expression, facing the camera (±15°).

**Multi-photo enrollment (recommended).** Register 3–5 photos of the same person: front, slight left, slight right, with glasses, different day. Each becomes its own embedding. At recognition time the person is matched by their *best* photo, which cuts false rejections roughly in half.

```bash
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"image_data": "'"$(base64 -w0 front.jpg)"'", "metadata": {"person_id": "E-1024", "name": "Alice", "angle": "front"}}'
# repeat with left.jpg, right.jpg, glasses.jpg … same person_id
```

**Metadata suggestions:** always include a stable `person_id` you control (employee number, national id hash). Add `name`, `department`, `angle`, `captured_at` — anything JSON-serializable. You can query and display these later; the system treats metadata as opaque.

### 2.2 Recognize someone

```bash
RESPONSE=$(curl -s -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"image_data": "'"$(base64 -w0 probe.jpg)"'", "top_k": 3}')
echo "$RESPONSE" | python -m json.tool
```

Reading the answer:

- `matches` is sorted best-first; `similarity_score` is 0..1 (cosine).
- **No match above threshold** → empty `matches` → treat as "unknown person".
- **Deciding match quality:** for access control accept only the top match and require it to be clearly above your threshold; for search applications show the top-5.

### 2.3 Manage the face database

```bash
curl -s http://localhost:5000/face/count -H "X-API-Key: $KEY"          # how many
curl -s "http://localhost:5000/face/list?limit=100" -H "X-API-Key: $KEY"  # browse
curl -s http://localhost:5000/face/$ID -H "X-API-Key: $KEY"            # inspect one
curl -s -X DELETE http://localhost:5000/face/delete/$ID -H "X-API-Key: $KEY"  # remove
```

**When someone leaves the organization, delete all their embeddings** — search `/face/list` for their `person_id` and delete each returned `embedding_id`.

### 2.4 Check system state

```bash
curl -s http://localhost:5000/health                 # no key needed
curl -s http://localhost:5000/system/stats -H "X-API-Key: $KEY"
curl -s http://localhost:5000/metrics -H "X-API-Key: $KEY" | head
```

---

## 3. Interactive Mode (REPL)

`python run.py interactive` gives a zero-client way to poke the system:

```
IdentiFaceCore> status      # what engine/store is live, thresholds, counts
IdentiFaceCore> switch      # toggle InsightFace <-> DeepFace (if installed)
IdentiFaceCore> detector    # toggle MTCNN <-> RetinaFace
IdentiFaceCore> stats       # vector store statistics
IdentiFaceCore> help
IdentiFaceCore> quit
```

Handy for: verifying a new engine loads before wiring it into production, and quick sanity checks after config changes.

## 4. Best Practices Checklist

**Photo quality**
- [ ] Faces ≥ 100×100 px in the image
- [ ] No sunglasses/masks for registration photos
- [ ] Consistent camera position for kiosk-style access points

**Accuracy**
- [ ] 3–5 enrollment photos per person
- [ ] Threshold tuned on *your* pairs (EER), not the default
- [ ] Re-tune after switching engines (ArcFace and FaceNet scores are not comparable)

**Security & privacy**
- [ ] `API_KEY` set in any shared/production environment
- [ ] HTTPS in front of the API (reverse proxy or nginx sidecar)
- [ ] Faces deleted when people leave; periodic audit with `/face/list`
- [ ] Storage volume encrypted at rest where the law requires
- [ ] Face data handled per your local biometric-privacy regulation (e.g., GDPR treats biometrics as special-category data)

**Operations**
- [ ] `/health` wired to your uptime monitor
- [ ] `/metrics` scraped by Prometheus or a cron logger
- [ ] Database backed up (the single SQLite file, or the Milvus volume)
- [ ] Log file rotated (see CONFIGURATION.md)

## 5. Common Recipes

**"Who just walked in?" kiosk logic**

```python
matches = recognize(current_frame)
if matches and matches[0]["similarity_score"] >= 0.75:
    greet(matches[0]["metadata"]["name"])
else:
    ask_to_register()
```

**Photo album deduplication** — group photos by person: register every face once with `metadata: {"album_tag": ...}`, then for each new photo recognize with `top_k=1` and a moderate threshold (0.55); unmatched faces get registered.

**Gradual rollover between engines** — because recognition is threshold-based per engine, keep the old engine running while enrolling fresh photos into the new one, compare `/face/count` growth, then cut over in `.env` and restart.

## 6. What To Do When Something Fails

1. `curl /health` — is the server up at all?
2. Check `status` in it says `unhealthy` → look at the server console/log file.
3. `401` → your `X-API-Key`/Bearer header doesn't match `API_KEY`.
4. `429` → you hit the rate limit; respect `Retry-After`.
5. Recognition always empty → threshold too high for your photo quality, or you registered with one engine and recognize with another (re-enroll after switching).
6. Still stuck → [TROUBLESHOOTING.md](TROUBLESHOOTING.md) then [FAQ.md](FAQ.md), then open an issue with the log excerpt.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
