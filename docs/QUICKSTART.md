# Quickstart — IdentiFaceCore (5 minutes)

**Goal:** a running face-recognition API on your machine, plus your first register→recognize round trip. If anything fails, [TROUBLESHOOTING.md](TROUBLESHOOTING.md) maps every common error to its fix.

---

## Step 0 — Prerequisites

- Python **3.10+** (`python --version`)
- pip and git
- ~200 MB disk
- No GPU, no Docker required for this quickstart

## Step 1 — Get the code

```bash
git clone https://github.com/Alqudimi/IdentiFaceCore.git
cd IdentiFaceCore
```

## Step 2 — (Recommended) Virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

## Step 3 — Install dependencies

**Minimal offline stack** (works instantly, no model downloads):

```bash
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn pymilvus
```

**Full stack** (adds InsightFace/DeepFace; downloads models on first run):

```bash
pip install -r requirements.txt
```

## Step 4 — Start the server

```bash
python run.py server
```

Expected output ends with:

```
IdentiFaceCore system initialized successfully
Starting IdentiFaceCore server on 0.0.0.0:5000
```

In `Auto` mode the log also states which engine was picked (`InsightFace`, `DeepFace`, or offline `HaarFace`).

## Step 5 — Verify

```bash
curl http://localhost:5000/health
```

```json
{"status":"healthy","backend":"local","recognizer":"HaarFace","total_embeddings":0, ...}
```

## Step 6 — Register your first face

Use any photo containing **exactly one** clear face (call it `photo.jpg`):

```bash
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 photo.jpg)"'", "metadata": {"name": "Me"}}'
```

Success:

```json
{"success":true,"embedding_id":"78b2aae2-d26d-45aa-b06c-c3cae190ce37","message":"Face registered successfully"}
```

> On Windows PowerShell, encode with:
> `[Convert]::ToBase64String([IO.File]::ReadAllBytes("photo.jpg"))` and paste it as `image_data`.

## Step 7 — Recognize

Second photo of the same person (`probe.jpg`):

```bash
curl -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" \
  -d '{"image_data": "'"$(base64 -w0 probe.jpg)"'", "top_k": 3}'
```

Expected:

```json
{"success":true,"matches":[{"embedding_id":"78b2...","similarity_score":0.89,"metadata":{"name":"Me"}}], "message":"Found 1 matches"}
```

🎉 **You have a working face-recognition system.**

## Step 8 — Secure it (2 minutes)

```bash
cp .env.example .env
# edit .env:
#   API_KEY=<generate: python -c "import secrets; print(secrets.token_urlsafe(32))">
```

Restart, then include the key on every request:

```bash
curl http://localhost:5000/face/count -H "X-API-Key: YOUR-KEY"
```

## Where to go next

| I want to… | Read |
|---|---|
| Use all 11 endpoints with examples in my language | [API_REFERENCE.md](API_REFERENCE.md) |
| Tune accuracy and thresholds for my data | [BENCHMARKING.md](BENCHMARKING.md) |
| Understand every configuration knob | [CONFIGURATION.md](CONFIGURATION.md) |
| Deploy with Milvus + Docker for real scale | [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) |
| Read best practices, recipes, workflows | [USER_GUIDE.md](USER_GUIDE.md) |
| Understand the design before modifying it | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Contribute code | [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) |

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
