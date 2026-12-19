# REST API Reference — IdentiFaceCore

**Complete reference for every endpoint, request schema, response schema, error code, and integration example.**

- Base URL (local): `http://localhost:5000`
- Content type: `application/json` for all request bodies
- Images: base64-encoded JPEG/PNG in the `image_data` field (raw base64 or a `data:image/...;base64,` URL — both accepted)
- Version: applies to IdentiFaceCore 1.1.0+

---

## Table of Contents

1. [Authentication](#authentication)
2. [Rate Limiting](#rate-limiting)
3. [Error Responses](#error-responses)
4. [Endpoints](#endpoints)
   - [`GET /health`](#get-health)
   - [`POST /face/register`](#post-faceregister)
   - [`POST /face/recognize`](#post-facerecognize)
   - [`GET /face/count`](#get-facecount)
   - [`GET /face/list`](#get-facelist)
   - [`GET /face/{id}`](#get-faceid)
   - [`DELETE /face/delete/{id}`](#delete-facerecognize-id) 
   - [`GET /system/stats`](#get-systemstats)
   - [`GET /system/config`](#get-systemconfig)
   - [`GET /metrics`](#get-metrics)
5. [Client Examples](#client-examples) (Python, JavaScript, cURL, Java, C#, Go)
6. [Recipes](#recipes) (batch import, duplicates, webhooks, monitoring)

---

## Authentication

When the server is configured with `API_KEY` (environment variable), every endpoint **except `/health`** requires the key. Send it in either header:

```
X-API-Key: <your-key>
```
or
```
Authorization: Bearer <your-key>
```

| Scenario | Result |
|---|---|
| Key valid | Request processed |
| Key missing | `401 {"error":"unauthorized","message":"Valid API key required."}` |
| Key invalid | `401` (same body) |
| No `API_KEY` configured | Auth disabled — a warning is logged at startup |

The key is compared with a **constant-time hash comparison** (`hmac.compare_digest`), and only a SHA-256 digest is kept in memory — the raw key is never stored. `/health` stays public so Docker/Kubernetes probes and uptime monitors keep working.

## Rate Limiting

Every client gets a **sliding window**: by default at most **100 requests per 60 seconds** (configurable via `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW`). `/health` has a separate, more generous budget so monitoring is never starved.

Exceeding the limit returns:

```
HTTP/1.1 429 Too Many Requests
Retry-After: 12
{"success": false, "error": "rate_limited", "message": "Too many requests. Please retry after 12 seconds."}
```

Client identity prefers `X-Forwarded-For` (first hop), then `X-Real-IP`, then the socket address — so the limit works correctly behind reverse proxies.

## Error Responses

All errors follow one shape:

```json
{
  "success": false,
  "message": "human-readable description"
}
```

| Code | Meaning | Typical cause |
|---|---|---|
| 400 | Bad request | invalid JSON, malformed base64, wrong request shape |
| 401 | Unauthorized | missing/invalid API key |
| 404 | Not found | unknown endpoint or embedding id |
| 405 | Method not allowed | e.g. `DELETE /health` |
| 413 | Payload too large | body exceeds the configured image size limit |
| 429 | Rate limited | too many requests in the window |
| 500 | Internal error | unexpected server fault (details only in server logs) |
| 503 | Not initialized | server starting up or failed init |

**Security note:** 500 responses never contain stack traces or exception text — internal details stay in the server log.

---

## Endpoints

### `GET /health`

Liveness/readiness probe. **No authentication.** Use it for Docker `HEALTHCHECK`, Kubernetes probes, and uptime monitors.

```bash
curl http://localhost:5000/health
```

```json
{
  "status": "healthy",
  "timestamp": "Sat, 19 Dec 2026 19:14:28 GMT",
  "version": "1.1.0",
  "backend": "local",
  "recognizer": "HaarFace",
  "collection_name": "identifacecore.db",
  "embedding_dimension": 512,
  "similarity_metric": "cosine",
  "total_embeddings": 1
}
```

| Field | Type | Notes |
|---|---|---|
| `status` | string | `healthy` or `unhealthy` |
| `timestamp` | string | server time, HTTP date format |
| `version` | string | server version |
| `backend` | string | `milvus` or `local` |
| `recognizer` | string | engine actually in use (`InsightFace`, `DeepFace`, `HaarFace`) |
| `total_embeddings` | int | number of stored faces |

---

### `POST /face/register`

Store one face. The image must contain **exactly one** face.

```bash
curl -X POST http://localhost:5000/face/register \
  -H "Content-Type: application/json" -H "X-API-Key: secret" \
  -d '{"image_data": "'"$(base64 -w0 photo.jpg)"'",
       "metadata": {"name": "Alice", "role": "employee", "department": "R&D"}}'
```

**Request body**

| Field | Type | Required | Notes |
|---|---|---|---|
| `image_data` | string | ✔ | base64 JPEG/PNG; `data:` URL prefix optional |
| `metadata` | object | ✖ | arbitrary JSON stored with the embedding |

**Response `201`**

```json
{
  "success": true,
  "embedding_id": "78b2aae2-d26d-45aa-b06c-c3cae190ce37",
  "message": "Face registered successfully"
}
```

**Errors**: `400` no face detected · `400` multiple faces detected · `400` invalid base64 · `413` image too large · `500` storage failure

> The returned `embedding_id` is the permanent handle for this face — store it in your application database linked to your user record. Multiple registrations create multiple embeddings (allowing several photos per person); combine them client-side via the `metadata` you attach.

---

### `POST /face/recognize`

Find the best matches for a probe image. All faces in the image are searched.

```bash
curl -X POST http://localhost:5000/face/recognize \
  -H "Content-Type: application/json" -H "X-API-Key: secret" \
  -d '{"image_data": "'"$(base64 -w0 probe.jpg)"'", "top_k": 5}'
```

**Request body**

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `image_data` | string | ✔ | — | base64 image |
| `top_k` | int | ✖ | `5` | max matches to return |

**Response `200`**

```json
{
  "success": true,
  "matches": [
    {
      "embedding_id": "78b2aae2-...",
      "similarity_score": 0.93,
      "metadata": {"name": "Alice", "role": "employee"}
    }
  ],
  "message": "Found 1 matches"
}
```

Matches are **sorted best-first** and only include results whose similarity ≥ `RECOGNITION_THRESHOLD` (default `0.6`). With no detected faces the response is still `200` with an empty `matches` array. With no match above threshold, `matches` is empty.

**Choosing a threshold:** start at `0.6` for InsightFace embeddings. Run the built-in threshold tuner on your own genuine/impostor pairs (`python run.py threshold pairs.json`) to find the EER-optimal value for your demographics and camera setup. See [BENCHMARKING.md](BENCHMARKING.md).

---

### `GET /face/count`

```bash
curl http://localhost:5000/face/count -H "X-API-Key: secret"
```

```json
{"success": true, "count": 1250}
```

---

### `GET /face/list`

Paginated listing for admin dashboards.

| Query param | Default | Range |
|---|---|---|
| `limit` | 50 | 1–200 |
| `offset` | 0 | ≥ 0 |

```bash
curl "http://localhost:5000/face/list?limit=10&offset=0" -H "X-API-Key: secret"
```

```json
{
  "success": true,
  "total": 1250,
  "limit": 10,
  "offset": 0,
  "items": [
    {"embedding_id": "78b2...", "metadata": {"name": "Alice"}, "created_at": "2026-12-19T19:14:28.123Z"}
  ]
}
```

---

### `GET /face/{id}`

Fetch a single stored embedding (vector + metadata).

```bash
curl http://localhost:5000/face/78b2aae2-d26d-45aa-b06c-c3cae190ce37 -H "X-API-Key: secret"
```

```json
{
  "success": true,
  "embedding_id": "78b2aae2-...",
  "embedding": [0.012, -0.087, "... 512 floats total ..."],
  "metadata": {"name": "Alice"}
}
```

`404` when the id does not exist.

---

### `DELETE /face/delete/{id}`

```bash
curl -X DELETE http://localhost:5000/face/delete/78b2aae2-d26d-45aa-b06c-c3cae190ce37 \
  -H "X-API-Key: secret"
```

```json
{"success": true, "message": "Face embedding deleted successfully"}
```

`404` when the id does not exist (or was already deleted).

---

### `GET /system/stats`

```bash
curl http://localhost:5000/system/stats -H "X-API-Key: secret"
```

```json
{
  "system_status": "running",
  "version": "1.1.0",
  "face_recognition_library": "HaarFace",
  "configured_library": "Auto",
  "face_detector": "HaarCascade (built-in)",
  "storage_backend": "local",
  "embedding_dimension": 512,
  "similarity_metric": "cosine",
  "recognition_threshold": 0.6,
  "authentication_enabled": true,
  "rate_limit": "1000/60s",
  "total_embeddings": 1,
  "collection_name": "live.db"
}
```

---

### `GET /system/config`

The effective runtime configuration. **Secrets are never included** — `api_key_configured` is a boolean, the key itself is redacted.

```json
{
  "success": true,
  "config": {
    "app_name": "IdentiFaceCore",
    "version": "1.1.0",
    "face_recognition_library": "Auto",
    "vector_store_backend": "auto",
    "milvus_host": "localhost",
    "milvus_port": 19530,
    "embedding_dimension": 512,
    "recognition_threshold": 0.6,
    "rate_limit_requests": 100,
    "rate_limit_window": 60,
    "max_image_payload_bytes": 10485760,
    "api_key_configured": false
  }
}
```

---

### `GET /metrics`

Prometheus-style plain text for scraping.

```
# HELP identifacecore_registered_faces Total registered face embeddings
# TYPE identifacecore_registered_faces gauge
identifacecore_registered_faces 1250
# HELP identifacecore_system_initialized Whether the system is initialized
# TYPE identifacecore_system_initialized gauge
identifacecore_system_initialized 1
```

Scrape config example (Prometheus):

```yaml
scrape_configs:
  - job_name: identifacecore
    metrics_path: /metrics
    static_configs:
      - targets: ["identifacecore-host:5000"]
    authorization:
      type: Bearer
      credentials: <your-api-key>
```

---

## Client Examples

### Python (requests)

```python
import base64
import requests

API = "http://localhost:5000"
HEADERS = {"X-API-Key": "secret"}

def register(path, meta):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post(f"{API}/face/register", headers=HEADERS,
                      json={"image_data": b64, "metadata": meta})
    r.raise_for_status()
    return r.json()["embedding_id"]

def recognize(path, top_k=3):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post(f"{API}/face/recognize", headers=HEADERS,
                     json={"image_data": b64, "top_k": top_k})
    r.raise_for_status()
    return r.json()["matches"]

uid = register("alice.jpg", {"name": "Alice"})
print("registered:", uid)
for m in recognize("probe.jpg"):
    print(f"{m['metadata'].get('name')}: {m['similarity_score']:.2f}")
```

### JavaScript / Node.js (fetch, Node 18+)

```javascript
const fs = require("fs/promises");
const API = "http://localhost:5000";
const KEY = "secret";

async function register(path, metadata) {
  const b64 = (await fs.readFile(path)).toString("base64");
  const res = await fetch(`${API}/face/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": KEY },
    body: JSON.stringify({ image_data: b64, metadata }),
  });
  if (!res.ok) throw new Error(`register failed: ${res.status}`);
  const data = await res.json();
  return data.embedding_id;
}

async function recognize(path, topK = 3) {
  const b64 = (await fs.readFile(path)).toString("base64");
  const res = await fetch(`${API}/face/recognize`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": KEY },
    body: JSON.stringify({ image_data: b64, top_k: topK }),
  });
  const data = await res.json();
  return data.matches;
}
```

### Browser (data-URL images work directly)

```javascript
async function recognizeFromFile(file) {
  const dataUrl = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.readAsDataURL(file);   // "data:image/jpeg;base64,..."
  });
  const res = await fetch("http://localhost:5000/face/recognize", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": KEY },
    body: JSON.stringify({ image_data: dataUrl, top_k: 3 }),
  });
  return (await res.json()).matches;
}
```

### Java (java.net.http, JDK 11+)

```java
import java.net.URI;
import java.net.http.*;
import java.nio.file.*;
import java.util.Base64;

public class IdentiFaceClient {
    private static final String API = "http://localhost:5000";

    public static void main(String[] args) throws Exception {
        byte[] image = Files.readAllBytes(Path.of("photo.jpg"));
        String b64 = Base64.getEncoder().encodeToString(image);
        String body = "{\"image_data\":\"" + b64 + "\",\"top_k\":3}";

        HttpClient client = HttpClient.newHttpClient();
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(API + "/face/recognize"))
                .header("Content-Type", "application/json")
                .header("X-API-Key", "secret")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();

        HttpResponse<String> response =
                client.send(request, HttpResponse.BodyHandlers.ofString());
        System.out.println(response.body());
    }
}
```

### C# (HttpClient)

```csharp
using System.Net.Http.Json;

var client = new HttpClient { BaseAddress = new Uri("http://localhost:5000") };
client.DefaultRequestHeaders.Add("X-API-Key", "secret");

var b64 = Convert.ToBase64String(File.ReadAllBytes("photo.jpg"));
var response = await client.PostAsJsonAsync("/face/recognize",
    new { image_data = b64, top_k = 3 });
response.EnsureSuccessStatusCode();
Console.WriteLine(await response.Content.ReadAsStringAsync());
```

### Go (net/http)

```go
package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
)

func main() {
	raw, _ := os.ReadFile("photo.jpg")
	b64 := base64.StdEncoding.EncodeToString(raw)
	payload, _ := json.Marshal(map[string]any{"image_data": b64, "top_k": 3})

	req, _ := http.NewRequest("POST", "http://localhost:5000/face/recognize",
		bytes.NewBuffer(payload))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-API-Key", "secret")

	res, err := http.DefaultClient.Do(req)
	if err != nil { panic(err) }
	defer res.Body.Close()
	body, _ := io.ReadAll(res.Body)
	fmt.Println(string(body))
}
```

---

## Recipes

### Batch import from a folder

```python
import base64, os, requests

API = "http://localhost:5000"
HEADERS = {"X-API-Key": "secret"}

for filename in os.listdir("people"):
    path = os.path.join("people", filename)
    name = os.path.splitext(filename)[0]
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post(f"{API}/face/register", headers=HEADERS,
                      json={"image_data": b64, "metadata": {"name": name}})
    print(name, "→", r.status_code)
```

### Preventing duplicates

The API deliberately allows several embeddings per person (accuracy improves with multiple angles). To enforce one-record-per-person in your app, check before registering:

```python
matches = recognize("new_photo.jpg", top_k=1)
if matches and matches[0]["similarity_score"] > 0.90:
    print("already registered as", matches[0]["metadata"].get("name"))
```

### Multi-photo enrollment

Register the same person 3–5 times (front, left, right, with/without glasses). At recognition time take the **max** similarity across their embeddings — it measurably reduces false rejections.

### Monitoring with curl + cron

```bash
# every minute: log face count and health
* * * * * curl -sf http://localhost:5000/health | grep -o '"status":"[a-z]*"'
* * * * * curl -sf http://localhost:5000/face/count -H "X-API-Key: secret"
```

### Full CRUD lifecycle

```bash
ID=$(curl -s -X POST .../face/register -d @reg.json | jq -r .embedding_id)
curl -s .../face/$ID                  # inspect
curl -s .../face/list?limit=100       # audit
curl -s -X DELETE .../face/delete/$ID # remove
```

---

## Versioning & Compatibility

Responses include a `version` field (health/stats). Breaking API changes bump the major version and are documented in [CHANGELOG.md](../CHANGELOG.md). Endpoints are additive within a major version: fields may be **added** to responses, never removed, so clients should ignore unknown fields.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
