# API — IdentiFaceCore

IdentiFaceCore exposes a full **REST API**. The complete endpoint reference — every schema, status code, and copy-paste client example (Python, JavaScript, Java, C#, Go, cURL) — lives in [API_REFERENCE.md](API_REFERENCE.md). The Arabic edition is [API_DOCUMENTATION.md](API_DOCUMENTATION.md).

Quick summary of the 11 endpoints:

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | public | liveness + store stats |
| POST | `/face/register` | key | store one face |
| POST | `/face/recognize` | key | best matches for a probe image |
| GET | `/face/count` | key | total registered |
| GET | `/face/list` | key | paginated listing |
| GET | `/face/{id}` | key | fetch one record |
| DELETE | `/face/delete/{id}` | key | remove one record |
| GET | `/system/stats` | key | runtime status |
| GET | `/system/config` | key | effective config (secrets redacted) |
| GET | `/metrics` | key | Prometheus text metrics |

Start the server with `python run.py server`, then try `curl localhost:5000/health`.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
