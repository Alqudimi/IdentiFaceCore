# Security Guide — IdentiFaceCore

**Threat model, built-in protections, deployment hardening checklist, and privacy/compliance notes.**

Report vulnerabilities privately per [SECURITY.md](../SECURITY.md).

---

## 1. Threat Model (what we defend against)

| Threat | Example | Mitigation |
|---|---|---|
| Unauthorized API use | someone registers/faces queries your server | API-key auth (`APIKeyAuth`), constant-time compare |
| Abuse / DoS-lite | flood of recognition requests | per-client sliding-window rate limiter (429 + Retry-After) |
| Information leakage | stack traces, internals in error bodies | generic 500s; details only in server logs |
| Secret exposure | API key committed to git | `.env` git-ignored; `GET /system/config` redacts; key stored as SHA-256 in memory |
| Oversized payloads | 2 GB base64 blobs to exhaust RAM | `MAX_IMAGE_PAYLOAD_BYTES` guard → 413 |
| Probe starvation | monitoring killed by rate limits | `/health` has a separate, generous budget |
| Cross-tenant metadata leaks | one app reading another's faces | single-tenant by design: keys & data are per deployment; segregate via collections + API keys |

**Out of scope by design** (add at your layer): TLS termination, mTLS, JWT/OIDC identity, audit logging to SIEM, image content moderation.

## 2. Built-in Protections (what the code does today)

- **Authentication** — `X-API-Key` or `Authorization: Bearer` on all endpoints except `/health`. Comparison uses `hmac.compare_digest` over SHA-256 digests — the raw key never persists in process memory, and timing attacks gain nothing.
- **Rate limiting** — sliding window per client (`X-Forwarded-For` → `X-Real-IP` → socket). Default 100 req/60 s; health probes use a higher allowance. No external dependencies; unit-tested in `tests/test_security.py`.
- **Input validation** — Pydantic DTOs reject malformed bodies; base64 decode failures return 400; payload size guarded before parsing; deletion by id is parameterized everywhere (no string-built storage queries; the Milvus expression uses a validated uuid-format id).
- **Fail-closed init** — if any component fails to initialize, endpoints return 503 instead of half-working behavior.
- **Logs over leaks** — full exception details (including tracebacks) go to the log file; clients get `"Registration failed due to an internal error"`.

## 3. Hardening Checklist (production)

### Network
- [ ] Terminate **HTTPS** at a reverse proxy (nginx/Caddy/ALB) — the API itself is HTTP
- [ ] Bind `FLASK_HOST=127.0.0.1` when running behind a local proxy; use firewall rules otherwise
- [ ] Restrict Milvus (`19530`) and MinIO (`9000/9001`) to the compose network — never expose them publicly
- [ ] Run the compose stack on a dedicated network; enable Docker's internal DNS names only

### Authentication & secrets
- [ ] Generate a strong key: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
- [ ] Store it in a secret manager (Vault, AWS SM, k8s Secrets) — not in git, not in compose files
- [ ] Rotate on a schedule; restart required to apply a new key
- [ ] Different keys per environment (dev/staging/prod) and per consuming service

### Application
- [ ] `FLASK_DEBUG=False` (never debug mode in production — it enables remote code execution)
- [ ] Rate limits sized to your clients: kiosk polling every second needs ≥ 60/min; public APIs may want tighter
- [ ] `MAX_IMAGE_PAYLOAD_BYTES` lowered to your real image sizes (2 MiB is plenty for one face)
- [ ] Run as a non-root container user; gunicorn (already in requirements) instead of the dev server

### Data protection
- [ ] Back up `data/identifacecore.db` (local) or the Milvus volume — encrypted at rest
- [ ] Define a retention/deletion process: delete embeddings when people leave (search `/face/list` by your `person_id` metadata and `DELETE` each)
- [ ] Encrypt volumes where required (LUKS, cloud KMS)

### Monitoring
- [ ] Scrape `/metrics` (Prometheus) and alert on `identifacecore_system_initialized 0`
- [ ] Ship logs somewhere durable; alert on bursts of `401`/`429` (attack probing)
- [ ] Keep `/health` unauthenticated but network-restricted to your probes

## 4. Privacy & Compliance Notes

Face templates are **biometric data**. Depending on your jurisdiction you may be bound by GDPR (EU), BIPA (Illinois), PDPL (Saudi), or similar:

- **Lawful basis first** — consent or another legal ground before collecting face prints.
- **Data minimization** — store only embeddings + minimal metadata; keep names and HR records in your system of record, linked by `person_id`.
- **Subject rights** — implement access/erasure: `/face/list` + `/face/{id}` + `DELETE /face/delete/{id}` cover retrieval and removal.
- **DPIA** — do a Data Protection Impact Assessment for production deployments; this system is a processor component, you are the controller.
- **Retention policy** — automate deletion; an orphaned face database is a liability.

*This is engineering guidance, not legal advice — consult counsel for your jurisdiction.*

## 5. Security Regression Tests

The suite includes dedicated security tests — run them after any security-relevant change:

```bash
python -m unittest tests.test_security -v
python -m unittest tests.test_api_integration -v   # includes auth + no-leak assertions
```

Key assertions: 401 without/with-wrong key, Bearer form accepted, `/health` public, key never stored in plaintext, rate window behavior, error bodies without stack traces, `/system/config` without the key value.

## 6. Vulnerability Reporting

See [SECURITY.md](../SECURITY.md): report privately to **abodx1234freey@gmail.com** with details and reproduction. Please do not open public issues for vulnerabilities; you'll be credited in the advisory if desired.

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
