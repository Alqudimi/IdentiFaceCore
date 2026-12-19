# FAQ — Frequently Asked Questions — IdentiFaceCore

**25+ real questions with direct answers.** Bilingual: English first, العربية below. Still stuck? [TROUBLESHOOTING.md](TROUBLESHOOTING.md) → [open an issue](../../issues/new/choose).

---

## General

**Q: What is IdentiFaceCore in one line?**
A: A REST face-recognition engine where both the AI library (InsightFace / DeepFace / offline HaarFace) and the vector storage (Milvus / local SQLite) are pluggable and switchable.

**Q: Is it free? Under what license?**
A: Yes — MIT License. See [LICENSE](../LICENSE). Third-party AI libraries keep their own licenses (Apache-2.0 / MIT).

**Q: Who maintains it?**
A: [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) (Alqudimi Technology). Contributions welcome via pull requests.

**Q: Can I use it commercially?**
A: Yes — MIT permits commercial use, modification, and distribution; keep the license notice. Check the licenses of the engine you enable (InsightFace code is Apache-2.0; note that some pretrained *models* have their own terms — verify for your jurisdiction).

**Q: Is there a web UI?**
A: No, by design: it's a headless API so any app (web, mobile, kiosk, script) can integrate. The [API reference](API_REFERENCE.md) ships copy-paste clients in Python, JavaScript, Java, C#, Go, and cURL.

## Installation & Setup

**Q: Minimum Python?**
A: 3.10. CI tests 3.10, 3.11, and 3.12.

**Q: Do I need Docker or Milvus to try it?**
A: No. `pip install` the 9 core packages and `python run.py server` — the `Auto` backend uses the offline HaarFace engine and the built-in SQLite store. Docker/Milvus only matter for scale.

**Q: Why does `pip install -r requirements.txt` feel heavy?**
A: It includes the optional high-accuracy engines (insightface/tensorflow). For the offline stack install the 9 core packages listed in the [README quick start](../README.md#getting-started) instead; requirements mark heavy extras with `python_version` markers.

**Q: Do I need a `.env` file?**
A: Optional — every setting has a sensible default. Copy `.env.example` when you want to customize; never commit `.env`.

**Q: Windows / macOS / Linux?**
A: All three work; CI covers Linux. On Windows, WSL2 is the smoothest path; native works with the offline stack.

## Usage

**Q: How do I register a person with multiple photos?**
A: Call `/face/register` once per photo with the same `person_id` in metadata. 3–5 angles noticeably reduce false rejections.

**Q: Why does registration reject multi-face photos?**
A: Ambiguity: which face is being enrolled? Crop to one face and retry. Recognition *does* accept multi-face images.

**Q: What similarity score means "same person"?**
A: Depends on engine + data. Start at the 0.6 default, then tune on your own pairs with `python run.py threshold pairs.json` (EER point). See [BENCHMARKING.md](BENCHMARKING.md).

**Q: Recognition returns empty matches — is that an error?**
A: No: `success: true` + empty `matches` means "no face reached the threshold" (or no face detected). Lower the threshold or improve photo quality if unexpected.

**Q: How many faces can it hold?**
A: Local store: comfortable to tens of thousands (vectors live in RAM). Milvus: millions and beyond. There's no hard code limit in either.

**Q: Can I change the engine while the server runs?**
A: Yes via `python run.py interactive` → `switch` (process-local). For whole deployments change `.env` and restart. Note: thresholds are engine-specific; re-tune after switching.

**Q: How do I delete a person's data?**
A: `/face/list` to find their `embedding_id`s (match on your metadata), then `DELETE /face/delete/{id}` each. See the delete recipe in the [user guide](USER_GUIDE.md).

## Security

**Q: Is authentication built in?**
A: Yes: set `API_KEY` and every endpoint except `/health` requires `X-API-Key` (or Bearer). Constant-time comparison; only a SHA-256 digest is kept in memory.

**Q: Is rate limiting built in?**
A: Yes: sliding window per client, default 100 req/60 s, `429` + `Retry-After` when exceeded. Tune via `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW`.

**Q: Is HTTPS provided?**
A: Not in-process; terminate TLS at a reverse proxy (nginx/Caddy/ALB). Checklist in [SECURITY_GUIDE.md](SECURITY_GUIDE.md).

**Q: Are face images stored?**
A: No — only the 512-float embedding and the JSON metadata you attach. Raw images are processed in memory and discarded.

## Development

**Q: How do I run the tests?**
A: `python -m unittest discover -s tests -p "test_*.py"` — 98 tests, fully offline.

**Q: How do I add a new recognition engine?**
A: Subclass `BaseFaceRecognizer`, implement the five methods, register it in the two factories (app + system_manager). Step-by-step: [ARCHITECTURE.md §7](ARCHITECTURE.md#7-extension-points).

**Q: How do I contribute?**
A: Read [CONTRIBUTING.md](../CONTRIBUTING.md) — focused PRs, tests for every change, docs updated in the same PR.

**Q: Do you accept documentation-only PRs?**
A: Absolutely — bilingual (EN/AR) doc improvements are the most wanted contributions.

**Q: Is there a code of conduct?**
A: Yes: [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md).

## Arabic — أسئلة بالعربية

**س: ما هو IdentiFaceCore؟**
ج: محرك تعرف على الوجوه بواجهة REST، تُبدَّل فيه مكتبة الذكاء الاصطناعي (InsightFace / DeepFace / HaarFace المحلي) ومحرك التخزين (Milvus / SQLite محلي) بحرية دون تغيير الكود.

**س: هل أحتاج Docker أو Milvus للتجربة؟**
ج: لا. ثبّت الحزم الأساسية وشغّل `python run.py server` — الوضع التلقائي يستخدم محرك HaarFace المتاح دائمًا ومخزن SQLite المدمج.

**س: هل الترخيص يسمح بالاستخدام التجاري؟**
ج: نعم، رخصة MIT. تحقق فقط من تراخيص النماذج المدربة لمكتبة المحرك التي تختارها.

**س: كيف أسجل شخصًا بعدة صور؟**
ج: استدعِ `/face/register` لكل صورة بنفس `person_id` في البيانات الوصفية. 3–5 زوايا تقلل الرفض الخاطئ بوضوح.

**س: ماذا يعني عدم وجود مطابقات في التعرف؟**
ج: ليس خطأ: `success: true` مع `matches` فارغة تعني أن لا وجه تجاوز العتبة. خفّض `RECOGNITION_THRESHOLD` أو حسّن جودة الصور.

**س: هل المصادقة وحدود المعدل مدمجة؟**
ج: نعم. اضبط `API_KEY` لتشغيل المصادقة (كل نقاط النهاية عدا `/health`)، و`RATE_LIMIT_REQUESTS`/`RATE_LIMIT_WINDOW` لحدود المعدل.

**س: هل تُخزَّن الصور نفسها؟**
ج: لا — يُخزَّن فقط متجه الاستدماج (512 رقمًا) والبيانات الوصفية التي ترفقها؛ الصور تُعالج في الذاكرة وتُنسى.

**س: كيف أحذف بيانات شخص؟**
ج: `/face/list` لإيجاد معرفاته ثم `DELETE /face/delete/{id}` لكل معرف.

**س: كيف أشغّل الاختبارات؟**
ج: `python -m unittest discover -s tests -p "test_*.py"` — 98 اختبارًا تعمل بلا إنترنت.

**س: كيف أساهم؟**
ج: اقرأ [CONTRIBUTING.md](../CONTRIBUTING.md) — نرحب بمساهمات التوثيق ثنائية اللغة خصوصًا.

---

More questions? [Open a Q&A issue](../../issues/new?template=question.md) · abodx1234freey@gmail.com
