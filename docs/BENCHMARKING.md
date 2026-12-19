# Benchmarking & Threshold Tuning — IdentiFaceCore

**How to measure your deployment's accuracy and speed, and pick the recognition threshold that is right for *your* data — not a guess.**

Tools used: `BenchmarkSuite` and `EvaluationMetrics` (`backend/evaluation_metrics.py`), `ThresholdTuner` (`backend/threshold_tuning.py`), driven by the CLI:

```bash
python run.py benchmark [dataset.json]
python run.py threshold pairs.json
```

---

## 1. Why measure?

A face-recognition threshold of 0.6 means nothing by itself — similarity score distributions differ between engines (ArcFace vs FaceNet vs the local engine), cameras, lighting, and demographics. Without measuring:

- too high a threshold → genuine users rejected (False Reject Rate, FRR);
- too low a threshold → strangers accepted (False Accept Rate, FAR).

The sweet spot is data-driven. IdentiFaceCore ships the tooling so you can compute FAR/FRR/EER curves on your own photo pairs and choose the operating point that matches your risk appetite.

## 2. Concepts (30 seconds)

| Term | Meaning |
|---|---|
| **Genuine pair** | two photos of the *same* person |
| **Impostor pair** | photos of *two different* people |
| **FAR** | fraction of impostor pairs wrongly *accepted* |
| **FRR** | fraction of genuine pairs wrongly *rejected* |
| **TAR / TRR** | the correct counterparts (true accept/reject rates) |
| **EER** | the threshold where FAR = FRR — the standard single-number summary; lower is better |
| **AUC** | area under the ROC curve; 1.0 = perfect separation |

## 3. Prepare a pairs file

Create `pairs.json` (embedding lists come from any engine; typically you extract them via a small script or from `/face/{id}`):

```json
{
  "genuine":  [[[0.12, -0.3, "...512 values..."], [0.11, -0.29, "..."]],
               ["...another pair of the same person..."]],
  "impostor": [["...two different people..."], ["..."]]
}
```

**How many pairs?** 100+ genuine and 500+ impostor pairs give a stable EER. Fewer still produce usable curves, just noisier ones.

**Where do I get embeddings?** Register photos via `/face/register`, read each vector from `GET /face/{id}`, and label pairs yourself. The metadata you attach at registration is a convenient place to keep track.

## 4. Find your optimal threshold

```bash
python run.py threshold pairs.json
```

Output (log):

```
Loaded 120 genuine and 600 impostor pairs from pairs.json
Optimal threshold (EER): 0.5832
EER: 0.0321
Accuracy: 0.9679
Threshold analysis completed. Report saved to threshold_analysis.json
```

Then set it:

```bash
# .env
RECOGNITION_THRESHOLD=0.58
```

and restart. `threshold_analysis.json` contains the full sweep (FAR/FRR per candidate threshold) plus ROC curve data — plot `fpr` vs `tpr` from it to visualize the trade-off.

**Choosing by risk instead of EER:** open the analysis JSON, pick the threshold where FAR ≤ your tolerated ceiling (e.g. 1-in-10,000 ≈ 0.0001 for door access), and accept the resulting FRR. EER balances both errors equally; real deployments usually want FAR far lower than FRR.

## 5. Run performance benchmarks

### Without a dataset — self-check probe

```bash
python run.py benchmark
```

`run_basic_checks()` verifies the live stack: recognizer loaded, store reachable, and a timed probe insert → count → search → delete round trip. Output lands in `benchmark_report.json` under `basic_checks` — useful as a post-deploy smoke test.

### With a dataset — extraction & accuracy

Prepare `dataset.json`:

```json
{
  "images": ["<base64 image 1>", "<base64 image 2>"],
  "pairs":  [["<base64 a>", "<base64 b>", true],
             ["<base64 c>", "<base64 d>", false]]
}
```

- `images` → measures extraction throughput (faces/image, ms/image, success rate) over 10 iterations each.
- `pairs` → runs genuine/impostor comparisons through the full pipeline and reports accuracy, precision, recall, F1, FAR, FRR, TAR, TRR, EER plus per-class score statistics and the confusion matrix.

```bash
python run.py benchmark dataset.json
```

### What to look for in the report

| Metric | Healthy signal | If it looks bad… |
|---|---|---|
| success_rate (extraction) | ≥ 0.95 on clear photos | check `MIN_FACE_SIZE` / photo quality |
| avg_extraction_time | engine-dependent; HaarFace ≪ InsightFace | cold model load, check disk/CPU |
| accuracy / F1 | context-dependent; compare across engines | threshold off; re-tune (§4) |
| FAR @ your threshold | below your risk ceiling | raise threshold or improve enrollment photos |
| FRR @ your threshold | below your annoyance ceiling | more enrollment angles, or lower threshold |

### Scalability benchmark (API/library use)

`BenchmarkSuite.benchmark_scalability([1000, 10000], query_images)` fills the store with dummy vectors and reports query latency per size — quantify the switch point to Milvus with real numbers instead of guessing (the local store is O(n) per search; Milvus is sub-linear via HNSW).

## 6. Comparing engines fairly

1. **Fix the data.** Same pairs file, same order, same thresholds sweep for every engine.
2. **Re-extract embeddings per engine.** Never mix vectors from two engines in one comparison — their similarity scores are not on the same scale.
3. **Report both EER and AUC** — EER summarizes one point, AUC the whole curve.
4. **Measure latency too** (`avg_extraction_time`): a 2 % accuracy gain at 3× latency may not be worth it for your workload.
5. **Repeat 3× and average** — ONNX/CPU timings jitter, and small pairs files add noise.

## 7. Automate it

Run the whole measure→tune→apply loop in CI or a cron:

```bash
python run.py benchmark dataset.json
python run.py threshold pairs.json
python - <<'PY'
import json
best = json.load(open("threshold_analysis.json"))
opt = best["optimal_threshold"]   # key present in the generated report
env_line = f"RECOGNITION_THRESHOLD={opt:.2f}\n"
open(".env", "a").write(env_line)
print("threshold updated to", opt)
PY
```

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · abodx1234freey@gmail.com · Alqudimi Technology
