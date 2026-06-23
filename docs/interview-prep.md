# Interview prep

Likely questions, answered against this code. The MLOps framing is the point —
practice explaining *why* the pieces are split the way they are.

---

## MLOps & design

**Q: What makes this "MLOps" and not just a model in a notebook?**
The model is trained offline into a versioned artifact, and a separate service
loads that artifact and serves it over an API, containerized so it runs
identically anywhere. Training and serving are decoupled — I can retrain
without touching the API, and deploy the API without retraining. That
separation, plus validation, health checks, and reproducible packaging, is the
difference between an experiment and something you can run in production.

**Q: Why separate `train.py` from `app.py`?**
Different lifecycles. Training is occasional, batch, and compute-heavy; serving
is continuous and latency-sensitive. Coupling them would mean retraining on
startup or per request, which is slow and non-reproducible. The artifact
(`model.joblib` + `metadata.json`) is the clean interface between the two.

**Q: How does the API know what the model expects?**
`FEATURE_NAMES` is defined once in `data.py` and imported by training, the
Pydantic schema, and the model service. So the column order the model was
trained on is the same order the service builds its input row in. If those
disagreed, you'd get silently wrong predictions — a notorious production bug.

**Q: How is the model loaded — per request?**
No. It's loaded once at startup via FastAPI's lifespan handler and held in the
`ModelService`. Loading per request would add disk I/O and deserialization to
every call.

---

## FastAPI & API design

**Q: Why FastAPI over Flask here?**
Two reasons that matter for an ML API: automatic request validation via
Pydantic (out-of-range or missing fields get a precise 422 before my code
runs), and auto-generated interactive docs at `/docs`. Plus async support for
handling concurrent requests.

**Q: Your inference is synchronous scikit-learn. How do you handle that in an
async app?**
Model inference is CPU-bound and blocking. Calling it directly inside an
`async def` would block the event loop and stall other requests. So I hand it
to a threadpool with `run_in_threadpool`, which keeps the server responsive
while the prediction runs off the event loop.

**Q: What do `/health` and `/model/info` give you?**
`/health` is a readiness check — orchestrators like Docker/Kubernetes poll it
to know if the container is ready for traffic (and it reports whether the model
actually loaded). `/model/info` exposes the metadata so you can verify, at
runtime, exactly which model and metrics are being served.

**Q: What happens to a bad request?**
Pydantic rejects it with a 422 and a field-level error — e.g. a negative income
violates the `ge=0` bound, or a missing feature is flagged — without reaching
my prediction code.

---

## The model

**Q: Why RandomForest? What are the metrics?**
RandomForest is a strong, low-tuning baseline for tabular regression and gives
feature importances for free. I evaluate with RMSE, MAE, and R² on a held-out
20% test split. On the real California Housing data expect roughly R² ≈ 0.80;
the headline number you quote should be the one *you* measured, not a synthetic
or borrowed figure.

**Q: Which feature matters most, and does that make sense?**
Median income is the top feature by importance — which matches intuition and
the real dataset, where income is the strongest predictor of house value. I'd
treat that as a sanity check that the pipeline is wired correctly.

**Q: How would you improve the model?**
Try gradient boosting (XGBoost/LightGBM) and compare honestly; add
cross-validation rather than a single split; engineer location features (e.g.
distance to coast); and add monitoring for prediction drift once it's serving.

---

## Docker & deployment

**Q: Walk me through the Dockerfile.**
Slim Python base; install requirements in their own layer for caching; copy the
code; train the model at build time so the image is self-contained; drop to a
non-root user; expose 8000; run uvicorn; and a HEALTHCHECK on `/health`.

**Q: You train inside the Docker build — is that good practice?**
It's a deliberate simplification so the demo runs out of the box. In a real
pipeline I'd train separately, push a versioned artifact to a registry or object
store, and have the build pull and copy that artifact in. That keeps the build
reproducible and decoupled from the data source — and I'd say that openly.

---

## Common issues & how to debug them

**API returns 503 "Model not loaded."**
The artifact isn't where the service is looking. Run `python -m src.train`
first (it writes to `models/`), or set `MODEL_DIR`. `/health` tells you whether
the model loaded.

**Predictions look wrong / nonsensical.**
Usually feature misalignment — the input columns aren't in training order. This
is exactly why `FEATURE_NAMES` is a single shared list and the service builds
its row from it. Check `/model/info` to confirm the feature order.

**422 on a request you think is valid.**
Read the error body — Pydantic names the offending field and rule (a bound or a
missing key). Often a value is just outside the declared range.

**Metrics differ between machines.**
The data source differs — real California Housing vs the offline synthetic
fallback. `/model/info` reports `data_source`. Synthetic data is easier, so its
R² is higher; report your real-data number.

**Async endpoint feels slow under load.**
Make sure blocking work goes through `run_in_threadpool` and isn't sitting
directly in an `async def`, which would block the event loop.
