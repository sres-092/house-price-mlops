# Resume bullets & GitHub checklist

## Resume bullets

Pick 1–2. **Replace the R² with the number YOU get on real California Housing**
(run `python -m src.train` on your machine — expect ~0.80, not the synthetic
0.94 from an offline run).

- Built an end-to-end MLOps pipeline for house-price prediction: trained a
  scikit-learn regression model (R² ≈ 0.8 on California Housing) and served it
  through an async FastAPI API with Pydantic validation, health checks, and a
  model-metadata endpoint.

- Containerized the model service with Docker (non-root, build-time training,
  HEALTHCHECK), separating offline training from online serving via a versioned
  model artifact — production ML structure, not a notebook.

- Wrote 14 unit + API tests (FastAPI TestClient) covering data loading, the
  model service, input validation (422s), and prediction correctness.

Fuller:

- **House-Price MLOps API (Python, scikit-learn, FastAPI, Docker).** End-to-end
  pipeline separating offline training (versioned `model.joblib` + metadata)
  from online serving. Async FastAPI with Pydantic request validation,
  `/health` readiness checks, batch prediction, and CPU-bound inference offloaded
  to a threadpool. Dockerized (non-root, healthcheck). 14 tests. R² ≈ 0.8 on
  California Housing.

## What to be ready to defend

- "separates training from serving" → `train.py` vs `app.py`, the artifact between
- "no feature drift" → single `FEATURE_NAMES` shared everywhere
- "async done right" → `run_in_threadpool` in `app.py`
- "validation" → `schemas.py` bounds → 422
- "loaded once" → lifespan handler in `app.py`
- "containerized" → `Dockerfile` (non-root, healthcheck)
- "14 tests" → `tests/` (run `pytest -q`)

Never quote a metric you didn't measure on real data.

## How this fits your portfolio

This is your **production ML** piece. Paired with your from-scratch NumPy neural
network, it shows the full arc: you understand the math underneath (the NN) AND
how a model actually ships (this). That contrast — "I can build it from first
principles *and* deploy it" — is a stronger story than either project alone.

## GitHub repo checklist

- [ ] `python -m src.train` then `pytest -v` passes on a clean clone (14 tests)
- [ ] README renders on GitHub; `/docs` screenshot optional but nice
- [ ] `.gitignore` excludes `models/` and `*.joblib` (don't commit the artifact)
- [ ] `Dockerfile` builds (`docker build -t house-price .`) and runs on your machine
- [ ] Repo description set (e.g. "End-to-end MLOps: scikit-learn + FastAPI +
      Docker house-price predictor")
- [ ] Topics: `mlops`, `machine-learning`, `fastapi`, `docker`, `scikit-learn`,
      `python`, `model-deployment`
- [ ] Verify it's pushed to the SAME GitHub username your resume links

## Suggested commit sequence

```
git init
git add .
git commit -m "Training pipeline: data + RandomForest + metrics/metadata artifact"
git commit -m "Add FastAPI serving layer with validation, health, batch"
git commit -m "Dockerize, add tests and docs"
```
