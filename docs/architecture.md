# Architecture

How this project is structured and *why*. The theme is one MLOps idea:
**separate training from serving.**

## Two halves

```
   OFFLINE (run occasionally)          ONLINE (runs continuously)
   ──────────────────────────          ──────────────────────────
   src/train.py                        src/app.py  (FastAPI)
     load data ──► train ──► evaluate     ├─ loads artifact ONCE at startup
            │                             ├─ GET  /health
            ▼                             ├─ GET  /model/info
   models/model.joblib  ───────────────► ├─ POST /predict
   models/metadata.json                  └─ POST /predict/batch
```

You train when the data or model changes, producing a versioned artifact. The
API just loads that artifact and serves predictions. **You never train on a
request.** This is the single most important idea here — it's what makes the
difference between "a model in a notebook" and "a model in production."

## Files

| File              | Responsibility                                             |
|-------------------|------------------------------------------------------------|
| `src/data.py`     | Load the dataset (real, with a synthetic offline fallback) |
| `src/train.py`    | Train, evaluate, and persist `model.joblib` + `metadata.json` |
| `src/model.py`    | `ModelService`: load the artifact once, run predictions    |
| `src/schemas.py`  | Pydantic request/response models (validation + shape)      |
| `src/app.py`      | FastAPI routes; loads the model via the lifespan handler   |

## Key design decisions

- **Training and serving are separate processes.** The artifact is the
  interface between them. Either can change without touching the other.
- **One schema source of truth** (`FEATURE_NAMES` in `data.py`), imported by
  training, the API schema, and the model service — so feature order can never
  silently drift, which is a classic production ML bug.
- **The model loads once, at startup** (FastAPI lifespan), not per request.
- **Pydantic validates inputs** before any of our code runs — bad or
  out-of-range input gets a precise `422` automatically.
- **CPU-bound inference runs in a threadpool** (`run_in_threadpool`), so a
  synchronous model call doesn't block the async event loop.
- **Metadata travels with the model** (metrics, data source, feature
  importances, timestamp), so the running service can report exactly what it's
  serving via `/model/info`.
- **Graceful data fallback.** `load_data` uses the real California Housing
  dataset, but falls back to a synthetic dataset with the same schema when
  offline — flagged in the metadata so it's never ambiguous.

## Containerization

The `Dockerfile` installs deps, copies the code, trains the model at build
time (so the image is self-contained), drops to a non-root user, and runs
uvicorn. It includes a `HEALTHCHECK` hitting `/health`.

In a real pipeline you would *not* train during the image build — you'd pull a
versioned artifact from a model registry / object store and copy it in, keeping
the build reproducible and independent of the data source. Training in the
build here is a deliberate simplification so the demo runs out of the box.

## Limitations / next steps

- Train-in-build → pull a versioned artifact from a registry instead.
- No model monitoring → add request/prediction logging and drift detection.
- Single model file → add a model registry + version routing.
- No CI → add a GitHub Actions workflow that trains, tests, and builds the image.
- RandomForest → try gradient boosting (XGBoost/LightGBM) and compare.
