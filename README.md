# House Price Predictor — End-to-End MLOps

A complete, production-style ML pipeline (not a notebook): train a scikit-learn
regression model on the California Housing dataset, serve it through an **async
FastAPI** API with input validation and health checks, and ship it in **Docker**.

The point of the project is the **separation of training from serving** — the
core idea that turns "a model" into "a deployed model."

```
 src/train.py  ──►  models/model.joblib  ──►  src/app.py (FastAPI)  ──►  Docker
 (train offline)    + metadata.json          (serve online)
```

## Features

- scikit-learn **RandomForest** regression on California Housing
- Saved **model artifact + metadata** (metrics, feature importances, data source)
- **Async FastAPI** API: `/predict`, `/predict/batch`, `/health`, `/model/info`
- **Pydantic validation** (bad/out-of-range input → clean 422)
- Inference offloaded to a **threadpool** so it doesn't block the event loop
- **Dockerized** (non-root user, build-time training, HEALTHCHECK)
- **14 tests** (unit + API via TestClient), all runnable offline

## Quickstart (local)

```bash
cd house-price-mlops
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1) train (produces models/model.joblib + metadata.json)
python -m src.train

# 2) serve
uvicorn src.app:app --reload
# open http://localhost:8000/docs  (interactive API)
```

Try a prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.0,"HouseAge":15,"AveRooms":6.5,"AveBedrms":1.0,
       "Population":1200,"AveOccup":2.8,"Latitude":33.9,"Longitude":-118.3}'
# -> {"predicted_value": ..., "predicted_price_usd": ..., "version": ...}
```

## Run with Docker

```bash
docker build -t house-price .
docker run -p 8000:8000 house-price
# or:
docker compose up --build
```

The image trains the model at build time, so it runs out of the box. Open
`http://localhost:8000/docs`.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

All 14 pass. They train a small model into a temp dir, so there's no dependency
on a committed artifact or on network access.

## A note on the data (read this)

`src/data.py` uses the **real** California Housing dataset via scikit-learn.
If it can't be downloaded (offline / restricted network), it **falls back to a
synthetic dataset with the same 8-feature schema** so the pipeline still runs —
and flags this in the model metadata (`data_source`).

This matters for your metrics: on **real** California Housing, a RandomForest
scores roughly **R² ≈ 0.80**. The synthetic fallback is easier and scores
higher (~0.94). **Report the number you get on real data.** Check `/model/info`
to see which source your model used.

## API

| Endpoint            | Method | Purpose                                   |
|---------------------|--------|-------------------------------------------|
| `/`                 | GET    | basic info                                |
| `/health`           | GET    | readiness check (is the model loaded?)    |
| `/model/info`       | GET    | model metadata: metrics, importances, etc.|
| `/predict`          | POST   | one prediction                            |
| `/predict/batch`    | POST   | many predictions                          |
| `/docs`             | GET    | interactive Swagger UI (auto-generated)   |

## Features used (California Housing)

`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`,
`Latitude`, `Longitude` → predicting median house value (in units of $100,000).

## Project layout

```
house-price-mlops/
├── src/
│   ├── data.py          # dataset loading (real + synthetic fallback)
│   ├── train.py         # train, evaluate, save artifact  (OFFLINE)
│   ├── model.py         # ModelService: load once, predict
│   ├── schemas.py       # Pydantic request/response models
│   └── app.py           # FastAPI serving layer           (ONLINE)
├── tests/               # 14 unit + API tests
├── docs/                # architecture, interview prep, resume bullets
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

See [`docs/architecture.md`](docs/architecture.md) for the design and
[`docs/interview-prep.md`](docs/interview-prep.md) for a Q&A bank.

## Roadmap

- [ ] Pull a versioned artifact from a registry instead of training in-build
- [ ] GitHub Actions CI (train → test → build image)
- [ ] Gradient boosting (XGBoost/LightGBM) comparison
- [ ] Prediction logging + drift monitoring
