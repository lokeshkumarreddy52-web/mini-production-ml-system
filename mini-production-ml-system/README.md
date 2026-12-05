# Mini Production ML System: Telco Customer Churn

End-to-end churn prediction system: leak-free preprocessing, class-weighted LightGBM,
cost-based threshold tuning, serialized artifacts, FastAPI service, batch CLI,
latency/throughput profiling, and PSI/KS drift monitoring.

**Dataset:** IBM Telco Customer Churn (7,043 customers, 26.5% churn), included at `data/telco_churn.csv`.
**Serving paradigm:** batch scoring (primary, weekly retention campaigns) + online REST API (secondary, call-centre use).

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.12
pip install -r requirements.txt

python -m src.train                  # trains, tunes threshold, writes artifacts/ and reports/
pytest -q                            # 19 unit/integration tests
```

## Online path (REST)
```bash
uvicorn src.serving.app:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customerID":"C-1","tenure":5,"MonthlyCharges":80.5,"Contract":"Month-to-month",
  "InternetService":"Fiber optic","PaymentMethod":"Electronic check"}'
curl localhost:8000/metrics          # request/error/fallback counters + rolling p50/p95/p99
```
Interactive docs: http://localhost:8000/docs. Malformed payloads return HTTP 422.

## Batch path (CLI)
```bash
python -m src.serving.predict_batch --input data/unseen_batch_sample.csv --output outputs/predictions.csv
```

## Profiling and monitoring
```bash
python -m src.benchmark                      # latency p50/p95/p99, throughput, robustness cases -> reports/benchmark.json
python -m src.monitor --current data/unseen_batch_sample.csv   # PSI + KS vs. training reference
python -m src.monitor --simulate             # injects drift; exits with code 2 if retrain trigger fires
```

## Docker (optional)
```bash
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

## Layout
```
src/config.py          schema, paths, cost constants
src/data_pipeline.py   cleaning, stratified split, train-only-fitted preprocessor
src/baselines.py       heuristic rule (baseline AND serving fallback)
src/train.py           baselines, LightGBM random search, threshold tuning, serialization
src/evaluate.py        PR-AUC, F1-macro, Recall@Precision, cost; plots
src/inference.py       shared predictor (API + CLI) with fallback logic
src/serving/           app.py (FastAPI), schemas.py (Pydantic), predict_batch.py (CLI)
src/benchmark.py       latency / throughput / robustness profiling
src/monitor.py         PSI / KS drift detection and retrain trigger
tests/                 schema, leakage, fallback and API tests
artifacts/             model.joblib, preprocessor.joblib, metadata.json, reference_sample.csv
reports/               metrics.json, benchmark.json, drift reports, figures
```
