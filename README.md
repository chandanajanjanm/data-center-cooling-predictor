# ThermalWatch – Data Center Inlet-Temperature Forecasting

ThermalWatch is a local web application for forecasting average data-center inlet temperature 30 and 60 minutes ahead and monitoring statistically unusual thermal and power patterns in historical data.

It is **not** a cooling-failure prediction system. The project has no validated cooling-failure labels, no failure probabilities, and no configured safety thresholds. The data are historical observations from 2019, not live sensor readings.

## Contents

- [Project architecture](#project-architecture)
- [Dataset and data pipeline](#dataset-and-data-pipeline)
- [Forecast models and evaluation](#forecast-models-and-evaluation)
- [Thermal anomaly detection](#thermal-anomaly-detection)
- [Application and API](#application-and-api)
- [Run locally](#run-locally)
- [Run with Docker Compose](#run-with-docker-compose)
- [Tests and production build](#tests-and-production-build)
- [Limitations and future work](#limitations-and-future-work)

## Project architecture

```text
Zenodo historical CSV files
          |
          v
merge -> aggregate features and future targets -> chronological sequences
                                                   |                |
                                                   v                v
                                      ANN forecasting        Isolation Forest
                                                   \                /
                                                    v              v
                                              FastAPI REST API
                                                     |
                                                     v
                                    React / Vite ThermalWatch dashboard
```

### Project structure

```text
backend/app/             FastAPI app, schemas, services, and API routes
data/raw/                Original compressed Zenodo CSV files
data/processed/          Merged, engineered, and sequence datasets
deployment/              Backend and frontend Dockerfiles
frontend/src/            React application, pages, components, and API client
ml/artifacts/            Existing model, scaler, detector, and evaluation artifacts
ml/evaluation/           Forecast and anomaly evaluation code
ml/features/             Feature definitions and preparation helpers
ml/inference/            Forecast inference
ml/models/               ANN model definitions
ml/preprocessing/        Dataset merge, validation, feature, and sequence scripts
ml/training/             Model training scripts
tests/                   Python tests
docker-compose.yml       Local API and frontend services
```

The active Compose stack contains the `api` and `frontend` services. The currently mounted API routers are predictions, model metrics, and anomalies. Auxiliary folders and route/page files elsewhere in the repository are not necessarily active application features.

## Dataset and data pipeline

The source is the [Zenodo HazardNet dataset, record 10050368](https://zenodo.org/records/10050368), “Dataset of the HazardNet: A Thermal Hazard Prediction Framework for Datacenters.” It contains temperature and power observations for 3,312 Marconi A2 computing nodes during 2019 (January 14 through December 31).

The three source files are:

- `Marconi_A2_Inlet_Air_Temp.csv.gz`
- `Marconi_A2_Outlet_Air_Temp.csv.gz`
- `Marconi_A2_Power_Consumption.csv.gz`

The source files are in `data/raw/`. The merged file, `data/processed/merged_dataset.csv`, contains 50,573 timestamp rows and 9,937 columns: a timestamp plus 3,312 inlet, 3,312 outlet, and 3,312 power series. The merged data were validated as chronologically ordered, with no duplicate timestamps or missing values. The merged CSV is approximately 6.26 GB; the compressed source files are much smaller.

The preprocessing scripts align the source series by timestamp, then derive ten aggregate features for each observation:

1. `inlet_mean`
2. `inlet_std`
3. `inlet_min`
4. `inlet_max`
5. `outlet_mean`
6. `outlet_std`
7. `power_mean`
8. `power_std`
9. `power_min`
10. `power_max`

These are ten statistical aggregates, not ten distinct physical sensor types. The modeling data in `data/processed/modeling_dataset.csv` contain 50,567 usable rows. The targets are the average inlet temperature three and six 10-minute observations into the future (30 and 60 minutes). Rows without future targets are excluded.

Sequence preparation uses the previous 12 observations and all ten features, producing an input shape of `(samples, 12, 10)` and two forecast targets per sample. Data are split chronologically into 70% training, 15% validation, and 15% test samples:

| Split | Samples |
|---|---:|
| Training | 35,385 |
| Validation | 7,574 |
| Test | 7,575 |

The `StandardScaler` is fitted on training data only, then applied to the other splits. The verified sequence arrays are stored in `data/processed/ann_sequences.npz`. These existing datasets and trained artifacts do not need to be regenerated to run the application.

## Forecast models and evaluation

The input is a 12-step sequence of ten aggregate features. Each model produces 30- and 60-minute average inlet-temperature forecasts in °C.

- **Original ANN:** fully connected network with 128, 64, and 32 ReLU units, followed by two linear outputs.
- **Delta ANN:** same hidden-layer sizes; predicts changes relative to the current inlet mean, which are added to that mean.
- **Regularized Delta ANN:** 64- and 32-unit ReLU layers with L2 regularization (`0.0001`) and dropout (`0.2`), followed by two linear outputs. This is the best-performing ANN in the reported test comparison.
- **Persistence:** baseline that carries the current inlet mean forward for both forecast horizons.

The training scripts use a maximum of 100 epochs, batch size 256, early stopping, and a checkpoint selected using validation loss. Existing models and their artifacts are used as-is; the project does not retrain them at application startup.

### Held-out test MAE

| Model | 30-minute MAE (°C) | 60-minute MAE (°C) |
|---|---:|---:|
| Original ANN | 1.0361 | 1.1437 |
| Delta ANN | 0.2264 | 0.3712 |
| Regularized Delta ANN | 0.1850 | 0.2871 |
| Persistence baseline | **0.1578** | **0.2230** |

Persistence performed better than every ANN on the held-out test set. The regularized Delta ANN is the best-performing ANN, but it is not the overall winner. The model-performance API serves these verified results; it does not recalculate the test evaluation during each request.

## Thermal anomaly detection

Anomaly monitoring is separate from temperature forecasting. It uses a reproducible Isolation Forest (`random_state=42`, 200 estimators) trained on training-period observations only. The detector uses the existing training-fitted scaler and the final-step values of the ten aggregate features. Its configured `contamination=0.01` sets an approximate training outlier fraction; it is a modeling choice, not a validated operational threshold.

The saved evaluation in `ml/artifacts/isolation_forest_evaluation.json` reports the following results. The anomaly score is the negative of scikit-learn's `score_samples` value, so higher scores indicate more isolated patterns; it is not a probability. The cutoff is approximately `0.633867`, selected from training-period scores using the configured contamination. Score ranges and means are shown below; the flagged fraction is the proportion classified as unusual.

| Split | Observations | Score range | Mean score | Flagged unusual |
|---|---:|---:|---:|---:|
| Training | 35,385 | 0.3737–0.7044 | 0.4443 | 354 (1.00%) |
| Validation | 7,574 | 0.3930–0.6858 | 0.4681 | 27 (0.36%) |
| Test | 7,575 | 0.3844–0.6544 | 0.5210 | 99 (1.31%) |

The evaluation also records representative flagged test observations and their feature values for inspection. These are statistically unusual patterns, not confirmed failures, failure probabilities, or safety alerts. There are no validated failure labels with which to calculate classification accuracy, precision, recall, or F1.

## Application and API

The FastAPI backend serves the forecasting and anomaly functionality. The React dashboard has three active pages:

- **Temperature Forecast:** current inlet mean, persistence baseline, and 30-/60-minute ANN forecasts. It loads a historical sample and requests forecasts from the API.
- **Thermal Anomaly Monitoring:** anomaly status and score, historical anomaly trend, unusual observation counts/rates, relevant aggregate features, and a limitations notice.
- **Model Performance:** verified test-set MAE comparisons.

The dashboard uses the API for computed predictions and anomaly analysis. Historical charts use the project’s saved historical evaluation/sample data, not live telemetry.

### Active endpoints

| Method and path | Purpose |
|---|---|
| `GET /` | API information |
| `GET /health` | API process health |
| `GET /model-info` | Forecast-model information |
| `GET /metrics` | Verified test-set model metrics |
| `GET /sample-sequence` | Historical sequence for inference |
| `POST /predict` | Forecast from a 12 × 10 input sequence |
| `GET /anomaly/summary` | Saved anomaly evaluation statistics |
| `GET /anomaly/history` | Historical anomaly records |
| `POST /anomaly/analyze` | Analyze a supplied set of aggregate feature values |

OpenAPI documentation is available at `http://127.0.0.1:8000/docs` when the backend is running. See the request schemas in the API docs for the exact JSON request shape.

PowerShell examples using the historical sample (no invented sensor values):

```powershell
$sample = Invoke-RestMethod http://127.0.0.1:8000/sample-sequence
$forecastBody = @{ sequence = $sample.sequence } | ConvertTo-Json -Depth 10
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body $forecastBody

$anomalyBody = @{ features = $sample.sequence[-1] } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/anomaly/analyze `
  -ContentType "application/json" `
  -Body $anomalyBody
```

The forecast request must contain exactly 12 rows of 10 finite raw feature values. The anomaly request takes one row of 10 finite raw feature values, in the order returned by `GET /model-info`.

## Run locally

Use Python 3.11 and Node.js/npm. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

Start the backend in one terminal:

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Install frontend dependencies and start the dashboard in another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Local URLs:

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8000`
- API docs: `http://127.0.0.1:8000/docs`

For data preprocessing or development scripts that depend on the root project requirements, also install `requirements.txt`. Do not rerun preprocessing or training merely to launch the app; the existing processed data and model artifacts are intended to be reused.

## Run with Docker Compose

Docker Compose runs the API and frontend locally. From the project root:

```powershell
docker compose build
docker compose up -d
docker compose ps
```

The local URLs are:

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8000`
- API docs: `http://127.0.0.1:8000/docs`

To stop and remove the Compose containers and network:

```powershell
docker compose down
```

These commands run a local Docker deployment; no cloud deployment is configured or claimed. The API health check indicates that the API process is responsive; it is not a forecast-quality or model-validation check.

## Tests and production build

From the project root, run the Python suite:

```powershell
python -m unittest discover -s tests
```

Build the React production bundle:

```powershell
cd frontend
npm ci
npm run build
```

## Limitations and future work

- The observations are historical 2019 data; no live sensor integration is implemented.
- The target is average inlet temperature, not cooling-system failure.
- No validated cooling-failure labels or operational safety thresholds are available.
- Anomaly detection identifies statistical unusualness only and has no ground-truth failure labels for supervised validation.
- The ten model inputs are aggregate statistics over node-level series; they do not include humidity, airflow, fan speed, compressor pressure, or other unprovided sensor types.
- The reported forecast metrics are held-out results for the existing test split; the API does not run a new evaluation at request time.

Possible future work, subject to suitable data and validation, includes integrating live telemetry, collecting expert-reviewed failure labels, evaluating warning policies with domain experts, and monitoring model drift. Such work would require new data and validation; none is represented as implemented here.
