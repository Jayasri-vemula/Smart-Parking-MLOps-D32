# Smart Parking Capacity Risk Prediction — Project Report

## Abstract
This project applies supervised machine learning to estimate whether a university parking area is likely to become capacity-constrained within the next hour. The baseline model is trained with regular-day observations (V1). The updated model uses regular-day and festival-condition observations (V2). Both models are evaluated against the same held-out test records.

## Problem statement
Parking demand can increase due to normal campus arrivals, visitors, and special events. A useful early-warning system can help campus staff prepare before parking capacity is reached. The classifier predicts a binary risk label: 0 (Normal) or 1 (At Risk).

## Dataset and features
- V1: 300 records, regular condition.
- V2: 420 records, combining regular and festival conditions.
- Held-out test: 60 records, containing regular and festival examples.
- Input observations: occupancy percentage, arrivals, visitors, departures.
- Target: `risk` (0/1); grouping field: `condition` (Regular/Festival).

The shared feature module derives occupancy ratio, arrival pressure (`arrivals + visitors`) and projected occupancy (`occupancy + arrivals + visitors - departures`). The same transformation is used in training and serving.

## MLOps workflow
1. Load and validate the versioned CSV datasets.
2. Split each training dataset into training and validation subsets.
3. Train Random Forest V1 and V2 models.
4. Track parameters and validation metrics in MLflow and register model versions.
5. Save portable joblib model files.
6. Evaluate both models on the same held-out dataset, including condition-wise metrics and confusion matrices.
7. Orchestrate training with Prefect.
8. Serve predictions with FastAPI and test the API with pytest.
9. Run automated tests through GitHub Actions after pushing the repository.

## Bundled evaluation results
The evaluation CSV currently included in `reports/evaluation_results.csv` records these condition-wise results from the bundled model run:

| Model | Condition | Accuracy | Precision | Recall | Positive-class F1 |
|---|---|---:|---:|---:|---:|
| V1 | Regular | 1.000 | 1.000 | 1.000 | 1.000 |
| V1 | Festival | 0.900 | 1.000 | 0.571 | 0.727 |
| V2 | Regular | 1.000 | 1.000 | 1.000 | 1.000 |
| V2 | Festival | 1.000 | 1.000 | 1.000 | 1.000 |

These are the saved results in the supplied project archive. Re-running `python src/train.py` regenerates the evaluation output using the installed versions and current project files. Metrics should always be reported from the latest generated CSV, not assumed to remain unchanged.

## API
- `GET /health`: reports service health and the model name.
- `POST /predict`: accepts occupancy, arrivals, visitors and departures; returns prediction, numeric risk value and estimated risk probability.

## Validation and limitations
The bundled API test file covers the health endpoint, regular-style and festival-style prediction requests, and invalid occupancy validation. The project includes a GitHub Actions workflow and a Prefect flow definition. Their presence is not evidence that a remote GitHub Actions run or a successful Prefect execution has already occurred; run them and retain screenshots/logs for submission. The MLflow database is local tracking metadata; model artifacts referenced from its original local paths may not be available on another computer. The joblib files under `models/` are the portable model files used by the API.

## Conclusion
The project demonstrates dataset versioning, reusable feature engineering, model training and comparison, MLflow experiment tracking, Prefect orchestration, FastAPI inference, automated tests and CI configuration. The V2 bundled evaluation shows improved festival-condition recall and positive-class F1 compared with V1. The final submission should include fresh screenshots of the local execution and the successful GitHub Actions run.
