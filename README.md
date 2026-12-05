# Smart Parking Capacity Risk Prediction (MLOps)

A machine-learning project that predicts whether university parking is likely to reach capacity within the next hour. The service returns **At Risk** or **Normal**, with a risk probability.

## 1. Aim
Build and deploy a repeatable ML pipeline that learns from regular-day and festival-day parking observations, compares a baseline V1 model with an updated V2 model, tracks experiments, and serves predictions through FastAPI.

## 2. Dataset files
| File | Records | Description |
|---|---:|---|
| `data/parking_v1.csv` | 300 | Regular-day training dataset |
| `data/parking_v2.csv` | 420 | V1 records plus additional festival-condition records |
| `data/heldout_test.csv` | 60 | Common held-out test set; not used for fitting |

The CSVs include occupancy, arrivals, visitors, departures, engineered/source columns, the binary `risk` target (0 = Normal, 1 = At Risk), and `condition` (Regular/Festival). The test set is shared by both models to make the comparison fair.

## 3. Project structure
```text
Smart-Parking-MLOps/
├── .github/workflows/ci.yml   # GitHub Actions tests
├── api/main.py                # FastAPI /health and /predict
├── data/                      # V1, V2 and held-out CSV datasets
├── models/                    # Bundled V1 and V2 joblib models
├── reports/                   # Evaluation CSV and plots; report PDF
├── src/                       # Shared features and training/evaluation
├── tests/                     # API tests
├── workflows/prefect_flow.py  # Prefect orchestration
├── demo_api.py                # Regular/festival API demo calls
├── run_api.py                 # API startup helper
├── mlflow.db                  # Local MLflow tracking/registry metadata
└── requirements.txt
```

## 4. Setup (Windows PowerShell / macOS / Linux)
Python 3.11 is recommended. The versions are pinned to match the bundled model files.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train, track and evaluate
From the project root:

```bash
python src/train.py
```

This trains V1 and V2 using a train/validation split, logs validation parameters and metrics to MLflow, registers the models, saves joblib copies, and evaluates both models on the same held-out test set. It generates/updates:
- `reports/evaluation_results.csv`
- `reports/V1_confusion_matrix.png`
- `reports/V2_confusion_matrix.png`
- `reports/model_comparison.png`

The held-out test data is only used for final evaluation, not training or tuning. Feature creation is centralized in `src/feature_engineering.py` and reused by the API. `arrival_pressure` is defined as the raw count `arrivals + visitors`; the same definition is used for both training and inference.

### View MLflow
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://127.0.0.1:5000` in a browser. MLflow model artifact paths are local to the machine that runs training; the portable API models are the `.joblib` files in `models/`.

## 6. Run the API (without Swagger UI)
Terminal 1:
```bash
python run_api.py
```
Terminal 2:
```bash
python demo_api.py
```

The demo calls `/health` and `/predict` with regular-day and festival-style sample inputs. You can also use curl:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"occupancy":62,"arrivals":8,"visitors":3,"departures":12}'
```

Example response shape (the exact prediction depends on the model):
```json
{
  "prediction": "Normal",
  "risk_value": 0,
  "risk_probability": 0.1234
}
```

## 7. Prefect workflow
```bash
python workflows/prefect_flow.py
```
The flow runs the training and evaluation script as a Prefect task. Prefect's local UI/server is optional; the flow can run locally without opening a dashboard.

## 8. Tests and GitHub Actions
```bash
pytest -v tests/
```
Push the repository to GitHub. The workflow in `.github/workflows/ci.yml` installs dependencies and runs the API tests on pushes and pull requests to `main` or `master`. Check the **Actions** tab on GitHub for the actual run result.

## 9. Upload to GitHub
1. Extract this ZIP.
2. Open the extracted `Smart-Parking-MLOps` folder in VS Code.
3. Create a new empty GitHub repository with the same name.
4. In the project folder terminal, run:

```bash
git init
git add .
git commit -m "Add Smart Parking MLOps project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Smart-Parking-MLOps.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Do not upload virtual environments or secrets.

## 10. Important submission checks
- Run `python src/train.py` once in your own environment after installing the pinned requirements.
- Run `pytest -v tests/` and confirm all tests pass.
- Run the Prefect flow and save a screenshot of its successful terminal output.
- Start the API and run `python demo_api.py`; capture screenshots of the health check and both prediction requests.
- Push to GitHub and confirm the Actions workflow passes. A workflow file in the repository does not itself prove that a remote CI run has passed.

**Note:** The included report describes the bundled evaluation output. Re-running training can update metrics and plots. The included CSV datasets and trained models are supplied as project assets; describe them as synthetic/demo data if that is how they were generated for your coursework.
