"""Train V1/V2 models, log them to MLflow, and evaluate on the common holdout."""
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from feature_engineering import create_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def load_data():
    v1 = pd.read_csv(DATA / "parking_v1.csv")
    v2 = pd.read_csv(DATA / "parking_v2.csv")
    holdout = pd.read_csv(DATA / "heldout_test.csv")
    for name, frame, minimum in [("V1", v1, 250), ("V2", v2, 350), ("holdout", holdout, 1)]:
        if len(frame) < minimum:
            raise ValueError(f"{name} has {len(frame)} rows; expected at least {minimum}.")
        if "risk" not in frame or "condition" not in frame:
            raise ValueError(f"{name} must contain risk and condition columns.")
        if not set(frame["risk"].unique()).issubset({0, 1}):
            raise ValueError(f"{name}: risk must contain only 0/1 labels.")
    return v1, v2, holdout


def fit_and_log(frame, model_name):
    X = create_features(frame)
    y = frame["risk"].astype(int)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42,
        class_weight="balanced", n_jobs=-1,
    )
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    val_metrics = {
        "val_accuracy": accuracy_score(y_val, val_pred),
        "val_precision": precision_score(y_val, val_pred, zero_division=0),
        "val_recall": recall_score(y_val, val_pred, zero_division=0),
        "val_f1": f1_score(y_val, val_pred, zero_division=0),
    }
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params({
            "model": "RandomForestClassifier", "dataset": model_name,
            "n_estimators": 100, "max_depth": 8,
            "train_rows": len(X_train), "validation_rows": len(X_val),
            "feature_count": len(X.columns),
        })
        mlflow.log_metrics(val_metrics)
        # Cloudpickle avoids skops' untrusted-type rejection for sklearn trees.
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            serialization_format="cloudpickle",
            registered_model_name=model_name,
        )
    joblib.dump(model, MODELS / f"{model_name}.joblib")
    print(f"{model_name} validation metrics: {val_metrics}")
    return model


def evaluate(model, holdout, label):
    X = create_features(holdout)
    y = holdout["risk"].astype(int)
    pred = model.predict(X)
    rows = []
    groups = [("Overall", holdout.index)]
    groups += [(str(c), holdout.index[holdout["condition"].astype(str) == str(c)])
               for c in holdout["condition"].dropna().unique()]
    for condition, idx in groups:
        if len(idx) == 0:
            continue
        actual, predicted = y.loc[idx], pd.Series(pred, index=holdout.index).loc[idx]
        rows.append({
            "Model": label, "Condition": condition, "Samples": len(idx),
            "Accuracy": accuracy_score(actual, predicted),
            "Precision": precision_score(actual, predicted, zero_division=0),
            "Recall": recall_score(actual, predicted, zero_division=0),
            "F1 Score": f1_score(actual, predicted, zero_division=0),
        })
    cm = confusion_matrix(y, pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "At Risk"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{label} - Held-out Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS / f"{label}_confusion_matrix.png", dpi=160)
    plt.close()
    return rows


def main():
    v1, v2, holdout = load_data()
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("Smart-Parking-Risk-Prediction")
    model_v1 = fit_and_log(v1, "Parking_Model_V1")
    model_v2 = fit_and_log(v2, "Parking_Model_V2")
    results = evaluate(model_v1, holdout, "V1") + evaluate(model_v2, holdout, "V2")
    result_df = pd.DataFrame(results)
    result_df.to_csv(REPORTS / "evaluation_results.csv", index=False)
    print("\nHeld-out evaluation (same records for V1 and V2):")
    print(result_df.to_string(index=False))
    # Simple model-level F1 comparison (overall rows only).
    overall = result_df[result_df.Condition == "Overall"]
    ax = overall.plot(x="Model", y="F1 Score", kind="bar", legend=False, ylim=(0, 1.05))
    ax.set_ylabel("Positive-class F1 score")
    ax.set_title("V1 vs V2 - Held-out F1")
    plt.tight_layout()
    plt.savefig(REPORTS / "model_comparison.png", dpi=160)
    plt.close()
    print("\nTraining and held-out evaluation completed.")


if __name__ == "__main__":
    main()
