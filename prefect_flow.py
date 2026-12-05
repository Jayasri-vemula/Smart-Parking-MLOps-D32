"""Prefect orchestration flow for the training and evaluation pipeline."""
from pathlib import Path
import subprocess
import sys
from prefect import flow, task

ROOT = Path(__file__).resolve().parents[1]


@task(name="Train-and-Evaluate-Models", retries=1, retry_delay_seconds=5)
def train_and_evaluate():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py")],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
        raise RuntimeError("Training/evaluation task failed")
    return "Training and evaluation completed successfully"


@flow(name="Smart-Parking-MLOps-Pipeline")
def parking_flow():
    return train_and_evaluate()


if __name__ == "__main__":
    parking_flow()
