"""Build the `backend/deploy/` folder to publish the API on Azure App Service.

It copies the FastAPI app, the production model and the frontend, and writes a light
requirements.txt with the SAME library versions used to train the model
(scikit-learn, lightgbm, numpy, pandas...) but with mlflow-skinny instead of mlflow.

Usage:  python backend/scripts/prepare_app_service.py [model_folder]
        (default: backend/model or backend/notebooks/model)
"""
import os
import re
import shutil
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BACKEND)
TARGET = os.path.join(BACKEND, "deploy")
SKIP = {"mlflow", "matplotlib", "pyarrow"}  # heavy and not needed to predict


def find_model(argv):
    for c in argv[1:2] + [os.path.join(BACKEND, "model"), os.path.join(BACKEND, "notebooks", "model")]:
        for r, _, files in os.walk(c):
            if "MLmodel" in files:
                return r
    sys.exit("Model not found. Run notebook 1 (or backend/scripts/train_local.py) first.")


def main():
    model = find_model(sys.argv)
    shutil.rmtree(TARGET, ignore_errors=True)
    shutil.copytree(os.path.join(BACKEND, "app"), TARGET, ignore=shutil.ignore_patterns("__pycache__", "logs"))
    shutil.copytree(model, os.path.join(TARGET, "model"))
    shutil.copytree(os.path.join(ROOT, "frontend"), os.path.join(TARGET, "frontend"))
    pinned, mlflow_v = [], "2.18.0"
    for line in open(os.path.join(model, "requirements.txt")).read().split():
        name = re.split(r"[=<>!~]", line)[0].strip().lower()
        if name == "mlflow":
            mlflow_v = line.split("==")[-1] if "==" in line else mlflow_v
        elif name and name not in SKIP:
            pinned.append(line)
    reqs = [f"mlflow-skinny=={mlflow_v}"] + pinned + ["fastapi", "uvicorn", "gunicorn", "python-multipart"]
    open(os.path.join(TARGET, "requirements.txt"), "w").write("\n".join(reqs) + "\n")
    open(os.path.join(TARGET, "startup.sh"), "w").write(
        "gunicorn -w 1 -k uvicorn.workers.UvicornWorker main:app --bind 0.0.0.0:8000 --timeout 600\n")
    print("Ready:", TARGET)
    print("requirements.txt:\n  " + "\n  ".join(reqs))


if __name__ == "__main__":
    main()
