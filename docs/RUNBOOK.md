# Runbook · Sentinel account-opening fraud service

*Sentinel · developed by Isabel Makishi and Beatriz Landeo for the course Analytics as a Service (AaaS),
Data Science Diploma, Pacífico Business School (Lima, 2026).*

This guide explains **what each part of the project does** and **how to run it**: on Azure Machine Learning,
on Google Colab or on your own computer. The data downloads itself: there is nothing to upload by hand.

---

## 1. The end-to-end process

| Step | What happens | File |
|---|---|---|
| 1. Ingestion | Downloads `Base.csv` (1M applications, ~213 MB) | `backend/scripts/download_data.py` |
| 2. Data asset | Registers it in Azure ML as `baf-base` version 1, so every model is linked to its data | notebook 1, section 2 |
| 3a. `prep` component | Turns documented negative values into missing values and splits **by time**: training, one validation month and test months | `backend/pipeline/prep/prep.py` · `prep.yml` |
| 3b. `train` component | Trains logistic regression, gradient boosting and LightGBM. Sets thresholds on the validation month (5% and 1% of legitimate flagged), picks the champion and registers it with MLflow | `backend/pipeline/train/train.py` · `train.yml` |
| 4. Champion/challenger | Runs the pipeline twice (v1: months 0-3, v2: months 0-5), compares both on months 6-7 and tags the winner `production` | notebook 1, sections 4-6 |
| 5. Service | REST API + web: score one application, score batches, measure drift, show the model card | `backend/app/` · `frontend/` · notebooks 2 and 3 |
| 6. Monitoring | PSI per feature against the training data and monthly performance | `backend/app/monitoring.py` |

Three files are stored next to every registered model and used by the service:

- `schema.json`: features, ranges and valid categories (the web builds its form from it and the API validates with it).
- `model_card.json`: lineage (data and months used), metrics of the 3 models, thresholds and fairness.
- `reference.csv`: 20,000 training applications used as the drift baseline.

---

## 2. Connection strings

The project connects to two things. Neither needs manual uploads.

### 2.1 Data connection
By default the data is downloaded from Kaggle with the public dataset id:

```python
KAGGLE_DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"   # file Base.csv
```

`kagglehub` downloads public datasets without an account. To use your own copy (for example an Azure Storage blob),
set a direct URL and the script uses it instead of Kaggle:

```bash
export BAF_DATA_URL="https://<account>.blob.core.windows.net/<container>/Base.csv?<SAS-token>"
python backend/scripts/download_data.py
```

> Never commit the SAS token to GitHub: keep it only as an environment variable.

Inside Azure ML, once registered, the pipeline reads the data through the data asset reference (`azureml:baf-base:1`)
and does not download it again.

### 2.2 Azure ML workspace connection
Notebook 1 connects in one of two ways:

1. **`config.json`** (recommended): in Azure ML Studio, workspace menu (top right) → *Download config file*. Copy it to `backend/notebooks/`. It contains:
   ```json
   {"subscription_id": "<SUBSCRIPTION_ID>", "resource_group": "<RESOURCE_GROUP>", "workspace_name": "<WORKSPACE>"}
   ```
2. **Three variables** in the first cell of the notebook: `SUBSCRIPTION`, `RESOURCE_GROUP` and `WS_NAME`.

Authentication uses `DefaultAzureCredential`, which on a Compute Instance takes the signed-in user's session
without asking for a password. `config.json` is in `.gitignore` so it is never published.

### 2.3 Frontend → API connection
The web console finds the API in this order: the `?api=` URL parameter, `window.SENTINEL_API` in
`frontend/config.js`, the same origin when it is served by the API at `/app/`, or the last URL typed in its
connection bar (saved in the browser).

---

## 3. How to run it

### Option A · Azure Machine Learning (full course flow)
Requirements: an Azure subscription (e.g. *Azure for Students*), an Azure ML workspace and a Compute Instance
(4 cores and 8 GB RAM or more).

1. On the Compute Instance, open a Terminal and clone the repository:
   ```bash
   cd ~/cloudfiles/code/Users/$(whoami)
   git clone https://github.com/<your-user>/sentinel-fraud-mlops.git
   ```
2. **Notebook 1** `backend/notebooks/1_azureml_pipeline.ipynb` (kernel *Python 3.10 - SDK v2*): connection, ingestion, data asset, components, pipelines v1 and v2 (~10-15 min each on serverless), champion/challenger and download of the model to `backend/notebooks/model`.
3. **Notebook 2** `backend/notebooks/2_fastapi_public_url.ipynb`: starts the API on port 8000 and publishes it with a Cloudflare tunnel. It prints the public URL (`https://….trycloudflare.com/app/`) and Swagger (`…/docs`).
4. **Notebook 3** (optional) `backend/notebooks/3_app_service.ipynb`: deploys the same API to Azure App Service (free F1 plan) with a fixed URL `https://<name>.azurewebsites.net/app/`.

### Option B · Google Colab (no Azure ML)
```python
!git clone https://github.com/<your-user>/sentinel-fraud-mlops.git
%cd sentinel-fraud-mlops
!pip install -q -r requirements.txt
!python backend/scripts/download_data.py     # backend/data/Base.csv from Kaggle (or BAF_DATA_URL)
!python backend/scripts/train_local.py       # v1, v2, champion/challenger -> backend/model (a few minutes)
!python backend/scripts/make_figures.py      # docs/images with the results
!pytest -q backend/tests                     # 11 tests
```
To open the web console from Colab, in another cell:
```python
import subprocess, os, time
subprocess.Popen(["python", "-m", "uvicorn", "main:app", "--app-dir", "backend/app", "--port", "8000"],
                 env={**os.environ, "MODEL_DIR": "backend/model"})
time.sleep(8)
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(8000)") + "app/")
```

### Option C · Your computer
```bash
git clone https://github.com/<your-user>/sentinel-fraud-mlops.git
cd sentinel-fraud-mlops
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
MODEL_DIR=backend/model uvicorn main:app --app-dir backend/app --port 8000
# open http://localhost:8000/app/  and  http://localhost:8000/docs
```
The repository already ships `backend/model/`, so this works even without retraining. To retrain, run
`download_data.py` and `train_local.py` first.

---

## 4. Using the API

```bash
curl https://<URL>/health
curl https://<URL>/v1/example/suspicious > application.json
curl -X POST https://<URL>/v1/applications/score -H "Content-Type: application/json" -d @application.json
curl -F file=@frontend/data/sample_month7.csv "https://<URL>/v1/applications/batch?top=20"
curl -F file=@frontend/data/sample_month7.csv https://<URL>/v1/monitoring/drift
```

From Python: `python backend/scripts/consume_api.py https://<URL> frontend/data/sample_month7.csv`.
CORS is open; to restrict it set `ALLOWED_ORIGINS=https://<your-user>.github.io`.

## 5. Publishing the frontend on GitHub Pages

1. Push the repository to GitHub.
2. *Settings → Pages → Build and deployment → Source: **GitHub Actions***.
3. The workflow `.github/workflows/pages.yml` publishes the `frontend/` folder on every push to `main`.
4. Share `https://<your-user>.github.io/sentinel-fraud-mlops/?api=https://<public-API-URL>`.
   Without `?api=` the page shows the bundled model card snapshot and a bar to paste the API URL.

---

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: lightgbm` when loading the model | Install the training version: `pip install lightgbm==4.5.0` |
| Model fails to load because of the scikit-learn version | The notebook reads the model's `requirements.txt` and installs that version. Restart the kernel afterwards |
| Kaggle download fails | Download `Base.csv` from the dataset page into `backend/data/`, or use `BAF_DATA_URL` |
| Pipeline does not start because of serverless quota | Create a 1-node compute cluster and replace `compute="serverless"` with its name |
| Tunnel URL stopped working | The tunnel lives while the kernel runs. Re-run cell 3 of notebook 2 (the URL changes) |
| App Service returns 503 for the first minutes | It is installing dependencies. Wait 2 to 5 minutes and reload |
| GitHub Pages page shows "no API connected" | Open it with `?api=<URL>` or paste the URL in the connection bar; the API must be running |

---

## 7. Reproducibility
- Fixed seeds (`random_state=42` in the models and in the reference sample).
- Pinned versions: scikit-learn 1.5.2, LightGBM 4.5.0, MLflow < 2.19, Python 3.10.
- The temporal split is deterministic (by the `month` column), so everyone gets the same partitions.
- GitHub Actions runs the tests on every push (`.github/workflows/tests.yml`).
