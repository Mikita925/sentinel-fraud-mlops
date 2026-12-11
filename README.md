<p align="center">
  <img src="docs/images/banner.png" alt="Sentinel · Account-opening fraud detection as a service" width="100%">
</p>

<h1 align="center">Sentinel · Account-Opening Fraud Detection as a Service</h1>

<p align="center">
  <b>An end-to-end MLOps service on Azure Machine Learning that scores bank account opening applications for fraud,<br>
  explains every decision and watches its own drift and fairness.</b>
</p>

<p align="center">
  <img alt="Azure ML" src="https://img.shields.io/badge/Azure%20ML-SDK%20v2-0078D4?logo=microsoftazure&logoColor=white">
  <img alt="MLflow" src="https://img.shields.io/badge/MLflow-2.18-0194E2?logo=mlflow&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-4.5.0-2E7D32">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="GitHub Pages" src="https://img.shields.io/badge/Frontend-GitHub%20Pages-222222?logo=githubpages&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>

<p align="center">
  Final project of the course <b>Analytics as a Service (AaaS)</b><br>
  <b>Data Science Diploma · Pacífico Business School</b> · Lima, Peru · December 2026<br>
  Team: <b>Isabel Makishi</b> and <b>Beatriz Landeo</b>
</p>

<p align="center">
  <a href="https://mikita925.github.io/sentinel-fraud-mlops/"><b>Live web console</b></a> ·
  <a href="docs/RUNBOOK.md"><b>Runbook</b></a> ·
  <a href="docs/model_card.md"><b>Model card</b></a>
</p>

---

## Table of contents

1. [About the project](#1-about-the-project)
2. [The business problem](#2-the-business-problem)
3. [What Sentinel delivers](#3-what-sentinel-delivers)
4. [Screens](#4-screens)
5. [Architecture](#5-architecture)
6. [Data](#6-data)
7. [Models and results](#7-models-and-results)
8. [MLOps: continuous training, champion/challenger and drift](#8-mlops-continuous-training-championchallenger-and-drift)
9. [Responsible AI: fairness by age](#9-responsible-ai-fairness-by-age)
10. [API reference](#10-api-reference)
11. [Repository layout](#11-repository-layout)
12. [Quick start](#12-quick-start)
13. [Deployment](#13-deployment)
14. [Limitations](#14-limitations)
15. [References](#15-references)
16. [Team and acknowledgements](#16-team-and-acknowledgements)

---

## 1. About the project

Sentinel was developed by **Isabel Makishi** and **Beatriz Landeo** as the final project of the course
**Analytics as a Service (AaaS)** of the **Data Science Diploma at Pacífico Business School** (Lima, 2026).

The course asks students to take the Azure ML tutorial pipeline (`data_prep` + `train`), register the model with
MLflow and publish it through a public web page. Sentinel keeps that skeleton and extends it into a service a bank
could actually operate:

| Course baseline | Sentinel |
|---|---|
| UCI credit card default dataset, random split | 1M bank account opening applications over 8 months, **temporal split** |
| One gradient boosting model | **Three models** (logistic regression, gradient boosting, LightGBM) with automatic champion selection |
| One training run | **Two pipeline versions** (v1, v2) and a **champion/challenger** promotion rule |
| Gradio page with a text box | **FastAPI REST service** + professional **web console** that anyone can host on GitHub Pages |
| Prediction only | Decision policy, **explanations**, alert queue, **drift (PSI)** and **fairness** monitoring |

## 2. The business problem

Digital banks open accounts 100% online. Fraudsters use **stolen or synthetic identities** to open accounts that are
later used to launder money or to take credit and disappear. The bank must decide, in milliseconds, whether to
**approve** the application, ask for **extra identity verification**, or **block** it.

Two costs pull in opposite directions:

- **Missing a fraud** (false negative): losses, regulatory exposure.
- **Stopping a legitimate customer** (false positive): friction, abandoned onboarding, lost revenue.

Following the dataset paper (Jesus et al., 2022), the business constraint is set as **at most 5% of legitimate
applicants flagged** (FPR = 5%), and the model is judged by the **share of frauds caught** at that limit.

## 3. What Sentinel delivers

| Capability | Where |
|---|---|
| Real-time score for one application with decision **APPROVE / REVIEW / BLOCK** | `POST /v1/applications/score` · *Score* view |
| Top 5 **risk drivers** for each decision (what moves the score) | Same response, `reasons` |
| **Batch scoring** of a CSV and a ranked **alert queue** for the fraud team | `POST /v1/applications/batch` · *Alert queue* view |
| **Data drift** (PSI per feature) against the training data | `POST /v1/monitoring/drift` · *Monitoring* view |
| **Model card**: champion vs. challengers, lineage, policy and fairness | `GET /v1/model` · *Model & fairness* view |
| Interactive API documentation | `/docs` (Swagger) |

Decision policy (thresholds are fixed on the **validation month**, never on test data):

| Decision | Rule | Meaning |
|---|---|---|
| **APPROVE** | score < review threshold | Normal onboarding flow |
| **REVIEW** | review threshold ≤ score < block threshold | Enhanced identity verification (≈ 5% of legitimate applicants) |
| **BLOCK** | score ≥ block threshold | Block and send to the fraud prevention team (≈ 1% of legitimate applicants) |

## 4. Screens

**Live demo:** <https://mikita925.github.io/sentinel-fraud-mlops/>. Add `?api=<public API URL>` to connect it to the
running service; without it the page shows the bundled model card.

<table>
  <tr>
    <td width="50%"><img src="docs/images/web_score.png" alt="Score an application"><br><sub><b>Score an application</b> · decision, risk scale and key risk drivers</sub></td>
    <td width="50%"><img src="docs/images/web_queue.png" alt="Alert queue"><br><sub><b>Alert queue</b> · 3,000 real month-7 applications scored in one call</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/web_monitoring.png" alt="Monitoring and drift"><br><sub><b>Monitoring & drift</b> · monthly performance and PSI per feature</sub></td>
    <td width="50%"><img src="docs/images/web_model.png" alt="Model and fairness"><br><sub><b>Model & fairness</b> · champion vs. challengers, fairness and lineage</sub></td>
  </tr>
</table>

The same frontend works in two modes:

- **Served by the API** at `https://<api>/app/`.
- **Static on GitHub Pages**, pointing to any running API with `?api=https://<api>`. Without an API it shows a
  bundled snapshot of the model card (`frontend/data/model_card.json`), so the page never looks empty.

## 5. Architecture

```mermaid
flowchart LR
    subgraph SRC[Data source]
        K[(Kaggle<br/>BAF Base.csv<br/>1M applications)]
    end
    subgraph AML[Azure Machine Learning workspace]
        DA[Data asset<br/>baf-base v1]
        subgraph PIPE[Pipeline · serverless compute]
            P[prep<br/>clean + temporal split]
            T[train<br/>LogReg · GBM · LightGBM<br/>champion on validation]
        end
        R[(MLflow model registry<br/>account_opening_fraud<br/>v1 · v2)]
        CC{Champion /<br/>challenger<br/>months 6-7}
    end
    subgraph SERVE[Serving]
        API[FastAPI · Sentinel API<br/>score · batch · drift · model card]
        URL[Public URL<br/>Cloudflare tunnel or<br/>Azure App Service]
    end
    subgraph WEB[Consumers]
        UI[Web console<br/>GitHub Pages]
        SYS[Other systems<br/>onboarding, CRM]
    end
    K --> DA --> P --> T --> R --> CC -->|promote| API --> URL
    URL --> UI
    URL --> SYS
```

The same pipeline running in **Azure Machine Learning**, both versions completed (data asset `baf-base` →
`prep` → `train` → registered model):

<table>
  <tr>
    <td width="50%"><img src="docs/images/azureml_pipeline_v1.png" alt="Pipeline v1 in Azure ML"><br><sub><b>v1</b> · <code>sentinel-v1-months-0-3</code> → model version 3 (archived)</sub></td>
    <td width="50%"><img src="docs/images/azureml_pipeline_v2.png" alt="Pipeline v2 in Azure ML"><br><sub><b>v2</b> · <code>sentinel-v2-months-0-5</code> → model version 4 (production)</sub></td>
  </tr>
</table>

Request flow for one application:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (web console / onboarding app)
    participant A as Sentinel API (FastAPI)
    participant M as Champion model (MLflow pyfunc)
    C->>A: POST /v1/applications/score (30 features)
    A->>A: Validate schema, ranges and categories (422 if invalid)
    A->>M: predict_proba
    M-->>A: fraud score
    A->>A: Apply policy (review / block thresholds)
    A->>M: Re-score with each feature set to its typical value
    M-->>A: score changes = risk drivers
    A-->>C: decision, action, score, thresholds, top 5 reasons, latency
    A->>A: Append to prediction log (for monitoring)
```

## 6. Data

**Bank Account Fraud Dataset Suite** (Feedzai, NeurIPS 2022), *Base* variant.

| Item | Value |
|---|---|
| Applications | 1,000,000 (8 months, `month` 0-7) |
| Features | 30 (applicant, identity and contact, application velocity, device and session) |
| Target | `fraud_bool` |
| Fraud rate | 1.10% overall, rising from 0.87% (month 2) to 1.47% (month 7) |
| Nature | Synthetic, generated from a real bank's applications with privacy-preserving methods |

<p align="center"><img src="docs/images/fraud_by_month.png" width="70%" alt="Fraud rate by month"></p>

Preparation (`backend/pipeline/prep/prep.py`):

- Negative values mean **missing** in six documented columns (e.g. `bank_months_count`) and become `NaN`.
- `device_fraud_count` is constant in this variant and is dropped.
- **Temporal split**, as the paper recommends, because fraud patterns change over time:

| Version | Train | Validation (threshold) | Test (out of time) |
|---|---|---|---|
| v1 | months 0-2 | month 3 | months 4-7 |
| v2 | months 0-4 | month 5 | months 6-7 |

## 7. Models and results

Three candidates are trained in the same pipeline step. The **champion** is the one that catches the most fraud on
the **validation month** at 5% FPR; test months are only used to report.

**Model v2, test months 6-7 (205,011 applications never seen in training):**

| Model | Recall validation | Recall test | FPR test | AUC test | Precision | Alerts / 1,000 | Fairness ratio |
|---|---|---|---|---|---|---|---|
| Logistic regression | 51.0% | 48.4% | 4.6% | 0.881 | 13.1% | 51.8 | 3.54 |
| Gradient boosting (tutorial) | 50.8% | 55.3% | 5.9% | 0.885 | 11.8% | 65.7 | 3.02 |
| **LightGBM ★ champion** | **53.2%** | **58.1%** | **6.1%** | **0.890** | **11.9%** | **68.3** | **3.13** |

<p align="center"><img src="docs/images/model_comparison.png" width="70%" alt="Model comparison"></p>

How to read it: with LightGBM the bank stops **58 of every 100 frauds** while sending about **6 of every 100
legitimate applicants** to extra verification. Precision is low (about 1 alert in 8 is fraud) because fraud is rare
(1.4% in the test months); that is why the decision is *review*, not *reject*, for most alerts.

## 8. MLOps: continuous training, champion/challenger and drift

**Why retrain?** Model v1 (trained on months 0-3) keeps its ranking power, but its threshold drifts: the share of
frauds caught falls from 55.5% in month 4 to 42.4% in month 7.

<p align="center"><img src="docs/images/v1_month_by_month.png" width="70%" alt="v1 month by month"></p>

**Champion/challenger between versions** on months 6-7 (data neither version used):

| | v1 (months 0-3) | v2 (months 0-5) |
|---|---|---|
| Recall with its own threshold | 43.3% | **58.1%** |
| Recall with both at 5% FPR | 52.0% | **53.9%** |
| AUC | 0.885 | **0.890** |

The promotion rule uses *recall at 5% FPR*, a fair comparison. v2 wins and is tagged `stage=production` in the
registry. Most of the operational gain comes from **recalibrating the threshold** on recent data; the model itself
improves modestly.

<p align="center"><img src="docs/images/champion_challenger.png" width="70%" alt="Champion vs challenger"></p>

**Data drift** (Population Stability Index, month 7 vs. training reference; < 0.10 stable, 0.10-0.25 watch,
> 0.25 alert): the application-velocity features change every month, which is the signal to keep retraining.

<p align="center"><img src="docs/images/drift_psi.png" width="70%" alt="PSI drift"></p>

## 9. Responsible AI: fairness by age

The paper proposes **age ≥ 50** as the protected group and **predictive equality** (equal FPR) as the fairness
metric. All three models flag older legitimate applicants about **3 times more often** (LightGBM: 14.2% vs. 4.5%).
Sentinel does not hide this: the ratio is computed in every training run, logged to MLflow, shown in the model card
and in the web console. Mitigation (group-specific thresholds or constrained training) is listed as future work and
would be a business and compliance decision.

<p align="center"><img src="docs/images/fairness_age.png" width="70%" alt="Fairness by age"></p>

## 10. API reference

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Uptime, latency p50/p95, decision counts |
| `GET` | `/v1/model` | Model card: champion, comparison, policy, lineage, fairness |
| `GET` | `/v1/schema` | Feature order, ranges and valid categories |
| `GET` | `/v1/example/{legitimate\|suspicious}` | A real application from the reference data |
| `POST` | `/v1/applications/score` | Score one application (JSON) |
| `POST` | `/v1/applications/batch` | Score a CSV (`file`), returns summary and top alerts (`format=json\|csv`, `top`) |
| `POST` | `/v1/monitoring/drift` | PSI per feature for a CSV (`file`), plus performance if `fraud_bool` is present |

```bash
curl -s https://<api>/v1/example/suspicious > app.json
curl -s -X POST https://<api>/v1/applications/score -H "Content-Type: application/json" -d @app.json
```

```json
{
  "score": 0.9168, "decision": "BLOCK", "action": "Block and send to the fraud prevention team",
  "thresholds": {"review": 0.02826, "block": 0.10006},
  "reasons": [{"feature": "device_os", "value": "windows", "typical_value": "linux", "effect": 0.3403}, "..."]
}
```

A Python client for other systems is in [`backend/scripts/consume_api.py`](backend/scripts/consume_api.py).
CORS is open by default; restrict it with the `ALLOWED_ORIGINS` environment variable.

## 11. Repository layout

```
sentinel-fraud-mlops/
├── backend/
│   ├── pipeline/
│   │   ├── prep/            prep.py + prep.yml      (Azure ML component: clean + temporal split)
│   │   └── train/           train.py + train.yml    (3 models, champion, MLflow logging and registry)
│   ├── app/                 main.py (FastAPI) · engine.py (scoring, policy, reasons) · monitoring.py (PSI)
│   ├── notebooks/           1_azureml_pipeline · 2_fastapi_public_url · 3_app_service
│   ├── scripts/             download_data · train_local · make_figures · prepare_app_service · consume_api
│   ├── tests/               pytest: prep, monitoring, end-to-end API
│   ├── model/               production model (MLflow format, v2 LightGBM)
│   └── data/                Base.csv goes here (not committed)
├── frontend/                static web console (index.html, assets/, config.js, data/)
├── docs/
│   ├── RUNBOOK.md           step-by-step execution guide (Azure ML, public URL, GitHub Pages)
│   ├── model_card.md        model card
│   ├── images/              charts and screenshots used in this README
│   └── results/             champion_challenger.json, drift_psi_month7.csv
├── .github/workflows/       tests.yml (CI) · pages.yml (deploys frontend/ to GitHub Pages)
├── requirements.txt
└── LICENSE
```

## 12. Quick start

Run everything locally (Python 3.10) without Azure:

```bash
git clone https://github.com/Mikita925/sentinel-fraud-mlops.git
cd sentinel-fraud-mlops
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python backend/scripts/download_data.py                  # Base.csv from Kaggle (or BAF_DATA_URL)
python backend/scripts/train_local.py                    # v1 + v2 + champion/challenger -> backend/model
MODEL_DIR=backend/model uvicorn main:app --app-dir backend/app --port 8000
```

Open <http://localhost:8000/app/> (web console) and <http://localhost:8000/docs> (Swagger).
Run the tests with `pytest -q backend/tests`.

## 13. Deployment

The full, step-by-step guide is in **[docs/RUNBOOK.md](docs/RUNBOOK.md)**. In short:

1. **Azure ML** · open `backend/notebooks/1_azureml_pipeline.ipynb` on a Compute Instance. It connects with
   `config.json` (or 3 variables), registers the data asset, runs pipelines v1 and v2 on serverless compute,
   registers both models in MLflow and promotes the champion.
2. **Public URL** · `2_fastapi_public_url.ipynb` starts the API and opens a Cloudflare quick tunnel
   (`https://xxxx.trycloudflare.com/app/`), or `3_app_service.ipynb` deploys it to Azure App Service (F1).
3. **GitHub Pages** · in the repository, *Settings → Pages → Source: GitHub Actions*. The `pages.yml` workflow
   publishes `frontend/`. Share `https://<your-user>.github.io/sentinel-fraud-mlops/?api=<public-api-url>`.

## 14. Limitations

- The data is **synthetic** (realistic, but not a real bank's production data).
- The explanation method (replace a feature with its typical value) is simple and model-agnostic; it is not SHAP.
- The Cloudflare quick tunnel URL changes every time it starts; App Service gives a fixed URL.
- The fairness gap by age is measured and reported, not mitigated.

## 15. References

- Jesus, S., Pombal, J., Alves, D., Cruz, A. F., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. *Advances in Neural Information Processing Systems, 35* (Datasets and Benchmarks Track). https://arxiv.org/abs/2211.13358
- Feedzai. (2022). *Bank Account Fraud Dataset Suite (NeurIPS 2022)* [Data set]. Kaggle. https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
- Feedzai. (2022). *bank-account-fraud* [Repository and datasheet]. GitHub. https://github.com/feedzai/bank-account-fraud
- Microsoft. (n.d.). *azureml-examples: tutorials/get-started-notebooks* [Source code]. GitHub. https://github.com/Azure/azureml-examples
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*, 3146-3154.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
- Zaharia, M., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39-45.

## 16. Team and acknowledgements

| | |
|---|---|
| **Isabel Makishi** | Data Science Diploma, Pacífico Business School |
| **Beatriz Landeo** | Data Science Diploma, Pacífico Business School |

Developed for the course **Analytics as a Service (AaaS)**, taught by Prof. Jorge Vicente, as part of the
**Data Science Diploma at Pacífico Business School** (Lima, 2026). Thanks to Feedzai for publishing the
Bank Account Fraud Dataset Suite and to Microsoft for the Azure ML tutorial this project builds on.

<p align="center"><sub>Code under the MIT License · Data under its own license (Apache 2.0, Feedzai)</sub></p>
