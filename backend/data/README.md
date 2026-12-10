# Data

- `Base.csv` is **not committed** (~200 MB). Download it with `python backend/scripts/download_data.py`
  (from [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), or from the
  URL in the `BAF_DATA_URL` environment variable).
- `frontend/data/sample_month7.csv`: 3,000 real applications from month 7 (53 frauds), a random sample
  (`random_state=7`) of `Base.csv`, used by the web console for the alert queue and drift monitoring.

Source: Jesus, S., Pombal, J., Alves, D., Cruz, A. F., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022).
*Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation*. NeurIPS 2022 Datasets and
Benchmarks Track. https://arxiv.org/abs/2211.13358 · Repository: https://github.com/feedzai/bank-account-fraud
(Apache 2.0 license; Feedzai asks to be contacted for commercial use). The data is synthetic: it was generated
from a real bank's account opening applications with privacy-preserving techniques (CTGAN plus noise).
