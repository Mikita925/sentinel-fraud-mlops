"""Download Base.csv from the Bank Account Fraud Dataset Suite (NeurIPS 2022).

Source: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
Paper : Jesus et al. (2022), https://arxiv.org/abs/2211.13358

Usage:  python backend/scripts/download_data.py          -> backend/data/Base.csv (~200 MB)

Where the data comes from (in this order):
  1. Environment variable BAF_DATA_URL: a direct link ("connection string") to Base.csv,
     for example an Azure Storage blob with a SAS token, or any https URL.
  2. Kaggle, using the public dataset id (no account needed for kagglehub).
If the anonymous download fails, download Base.csv by hand from the Kaggle page and copy
it to backend/data/Base.csv.
"""
import os
import shutil
import sys

KAGGLE_DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(BACKEND, "data", "Base.csv")


def main(target=TARGET):
    if os.path.exists(target):
        print("Already there:", target)
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    url = os.environ.get("BAF_DATA_URL")
    if url:
        import urllib.request
        print("Downloading from BAF_DATA_URL ...")
        urllib.request.urlretrieve(url, target)
    else:
        try:
            import kagglehub
        except ImportError:
            os.system(f"{sys.executable} -m pip install -q kagglehub")
            import kagglehub
        shutil.copy(kagglehub.dataset_download(KAGGLE_DATASET, path="Base.csv"), target)
    print("Downloaded:", target, round(os.path.getsize(target) / 1e6, 1), "MB")
    return target


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else TARGET)
