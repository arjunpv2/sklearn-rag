import time
from pathlib import Path

import requests

VERSION = "1.8"
BASE = f"https://scikit-learn.org/{VERSION}/"
OUT_DIR = Path("data/raw")

PAGES = [
    # Supervised learning
    "modules/linear_model.html",
    "modules/svm.html",
    "modules/neighbors.html",
    "modules/naive_bayes.html",
    "modules/tree.html",
    "modules/ensemble.html",
    "modules/feature_selection.html",
    "modules/calibration.html",
    # Unsupervised learning
    "modules/clustering.html",
    "modules/decomposition.html",
    "modules/outlier_detection.html",
    # Model selection and evaluation
    "modules/cross_validation.html",
    "modules/grid_search.html",
    "modules/model_evaluation.html",
    # Preprocessing and pipelines
    "modules/compose.html",
    "modules/preprocessing.html",
    "modules/impute.html",
    # Inspection and pitfalls
    "modules/permutation_importance.html",
    "common_pitfalls.html",
]

HEADERS = {"User-Agent": "sklearn-rag-student-project"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for page in PAGES:
        name = page.replace("/", "_")
        path = OUT_DIR / name
        if path.exists():
            print(f"skip   {page}")
            continue
        resp = requests.get(BASE + page, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            path.write_text(resp.text, encoding="utf-8")
            print(f"ok     {page} ({len(resp.text) // 1024} KB)")
        else:
            print(f"FAILED {page} (HTTP {resp.status_code})")
            failed.append(page)
        time.sleep(1)  # be polite to the server
    print(f"\nDownloaded to {OUT_DIR}/ | failed: {failed or 'none'}")


if __name__ == "__main__":
    main()