"""Built-in sample datasets so the app has something to show with
zero clicks -- no CSV upload needed for a live demo."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs


def regression_sample():
    rng = np.random.default_rng(42)
    hours = np.linspace(1, 10, 40)
    score = 5 * hours + rng.normal(0, 5, size=hours.shape) + 20
    return pd.DataFrame({"study_hours": hours.round(2), "exam_score": score.round(2)})


def classification_sample(name="Iris (3 classes)"):
    loader = {"Iris (3 classes)": load_iris,
              "Breast Cancer (2 classes)": load_breast_cancer}[name]
    data = loader(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def clustering_sample():
    X, _ = make_blobs(n_samples=180, centers=4, n_features=2, cluster_std=1.1, random_state=42)
    return pd.DataFrame(X, columns=["feature_1", "feature_2"])


REGRESSION_SAMPLES = ["Study Hours vs Exam Score"]
CLASSIFICATION_SAMPLES = ["Iris (3 classes)", "Breast Cancer (2 classes)"]
CLUSTERING_SAMPLES = ["Customer Segments (synthetic blobs)"]
