import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class KNNModel:
    """K-Nearest Neighbours classifier -- classifies a point by the
    majority class among its k closest neighbours."""

    def __init__(self, n_neighbors=5):
        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ])
        self.classes_ = None
        self.is_trained = False

    def fit(self, X, y):
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            raise ValueError("Target column needs at least 2 distinct classes.")
        self.model.fit(X, y)
        self.classes_ = self.model.named_steps["classifier"].classes_
        self.is_trained = True
        return self

    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model not trained.")
        return self.model.predict(X)

    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model not trained.")
        return self.model.predict_proba(X)
