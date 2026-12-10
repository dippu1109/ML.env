import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LogisticRegressionModel:
    """Logistic Regression with imputation + scaling baked in, so it
    survives messy real-world CSVs (missing numeric values)."""

    def __init__(self, C=1.0, max_iter=1000):
        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=C, max_iter=max_iter)),
        ])
        self.classes_ = None
        self.is_trained = False

    def fit(self, X, y):
        y = np.asarray(y)
        n_classes = len(np.unique(y))
        if n_classes < 2:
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

    def coefficients(self, feature_names):
        coef = self.model.named_steps["classifier"].coef_
        if coef.shape[0] == 1:
            return dict(zip(feature_names, coef[0]))
        return {cls: dict(zip(feature_names, row))
                for cls, row in zip(self.classes_, coef)}
