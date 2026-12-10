import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


class DecisionTreeModel:
    """Decision Tree Classifier -- predicts by asking a series of
    yes/no questions about the features."""

    def __init__(self, max_depth=3, min_samples_split=2):
        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42,
            )),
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

    def feature_importances(self, feature_names):
        imp = self.model.named_steps["classifier"].feature_importances_
        return dict(zip(feature_names, imp))

    @property
    def tree_classifier(self):
        return self.model.named_steps["classifier"]
