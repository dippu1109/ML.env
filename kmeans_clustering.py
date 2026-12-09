
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class KMeansClustering:
    def __init__(self, n_clusters=3):
        self.scaler = StandardScaler()
        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        self.is_trained = False

    def fit(self, X):
        X = np.array(X, dtype=float)

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)

        self.is_trained = True

    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model not trained.")

        X = np.array(X, dtype=float)
        X_scaled = self.scaler.transform(X)

        return self.model.predict(X_scaled)
