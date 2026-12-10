import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


class KMeansClustering:
    def __init__(self, n_clusters=3):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.is_trained = False

    def fit(self, X):
        X = np.array(X, dtype=float)
        X = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_trained = True
        return self

    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model not trained.")
        X = np.array(X, dtype=float)
        X = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def transform_scaled(self, X):
        X = np.array(X, dtype=float)
        X = self.imputer.transform(X)
        return self.scaler.transform(X)

    @property
    def inertia_(self):
        return self.model.inertia_

    @property
    def cluster_centers_(self):
        return self.model.cluster_centers_


def silhouette(X_scaled, labels):
    if len(set(labels)) < 2 or len(set(labels)) >= len(X_scaled):
        return float("nan")
    return silhouette_score(X_scaled, labels)


def elbow_curve(X_scaled, k_max=8, seed=42):
    k_max = min(k_max, len(X_scaled) - 1)
    ks = list(range(1, k_max + 1))
    inertias = [KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_scaled).inertia_
                for k in ks]
    return ks, inertias


def pca_2d(X_scaled, centers_scaled, seed=42):
    if X_scaled.shape[1] < 2:
        pts = np.c_[X_scaled[:, 0], np.zeros(len(X_scaled))]
        cents = np.c_[centers_scaled[:, 0], np.zeros(len(centers_scaled))]
        return pts, cents
    pca = PCA(n_components=2, random_state=seed).fit(X_scaled)
    return pca.transform(X_scaled), pca.transform(centers_scaled)
