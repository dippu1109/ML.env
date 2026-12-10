import numpy as np


class LinearRegression:
    """Simple linear regression (from scratch, no sklearn)."""

    def __init__(self):
        self.weight = None
        self.bias = None

    def fit(self, x, y):
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)

        x_mean = np.mean(x)
        y_mean = np.mean(y)

        denom = np.sum((x - x_mean) ** 2)
        if denom == 0:
            raise ValueError(
                "All X values are identical, so a line can't be fit. "
                "Pick a column with varying values."
            )

        self.weight = np.sum((x - x_mean) * (y - y_mean)) / denom
        self.bias = y_mean - self.weight * x_mean

    def predict(self, x):
        if self.weight is None or self.bias is None:
            raise ValueError("Model not trained.")
        x = np.array(x, dtype=float)
        return self.weight * x + self.bias

    def r2_score(self, x, y):
        y = np.array(y, dtype=float)
        y_pred = self.predict(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot != 0 else float("nan")
