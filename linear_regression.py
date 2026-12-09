import numpy as np

class LinearRegression:

    def __init__(self):
        self.weight = None
        self.bias = None

    def fit(self, x, y):

        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)

        x_mean = np.mean(x)
        y_mean = np.mean(y)

        self.weight = np.sum(
            (x - x_mean) * (y - y_mean)
        ) / np.sum((x - x_mean) ** 2)

        self.bias = y_mean - self.weight * x_mean

    def predict(self, x):

        if self.weight is None or self.bias is None:
            raise ValueError("Model not trained.")

        x = np.array(x, dtype=float)

        return self.weight * x + self.bias