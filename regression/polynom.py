import numpy as np
from linear import LinearRegression, report
from metrics import mse, mae, rmse, r2
from itertools import combinations_with_replacement


class PolynomialRegression(LinearRegression):
    def __init__(self, degree=2, learning_rate=1e-1, n=1000000, tolerance=1e-10):
        super().__init__(learning_rate=learning_rate, n=n, tolerance=tolerance)
        self.degree = degree

    def _transform(self, X):
        X = self._ensure_2d(X)
        n, k = X.shape
        cols = []
        for d in range(1, self.degree + 1):
            for idx in combinations_with_replacement(range(k), d):
                cols.append(np.prod(X[:, idx], axis=1))
        return np.column_stack(cols)

    def fit(self, X, y):
        X_poly = self._transform(X)
        super().fit(X_poly, y)

        return self

    def predict(self, X):
        if self._mean is None or self.weights is None:
            raise RuntimeError("Сначала вызовите fit()")
        X = self._transform(X)
        return super().predict((X - self._mean) / self._std)


if __name__ == "__main__":
    # y = 2 - 1.5x + 0.8x^2
    x = np.linspace(-3, 3, 20).reshape(-1, 1)
    y = 2.0 - 1.5 * x[:, 0] + 0.8 * x[:, 0] ** 2

    m = PolynomialRegression(degree=2, learning_rate=1e-2, n=200000).fit(x, y)
    y_pred = m.predict(x)

    print("y = 2 - 1.5x + 0.8x^2")
    report("PolynomialRegression", y, y_pred)
    A = np.c_[np.ones(len(x)), m._transform(x)]      # [1, x, x²]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    print(f"коэф. [1, x, x²]: {np.round(coef, 4)}")
