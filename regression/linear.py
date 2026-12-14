import numpy as np
from metrics import mae, r2, mse, rmse

class LinearRegression():

    def __init__(self, learning_rate=1e-1, n=100000, tolerance=1e-10, scale=True):
        self.lr = learning_rate
        self.n = n
        self.tolerance = tolerance
        self.weights = None
        self.bias = None
        self.loss_history = []
        
        self.scale = scale
        self.mean_ = None
        self.std_ = None

    def _ensure_2d(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def _compute_scale_params(self, X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1.0

        return mean, std

    def _scale_data(self, X):
        if not self.scale:
            return X

        if self.mean_ is None or self.std_ is None:
            raise ValueError("Сначала вызовите fit()")

        return (X - self.mean_) / self.std_

    def fit(self, X, y):
        X = self._ensure_2d(X)
        y = np.asarray(y, dtype=float)

        if self.scale:
            self.mean_, self.std_ = self._compute_scale_params(X)
            X = self._scale_data(X)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.n):
            y_pred = X @ self.weights + self.bias

            error = y_pred - y
            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

            db = (2 / n_samples) * np.sum(error)
            dw = (2 / n_samples) * (X.T @ error)

            self.bias -= self.lr * db
            self.weights -= self.lr * dw

            if i > 0 and abs(self.loss_history[-2] - loss) < self.tolerance:
                print(f"сошлось на итерации {i}, loss={loss}")
                break
            
        return self

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Сначала вызовите fit()")

        X = self._ensure_2d(X)
        X = self._scale_data(X)
        return X @ self.weights + self.bias

def report(name, y_true, y_pred):
    print(f"\nmetrics: {name}")
    print(f"MSE = {mse(y_true, y_pred):.6f}")
    print(f"RMSE = {rmse(y_true, y_pred):.6f}")
    print(f"MAE = {mae(y_true, y_pred):.6f}")
    print(f"R² = {r2(y_true, y_pred):.6f}")


if __name__ == "__main__":
    x = np.array([[5, 6], [1, 5], [3, 10]], dtype=float)
    y = np.array([16, 7, 16], dtype=float)

    ours = LinearRegression(learning_rate=1e-4, n=1000000).fit(x, y)

    Xb = np.c_[np.ones(x.shape[0]), x]
    theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
    bias_true, weights_true = theta[0], theta[1:]

    print("GD: bias =", ours.bias, " weights =", ours.weights)
    print("analytic: bias =", bias_true, " weights =", weights_true)   

    x_t = [[2, 3]]
    y_pred_gd = ours.predict(x)
    print(y_pred_gd)
    y_pred_analytic = Xb @ theta
    print(y_pred_analytic)
    report("GD", y, y_pred_gd)
    report("analytic", y, y_pred_analytic)
