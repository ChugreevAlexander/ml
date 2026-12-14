import numpy as np
from linear import LinearRegression
from metrics import f1, accuracy, precision, recall, _confusion

class LogisticRegression(LinearRegression):
    def __init__(self, learning_rate=1e-1, n=100000, tolerance=1e-10, threshold=0.5):
        super().__init__(learning_rate=learning_rate, n=n, tolerance=tolerance)
        self.threshold = threshold

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = self._ensure_2d(X)
        y = np.asarray(y, dtype=float)
        self.loss_history = []
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for i in range(self.n):
            z = X @ self.weights + self.bias
            p = self._sigmoid(z)

            # BCE + eps, чтобы log не улетел в -inf
            eps = 1e-12
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            self.loss_history.append(loss)

            # градиенты BCE: (p - y) вместо (y_pred - y) у MSE
            db = np.mean(p - y)
            dw = (X.T @ (p - y)) / n_samples

            self.bias   -= self.lr * db
            self.weights -= self.lr * dw

            if i > 0 and abs(self.loss_history[-2] - loss) < self.tolerance:
                print(f"сошлось на итерации {i}, loss={loss}")
                break
        return self

    def predict_proba(self, X):
        X = self._ensure_2d(X)
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    true_w = np.array([1.5, -2.0])
    true_b = 0.3
    p_true = 1 / (1 + np.exp(-(X @ true_w + true_b)))
    y = (rng.random(200) < p_true).astype(int)

    X_norm = (X - X.mean(0)) / X.std(0)
    clf = LogisticRegression(learning_rate=1e-4, n=500_000).fit(X_norm, y)

    y_pred = clf.predict(X_norm)
    y_proba = clf.predict_proba(X_norm)

    print(f"accuracy  = {accuracy(y, y_pred):.3f}")
    print(f"precision = {precision(y, y_pred):.3f}")
    print(f"recall    = {recall(y, y_pred):.3f}")
    print(f"f1        = {f1(y, y_pred):.3f}")
    print(f"bias = {clf.bias:.3f}, weights = {clf.weights}")