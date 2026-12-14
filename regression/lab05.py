import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


class MySVM:
    def __init__(self, eta=0.01, n_iterations=5000):
        self.eta = eta
        self.n_iterations = n_iterations
        self.models = None
        self.classes = None
        self.losses = None

    def _train_binary(self, X, y_signed):
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        losses = []

        for _ in range(self.n_iterations):
            margin = y_signed * (X @ w + b)
            active = margin < 1.0

            dw = w.copy()
            db = 0.0
            if active.any():
                dw -= (y_signed[active, None] * X[active]).sum(axis=0)
                db -= y_signed[active].sum()

            w -= self.eta * dw 
            b -= self.eta * db 

            loss = 0.5 * np.dot(w, w) + np.maximum(0.0, 1.0 - margin).sum()
            losses.append(loss)

        return w, b, losses

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.models = []
        self.losses = []

        for c in self.classes:
            y_signed = np.where(y == c, 1.0, -1.0)
            w, b, losses = self._train_binary(X, y_signed)
            self.models.append((w, b))
            self.losses.append(losses)

        return self

    def predict(self, X):
        scores = np.column_stack([X @ w + b for w, b in self.models])
        return self.classes[np.argmax(scores, axis=1)]

    def accuracy(self, y_true, y_pred):
        return float(np.mean(y_true == y_pred))


class MySVR:
    def __init__(self, C=1.0, eta=0.005, n_iterations=5000, epsilon=0.1):
        self.C = C
        self.eta = eta
        self.n_iterations = n_iterations
        self.epsilon = epsilon
        self.w = None
        self.b = None
        self.losses = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        losses = []

        for _ in range(self.n_iterations):
            r = y - (X @ w + b)
            upper = r > self.epsilon
            lower = r < -self.epsilon

            dw = w.copy()
            db = 0.0
            if upper.any():
                dw -= self.C * X[upper].sum(axis=0)
                db -= self.C * np.count_nonzero(upper)
            if lower.any():
                dw += self.C * X[lower].sum(axis=0)
                db += self.C * np.count_nonzero(lower)

            w -= self.eta * dw / n
            b -= self.eta * db / n

            loss = 0.5 * np.dot(w, w) + self.C * (
                    np.maximum(0.0, r - self.epsilon).sum()
                    + np.maximum(0.0, -r - self.epsilon).sum()
            )
            losses.append(loss)

        self.w = w
        self.b = b
        self.losses = losses
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b

    def mse(self, X, y):
        y = np.asarray(y, dtype=float)
        return float(np.mean((self.predict(X) - y) ** 2))

    def mae(self, X, y):
        y = np.asarray(y, dtype=float)
        return float(np.mean(np.abs(self.predict(X) - y)))


if __name__ == "__main__":
    np.random.seed(0)
    X = np.vstack([
        np.random.randn(20, 2) + [-3, 0],
        np.random.randn(20, 2) + [3, 0],
        np.random.randn(20, 2) + [0, 3],
    ])
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)

    clf = MySVM(eta=0.01, n_iterations=2000)
    clf.fit(X, y)
    pred = clf.predict(X)

    print("Классификация:")
    print("  accuracy:", clf.accuracy(y, pred))

    np.random.seed(1)
    X_reg = np.random.randn(100, 2)
    y_reg = 2 * X_reg[:, 0] - 1.5 * X_reg[:, 1] + 0.5 + np.random.randn(100) * 0.1

    reg = MySVR(eta=0.01, n_iterations=2000, epsilon=0.1)
    reg.fit(X_reg, y_reg)

    print("\nРегрессия:")
    print("  w =", np.round(reg.w, 2), " b =", round(reg.b, 2))
    print("  MSE:", round(reg.mse(X_reg, y_reg), 4))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 300),
        np.linspace(x2_min, x2_max, 300),
    )
    grid = np.c_[xx1.ravel(), xx2.ravel()]
    Z = clf.predict(grid).reshape(xx1.shape)

    bg = ListedColormap(['#ffd0d0', '#d0ffd0', '#d0d0ff'])
    fg = ['red', 'green', 'blue']

    ax.contourf(xx1, xx2, Z, cmap=bg, alpha=0.6)
    for c in clf.classes:
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], color=fg[int(c)],
                   edgecolors='k', s=50, label=f'class {c}')
    ax.set_title('SVM классификация')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    for c, losses in zip(clf.classes, clf.losses):
        ax.plot(losses, label=f'class {c} vs rest')
    ax.set_xlabel('iteration')
    ax.set_ylabel('loss')
    ax.set_title('SVM: функция потерь')
    ax.legend()
    ax.grid(True)

    ax = axes[2]
    y_pred = reg.predict(X_reg)
    ax.scatter(y_reg, y_pred, alpha=0.7, edgecolors='k')
    lo = min(y_reg.min(), y_pred.min())
    hi = max(y_reg.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], 'r--', label='y = x')
    ax.set_xlabel('y_true')
    ax.set_ylabel('y_pred')
    ax.set_title(f'SVR: предсказания (MSE = {reg.mse(X_reg, y_reg):.4f})')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()
