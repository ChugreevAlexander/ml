import numpy as np
from dataclasses import dataclass


@dataclass
class Node:
    index: int = None
    t: float = None
    true_branch: Node = None
    false_branch: Node = None
    prediction : object = None

    def is_leaf(self):
        return self.true_branch is None and self.false_branch is None

class DecisionTree:
    def __init__(self, task="classification", max_depth=None, min_samples_leaf=1, max_features=None):
        self.task = task
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.root_ = None

        if task not in ("classification", "regression"):
            raise ValueError("task должен быть 'classification' или 'regression'")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if self.task == "regression":
            y = np.asarray(y, dtype=float)
        else:
            y = np.asarray(y)

        self.root_ = self._build_tree(X, y, depth=0)
        return self

    @staticmethod
    def _gini(y):
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1 - np.sum(probabilities ** 2)

    def _impurity(self, y):
        if self.task == "classification":
            return self._gini(y)

        return np.var(y)

    def _make_leaf(self, y):
        if self.task == "classification":
            classes, counts = np.unique(y, return_counts=True)
            prediction = classes[np.argmax(counts)]
        else:
            prediction = np.mean(y)

        return Node(prediction=prediction)

    @staticmethod
    def _split(X, index, t):
        true_mask = X[:, index] <= t
        false_mask = ~true_mask

        return true_mask, false_mask

    def _quality(self, true_y, false_y, current_impurity):
        p = len(true_y) / (len(true_y) + len(false_y))

        return current_impurity - p * self._impurity(true_y) - (1 - p) * self._impurity(false_y)

    def _find_best_split(self, X, y, current_impurity):
        best_quality = 0
        best_split = None
        n_features = X.shape[1]
        feature_indicies = range(n_features)

        if self.max_features is not None:
            feature_indicies = np.random.choice(n_features, size=self.max_features, replace=False)

        for index in feature_indicies:
            for t in np.unique(X[:, index]):
                true_mask, false_mask = self._split(X, index, t)

                if np.sum(true_mask) < self.min_samples_leaf or np.sum(false_mask) < self.min_samples_leaf:
                    continue

                quality = self._quality(y[true_mask], y[false_mask], current_impurity)

                if quality > best_quality:
                    best_quality = quality
                    best_split = (index, t)

        return best_split


    def _build_tree(self, X, y, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return self._make_leaf(y)

        if len(y) < 2 * self.min_samples_leaf:
            return self._make_leaf(y)

        current_impurity = self._impurity(y)

        if current_impurity == 0:
            return self._make_leaf(y)

        best_split = self._find_best_split(X, y, current_impurity)
        if best_split is None:
            return self._make_leaf(y)

        index, t = best_split
        true_mask, false_mask = self._split(X, index, t)

        return Node(index=index, t=t, true_branch=self._build_tree( X[true_mask], y[true_mask], depth + 1),
                    false_branch=self._build_tree(X[false_mask], y[false_mask], depth + 1))


    def _predict_one(self, x):
        node = self.root_

        while not node.is_leaf():
            if x[node.index] <= node.t:
                node = node.true_branch
            else:
                node = node.false_branch

        return node.prediction

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.asarray([self._predict_one(x) for x in X])


class RandomForest(DecisionTree):
    def __init__(self, task ="classification", n_estimators=10, max_features=None, max_depth=None, min_samples_leaf=1):
        self.task = task
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.trees_ = []

    @staticmethod
    def get_bootstrap(data, labels, N):
        data = np.asarray(data)
        labels = np.asarray(labels)
        n_samples = data.shape[0]
        bootstrap = []

        for _ in range(N):
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            bootstrap.append((data[indices], labels[indices]))

        return bootstrap

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_features = X.shape[1]
        max_features = self.max_features
        if max_features is None:
            if self.task == "classification":
                max_features = max(1, int(np.sqrt(n_features)))
            else:
                max_features = max(1, n_features // 3)

        self.trees_ = []
        for b_data, b_labels in self.get_bootstrap(X, y, self.n_estimators):
            tree = DecisionTree(
                task=self.task,
                max_features=max_features,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(b_data, b_labels)
            self.trees_.append(tree)

        return self

    def predict(self, X):
        predictions = np.asarray([tree.predict(X) for tree in self.trees_])

        if self.task == "regression":
            return predictions.mean(axis=0)

        result = []
        for votes in predictions.T:
            classes, counts = np.unique(votes, return_counts=True)
            result.append(classes[counts.argmax()])

        return np.asarray(result)

X = [[1], [2], [3], [4]]

classifier = DecisionTree().fit(X, ["A", "A", "B", "B"])
print(classifier.predict([[2], [3]]))
# ['A' 'B']

regressor = DecisionTree(task="regression", max_depth=1)
regressor.fit(X, [2, 4, 8, 10])
print(regressor.predict([[2], [3]]))
# [3. 9.]
    