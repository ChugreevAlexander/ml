import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class LinearSVM:
    
    def __init__(self, C=1.0, learning_rate=0.01, n_iterations=1000, scale=True):
        self.C = C
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.scale = scale
        self.w = None 
        self.b = None 
        self.mean_ = None
        self.std_ = None

    def _compute_scale_params(self, X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1.0
        return mean, std

    def _scale_data(self, X):
        if not self.scale:
            return X
        
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Параметры масштабирования не вычислены. Сначала вызовите fit().")
        
        X_scaled = (X - self.mean_) / self.std_
        
        return X_scaled
    
    def fit(self, X, y):

        if self.scale:
            self.mean_, self.std_ = self._compute_scale_params(X)
            X = self._scale_data(X)
        
        n_samples, n_features = X.shape
        
        self.w = np.zeros(n_features)
        self.b = 0
        
        for iteration in range(self.n_iterations):
            for i in range(n_samples):
                x_i = X[i]
                y_i = y[i]
                
                margin = y_i * (np.dot(x_i, self.w) + self.b)
                
                if margin >= 1:
                    # Объект классифицирован верно и вне зазора
                    dw = self.w
                    db = 0
                else:
                    # Объект внутри зазора или ошибка
                    dw = self.w - self.C * y_i * x_i
                    db = -self.C * y_i

                self.w -= self.learning_rate * dw
                self.b -= self.learning_rate * db
    
    
    def decision_function(self, X):
        X = self._scale_data(X)
        return np.dot(X, self.w) + self.b

    def predict(self, X):
        X = self._scale_data(X)
        return np.sign(np.dot(X, self.w) + self.b)

    def transform(self, X):
        return self._scale_data(X)

    def get_params(self, deep=True):
        return {
            'C': self.C,
            'learning_rate': self.learning_rate,
            'n_iterations': self.n_iterations,
            'scale': self.scale
        }


class OneVsRestSVM:
    def __init__(self, base_svm):
        self.base_svm = base_svm
        self.estimators_ = []
        self.classes_ = None
    
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.estimators_ = []
        
        for class_label in self.classes_:
            svm = LinearSVM(
                C=self.base_svm.C,
                learning_rate=self.base_svm.learning_rate,
                n_iterations=self.base_svm.n_iterations,
                scale=self.base_svm.scale
            )
            
            y_binary = np.where(y == class_label, 1, -1)
            
            svm.fit(X, y_binary)
            
            self.estimators_.append(svm)
            
    def decision_function(self, X):
        scores = np.column_stack([svm.decision_function(X) for svm in self.estimators_])
        return scores
    
    def predict(self, X):

        scores = self.decision_function(X)
        
        best_class_indices = np.argmax(scores, axis=1)
        
        return self.classes_[best_class_indices]

    def get_params(self, deep=True):
        return {
            'C': self.C,
            'learning_rate': self.learning_rate,
            'n_iterations': self.n_iterations,
            'scale': self.scale}



class BaseKernel(ABC):
    """Базовый класс для ядер SVM."""
    
    @abstractmethod
    def compute(self, X1, X2):
        """Вычисляет матрицу ядра K(X1, X2)."""
        pass


class LinearKernel(BaseKernel):
    """Линейное ядро: K(x, z) = x · z."""
    
    def compute(self, X1, X2):
        return X1 @ X2.T


class PolyKernel(BaseKernel):
    """Полиномиальное ядро: K(x, z) = (γ·x·z + r)^d."""
    
    def __init__(self, gamma=1.0, degree=3, coef0=1.0):
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
    
    def compute(self, X1, X2):
        return (self.gamma * (X1 @ X2.T) + self.coef0) ** self.degree


class RBFKernel(BaseKernel):
    """Гауссово (RBF) ядро: K(x, z) = exp(-γ·||x - z||²)."""
    
    def __init__(self, gamma=None):
        self.gamma = gamma  # Вычисляется при первом вызове, если None
    
    def _compute_gamma(self, X):
        """Вычисляет gamma по правилу 'scale': 1 / (n_features * var(X))."""
        if self.gamma is not None:
            return self.gamma
        return 1.0 / (X.shape[1] * X.var())
    
    def compute(self, X1, X2):
        gamma = self._compute_gamma(X1)
        X1_sq = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
        X2_sq = np.sum(X2 ** 2, axis=1).reshape(1, -1)
        dist_sq = X1_sq + X2_sq - 2 * (X1 @ X2.T)
        dist_sq = np.maximum(dist_sq, 0)  # Защита от численных ошибок
        return np.exp(-gamma * dist_sq)