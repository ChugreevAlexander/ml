import numpy as np


def mse(y_true, y_pred):
    return np.mean((y_pred - y_true) ** 2)

def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))

def mae(y_true, y_pred):
    return np.mean(np.abs(y_pred - y_true))

def r2(y_true, y_pred):
    s_res = np.sum((y_true - y_pred) ** 2)
    s_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - s_res / s_tot

def _confusion(y_true, y_pred):
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn

def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.mean(y_true == y_pred))

def precision(y_true, y_pred):
    tp, _, fp, _ = _confusion(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) else 0.0

def recall(y_true, y_pred):
    tp, _, _, fn = _confusion(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) else 0.0

def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0
