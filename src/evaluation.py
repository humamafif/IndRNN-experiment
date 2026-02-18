import numpy as np
# ==================== EVALUATION METRICS ====================
def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Square Error:
    RMSE = sqrt(1/n * Σ(Y_i - Ŷ_i)²)
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_mape(Y: np.ndarray, Ŷ: np.ndarray, eps: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error:
    MAPE = 1/n * Σ|Y_i - Ŷ_i| / |Y_i| * 100%
    """
    # return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    Y = np.asarray(Y).ravel().astype(np.float64)
    Ŷ = np.asarray(Ŷ).ravel().astype(np.float64)
    return np.mean(np.abs(Ŷ - Y) / (np.abs(Y) + eps)) * 100.0


def calculate_da(y_t: np.ndarray, ŷ_t: np.ndarray) -> float:
    """
    Directional Accuracy:
    DA = 1/N * Σ I[sign(ŷ_t - y_{t-1}) = sign(y_t - y_{t-1})] * 100%
    """
    y_t = np.asarray(y_t).ravel()
    ŷ_t = np.asarray(ŷ_t).ravel()
    d_act  = np.sign(y_t[1:] - y_t[:-1])
    d_pred = np.sign(ŷ_t[1:] - y_t[:-1])
    return (d_act == d_pred).mean() * 100.0