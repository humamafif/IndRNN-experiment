import numpy as np
from typing import Tuple

def create_sliding_window(data: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    y_t = f(y_{t-1}, y_{t-2}, ..., y_{t-k})
    """
    X, y = [], []
    
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size].reshape(-1, 1))
        y.append(data[i+window_size])
    
    return np.array(X), np.array(y)


def split_data(data: np.ndarray, train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Split data time series (berurutan, bukan random)"""
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]
