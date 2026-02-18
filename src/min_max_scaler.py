import  numpy as np
# ==================== NORMALIZATION ====================
class MinMaxScaler:
    """
    Min-Max Normalization
    Formula dari proposal (3.1):
    x́ = (x_i - x_min) / (x_max - x_min)
    """
    def __init__(self):
        self.x_min = None
        self.x_max = None
    
    def fit(self, data: np.ndarray):
        """Fit scaler pada training data"""
        self.x_min = np.min(data)
        self.x_max = np.max(data)
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data"""
        return (data - self.x_min) / (self.x_max - self.x_min)
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit dan transform sekaligus"""
        self.fit(data)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Kembalikan ke skala asli"""
        return data * (self.x_max - self.x_min) + self.x_min