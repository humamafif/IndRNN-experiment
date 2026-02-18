import numpy as np

class ReLU:
    """
    Rectified Linear Unit (ReLU)
    Formula:
    ReLU(x) = max(0, x) = x     if x ≥ 0
                          0     otherwise
    
    ReLU'(x) = 1     if x > 0
               0     otherwise
    """
    def __init__(self):
        self.cache = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass ReLU"""
        self.cache = x
        return np.maximum(0, x)
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backward pass ReLU"""
        x = self.cache
        return dout * (x > 0)
    
class ELU:
    """
    Exponential Linear Unit (ELU)
    Formula:
    f(x) = x                    if x > 0
    f(x) = α(exp(x) - 1)       if x ≤ 0
    
    f'(x) = 1                   if x > 0
    f'(x) = f(x) + α           if x ≤ 0
    """
    def __init__(self):
        self.alpha = 1.0
        self.cache = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass ELU"""
        self.cache = x
        return np.where(x > 0, x, self.alpha * (np.exp(x) - 1))
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backward pass ELU"""
        x = self.cache
        fx = self.forward(x)
        return np.where(x > 0, dout, dout * (fx + self.alpha))


class Tanh:
    """
    Hyperbolic Tangent (Tanh)
    
    Formula:
        f(x) = tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    
    Derivative:
        f'(x) = 1 - tanh²(x)
    """
    def __init__(self):
        self.cache = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass Tanh"""
        self.cache = x
        return np.tanh(x)
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backward pass Tanh"""
        x = self.cache
        tanh_x = np.tanh(x)
        return dout * (1 - tanh_x ** 2)


class PReLU:
    """
    Parametric Rectified Linear Unit (PReLU)
    Formula:
        f(x) = x        if x > 0
        f(x) = α * x    if x ≤ 0
    
    Derivative:
        f'(x) = 1       if x > 0
        f'(x) = α       if x ≤ 0
    """
    def __init__(self):
        self.alpha = 0.25  # Parameter α
        self.cache = None
        self.grad_alpha = 0.0  # Gradient untuk update α
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass PReLU"""
        self.cache = x
        return np.where(x > 0, x, self.alpha * x)
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backward pass PReLU"""
        x = self.cache
        # Gradient untuk x
        dx = np.where(x > 0, dout, dout * self.alpha)
        # Gradient untuk α (diakumulasi untuk update)
        self.grad_alpha = np.sum(dout * np.where(x > 0, 0, x))
        
        return dx
    
    def update_alpha(self, learning_rate: float):
        """Update parameter α menggunakan gradient descent"""
        self.alpha -= learning_rate * self.grad_alpha
        self.grad_alpha = 0.0  # Reset gradient