import numpy as np
from typing import Tuple, List
from src.activation_function import ReLU, ELU, Tanh, PReLU
from src.optimizer import AdamOptimizer
# ==================== INDRNN LAYER ====================
class IndRNNLayer:
    """
    Independent Recurrent Neural Network Layer
    Formula dari paper Li et al. (2018) - Persamaan (2.1):
    h_t^(n) = σ(w_n*x_t + u_n*h_{t-1}^(n) + b_n)
    """
    def __init__(self, input_size: int, hidden_size: int, activation='elu'):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Inisialisasi parameters
        # w_n: (hidden_size x input_size)
        limit_w = np.sqrt(6.0 / (input_size + hidden_size)) #sqrt = akar kuadrat
        self.W = np.random.uniform(-limit_w, limit_w, (hidden_size, input_size))
        
        # u_n: VECTOR (bukan matrix) - ini perbedaan utama dari RNN biasa
        # Setiap neuron punya 1 scalar untuk rekuren ke dirinya sendiri
        # self.u = np.random.randn(hidden_size) * 0.01 # sebelumnya

        # ==================== INISIALISASI u ====================
        # Berdasarkan paper IndRNN (Li et al. 2018) hal. 3
        # Constraint: |u_n| ∈ [0, √γ] untuk ReLU
        #             |u_n| ∈ [-u_max, u_max] untuk activation lain
        gamma = 2.0 # nilai gamma dari paper
        if activation == 'relu':
            # Untuk ReLU: u dalam range [0, √γ]
            u_max = np.sqrt(gamma)  # = 1.414
            self.u = np.random.uniform(0, u_max, hidden_size)  # Hanya positif (u ~ random uniform dari 0 sampai 1.414)
            
        elif activation == 'elu' or activation == 'tanh' or activation == 'prelu':
            # Untuk ELU/tanh/PReLU: u dalam range [-u_max, u_max]
            # Gunakan u_max yang lebih konservatif untuk sequence pendek-menengah
            max_seq_len = 60  # Estimasi panjang sequence maksimum
            u_max = np.power(gamma, 1.0 / max_seq_len) # ≈ 1.0069 untuk seq_len=100
            self.u = np.random.uniform(-u_max, u_max, hidden_size) # Random uniform dari -1.0069 sampai 1.0069
        
        else:
            raise ValueError(f"Activation {activation} not supported")
        
        # b_n: bias vector
        self.b = np.zeros((hidden_size, 1))
        
        # Activation function
        if activation == 'elu':
            self.activation = ELU()
        elif activation == 'relu':
            self.activation = ReLU()
        elif activation == 'tanh':
            self.activation = Tanh()
        elif activation == 'prelu':
            self.activation = PReLU()
        else:
            raise ValueError(f"Activation {activation} not supported")
        
        # Cache untuk backward
        self.cache = {}
    
    def forward(self, x: np.ndarray, h_prev: np.ndarray = None) -> Tuple[np.ndarray, List[np.ndarray]]:
        seq_len = x.shape[0] # sesuai dengan window size
        
        # Initialize h_0
        if h_prev is None:
            h_prev = np.zeros((self.hidden_size, 1))
        
        h_sequence = []
        h_t = h_prev
        
        # Cache untuk backward
        self.cache['x'] = x
        self.cache['h_sequence'] = [h_prev]
        self.cache['linear_sequence'] = []
        
        for t in range(seq_len):
            # x_t: (input_size, 1)
            x_t = x[t:t+1].T # convert dari 1D ke 2D
            
            # Formula IndRNN dari paper (2.1):
            # h_t^(n) = σ(w_n*x_t + u_n*h_{t-1}^(n) + b_n)
            # linear = w_n*x_t + u_n*h_{t-1}^(n) + b_n
            linear = self.W @ x_t + (self.u * h_t.flatten()).reshape(-1, 1) + self.b
            
            # Apply activation
            # h_t^(n) = σ(linear)
            h_t = self.activation.forward(linear)
            
            h_sequence.append(h_t)
            self.cache['h_sequence'].append(h_t.copy())
            self.cache['linear_sequence'].append(linear.copy())
        
        return h_t, h_sequence
    
    def backward(self, dh_next: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Backward pass through time (BPTT)
        Gradient formula (persamaan 4):
        ∂J_n/∂h_{n,t} = ∂J_n/∂h_{n,T} * u_n^(T-t) * ∏(σ'_{n,k+1})
        
        Returns:
            dW, du, db, dx: gradients
        """
        # Get cached values
        x = self.cache['x']
        h_sequence = self.cache['h_sequence']
        linear_sequence = self.cache['linear_sequence']  # z = W*x + u*h + b 
        
        # Initialize gradients
        dW = np.zeros_like(self.W)  # ∂J/∂W: Gradient untuk input weight
        du = np.zeros_like(self.u)  # ∂J/∂u: Gradient untuk recurrent weight
        db = np.zeros_like(self.b)  # ∂J/∂b: Gradient untuk bias
        dx = np.zeros_like(x)       # ∂J/∂x: Gradient untuk input
        
        dalpha = 0.0
         
        dh_t = dh_next  # dh_next = ∂J/∂h_{n,T}, dh_t = ∂J/∂h_{n,t} 
        
        # BPTT Loop dari T (timestep terakhir) ke 0
        for t in reversed(range(seq_len)):  # t = T, T-1, T-2, ..., 0
            #  z = w_n*x_t + u_n*h_{t-1}^(n) + b_n (linear output dari forward) tanpa aktivasi
            z = linear_sequence[t]

            # σ'(z): Turunan fungsi aktivasi terhadap z
            # dz = ∂σ/∂z
            if isinstance(self.activation, ELU):
                alpha = self.activation.alpha
                # ELU(z) = z if z > 0, else α(e^z - 1)
                fx = np.where(z > 0, z, alpha * (np.exp(z) - 1)) # ELU
                # ELU'(z) = 1 if z > 0, else ELU(z) + α
                dσ = np.where(z > 0, 1.0, fx + alpha) #σ'(z) ELU'
            elif isinstance(self.activation, ReLU):
                # ReLU'(z) = 1 if z > 0, else 0
                dσ = np.where(z > 0, 1.0, 0.0)  #σ'(z) ReLU'
            elif isinstance(self.activation, Tanh):
                # Tanh'(z) = 1 - tanh²(z)
                tanh_z = np.tanh(z)
                dσ = 1 - tanh_z ** 2
            elif isinstance(self.activation, PReLU):
                # PReLU'(z) = 1 if z > 0, else α
                dσ = np.where(z > 0, 1.0, self.activation.alpha)
            else:
                raise ValueError("Unsupported activation in backward")
            
            # ========== CHAIN RULE: ∂J/∂z ==========
            # dz = ∂J/∂z_t = ∂J/∂h_t × ∂h_t/∂z_t
            #              = dh_t × σ'(z_t)
            dz = dh_t * dσ   # Gradient terhadap z
            if isinstance(self.activation, PReLU):
                # dL/dalpha = dL/dz * dz/dalpha
                # dz/dalpha = z (jika z <= 0), 0 (jika z > 0)
                grad_alpha_t = np.where(z <= 0, z, 0.0) * dh_t
                dalpha += np.sum(grad_alpha_t) # Sum karena alpha dibagi ke semua neuron
            
            # Gradient untuk W
            x_t = x[t:t+1].T
            dW += dz @ x_t.T
            
            # Gradient untuk u (element-wise)
            h_prev = h_sequence[t]  # h_{t-1}
            du += (dz * h_prev).flatten()
            
            # Gradient untuk b
            db += dz
            
            # Gradient untuk x
            dx[t] = (self.W.T @ dz).flatten()
            
            # Gradient untuk h_prev (propagate ke timestep sebelumnya)
            # Formula: dh_{t-1} = u_n * σ' * dh_t
            dh_t = (self.u * dz.flatten()).reshape(-1, 1)
        
        return dW, du, db, dx, dalpha


# ==================== DENSE LAYER ====================
class DenseLayer:
    """
    Fully Connected Layer
    Formula dari proposal (3.3):
    y_{t+1} = W*h + b
    """
    def __init__(self, input_size: int, output_size: int):
        self.input_size = input_size # jumlah hidden size dari layer IndRNN
        self.output_size = output_size # jumlah output
        
        # Initialize weights
        self.W = np.random.randn(output_size, input_size) * 0.01
        self.b = np.zeros((output_size, 1))
        
        self.cache = {}
    
    def forward(self, h: np.ndarray) -> np.ndarray:
        """
        Forward pass
        y = W*h + b
        """
        self.cache['h'] = h
        return self.W @ h + self.b
    
    def backward(self, dy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.cache['h']
        
        dW = dy @ h.T
        db = dy
        dh = self.W.T @ dy
        
        return dW, db, dh
    
    
# ==================== INDRNN MODEL ====================
class IndRNNModel:
    """Complete IndRNN Model"""
    def __init__(self,hidden_size: int, input_size: int = 1,  output_size: int = 1, learning_rate: float = 0.001, activation: str = 'elu', shuffle: bool = True):
        self.input_size = input_size #jumlah feature yang digunakan 
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.shuffle = shuffle

        # Layers
        self.indrnn = IndRNNLayer(input_size, hidden_size, activation=activation)
        self.dense = DenseLayer(hidden_size, output_size)
        
        # Optimizer
        self.optimizer = AdamOptimizer(learning_rate=learning_rate)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass"""
        # IndRNN layer
        h_t, _ = self.indrnn.forward(x)
        
        # Dense layer
        y = self.dense.forward(h_t)
        
        return y
    
    def constrain_u(self, seq_len, gamma=2.0):
        """
        Constraint recurrent weight berdasarkan paper IndRNN (Li et al. 2018)
        Untuk ReLU: |u_n| ∈ [0, √γ]
        Paper halaman 3
        """
        if isinstance(self.indrnn.activation, ReLU):
            # Untuk ReLU: gunakan √γ (simplified)
            u_max = np.sqrt(gamma)
            self.indrnn.u = np.clip(self.indrnn.u, 0, u_max)
        else:
            # Untuk activation function lain (ELU, tanh) yang σ' ≤ 1
            u_max = np.power(gamma, 1.0 / seq_len)
            self.indrnn.u = np.clip(self.indrnn.u, -u_max, u_max)
    
    def compute_gradients(self, y_pred: np.ndarray, y_true: np.ndarray, seq_len: int):
        """
        Compute gradients tanpa update weights (untuk mini-batch training)
        Returns: dictionary of gradients
        """
        # MSE gradient
        dy = 2 * (y_pred - y_true) / y_true.size
        
        # Dense backward
        dW_dense, db_dense, dh = self.dense.backward(dy)
        
        # IndRNN backward
        dW_indrnn, du_indrnn, db_indrnn, dx, dalpha_indrnn = self.indrnn.backward(dh, seq_len)
        
        # Return gradients
        grads = {
        'W_indrnn': dW_indrnn,
        'u_indrnn': du_indrnn,
        'b_indrnn': db_indrnn,
        'W_dense': dW_dense,
        'b_dense': db_dense
        }

        if isinstance(self.indrnn.activation, PReLU):
            grads['alpha_indrnn'] = dalpha_indrnn
        
        # Return gradients
        return grads
    
    def update_weights(self, accumulated_grads: dict, seq_len: int):
        """
        Update weights dengan accumulated & averaged gradients
        """
        # Get current parameters
        params = {
            'W_indrnn': self.indrnn.W,
            'u_indrnn': self.indrnn.u,
            'b_indrnn': self.indrnn.b,
            'W_dense': self.dense.W,
            'b_dense': self.dense.b
        }

        if isinstance(self.indrnn.activation, PReLU):
            # Bungkus dalam array karena optimizer bekerja dengan array
            params['alpha_indrnn'] = np.array(self.indrnn.activation.alpha)
        
        # Update dengan optimizer (Adam)
        params = self.optimizer.update(params, accumulated_grads)
        
        # Apply updated parameters
        self.indrnn.W = params['W_indrnn']
        self.indrnn.u = params['u_indrnn']
        self.indrnn.b = params['b_indrnn']
        self.dense.W = params['W_dense']
        self.dense.b = params['b_dense']

        if isinstance(self.indrnn.activation, PReLU):
        # Ambil value scalar-nya
            new_alpha = params['alpha_indrnn']
            self.indrnn.activation.alpha = float(new_alpha) if np.ndim(new_alpha) == 0 else new_alpha
        
        # Constrain u setelah update
        self.constrain_u(seq_len)

    def mse_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """MSE Loss"""
        return np.mean((y_pred - y_true) ** 2)
    
    def train_epoch(self, X_train: np.ndarray, y_train: np.ndarray, batch_size: int) -> float:
        """
        Train satu epoch dengan MINI-BATCH GRADIENT DESCENT
        Update dilakukan SEKALI PER BATCH, bukan per sample!
        """
        n_samples = len(X_train)
        # SHUFFLE
        if self.shuffle:
            indices = np.random.permutation(n_samples)
        else:
            indices = np.arange(n_samples)
        total_loss = 0
        n_batches = 0
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            actual_batch_size = len(batch_indices)
            
            # ============================================
            # ACCUMULATE GRADIENTS ACROSS BATCH
            # ============================================
            accumulated_grads = {
                'W_indrnn': np.zeros_like(self.indrnn.W),
                'u_indrnn': np.zeros_like(self.indrnn.u),
                'b_indrnn': np.zeros_like(self.indrnn.b),
                'W_dense': np.zeros_like(self.dense.W),
                'b_dense': np.zeros_like(self.dense.b)
            }
            if isinstance(self.indrnn.activation, PReLU):
                accumulated_grads['alpha_indrnn'] = 0.0
            
            batch_loss = 0
            sample_seq_len = 0  # To store sequence length
            
            # Forward + Backward untuk setiap sample dalam batch
            for idx in batch_indices:
                x = X_train[idx]
                y_true = y_train[idx:idx+1].reshape(-1, 1)
                sample_seq_len = len(x)  # Save for constrain_u later
                
                # Forward
                y_pred = self.forward(x)
                
                # Loss
                loss = self.mse_loss(y_pred, y_true)
                batch_loss += loss
                
                # Compute gradients (TANPA UPDATE!)
                grads = self.compute_gradients(y_pred, y_true, len(x))
                
                # Accumulate gradients
                for key in accumulated_grads:
                    accumulated_grads[key] += grads[key]
            
            # ============================================
            # AVERAGE GRADIENTS & UPDATE SEKALI PER BATCH
            # ============================================
            for key in accumulated_grads:
                accumulated_grads[key] /= actual_batch_size
            
            # UPDATE WEIGHTS (SEKALI per batch!)
            self.update_weights(accumulated_grads, sample_seq_len)
            
            total_loss += batch_loss / actual_batch_size
            n_batches += 1
        
        return total_loss / n_batches
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction"""
        predictions = []
        for x in X:
            y_pred = self.forward(x)
            predictions.append(y_pred.flatten()[0])
        
        return np.array(predictions)
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, 
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            epochs: int = 100, batch_size: int = 32, verbose: bool = True):
        """Training loop"""
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(X_train, y_train, batch_size)
            self.train_losses.append(train_loss)
            
            # Validation
            if X_val is not None and y_val is not None:
                y_val_pred = self.predict(X_val)
                val_loss = np.mean((y_val_pred - y_val) ** 2)
                self.val_losses.append(val_loss)
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.6f}")
