import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

class IndRNNVisualizer:
    """
    Visualizer untuk IndRNN Model
    Menyediakan berbagai fungsi visualisasi untuk analisis model
    """
    
    def __init__(self, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize visualizer
        
        Args:
            figsize: Default figure size (width, height)
        """
        self.figsize = figsize
        plt.style.use('default')
    
    def plot_loss_curves(self, 
                        train_losses: List[float], 
                        val_losses: Optional[List[float]] = None,
                        title: str = "Training Loss",
                        xlabel: str = "Epoch",
                        ylabel: str = "Loss",
                        save_path: Optional[str] = None,
                        show: bool = True):
        """
        Plot training dan validation loss curves
        
        Args:
            train_losses: List of training losses per epoch
            val_losses: List of validation losses per epoch (optional)
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            save_path: Path to save figure (optional)
            show: Whether to display the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize, facecolor='white')
        ax.set_facecolor('white')
        
        # Epoch dimulai dari 1, bukan 0
        epochs = range(1, len(train_losses) + 1)
        
        # Plot training loss
        ax.plot(epochs, train_losses, color='#1f77b4', label='Training Loss', linewidth=2)
        
        # Plot validation loss if provided
        if val_losses is not None:
            ax.plot(epochs, val_losses, color='#ff7f0e', label='Validation Loss', linewidth=2)
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, pad=15)
        
        # Legend dengan border box
        ax.legend(loc='upper right', fontsize=11, frameon=True, fancybox=False, 
                 edgecolor='black', facecolor='white')
        
        # Grid styling
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8, color='gray')
        
        # Hitung padding untuk axis
        max_epoch = len(train_losses)
        epoch_padding = max_epoch * 0.03  # 3% padding horizontal
        
        # Hitung max loss untuk y-axis
        all_losses = list(train_losses)
        if val_losses is not None:
            all_losses.extend(val_losses)
        max_loss = max(all_losses)
        loss_padding = max_loss * 0.05  # 5% padding vertikal
        
        # Set axis limits dengan padding - dari 1 sampai max_epoch
        ax.set_xlim(1 - epoch_padding, max_epoch + epoch_padding)
        ax.set_ylim(-loss_padding * 0.5, max_loss + loss_padding)
        
        # Pastikan tick terakhir menampilkan nilai maksimal epoch
        xticks = ax.get_xticks()
        # Pastikan max_epoch ada di xticks
        if max_epoch not in xticks and max_epoch > 0:
            xticks_list = list(xticks)
            # Filter xticks yang dalam range
            xticks_list = [x for x in xticks_list if 1 - epoch_padding <= x <= max_epoch + epoch_padding]
            # Pastikan 1 dan max_epoch ada (bukan 0)
            if 1 not in xticks_list:
                xticks_list.insert(0, 1)
            if max_epoch not in xticks_list:
                xticks_list.append(max_epoch)
            ax.set_xticks(sorted(set(xticks_list)))
        
        # Tick parameters
        ax.tick_params(axis='both', which='major', labelsize=11)
        
        # Tambahkan border pada plot
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(1.2)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✅ Loss curve saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_predictions(self,
                        y_true: np.ndarray,
                        y_pred: np.ndarray,
                        rmse: float,
                        mape: float,
                        title: str = "IndRNN Predictions vs Actual (Original Price)",
                        xlabel: str = "Timestep",
                        ylabel: str = "Price",
                        save_path: Optional[str] = None,
                        show: bool = True):
        """
        Plot predictions vs actual values
        
        Args:
            y_true: Actual values (ground truth)
            y_pred: Predicted values
            rmse: RMSE metric for display
            mape: MAE metric for display
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            save_path: Path to save figure (optional)
            show: Whether to display the plot
        """
        fig, ax = plt.subplots(figsize=(16, 6))
        
        timesteps = range(len(y_true))
        
        # Plot actual values
        ax.plot(timesteps, y_true, 'b-', label='Actual', linewidth=2, alpha=0.7)
        
        # Plot predictions
        ax.plot(timesteps, y_pred, 'r--', label='Prediction', linewidth=2, alpha=0.7)
        
        # Add metrics text box
        textstr = f'RMSE: {rmse:.2f}\nMAPE: {mape:.2f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=props,)
        
        ax.set_xlabel(xlabel, fontsize=12,)
        ax.set_ylabel(ylabel, fontsize=12,)
        ax.set_title(title, fontsize=14, )
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Predictions plot saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()