"""
VAE Models Module
==================
Implements three types of Variational Autoencoders:
- LinearVAE: For vector data (text embeddings) - Easy Task
- ConvVAE: For image data (spectrograms) - Medium Task
- BetaVAE: For multi-modal fusion data - Hard Task

All models implement the reparameterization trick for backpropagation through
the stochastic sampling operation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional, List
import numpy as np


# =============================================================================
# BASE VAE CLASS
# =============================================================================

class BaseVAE(nn.Module):
    """
    Base class for all VAE models.
    Provides common functionality like the reparameterization trick and loss computation.
    """
    
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon
        
        This allows backpropagation through the stochastic sampling operation
        by moving the randomness to an input (epsilon).
        
        Parameters:
        -----------
        mu : torch.Tensor
            Mean of the latent distribution
        log_var : torch.Tensor
            Log variance of the latent distribution
            
        Returns:
        --------
        torch.Tensor
            Sampled latent vector z
        """
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        z = mu + std * epsilon
        return z
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution parameters (mu, log_var)."""
        raise NotImplementedError
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction."""
        raise NotImplementedError
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the VAE.
        
        Returns:
        --------
        Tuple containing:
            - reconstruction: Reconstructed input
            - mu: Mean of latent distribution
            - log_var: Log variance of latent distribution
        """
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        reconstruction = self.decode(z)
        return reconstruction, mu, log_var
    
    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get latent representation of input (using mean, no sampling).
        Useful for clustering.
        """
        mu, _ = self.encode(x)
        return mu
    
    def sample(self, num_samples: int, device: str = 'cpu') -> torch.Tensor:
        """
        Sample from the prior and decode.
        
        Parameters:
        -----------
        num_samples : int
            Number of samples to generate
        device : str
            Device to generate samples on
            
        Returns:
        --------
        torch.Tensor
            Generated samples
        """
        z = torch.randn(num_samples, self.latent_dim).to(device)
        return self.decode(z)


# =============================================================================
# LINEAR VAE (Easy Task - Text Embeddings)
# =============================================================================

class LinearVAE(BaseVAE):
    """
    Linear (Fully Connected) VAE for vector data.
    
    Suitable for:
    - Text embeddings (BERT, TF-IDF)
    - Tabular feature vectors
    
    Architecture:
    - Encoder: FC layers with ReLU activation
    - Latent: mu and log_var projections
    - Decoder: FC layers with ReLU activation
    
    Parameters:
    -----------
    input_dim : int
        Dimension of input vectors
    hidden_dims : List[int]
        List of hidden layer dimensions
    latent_dim : int
        Dimension of latent space
    """
    
    def __init__(
        self,
        input_dim: int = 384,
        hidden_dims: List[int] = [256, 128, 64],
        latent_dim: int = 32,
        dropout: float = 0.1
    ):
        super().__init__(latent_dim=latent_dim)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        # Build Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space projections
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Build Decoder
        decoder_layers = []
        reversed_dims = hidden_dims[::-1]
        
        # First layer from latent to hidden
        decoder_layers.extend([
            nn.Linear(latent_dim, reversed_dims[0]),
            nn.BatchNorm1d(reversed_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])
        
        # Hidden layers
        for i in range(len(reversed_dims) - 1):
            decoder_layers.extend([
                nn.Linear(reversed_dims[i], reversed_dims[i + 1]),
                nn.BatchNorm1d(reversed_dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        
        # Output layer
        decoder_layers.append(nn.Linear(reversed_dims[-1], input_dim))
        decoder_layers.append(nn.Sigmoid())  # Output in [0, 1]
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input vector to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction."""
        return self.decoder(z)


# =============================================================================
# CONVOLUTIONAL VAE (Medium Task - Spectrograms)
# =============================================================================

class ConvVAE(BaseVAE):
    """
    Convolutional VAE for image data (spectrograms).
    
    Suitable for:
    - Mel-spectrograms
    - Any single-channel image data
    
    Architecture:
    - Encoder: Conv2D layers with BatchNorm and LeakyReLU
    - Latent: Flattened features -> mu and log_var
    - Decoder: ConvTranspose2D layers with BatchNorm and ReLU
    
    Parameters:
    -----------
    in_channels : int
        Number of input channels (1 for grayscale spectrograms)
    image_size : int
        Height/Width of input images (assumes square)
    hidden_channels : List[int]
        List of channel dimensions for conv layers
    latent_dim : int
        Dimension of latent space
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 128,
        hidden_channels: List[int] = [32, 64, 128, 256],
        latent_dim: int = 64
    ):
        super().__init__(latent_dim=latent_dim)
        
        self.in_channels = in_channels
        self.image_size = image_size
        self.hidden_channels = hidden_channels
        
        # Calculate the size after conv layers
        # Each conv with stride 2 halves the spatial dimensions
        self.final_size = image_size // (2 ** len(hidden_channels))
        self.flatten_size = hidden_channels[-1] * self.final_size * self.final_size
        
        # Build Encoder
        encoder_layers = []
        prev_channels = in_channels
        
        for h_channels in hidden_channels:
            encoder_layers.extend([
                nn.Conv2d(prev_channels, h_channels, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(h_channels),
                nn.LeakyReLU(0.2)
            ])
            prev_channels = h_channels
        
        self.encoder_conv = nn.Sequential(*encoder_layers)
        
        # Latent space projections
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_var = nn.Linear(self.flatten_size, latent_dim)
        
        # Decoder input
        self.decoder_input = nn.Linear(latent_dim, self.flatten_size)
        
        # Build Decoder (reverse of encoder)
        decoder_layers = []
        reversed_channels = hidden_channels[::-1]
        
        for i in range(len(reversed_channels) - 1):
            decoder_layers.extend([
                nn.ConvTranspose2d(
                    reversed_channels[i], 
                    reversed_channels[i + 1],
                    kernel_size=4, stride=2, padding=1
                ),
                nn.BatchNorm2d(reversed_channels[i + 1]),
                nn.ReLU()
            ])
        
        # Final layer
        decoder_layers.extend([
            nn.ConvTranspose2d(
                reversed_channels[-1], 
                in_channels,
                kernel_size=4, stride=2, padding=1
            ),
            nn.Sigmoid()  # Output in [0, 1]
        ])
        
        self.decoder_conv = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode image to latent distribution parameters."""
        h = self.encoder_conv(x)
        h = h.view(h.size(0), -1)  # Flatten
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to image reconstruction."""
        h = self.decoder_input(z)
        h = h.view(h.size(0), self.hidden_channels[-1], self.final_size, self.final_size)
        reconstruction = self.decoder_conv(h)
        return reconstruction


# =============================================================================
# BETA-VAE (Hard Task - Multi-Modal Fusion)
# =============================================================================

class BetaVAE(BaseVAE):
    """
    Beta-VAE for multi-modal fusion data.
    
    Beta-VAE introduces a hyperparameter beta that weights the KL divergence
    term, encouraging disentangled latent representations when beta > 1.
    
    Reference: "beta-VAE: Learning Basic Visual Concepts with a Constrained 
    Variational Framework" (Higgins et al., 2017)
    
    Suitable for:
    - Concatenated audio features + text embeddings
    - Any multi-modal fusion vectors
    
    Parameters:
    -----------
    input_dim : int
        Dimension of fused input vector
    hidden_dims : List[int]
        List of hidden layer dimensions
    latent_dim : int
        Dimension of latent space
    beta : float
        Weight for KL divergence (beta > 1 for disentanglement)
    """
    
    def __init__(
        self,
        input_dim: int = 394,  # e.g., 10 audio features + 384 text embedding
        hidden_dims: List[int] = [512, 256, 128],
        latent_dim: int = 32,
        beta: float = 4.0,
        dropout: float = 0.2
    ):
        super().__init__(latent_dim=latent_dim)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.beta = beta
        
        # Build Encoder with residual-like connections
        encoder_layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space projections
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Build Decoder
        decoder_layers = []
        reversed_dims = hidden_dims[::-1]
        
        # First layer from latent to hidden
        decoder_layers.extend([
            nn.Linear(latent_dim, reversed_dims[0]),
            nn.LayerNorm(reversed_dims[0]),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout)
        ])
        
        # Hidden layers
        for i in range(len(reversed_dims) - 1):
            decoder_layers.extend([
                nn.Linear(reversed_dims[i], reversed_dims[i + 1]),
                nn.LayerNorm(reversed_dims[i + 1]),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout)
            ])
        
        # Output layer
        decoder_layers.append(nn.Linear(reversed_dims[-1], input_dim))
        decoder_layers.append(nn.Sigmoid())
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode fused vector to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction."""
        return self.decoder(z)
    
    def get_beta(self) -> float:
        """Get the beta value for KL weighting."""
        return self.beta
    
    def set_beta(self, beta: float):
        """Set a new beta value."""
        self.beta = beta


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

def vae_loss(
    reconstruction: torch.Tensor,
    original: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0,
    reduction: str = 'mean'
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute VAE loss: Reconstruction Loss + β * KL Divergence
    
    Parameters:
    -----------
    reconstruction : torch.Tensor
        Reconstructed output from decoder
    original : torch.Tensor
        Original input
    mu : torch.Tensor
        Mean of latent distribution
    log_var : torch.Tensor
        Log variance of latent distribution
    beta : float
        Weight for KL divergence term (default 1.0 for standard VAE)
    reduction : str
        'mean' or 'sum'
        
    Returns:
    --------
    Tuple containing:
        - total_loss: Combined loss
        - recon_loss: Reconstruction loss (MSE or BCE)
        - kl_loss: KL divergence (weighted by beta)
    """
    # Reconstruction loss (MSE for continuous data)
    if reduction == 'mean':
        recon_loss = F.mse_loss(reconstruction, original, reduction='mean')
    else:
        recon_loss = F.mse_loss(reconstruction, original, reduction='sum')
    
    # KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # This is the closed-form KL divergence for two Gaussians
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    if reduction == 'mean':
        kl_loss = kl_loss / mu.size(0)  # Average over batch
    
    # Total loss with beta weighting
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


def conv_vae_loss(
    reconstruction: torch.Tensor,
    original: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute VAE loss for convolutional VAE (images).
    Uses Binary Cross Entropy for image reconstruction.
    
    Parameters:
    -----------
    reconstruction : torch.Tensor
        Reconstructed image (B, C, H, W)
    original : torch.Tensor
        Original image (B, C, H, W)
    mu : torch.Tensor
        Mean of latent distribution
    log_var : torch.Tensor
        Log variance of latent distribution
    beta : float
        Weight for KL divergence term
        
    Returns:
    --------
    Tuple containing:
        - total_loss: Combined loss
        - recon_loss: Reconstruction loss (BCE)
        - kl_loss: KL divergence (weighted by beta)
    """
    batch_size = original.size(0)
    
    # Reconstruction loss (BCE for images in [0, 1])
    recon_loss = F.binary_cross_entropy(
        reconstruction.view(batch_size, -1),
        original.view(batch_size, -1),
        reduction='sum'
    ) / batch_size
    
    # KL Divergence
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / batch_size
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

class VAETrainer:
    """
    Trainer class for VAE models.
    
    Handles training loop, validation, and logging.
    """
    
    def __init__(
        self,
        model: BaseVAE,
        optimizer: torch.optim.Optimizer,
        device: str = 'cpu',
        beta: float = 1.0,
        use_conv_loss: bool = False
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.beta = beta
        self.use_conv_loss = use_conv_loss
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_recon_loss': [],
            'train_kl_loss': [],
            'val_loss': [],
            'val_recon_loss': [],
            'val_kl_loss': []
        }
    
    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        total_recon = 0
        total_kl = 0
        n_batches = 0
        
        for batch_data, _ in dataloader:
            batch_data = batch_data.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            reconstruction, mu, log_var = self.model(batch_data)
            
            # Compute loss
            if self.use_conv_loss:
                loss, recon_loss, kl_loss = conv_vae_loss(
                    reconstruction, batch_data, mu, log_var, self.beta
                )
            else:
                loss, recon_loss, kl_loss = vae_loss(
                    reconstruction, batch_data, mu, log_var, self.beta
                )
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1
        
        return {
            'loss': total_loss / n_batches,
            'recon_loss': total_recon / n_batches,
            'kl_loss': total_kl / n_batches
        }
    
    @torch.no_grad()
    def validate(self, dataloader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0
        total_recon = 0
        total_kl = 0
        n_batches = 0
        
        for batch_data, _ in dataloader:
            batch_data = batch_data.to(self.device)
            
            reconstruction, mu, log_var = self.model(batch_data)
            
            if self.use_conv_loss:
                loss, recon_loss, kl_loss = conv_vae_loss(
                    reconstruction, batch_data, mu, log_var, self.beta
                )
            else:
                loss, recon_loss, kl_loss = vae_loss(
                    reconstruction, batch_data, mu, log_var, self.beta
                )
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1
        
        return {
            'loss': total_loss / n_batches,
            'recon_loss': total_recon / n_batches,
            'kl_loss': total_kl / n_batches
        }
    
    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        epochs: int = 50,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the VAE model.
        
        Parameters:
        -----------
        train_loader : DataLoader
            Training data loader
        val_loader : DataLoader, optional
            Validation data loader
        epochs : int
            Number of training epochs
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        Dict[str, List[float]]
            Training history
        """
        from tqdm import tqdm
        
        iterator = tqdm(range(epochs), desc='Training') if verbose else range(epochs)
        
        for epoch in iterator:
            # Training
            train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_recon_loss'].append(train_metrics['recon_loss'])
            self.history['train_kl_loss'].append(train_metrics['kl_loss'])
            
            # Validation
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_recon_loss'].append(val_metrics['recon_loss'])
                self.history['val_kl_loss'].append(val_metrics['kl_loss'])
            
            if verbose:
                msg = f"Loss: {train_metrics['loss']:.4f} | Recon: {train_metrics['recon_loss']:.4f} | KL: {train_metrics['kl_loss']:.4f}"
                if val_loader is not None:
                    msg += f" | Val Loss: {val_metrics['loss']:.4f}"
                iterator.set_postfix_str(msg)
        
        return self.history
    
    @torch.no_grad()
    def get_latent_representations(
        self, 
        dataloader: torch.utils.data.DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get latent representations for all data.
        
        Returns:
        --------
        Tuple[np.ndarray, np.ndarray]
            (latent_vectors, labels)
        """
        self.model.eval()
        
        all_latents = []
        all_labels = []
        
        for batch_data, batch_labels in dataloader:
            batch_data = batch_data.to(self.device)
            latent = self.model.get_latent(batch_data)
            all_latents.append(latent.cpu().numpy())
            all_labels.append(batch_labels.numpy())
        
        return np.concatenate(all_latents), np.concatenate(all_labels)


# =============================================================================
# MODEL FACTORY
# =============================================================================

def create_vae(
    task: str,
    input_dim: int = None,
    image_size: int = 128,
    latent_dim: int = 32,
    beta: float = 1.0,
    **kwargs
) -> BaseVAE:
    """
    Factory function to create appropriate VAE model for a task.
    
    Parameters:
    -----------
    task : str
        One of ['easy', 'medium', 'hard', 'linear', 'conv', 'beta']
    input_dim : int
        Input dimension for linear models
    image_size : int
        Image size for ConvVAE
    latent_dim : int
        Latent space dimension
    beta : float
        Beta value for BetaVAE
    **kwargs
        Additional arguments for specific models
        
    Returns:
    --------
    BaseVAE
        Instantiated VAE model
    """
    task = task.lower()
    
    if task in ['easy', 'linear', 'text']:
        if input_dim is None:
            input_dim = 384  # Default for BERT embeddings
        return LinearVAE(input_dim=input_dim, latent_dim=latent_dim, **kwargs)
    
    elif task in ['medium', 'conv', 'audio', 'spectrogram']:
        return ConvVAE(image_size=image_size, latent_dim=latent_dim, **kwargs)
    
    elif task in ['hard', 'beta', 'fusion', 'multimodal']:
        if input_dim is None:
            input_dim = 394  # Default: 10 audio features + 384 text embedding
        return BetaVAE(input_dim=input_dim, latent_dim=latent_dim, beta=beta, **kwargs)
    
    else:
        raise ValueError(f"Unknown task: {task}. Use one of ['easy', 'medium', 'hard']")


if __name__ == '__main__':
    # Test models
    print("=" * 60)
    print("Testing VAE Models")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test LinearVAE
    print("\n--- LinearVAE ---")
    linear_vae = LinearVAE(input_dim=384, latent_dim=32).to(device)
    x_linear = torch.randn(16, 384).to(device)
    recon, mu, log_var = linear_vae(x_linear)
    print(f"Input: {x_linear.shape} -> Reconstruction: {recon.shape}")
    print(f"Latent: mu={mu.shape}, log_var={log_var.shape}")
    
    # Test ConvVAE
    print("\n--- ConvVAE ---")
    conv_vae = ConvVAE(in_channels=1, image_size=128, latent_dim=64).to(device)
    x_conv = torch.randn(16, 1, 128, 128).to(device)
    recon, mu, log_var = conv_vae(x_conv)
    print(f"Input: {x_conv.shape} -> Reconstruction: {recon.shape}")
    print(f"Latent: mu={mu.shape}, log_var={log_var.shape}")
    
    # Test BetaVAE
    print("\n--- BetaVAE ---")
    beta_vae = BetaVAE(input_dim=394, latent_dim=32, beta=4.0).to(device)
    x_fusion = torch.randn(16, 394).to(device)
    recon, mu, log_var = beta_vae(x_fusion)
    print(f"Input: {x_fusion.shape} -> Reconstruction: {recon.shape}")
    print(f"Latent: mu={mu.shape}, log_var={log_var.shape}")
    print(f"Beta value: {beta_vae.get_beta()}")
    
    # Test loss functions
    print("\n--- Loss Functions ---")
    loss, recon_loss, kl_loss = vae_loss(recon, x_fusion, mu, log_var, beta=4.0)
    print(f"Total Loss: {loss.item():.4f}")
    print(f"Recon Loss: {recon_loss.item():.4f}")
    print(f"KL Loss: {kl_loss.item():.4f}")
