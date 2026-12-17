"""
MLP Classifier for AMP prediction.

ADR-001: Primary classifier architecture
- Input: 1280-dim ESM-2 embeddings (frozen)
- Architecture: 1280 → 512 → 128 → 1
- Activation: ReLU
- Dropout: 0.3, 0.2
- Output: Raw logits (sigmoid applied in predict_proba())
- Loss: BCEWithLogitsLoss for numerical stability
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class MLPClassifier(nn.Module):
    """
    MLP classifier for frozen ESM-2 embeddings.

    Architecture (ADR-001):
        1280 (input) → 512 (ReLU, Dropout 0.3)
                     → 128 (ReLU, Dropout 0.2)
                     → 1 (raw logits)

    Note: forward() returns raw logits. Use predict_proba() for probabilities.
    """

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dims: list = None,
        dropout_rates: list = None,
    ):
        """
        Initialize MLP classifier.

        Args:
            input_dim: Input dimension (default 1280 for ESM-2)
            hidden_dims: Hidden layer dimensions (default [512, 128])
            dropout_rates: Dropout rates per layer (default [0.3, 0.2])
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [512, 128]
        if dropout_rates is None:
            dropout_rates = [0.3, 0.2]

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rates = dropout_rates

        # Build layers
        layers = []
        prev_dim = input_dim

        for i, (hidden_dim, dropout) in enumerate(zip(hidden_dims, dropout_rates)):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        # Output layer (NO sigmoid - returns raw logits)
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights with Xavier/Glorot uniform
        self._initialize_weights()

        logger.info(f"Initialized MLP: {input_dim} → {' → '.join(map(str, hidden_dims))} → 1")

    def _initialize_weights(self):
        """Initialize weights using Xavier/Glorot uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input embeddings (batch_size, 1280)

        Returns:
            Raw logits (batch_size, 1) - NOT probabilities
        """
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict probabilities (applies sigmoid to logits).

        Args:
            x: Input embeddings (batch_size, 1280)

        Returns:
            Probabilities (batch_size,) in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x).squeeze(-1)
            probs = torch.sigmoid(logits)
        return probs

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict binary labels.

        Args:
            x: Input embeddings (batch_size, 1280)
            threshold: Classification threshold (default 0.5)

        Returns:
            Binary predictions (batch_size,) - 1=AMP, 0=non-AMP
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).long()

    def save(self, filepath: Path) -> None:
        """
        Save model checkpoint.

        Args:
            filepath: Output path for checkpoint
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'model_state_dict': self.state_dict(),
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'dropout_rates': self.dropout_rates,
        }

        torch.save(checkpoint, filepath)
        logger.info(f"Saved MLP checkpoint to {filepath}")

    @classmethod
    def load(cls, filepath: Path, device: str = 'cpu') -> 'MLPClassifier':
        """
        Load model checkpoint.

        Args:
            filepath: Path to checkpoint
            device: Device to load model on

        Returns:
            Loaded MLPClassifier
        """
        checkpoint = torch.load(filepath, map_location=device)

        model = cls(
            input_dim=checkpoint['input_dim'],
            hidden_dims=checkpoint['hidden_dims'],
            dropout_rates=checkpoint['dropout_rates'],
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        logger.info(f"Loaded MLP checkpoint from {filepath}")
        return model

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        """String representation."""
        n_params = self.count_parameters()
        return (
            f"MLPClassifier(layers={self.input_dim}→{self.hidden_dims}→1, "
            f"params={n_params:,})"
        )


def create_mlp(config: dict) -> MLPClassifier:
    """
    Create MLP classifier from configuration.

    Args:
        config: Classifier configuration dict

    Returns:
        Initialized MLPClassifier
    """
    architecture = config.get('architecture', [1280, 512, 128, 1])
    dropout = config.get('dropout', [0.3, 0.2])

    # Extract input dim and hidden dims
    input_dim = architecture[0]
    hidden_dims = architecture[1:-1]  # Exclude input and output

    return MLPClassifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout_rates=dropout,
    )
