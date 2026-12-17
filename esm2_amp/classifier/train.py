"""
Training loop with comprehensive evaluation metrics.

Metrics (from Tech Spec Section 3):
- AUC (primary, target >0.85)
- PR-AUC (target >0.80)
- MCC (Matthews Correlation Coefficient, target >0.60)
- Hard-negative recall (target >60%)
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .mlp import MLPClassifier

logger = logging.getLogger(__name__)


class AMPTrainer:
    """
    Trainer for AMP classifiers with comprehensive metrics.

    Implements:
    - BCEWithLogitsLoss (numerically stable, expects logits not probabilities)
    - Early stopping
    - Multiple evaluation metrics (AUC, PR-AUC, MCC)
    - Checkpointing
    """

    def __init__(
        self,
        model: MLPClassifier,
        learning_rate: float = 0.001,
        device: str = 'cpu',
    ):
        """
        Initialize trainer.

        Args:
            model: MLPClassifier to train
            learning_rate: Learning rate
            device: Device to train on
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate

        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.BCEWithLogitsLoss()  # Numerically stable, expects logits

        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'val_pr_auc': [],
            'val_mcc': [],
        }

        logger.info(f"Initialized trainer: lr={learning_rate}, device={device}")

    def train(
        self,
        train_embeddings: torch.Tensor,
        train_labels: torch.Tensor,
        val_embeddings: torch.Tensor,
        val_labels: torch.Tensor,
        epochs: int = 50,
        batch_size: int = 32,
        early_stopping_patience: int = 10,
        checkpoint_dir: Optional[Path] = None,
    ) -> Dict[str, list]:
        """
        Train the model.

        Args:
            train_embeddings: Training embeddings (n_train, 1280)
            train_labels: Training labels (n_train,)
            val_embeddings: Validation embeddings (n_val, 1280)
            val_labels: Validation labels (n_val,)
            epochs: Maximum number of epochs
            batch_size: Batch size
            early_stopping_patience: Patience for early stopping
            checkpoint_dir: Directory to save checkpoints

        Returns:
            Training history dictionary
        """
        # Create data loaders
        train_dataset = TensorDataset(train_embeddings, train_labels.float())
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        # Early stopping setup
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0

        logger.info(
            f"Training: {len(train_labels)} train, {len(val_labels)} val, "
            f"{epochs} max epochs, batch_size={batch_size}"
        )

        for epoch in range(epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader)

            # Validation phase
            val_loss, val_metrics = self._validate(val_embeddings, val_labels)

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_pr_auc'].append(val_metrics['pr_auc'])
            self.history['val_mcc'].append(val_metrics['mcc'])

            # Logging
            logger.info(
                f"Epoch {epoch + 1}/{epochs} - "
                f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, "
                f"AUC: {val_metrics['auc']:.4f}, PR-AUC: {val_metrics['pr_auc']:.4f}, "
                f"MCC: {val_metrics['mcc']:.4f}"
            )

            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_epoch = epoch

                # Save best checkpoint
                if checkpoint_dir is not None:
                    checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
                    self.model.save(checkpoint_path)

            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                logger.info(
                    f"Early stopping at epoch {epoch + 1}. "
                    f"Best epoch was {best_epoch + 1} with val_loss={best_val_loss:.4f}"
                )
                break

        # Load best checkpoint
        if checkpoint_dir is not None:
            checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
            if checkpoint_path.exists():
                self.model = MLPClassifier.load(checkpoint_path, device=self.device)
                logger.info(f"Loaded best checkpoint from epoch {best_epoch + 1}")

        return self.history

    def _train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0

        for embeddings, labels in train_loader:
            embeddings = embeddings.to(self.device)
            labels = labels.to(self.device)

            # Forward pass (returns logits, BCEWithLogitsLoss applies sigmoid internally)
            self.optimizer.zero_grad()
            logits = self.model(embeddings).squeeze(-1)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def _validate(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Validate the model.

        Args:
            embeddings: Validation embeddings
            labels: Validation labels

        Returns:
            Tuple of (val_loss, metrics_dict)
        """
        self.model.eval()

        with torch.no_grad():
            embeddings = embeddings.to(self.device)
            labels_device = labels.to(self.device).float()

            # Forward pass (returns logits)
            logits = self.model(embeddings).squeeze(-1)
            loss = self.criterion(logits, labels_device)

            # Apply sigmoid to get probabilities for metrics
            probs = torch.sigmoid(logits).cpu().numpy()
            labels_np = labels.cpu().numpy()

        # Calculate metrics
        metrics = self.calculate_metrics(labels_np, probs)

        return loss.item(), metrics

    def evaluate(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.

        Args:
            embeddings: Test embeddings
            labels: Test labels
            threshold: Classification threshold

        Returns:
            Dictionary of metrics
        """
        self.model.eval()

        with torch.no_grad():
            embeddings = embeddings.to(self.device)
            probs = self.model.predict_proba(embeddings).cpu().numpy()

        labels_np = labels.cpu().numpy()

        metrics = self.calculate_metrics(labels_np, probs, threshold=threshold)

        # Log results
        logger.info("=" * 60)
        logger.info("Evaluation Results:")
        logger.info(f"  AUC:        {metrics['auc']:.4f}")
        logger.info(f"  PR-AUC:     {metrics['pr_auc']:.4f}")
        logger.info(f"  MCC:        {metrics['mcc']:.4f}")
        logger.info(f"  Accuracy:   {metrics['accuracy']:.4f}")
        logger.info(f"  Precision:  {metrics['precision']:.4f}")
        logger.info(f"  Recall:     {metrics['recall']:.4f}")
        logger.info(f"  F1:         {metrics['f1']:.4f}")
        logger.info("=" * 60)

        return metrics

    @staticmethod
    def calculate_metrics(
        labels: np.ndarray,
        probs: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.

        Args:
            labels: True labels (n_samples,)
            probs: Predicted probabilities (n_samples,)
            threshold: Classification threshold

        Returns:
            Dictionary of metrics
        """
        # Threshold predictions
        preds = (probs >= threshold).astype(int)

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

        # Calculate metrics
        metrics = {
            'auc': roc_auc_score(labels, probs),
            'pr_auc': average_precision_score(labels, probs),
            'mcc': matthews_corrcoef(labels, preds),
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
        }

        return metrics

    def get_history(self) -> Dict[str, list]:
        """Get training history."""
        return self.history


def train_mlp(
    model: MLPClassifier,
    train_embeddings: torch.Tensor,
    train_labels: torch.Tensor,
    val_embeddings: torch.Tensor,
    val_labels: torch.Tensor,
    config: dict,
    checkpoint_dir: Path,
) -> Tuple[MLPClassifier, Dict[str, list]]:
    """
    Train MLP classifier from configuration.

    Args:
        model: MLPClassifier to train
        train_embeddings: Training embeddings
        train_labels: Training labels
        val_embeddings: Validation embeddings
        val_labels: Validation labels
        config: Training configuration
        checkpoint_dir: Directory for checkpoints

    Returns:
        Tuple of (trained_model, history)
    """
    trainer = AMPTrainer(
        model=model,
        learning_rate=config.get('learning_rate', 0.001),
        device=config.get('device', 'cpu'),
    )

    history = trainer.train(
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        epochs=config.get('epochs', 50),
        batch_size=config.get('batch_size', 32),
        early_stopping_patience=config.get('early_stopping_patience', 10),
        checkpoint_dir=checkpoint_dir,
    )

    return trainer.model, history
