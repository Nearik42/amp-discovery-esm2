"""
XGBoost baseline classifier.

ADR-001: Control baseline to verify that neural head adds value.
If XGBoost ≈ MLP, then MLP brings little benefit.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)


class XGBoostBaseline:
    """
    XGBoost baseline classifier for frozen ESM-2 embeddings.

    This serves as a control to verify that the MLP architecture
    adds meaningful value beyond a gradient boosting baseline.
    """

    def __init__(
        self,
        max_depth: int = 6,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        random_state: int = 42,
    ):
        """
        Initialize XGBoost classifier.

        Args:
            max_depth: Maximum tree depth
            n_estimators: Number of boosting rounds
            learning_rate: Learning rate
            subsample: Subsample ratio
            random_state: Random seed
        """
        self.model = xgb.XGBClassifier(
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
            eval_metric='logloss',
            use_label_encoder=False,
        )

        self.config = {
            'max_depth': max_depth,
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'subsample': subsample,
        }

        logger.info(f"Initialized XGBoost baseline: {self.config}")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 10,
    ) -> 'XGBoostBaseline':
        """
        Train XGBoost classifier.

        Args:
            X_train: Training embeddings (n_samples, 1280)
            y_train: Training labels (n_samples,)
            X_val: Validation embeddings (optional)
            y_val: Validation labels (optional)
            early_stopping_rounds: Early stopping patience

        Returns:
            Self
        """
        logger.info(f"Training XGBoost on {len(X_train)} samples")

        # Simple training without early stopping (for compatibility)
        # XGBoost 2.0+ changed API for early stopping
        self.model.fit(
            X_train,
            y_train,
            verbose=False,
        )

        logger.info("XGBoost training complete")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities.

        Args:
            X: Input embeddings (n_samples, 1280)

        Returns:
            Probabilities (n_samples,) for positive class
        """
        # XGBoost returns (n_samples, 2) for binary classification
        probs = self.model.predict_proba(X)
        return probs[:, 1]  # Return probability of positive class

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels.

        Args:
            X: Input embeddings (n_samples, 1280)
            threshold: Classification threshold

        Returns:
            Binary predictions (n_samples,)
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)

    def save(self, filepath: Path) -> None:
        """
        Save model to file.

        Args:
            filepath: Output path for model
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(filepath))
        logger.info(f"Saved XGBoost model to {filepath}")

    def load(self, filepath: Path) -> 'XGBoostBaseline':
        """
        Load model from file.

        Args:
            filepath: Path to saved model

        Returns:
            Self
        """
        self.model.load_model(str(filepath))
        logger.info(f"Loaded XGBoost model from {filepath}")
        return self

    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance scores.

        Returns:
            Feature importance array (1280,)
        """
        return self.model.feature_importances_

    def __repr__(self) -> str:
        """String representation."""
        return f"XGBoostBaseline({self.config})"


def create_xgboost(config: dict) -> XGBoostBaseline:
    """
    Create XGBoost baseline from configuration.

    Args:
        config: XGBoost configuration dict

    Returns:
        Initialized XGBoostBaseline
    """
    return XGBoostBaseline(
        max_depth=config.get('max_depth', 6),
        n_estimators=config.get('n_estimators', 100),
        learning_rate=config.get('learning_rate', 0.1),
        subsample=config.get('subsample', 0.8),
    )
