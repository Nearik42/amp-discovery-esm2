"""
Configuration loader for ESM-2 AMP Discovery Pipeline.

Loads configuration from config.yaml and provides typed access to all settings.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


class Config:
    """
    Central configuration object for the ESM-2 AMP pipeline.

    Usage:
        config = Config.load("config.yaml")
        model_id = config.get("esm2.model_id")
        auc_target = config.get("metrics.targets.auc")
    """

    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize config from dictionary."""
        self._config = config_dict
        self._setup_logging()
        self._validate_critical_paths()

    @classmethod
    def load(cls, config_path: str = "config.yaml") -> "Config":
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to config.yaml file

        Returns:
            Config object

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If config file is invalid
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_file, 'r') as f:
            config_dict = yaml.safe_load(f)

        logger.info(f"Loaded configuration from {config_path}")
        return cls(config_dict)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get nested configuration value using dot notation.

        Args:
            key: Dot-separated path (e.g., "esm2.model_id")
            default: Default value if key not found

        Returns:
            Configuration value

        Examples:
            >>> config.get("esm2.embedding_dim")
            1280
            >>> config.get("metrics.targets.auc")
            0.85
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def _setup_logging(self) -> None:
        """Configure logging based on config settings."""
        log_config = self._config.get('logging', {})
        log_level = log_config.get('level', 'INFO')
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        logging.basicConfig(
            level=getattr(logging, log_level),
            format=log_format,
            handlers=[
                logging.StreamHandler(),
            ]
        )

        # Add file handler if specified
        log_file = log_config.get('file')
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(logging.Formatter(log_format))
            logging.getLogger().addHandler(file_handler)

    def _validate_critical_paths(self) -> None:
        """Validate critical configuration values."""
        # Check ESM-2 is frozen
        if not self.get("esm2.frozen", True):
            logger.warning("⚠️  ESM-2 frozen=False detected! MVP requires frozen=True (ADR-002)")

        # Check ESCAPE is not in training
        if self.get("databases.escape.enabled", False):
            logger.error("❌ ESCAPE enabled in training databases! This violates ADR-004.")
            raise ValueError("ESCAPE must NEVER be used in training (eval only)")

        # Validate cluster-aware split
        split_method = self.get("split.method")
        if split_method != "cluster_aware":
            logger.warning(f"⚠️  Split method is '{split_method}', should be 'cluster_aware' (ADR-006)")

    def get_paths(self) -> Dict[str, Path]:
        """
        Get all configured paths as Path objects.

        Returns:
            Dictionary of path names to Path objects
        """
        paths_config = self._config.get('paths', {})
        return {name: Path(path) for name, path in paths_config.items()}

    def create_directories(self) -> None:
        """Create all configured directories if they don't exist."""
        paths = self.get_paths()
        for name, path in paths.items():
            path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {name} -> {path}")

    def get_esm2_config(self) -> Dict[str, Any]:
        """Get ESM-2 specific configuration."""
        return self._config.get('esm2', {})

    def get_classifier_config(self, classifier_type: str = "mlp") -> Dict[str, Any]:
        """
        Get classifier-specific configuration.

        Args:
            classifier_type: "mlp" or "xgboost"

        Returns:
            Classifier configuration dict
        """
        return self._config.get('classifier', {}).get(classifier_type, {})

    def get_metric_targets(self) -> Dict[str, float]:
        """Get target values for all evaluation metrics."""
        return self._config.get('metrics', {}).get('targets', {})

    def __repr__(self) -> str:
        """String representation."""
        phase = self.get("project.phase", "unknown")
        version = self.get("project.version", "unknown")
        return f"Config(phase={phase}, version={version})"


# Convenience function for quick access
def load_config(path: str = "config.yaml") -> Config:
    """
    Load configuration from YAML file.

    Args:
        path: Path to config.yaml

    Returns:
        Config object
    """
    return Config.load(path)
