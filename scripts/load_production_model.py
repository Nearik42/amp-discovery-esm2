#!/usr/bin/env python3
"""
Canonical production model loader.
Always loads the current production model (v4.3) from the frozen checkpoint.
Use this for all new scoring/pipeline work. Old scripts retain their own paths.

Usage:
    from load_production_model import load_production_model
    model, threshold_broad, threshold_precision = load_production_model()
    
    # Score sequences
    with torch.no_grad():
        probs = torch.sigmoid(model(embeddings)).numpy()
    
    # Apply threshold
    candidates_broad = probs >= threshold_broad      # 0.41 — maximize recall
    candidates_precision = probs >= threshold_precision  # 0.50 — balanced
"""
import torch
import torch.nn as nn
from pathlib import Path

PROJECT = Path(__file__).parent.parent
PRODUCTION_MODEL = PROJECT / "production" / "v4.3_precision.pt"
FALLBACK_MODEL = PROJECT / "results" / "ablation_v3" / "mlp_v3.1b.pt"

# Expected MD5 for integrity check
PRODUCTION_MD5 = "959c0e84cf5078c68dce01a43d84490c"

THRESHOLD_BROAD = 0.41      # ValT — maximize recall, broad screening
THRESHOLD_PRECISION = 0.50  # Balanced — high-confidence shortlist


class MLPClassifier(nn.Module):
    def __init__(self, input_dim=1280, hidden_dims=[512, 128], dropout_rates=[0.3, 0.2]):
        super().__init__()
        layers = []
        prev = input_dim
        for h, d in zip(hidden_dims, dropout_rates):
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(d)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_production_model(use_fallback=False):
    """Load the current production model.
    
    Returns:
        (model, threshold_broad, threshold_precision)
    """
    path = FALLBACK_MODEL if use_fallback else PRODUCTION_MODEL
    
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    
    # Handle old key naming
    if any(k.startswith("network.") for k in state):
        state = {k.replace("network.", "net."): v for k, v in state.items()}
    
    model = MLPClassifier()
    model.load_state_dict(state)
    model.eval()
    
    return model, THRESHOLD_BROAD, THRESHOLD_PRECISION


if __name__ == "__main__":
    import hashlib
    
    # Verify integrity
    with open(PRODUCTION_MODEL, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    
    print(f"Production model: {PRODUCTION_MODEL}")
    print(f"MD5: {md5}")
    print(f"Expected: {PRODUCTION_MD5}")
    print(f"Integrity: {'✅ OK' if md5 == PRODUCTION_MD5 else '❌ MISMATCH'}")
    
    model, t_broad, t_prec = load_production_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    print(f"Thresholds: broad={t_broad}, precision={t_prec}")
