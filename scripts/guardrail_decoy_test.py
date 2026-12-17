#!/usr/bin/env python3
"""
Permanent Decoy Guardrail: scores any model checkpoint against frozen decoys.
Must be run after every model training. Exit code 1 if FPR exceeds threshold.

Usage:
  python3 scripts/guardrail_decoy_test.py models/mlp_v3_best.pt --threshold 0.45
"""
import argparse
import hashlib
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DECOY_FASTA = PROJECT / "data" / "negatives_v4" / "removed_negatives.fasta"

# Acceptance thresholds from MODEL_ACCEPTANCE.md
MAX_DECOY_FPR = 0.331  # v3.1b baseline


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


def load_model(path):
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    if any(k.startswith("network.") for k in state):
        state = {k.replace("network.", "net."): v for k, v in state.items()}
    model = MLPClassifier()
    model.load_state_dict(state)
    model.eval()
    return model


def get_decoy_embeddings():
    """Load decoy embeddings from v3 cache."""
    def parse_fasta(path):
        records = []
        header, parts = None, []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if header: records.append((header, "".join(parts)))
                    header = line[1:]; parts = []
                else: parts.append(line.upper())
        if header: records.append((header, "".join(parts)))
        return records

    # Build hash→embedding from v3
    v3_hash_to_emb = {}
    for split in ["train", "val", "test"]:
        recs = parse_fasta(PROJECT / "data" / "splits_v3" / f"{split}.fasta")
        X = np.load(PROJECT / "embeddings_v3" / f"{split}_X.npy")
        ids = json.load(open(PROJECT / "embeddings_v3" / f"{split}_ids.json"))
        id_to_idx = {sid: i for i, sid in enumerate(ids)}
        for hdr, seq in recs:
            sid = hdr.split()[0]
            if sid in id_to_idx:
                h = hashlib.md5(seq.encode()).hexdigest()[:12]
                v3_hash_to_emb[h] = X[id_to_idx[sid]]

    # Match decoy sequences
    decoy_recs = parse_fasta(DECOY_FASTA)
    embeddings, cats = [], []
    for hdr, seq in decoy_recs:
        h = hashlib.md5(seq.encode()).hexdigest()[:12]
        if h in v3_hash_to_emb:
            embeddings.append(v3_hash_to_emb[h])
            cats.append("shuffled" if "shuffled" in hdr.lower() else "composition")

    return torch.FloatTensor(np.stack(embeddings)), cats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", help="Path to model checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--max-fpr", type=float, default=MAX_DECOY_FPR, help="Max acceptable FPR")
    args = parser.parse_args()

    model = load_model(args.model_path)
    X_decoy, cats = get_decoy_embeddings()

    with torch.no_grad():
        probs = torch.sigmoid(model(X_decoy)).numpy()

    fpr = (probs >= args.threshold).mean()
    shuf_mask = np.array([c == "shuffled" for c in cats])
    comp_mask = np.array([c == "composition" for c in cats])
    fpr_shuf = (probs[shuf_mask] >= args.threshold).mean() if shuf_mask.any() else 0
    fpr_comp = (probs[comp_mask] >= args.threshold).mean() if comp_mask.any() else 0

    print(f"Model: {args.model_path}")
    print(f"Threshold: {args.threshold}")
    print(f"Decoy FPR: {fpr:.1%} (shuffled: {fpr_shuf:.1%}, composition: {fpr_comp:.1%})")
    print(f"Max acceptable: {args.max_fpr:.1%}")

    if fpr <= args.max_fpr:
        print("✅ PASS — Decoy robustness OK")
        return 0
    else:
        print(f"❌ FAIL — FPR {fpr:.1%} exceeds {args.max_fpr:.1%}")
        return 1


if __name__ == "__main__":
    exit(main())
