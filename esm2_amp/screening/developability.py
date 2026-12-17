"""
Developability screening: Hemolysis (HemoPI2) + Aggregation + Solubility.

P1.5 + P1.6 from Pipeline Improvement Plan (2026-03-28).
"""
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---- Aggregation Prediction (sequence-based heuristics) ----

# Gatekeeping aggregation using established heuristics
# Based on: Conchillo-Sole et al. TANGO (2007), Fernandez-Escamilla et al.
AGGREGATION_PRONE_MOTIFS = [
    "VVV", "III", "LLL", "FFF", "YYY",  # Hydrophobic stretches
    "VVIV", "LLIL", "IIIV",  # Beta-sheet forming
]

def predict_aggregation_risk(sequence: str) -> dict:
    """Predict aggregation risk from sequence features.
    
    Uses:
    1. Hydrophobic stretch detection (>=4 consecutive hydrophobic residues)
    2. Net charge (low charge → higher aggregation risk)
    3. Cysteine count (disulfide bonds can stabilize or aggregate)
    
    Returns dict with: risk_score (0-1), risk_label, features
    """
    seq = sequence.upper()
    
    hydrophobic = set("AILMFWVP")
    h_stretches = 0
    max_h_stretch = 0
    current_stretch = 0
    
    for aa in seq:
        if aa in hydrophobic:
            current_stretch += 1
            max_h_stretch = max(max_h_stretch, current_stretch)
        else:
            if current_stretch >= 4:
                h_stretches += 1
            current_stretch = 0
    if current_stretch >= 4:
        h_stretches += 1
    
    # Hydrophobic fraction
    h_frac = sum(1 for aa in seq if aa in hydrophobic) / max(len(seq), 1)
    
    # Net charge
    charge = sum(1 for aa in seq if aa in "KR") - sum(1 for aa in seq if aa in "DE")
    charge += sum(0.5 for aa in seq if aa == "H")
    
    # Cysteine fraction
    cys_frac = seq.count("C") / max(len(seq), 1)
    
    # Score: higher = more aggregation risk
    score = 0.0
    flags = []
    
    if max_h_stretch >= 5:
        score += 0.4
        flags.append(f"long_hydrophobic_stretch_{max_h_stretch}")
    elif max_h_stretch >= 4:
        score += 0.2
        flags.append(f"hydrophobic_stretch_{max_h_stretch}")
    
    if h_frac > 0.6:
        score += 0.3
        flags.append(f"high_hydrophobic_frac_{h_frac:.2f}")
    elif h_frac > 0.5:
        score += 0.15
    
    if abs(charge) < 2:
        score += 0.2
        flags.append(f"low_net_charge_{charge:.1f}")
    
    if cys_frac > 0.1:
        score += 0.1
        flags.append(f"cysteine_rich_{cys_frac:.2f}")
    
    score = min(score, 1.0)
    
    if score >= 0.5:
        label = "HIGH"
    elif score >= 0.25:
        label = "MODERATE"
    else:
        label = "LOW"
    
    return {
        "aggregation_score": round(score, 3),
        "aggregation_risk": label,
        "max_hydrophobic_stretch": max_h_stretch,
        "hydrophobic_fraction": round(h_frac, 3),
        "net_charge_agg": charge,
        "aggregation_flags": "|".join(flags) if flags else "",
    }


# ---- Solubility Prediction (CamSol-inspired heuristics) ----

# Based on CamSol intrinsic solubility profiles (Sormanni et al. 2015)
SOLUBILITY_SCALE = {
    'A': 0.0, 'C': -0.1, 'D': 0.6, 'E': 0.6, 'F': -0.8,
    'G': 0.0, 'H': 0.2, 'I': -0.7, 'K': 0.8, 'L': -0.7,
    'M': -0.4, 'N': 0.3, 'P': 0.3, 'Q': 0.3, 'R': 0.8,
    'S': 0.1, 'T': 0.0, 'V': -0.5, 'W': -0.9, 'Y': -0.4,
}

def predict_solubility(sequence: str) -> dict:
    """Predict solubility from amino acid composition.
    
    Returns dict with: solubility_score, solubility_label
    """
    seq = sequence.upper()
    
    scores = [SOLUBILITY_SCALE.get(aa, 0.0) for aa in seq]
    mean_score = np.mean(scores) if scores else 0.0
    
    if mean_score > 0.1:
        label = "SOLUBLE"
    elif mean_score > -0.2:
        label = "MODERATE"
    else:
        label = "POOR"
    
    return {
        "solubility_score": round(float(mean_score), 3),
        "solubility_label": label,
    }


# ---- HemoPI2 Integration ----

def run_hemopi2_batch(sequences: list[tuple[str, str]], working_dir: str = None) -> dict:
    """Run HemoPI2 classification on a batch of sequences.
    
    Args:
        sequences: List of (id, sequence) tuples
        working_dir: Working directory for HemoPI2
    
    Returns:
        dict: seq_id -> {ml_score, prediction}
    """
    if not sequences:
        return {}
    
    with tempfile.TemporaryDirectory(prefix="hemopi2_") as tmpdir:
        wd = working_dir or tmpdir
        os.makedirs(os.path.join(wd, "tmp"), exist_ok=True)
        
        # Write FASTA
        fasta_path = os.path.join(tmpdir, "input.fasta")
        with open(fasta_path, 'w') as f:
            for seq_id, seq in sequences:
                # HemoPI2 truncates to 40aa
                f.write(f">{seq_id}\n{seq}\n")
        
        output_path = os.path.join(wd, "tmp", "hemopi2_batch_out")
        
        cmd = [
            "hemopi2_classification",
            "-i", fasta_path,
            "-o", "hemopi2_batch_out",
            "-m", "2",  # ML model
            "-wd", wd,
            "-j", "1",  # Job type: classification
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            logger.error("HemoPI2 timed out after 300s")
            return {}
        except FileNotFoundError:
            logger.error("hemopi2_classification not found in PATH")
            return {}
        
        # Parse output
        results = {}
        if os.path.exists(output_path):
            try:
                df = pd.read_csv(output_path)
                for _, row in df.iterrows():
                    results[str(row['SeqID'])] = {
                        'hemopi2_ml_score': float(row.get('ML Score', 0)),
                        'hemopi2_prediction': str(row.get('Prediction', 'unknown')),
                    }
            except Exception as e:
                logger.error(f"Error parsing HemoPI2 output: {e}")
        else:
            logger.warning(f"HemoPI2 output not found at {output_path}")
        
        return results


def screen_developability(
    df: pd.DataFrame,
    sequence_col: str = "sequence",
    id_col: str = "candidate_id",
    run_hemopi2: bool = True,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Run full developability screening: aggregation + solubility + hemolysis.
    
    Args:
        df: DataFrame with candidate sequences
        sequence_col: Column with sequences
        id_col: Column with IDs
        run_hemopi2: Whether to run HemoPI2 (requires installation)
        batch_size: Batch size for HemoPI2
    
    Returns:
        DataFrame with added developability columns
    """
    df = df.copy()
    logger.info(f"Screening {len(df)} candidates for developability")
    
    # 1. Aggregation
    logger.info("Running aggregation prediction...")
    agg_results = df[sequence_col].apply(predict_aggregation_risk)
    agg_df = pd.DataFrame(agg_results.tolist())
    for col in agg_df.columns:
        df[col] = agg_df[col].values
    
    agg_counts = df['aggregation_risk'].value_counts()
    logger.info(f"Aggregation: {agg_counts.to_dict()}")
    
    # 2. Solubility
    logger.info("Running solubility prediction...")
    sol_results = df[sequence_col].apply(predict_solubility)
    sol_df = pd.DataFrame(sol_results.tolist())
    for col in sol_df.columns:
        df[col] = sol_df[col].values
    
    sol_counts = df['solubility_label'].value_counts()
    logger.info(f"Solubility: {sol_counts.to_dict()}")
    
    # 3. HemoPI2
    if run_hemopi2:
        logger.info("Running HemoPI2 hemolysis prediction...")
        sequences = [(str(row[id_col]), str(row[sequence_col])) for _, row in df.iterrows()]
        
        all_results = {}
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i+batch_size]
            logger.info(f"  HemoPI2 batch {i//batch_size + 1}/{(len(sequences)-1)//batch_size + 1} ({len(batch)} seqs)")
            batch_results = run_hemopi2_batch(batch)
            all_results.update(batch_results)
        
        # Map results
        df['hemopi2_ml_score'] = df[id_col].map(lambda x: all_results.get(str(x), {}).get('hemopi2_ml_score', np.nan))
        df['hemopi2_prediction'] = df[id_col].map(lambda x: all_results.get(str(x), {}).get('hemopi2_prediction', 'unknown'))
        
        hemo_counts = df['hemopi2_prediction'].value_counts()
        logger.info(f"HemoPI2: {hemo_counts.to_dict()}")
    
    # 4. Composite developability score
    df['developability_flags'] = ''
    flags = []
    for idx, row in df.iterrows():
        f = []
        if row.get('aggregation_risk') == 'HIGH':
            f.append('high_aggregation')
        if row.get('solubility_label') == 'POOR':
            f.append('poor_solubility')
        if row.get('hemopi2_prediction') == 'Hemolytic':
            f.append('hemolytic_hemopi2')
        df.at[idx, 'developability_flags'] = '|'.join(f)
    
    flagged = (df['developability_flags'] != '').sum()
    logger.info(f"Total flagged: {flagged}/{len(df)} ({100*flagged/len(df):.1f}%)")
    
    return df
