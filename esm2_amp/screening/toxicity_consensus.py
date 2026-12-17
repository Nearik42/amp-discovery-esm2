"""
Consensus Toxicity Screening.

Best practice: combine ToxinPred3 (AUROC 0.98) with sequence-based heuristics
for a robust toxicity assessment.

Consensus approach:
1. ToxinPred3 (ML, hybrid with MERCI motif search) — AUROC 0.95-0.98
2. Charge-based toxicity heuristic (high positive charge → membrane disruption risk)
3. Known toxic motif scan

Final call: majority vote with confidence weighting.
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


# ---- Known Toxic Motifs ----
# From literature: motifs associated with cytotoxicity
TOXIC_MOTIFS = {
    "KKK": 0.2,   # High cationic stretch → membrane disruption
    "RRR": 0.2,
    "KKKK": 0.4,
    "RRRR": 0.4,
    "KKRKK": 0.3, # Classic cell-penetrating motif
    "RRKRR": 0.3,
    "FWF": 0.15,   # Tryptophan-rich → membrane insertion
    "WFW": 0.15,
    "WWW": 0.25,
}


def motif_toxicity_score(sequence: str) -> dict:
    """Score toxicity risk from known toxic motifs."""
    seq = sequence.upper()
    score = 0.0
    hits = []
    
    for motif, weight in TOXIC_MOTIFS.items():
        count = seq.count(motif)
        if count > 0:
            score += weight * count
            hits.append(f"{motif}x{count}")
    
    # High net positive charge is a toxicity risk factor
    charge = sum(1 for aa in seq if aa in "KR") - sum(1 for aa in seq if aa in "DE")
    charge_density = charge / max(len(seq), 1)
    
    if charge_density > 0.4:
        score += 0.3
        hits.append(f"high_charge_density_{charge_density:.2f}")
    elif charge_density > 0.3:
        score += 0.15
        hits.append(f"mod_charge_density_{charge_density:.2f}")
    
    return {
        "motif_tox_score": round(min(score, 1.0), 3),
        "motif_tox_hits": "|".join(hits) if hits else "",
    }


def run_toxinpred3_batch(sequences: list[tuple[str, str]]) -> dict:
    """Run ToxinPred3 on a batch of sequences.
    
    Returns: dict of seq_id -> {tp3_score, tp3_prediction, tp3_ppv}
    """
    if not sequences:
        return {}
    
    with tempfile.TemporaryDirectory(prefix="tp3_") as tmpdir:
        # Use short IDs
        id_map = {}
        fasta_path = os.path.join(tmpdir, "input.fasta")
        with open(fasta_path, 'w') as f:
            for i, (seq_id, seq) in enumerate(sequences):
                short_id = f"s{i}"
                id_map[short_id] = seq_id
                f.write(f">{short_id}\n{seq}\n")
        
        output_path = os.path.join(tmpdir, "tp3_out")
        
        cmd = [
            "toxinpred3",
            "-i", fasta_path,
            "-o", output_path,
            "-m", "1",  # ML model (works with sklearn 1.2.2)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.error(f"ToxinPred3 error: {e}")
            return {}
        
        results = {}
        if os.path.exists(output_path):
            try:
                df = pd.read_csv(output_path)
                for _, row in df.iterrows():
                    short_id = str(row.get('ID', ''))
                    real_id = id_map.get(short_id, short_id)
                    results[real_id] = {
                        'tp3_ml_score': float(row.get('ML Score', 0)),
                        'tp3_prediction': str(row.get('Prediction', 'unknown')),
                        'tp3_ppv': float(row.get('PPV', 0)),
                    }
            except Exception as e:
                logger.error(f"Error parsing ToxinPred3 output: {e}")
        else:
            logger.warning(f"ToxinPred3 output not found: {output_path}")
        
        return results


def consensus_toxicity(
    df: pd.DataFrame,
    sequence_col: str = "sequence",
    id_col: str = "candidate_id",
    batch_size: int = 200,
) -> pd.DataFrame:
    """Run consensus toxicity screening.
    
    Combines:
    1. ToxinPred3 (ML-based)
    2. Motif-based toxicity scoring
    3. Charge density assessment
    
    Consensus: weighted vote → toxic/non-toxic/uncertain
    """
    df = df.copy()
    n = len(df)
    logger.info(f"Consensus toxicity screening on {n} candidates")
    
    # 1. ToxinPred3
    logger.info("Running ToxinPred3...")
    sequences = [(str(row[id_col]), str(row[sequence_col])) for _, row in df.iterrows()]
    
    all_tp3 = {}
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i+batch_size]
        logger.info(f"  TP3 batch {i//batch_size+1}/{(len(sequences)-1)//batch_size+1}")
        batch_results = run_toxinpred3_batch(batch)
        all_tp3.update(batch_results)
    
    df['tp3_ml_score'] = df[id_col].map(lambda x: all_tp3.get(str(x), {}).get('tp3_ml_score', np.nan))
    df['tp3_prediction'] = df[id_col].map(lambda x: all_tp3.get(str(x), {}).get('tp3_prediction', 'unknown'))
    df['tp3_ppv'] = df[id_col].map(lambda x: all_tp3.get(str(x), {}).get('tp3_ppv', np.nan))
    
    tp3_coverage = df['tp3_prediction'].ne('unknown').sum()
    logger.info(f"  TP3 coverage: {tp3_coverage}/{n}")
    logger.info(f"  TP3: {df['tp3_prediction'].value_counts().to_dict()}")
    
    # 2. Motif-based toxicity
    logger.info("Running motif toxicity scan...")
    motif_results = df[sequence_col].apply(motif_toxicity_score)
    motif_df = pd.DataFrame(motif_results.tolist())
    df['motif_tox_score'] = motif_df['motif_tox_score'].values
    df['motif_tox_hits'] = motif_df['motif_tox_hits'].values
    
    # 3. Consensus vote
    logger.info("Computing consensus...")
    
    consensus_labels = []
    consensus_scores = []
    
    for _, row in df.iterrows():
        votes_toxic = 0.0
        votes_nontoxic = 0.0
        total_weight = 0.0
        
        # ToxinPred3 vote (weight: 0.6 — best model)
        tp3 = row.get('tp3_prediction', 'unknown')
        if tp3 == 'Toxin':
            votes_toxic += 0.6
            total_weight += 0.6
        elif tp3 == 'Non-Toxin':
            votes_nontoxic += 0.6
            total_weight += 0.6
        
        # Motif vote (weight: 0.2)
        motif_score = float(row.get('motif_tox_score', 0))
        if motif_score >= 0.3:
            votes_toxic += 0.2
        elif motif_score < 0.1:
            votes_nontoxic += 0.2
        total_weight += 0.2
        
        # Charge density vote (weight: 0.2)
        seq = str(row.get(sequence_col, ''))
        charge = sum(1 for aa in seq if aa in "KR") - sum(1 for aa in seq if aa in "DE")
        charge_density = charge / max(len(seq), 1)
        if charge_density > 0.35:
            votes_toxic += 0.2
        elif charge_density < 0.2:
            votes_nontoxic += 0.2
        total_weight += 0.2
        
        # Consensus
        if total_weight == 0:
            consensus_labels.append("unknown")
            consensus_scores.append(0.5)
        else:
            toxic_frac = votes_toxic / total_weight
            if toxic_frac >= 0.6:
                consensus_labels.append("Toxic")
            elif toxic_frac <= 0.3:
                consensus_labels.append("Non-Toxic")
            else:
                consensus_labels.append("Uncertain")
            consensus_scores.append(round(toxic_frac, 3))
    
    df['toxicity_consensus'] = consensus_labels
    df['toxicity_consensus_score'] = consensus_scores
    
    logger.info(f"Consensus: {pd.Series(consensus_labels).value_counts().to_dict()}")
    
    return df
