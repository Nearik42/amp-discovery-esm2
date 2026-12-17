"""
MMseqs2-based novelty screening for AMP candidates.

Replaces pairwise_identity_simple() with proper alignment-based identity.
Uses MMseqs2 easy-search for fast, alignment-aware identity calculation.

P0.1 from Pipeline Improvement Plan (2026-03-28).
"""
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MMSEQS_BIN = os.environ.get("MMSEQS_BIN", "mmseqs")


def _check_mmseqs():
    """Verify mmseqs2 is available."""
    try:
        result = subprocess.run([MMSEQS_BIN, "version"], capture_output=True, text=True, timeout=10)
        logger.info(f"MMseqs2 version: {result.stdout.strip()}")
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        raise RuntimeError(
            "mmseqs2 not found. Install: wget https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"
        )


def _write_fasta(sequences: list[tuple[str, str]], path: str):
    """Write list of (id, sequence) tuples to FASTA file."""
    with open(path, 'w') as f:
        for seq_id, seq in sequences:
            f.write(f">{seq_id}\n{seq}\n")


def _parse_mmseqs_results(result_path: str) -> dict[str, tuple[float, str, str]]:
    """Parse MMseqs2 easy-search output.
    
    Returns dict: query_id -> (max_identity, best_db, best_target)
    """
    hits = {}  # query_id -> (identity, db_name, target_id)
    
    if not os.path.exists(result_path):
        return hits
    
    with open(result_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            query_id = parts[0]
            target_id = parts[1]
            identity = float(parts[2])
            
            # Extract DB name from target_id prefix (e.g., "APD3_AMP001" -> "APD3")
            db_name = target_id.split('_')[0] if '_' in target_id else "unknown"
            
            if query_id not in hits or identity > hits[query_id][0]:
                hits[query_id] = (identity, db_name, target_id)
    
    return hits


def screen_novelty_mmseqs2(
    df: pd.DataFrame,
    db_paths: Dict[str, str],
    known_threshold: float = 0.90,
    near_novel_threshold: float = 0.50,
    sequence_col: str = "sequence",
    id_col: Optional[str] = None,
    threads: int = 4,
    sensitivity: float = 7.5,
) -> pd.DataFrame:
    """Screen candidates against reference databases using MMseqs2.
    
    Args:
        df: DataFrame with candidate sequences
        db_paths: Dict of {db_name: fasta_path}
        known_threshold: Identity >= this = "known"
        near_novel_threshold: Identity >= this (but < known) = "near-novel"
        sequence_col: Column name for sequences
        id_col: Column name for IDs (auto-detect if None)
        threads: MMseqs2 threads
        sensitivity: MMseqs2 sensitivity (1-8, higher = more sensitive but slower)
    
    Returns:
        DataFrame with added columns:
            novelty_identity_max, novelty_best_db, novelty_best_target, novelty_tier
    """
    _check_mmseqs()
    
    # Auto-detect ID column
    if id_col is None:
        for col in ['candidate_id', 'id', 'seq_id', 'name']:
            if col in df.columns:
                id_col = col
                break
        if id_col is None:
            id_col = df.index.astype(str).tolist()
    
    # Prepare query FASTA
    sequences = []
    for idx, row in df.iterrows():
        seq = str(row[sequence_col]).upper().strip()
        seq_id = str(row[id_col]) if isinstance(id_col, str) else str(idx)
        if seq and seq.isalpha():
            sequences.append((seq_id, seq))
    
    logger.info(f"Screening {len(sequences)} candidates against {len(db_paths)} databases")
    
    with tempfile.TemporaryDirectory(prefix="mmseqs_novelty_") as tmpdir:
        # Write query FASTA
        query_fasta = os.path.join(tmpdir, "queries.fasta")
        _write_fasta(sequences, query_fasta)
        
        # Merge all reference databases into one FASTA with DB-prefixed IDs
        merged_ref = os.path.join(tmpdir, "refs.fasta")
        ref_count = 0
        with open(merged_ref, 'w') as out:
            for db_name, db_path in db_paths.items():
                if not Path(db_path).exists():
                    logger.warning(f"DB not found: {db_path}, skipping")
                    continue
                with open(db_path) as f:
                    for line in f:
                        if line.startswith('>'):
                            # Prefix ID with db name for tracking
                            orig_id = line[1:].split()[0]
                            out.write(f">{db_name}_{orig_id}\n")
                            ref_count += 1
                        else:
                            out.write(line)
        
        logger.info(f"Merged reference DB: {ref_count} sequences")
        
        if ref_count == 0:
            logger.error("No reference sequences loaded!")
            df = df.copy()
            df["novelty_identity_max"] = 0.0
            df["novelty_best_db"] = ""
            df["novelty_best_target"] = ""
            df["novelty_tier"] = "database-novel"
            return df
        
        # Run MMseqs2 easy-search
        result_file = os.path.join(tmpdir, "results.m8")
        mmseqs_tmp = os.path.join(tmpdir, "tmp")
        
        cmd = [
            MMSEQS_BIN, "easy-search",
            query_fasta,
            merged_ref,
            result_file,
            mmseqs_tmp,
            "--threads", str(threads),
            "-s", str(sensitivity),
            "--format-output", "query,target,fident",
            "--min-seq-id", str(near_novel_threshold * 0.5),  # Cast wide net
            "-e", "10",  # Relaxed e-value for short peptides
            "--search-type", "1",  # Protein search
        ]
        
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        if result.returncode != 0:
            logger.error(f"MMseqs2 failed: {result.stderr}")
            raise RuntimeError(f"MMseqs2 error: {result.stderr[:500]}")
        
        logger.info(f"MMseqs2 complete. Parsing results...")
        
        # Parse results
        hits = _parse_mmseqs_results(result_file)
    
    # Map results back to DataFrame
    df = df.copy()
    max_identities = []
    best_dbs = []
    best_targets = []
    
    for idx, row in df.iterrows():
        seq_id = str(row[id_col]) if isinstance(id_col, str) else str(idx)
        if seq_id in hits:
            identity, db_name, target_id = hits[seq_id]
            max_identities.append(identity)
            best_dbs.append(db_name)
            best_targets.append(target_id)
        else:
            max_identities.append(0.0)
            best_dbs.append("")
            best_targets.append("")
    
    df["novelty_identity_max"] = max_identities
    df["novelty_best_db"] = best_dbs
    df["novelty_best_target"] = best_targets
    df["novelty_tier"] = df["novelty_identity_max"].apply(
        lambda x: "known" if x >= known_threshold
        else ("near-novel" if x >= near_novel_threshold else "database-novel")
    )
    
    # Log summary
    tier_counts = df["novelty_tier"].value_counts()
    logger.info(f"Novelty results: {tier_counts.to_dict()}")
    
    return df


if __name__ == "__main__":
    """CLI usage: python -m esm2_amp.novelty.mmseqs2_screen --input candidates.csv --output novelty_results.csv"""
    import argparse
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    parser = argparse.ArgumentParser(description="MMseqs2 novelty screening")
    parser.add_argument("--input", required=True, help="Input CSV with candidates")
    parser.add_argument("--output", required=True, help="Output CSV with novelty annotations")
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sensitivity", type=float, default=7.5)
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    
    db_paths = {
        "APD3": "data/amp_dbs/apd3.fasta",
        "DRAMP_natural": "data/amp_dbs/dramp_natural.fasta",
        "AMPSphere": "data/ampsphere/AMPSphere_v.2022-03.faa",
    }
    
    result = screen_novelty_mmseqs2(
        df, db_paths,
        sequence_col=args.sequence_col,
        threads=args.threads,
        sensitivity=args.sensitivity,
    )
    result.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")
