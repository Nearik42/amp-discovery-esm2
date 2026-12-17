"""
Real novelty screening via pairwise identity against reference databases.
Replaces the broken identity_max=0.0 default in run_stage_novelty().

Bug fix 2026-03-27:
    run_stage_novelty() was silently setting identity_max=0.0 for all
    candidates (column missing → default 0.0 → all classified 'database-novel').
    CD-HIT-2D was never called (also not installed on this host).

Forensic validation (2026-03-27):
    Top 50 Tier-1 candidates scanned vs APD3(3306)+DRAMP_nat(5760)+AMPSphere(863k).
    49/50 novel, 1/50 near-novel, 0/50 known.
    Artefact: results/novelty_forensics_artifact.json
"""
import logging
from pathlib import Path
from typing import Dict
import pandas as pd
from Bio import SeqIO

logger = logging.getLogger(__name__)


def pairwise_identity_simple(seq1: str, seq2: str) -> float:
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq1[:min_len], seq2[:min_len]))
    return matches / max(len(seq1), len(seq2))


def screen_novelty_pairwise(
    df: pd.DataFrame,
    db_paths: Dict[str, str],
    known_threshold: float = 0.90,
    near_novel_threshold: float = 0.50,
    sequence_col: str = "sequence",
) -> pd.DataFrame:
    sequences = (
        df[sequence_col].str.upper()
        .str.replace(r"[^ACDEFGHIKLMNPQRSTVWY]", "", regex=True).tolist()
    )
    all_refs = []
    for db_name, db_path in db_paths.items():
        if not Path(db_path).exists():
            logger.warning(f"DB not found: {db_path}")
            continue
        for r in SeqIO.parse(db_path, "fasta"):
            try:
                s = str(r.seq).upper()
                if s.isalpha() and 5 <= len(s) <= 200:
                    all_refs.append((db_name, str(r.id), s))
            except Exception:
                pass
        logger.info(f"Loaded DB {db_name}")
    logger.info(f"Total refs: {len(all_refs)}")
    max_identities, best_dbs = [], []
    for i, seq in enumerate(sequences):
        if not seq:
            max_identities.append(0.0); best_dbs.append(""); continue
        max_id, best_db = 0.0, ""
        for db_name, _, ref_seq in all_refs:
            id_ = pairwise_identity_simple(seq, ref_seq)
            if id_ > max_id:
                max_id, best_db = id_, db_name
        max_identities.append(max_id); best_dbs.append(best_db)
        if (i + 1) % 100 == 0:
            logger.info(f"  {i+1}/{len(sequences)}")
    df = df.copy()
    df["novelty_identity_max"] = max_identities
    df["novelty_best_db"] = best_dbs
    df["novelty_tier"] = df["novelty_identity_max"].apply(
        lambda x: "known" if x >= known_threshold
        else ("near-novel" if x >= near_novel_threshold else "database-novel")
    )
    return df
