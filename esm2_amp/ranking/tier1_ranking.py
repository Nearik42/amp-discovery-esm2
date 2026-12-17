"""Tier-1 candidate ranking using 4-axis model (no god score).

Axis 1 - Discovery Plausibility: ESM2 score + charge + amphipathicity
Axis 2 - Safety/Selectivity Risk: hemolysis probability + hydrophobicity
Axis 3 - Practical Feasibility: length + synthesis + aggregation
Axis 4 - Structural Confidence: pLDDT/PAE (pending until ColabFold)

Final decision labels:
  Tier-1 Lead | Tier-1 Lead (risk-flagged) | Tier-2 Exploratory | Hold | Reject
"""
import os
import logging
import pandas as pd
import numpy as np

log = logging.getLogger(__name__)


# ---- Axis scoring functions ----

def score_axis1_plausibility(row: dict) -> str:
    """Axis 1: Discovery Plausibility."""
    # Support multiple column name variants
    esm = float(row.get("ranking_score_raw") or row.get("esm2_score") or row.get("amp_score") or row.get("score") or 0)
    charge = int(row.get("net_charge") or row.get("charge") or 0)
    # hydrophobic_moment: modlamp µH; fallback to hydrophobicity as proxy
    muh = float(row.get("hydrophobic_moment") or row.get("mu_h") or
                row.get("hydrophobicity") or row.get("hydrophobic_fraction") or 0)
    
    # Adjust thresholds: if muh is Eisenberg scale (0-1 range), scale differently
    # Existing data uses Eisenberg hydrophobicity (0-0.5 range typically)
    # Check if it looks like normalized hydrophobicity (<1) vs µH scale (>1)
    if muh < 1.0 and muh > 0:
        muh_normalized = muh  # use as-is for relative comparison
        high_muh_thresh = 0.45
        medium_muh_thresh = 0.35
    else:
        muh_normalized = muh
        high_muh_thresh = 1.2
        medium_muh_thresh = 1.0
    
    if esm >= 0.85 and charge >= 4 and muh_normalized >= high_muh_thresh:
        return "high"
    elif esm >= 0.75 and charge >= 2 and muh_normalized >= medium_muh_thresh:
        return "medium"
    elif esm >= 0.80 and charge >= 3:
        return "medium"  # good score + charge even without high muh
    else:
        return "low"


def score_axis2_safety(row: dict) -> str:
    """Axis 2: Safety / Selectivity Risk."""
    hemo_prob = row.get("hemopi2_prob") or row.get("hemopi3_svm_prob")
    if hemo_prob is None:
        return "unknown"
    hemo_prob = float(hemo_prob)
    
    if hemo_prob < 0.50:
        return "low"
    elif hemo_prob < 0.75:
        return "moderate"
    else:
        return "high"


def score_axis3_feasibility(row: dict) -> str:
    """Axis 3: Practical Feasibility."""
    import pandas as pd
    length = int(row.get("length_aa") or row.get("length") or 0)
    agg_raw = row.get("aggregation_risk")
    synth_raw = row.get("synthesis_feasibility")
    # Treat NaN/None as unknown (not blocking)
    agg = "" if (agg_raw is None or (hasattr(agg_raw, "__float__") and pd.isna(float(agg_raw))) or str(agg_raw).lower() in ("nan","none","")) else str(agg_raw).upper()
    synth = "" if (synth_raw is None or (hasattr(synth_raw, "__float__") and pd.isna(float(synth_raw))) or str(synth_raw).lower() in ("nan","none","")) else str(synth_raw).upper()
    
    if length > 40 or agg == "HIGH" or synth in ("DIFFICULT", "CHALLENGING"):
        return "difficult"
    elif length <= 25 and agg not in ("HIGH",) and synth not in ("DIFFICULT", "CHALLENGING"):
        return "easy"
    else:
        return "moderate"


def score_axis4_structure(row: dict) -> str:
    """Axis 4: Structural Confidence (based on ColabFold data if available)."""
    plddt = row.get("plddt_mean")
    if plddt is None:
        return "pending"
    plddt = float(plddt)
    if plddt >= 85:
        return "supported"
    elif plddt >= 70:
        return "ambiguous"
    else:
        return "concerning"


def assign_decision_label(axis1: str, axis2: str, axis3: str) -> str:
    """Assign final decision label from axis scores.
    
    v1.1: Axis3 (feasibility) now influences the decision as a flag/downgrade,
    not as a hard reject. See review of 2026-03-28.
    """
    if axis1 == "low":
        return "Reject"
    
    if axis1 == "high":
        if axis2 == "low":
            if axis3 == "difficult":
                return "Tier-1 Lead (feasibility-flagged)"
            return "Tier-1 Lead"
        elif axis2 == "moderate":
            if axis3 == "difficult":
                return "Tier-2 Exploratory"
            return "Tier-1 Lead (risk-flagged)"
        else:  # axis2 high
            return "Tier-2 Exploratory"
    
    if axis1 == "medium":
        if axis2 == "low":
            return "Tier-2 Exploratory"
        else:
            return "Hold"
    
    return "Hold"


# ---- Priority score for sorting (no god score, just for ordering within tiers) ----

LABEL_PRIORITY = {
    "Tier-1 Lead": 1,
    "Tier-1 Lead (risk-flagged)": 2,
    "Tier-1 Lead (feasibility-flagged)": 2,
    "Tier-2 Exploratory": 3,
    "Hold": 4,
    "Reject": 5,
}


def priority_sort_key(row) -> tuple:
    """Tuple for stable sorting: (label_rank, -esm2_score, hemopi_prob)."""
    label = row.get("final_decision_label", "Hold")
    label_rank = LABEL_PRIORITY.get(label, 99)
    esm = float(row.get("ranking_score_raw") or row.get("esm2_score") or 0)
    hemo = float(row.get("hemopi2_prob") or row.get("hemopi3_svm_prob") or 0.5)
    return (label_rank, -esm, hemo)


def compute_sequence_identity(seq1: str, seq2: str) -> float:
    """Simple pairwise sequence identity (no gap penalties).
    Uses shorter sequence length as denominator.
    """
    if not seq1 or not seq2:
        return 0.0
    min_len = min(len(seq1), len(seq2))
    matches = sum(a == b for a, b in zip(seq1[:min_len], seq2[:min_len]))
    return matches / min_len


def cluster_by_identity(sequences: list, threshold: float = 0.50) -> list:
    """Simple greedy identity clustering (CD-HIT-style, no external dependency).
    
    Returns cluster_ids: list[int] of same length as sequences.
    Sequences within 'threshold' identity get same cluster ID.
    cluster_id = index of representative sequence.
    
    Review fix 3: prevents selecting near-identical sequences.
    """
    n = len(sequences)
    cluster_ids = [-1] * n
    rep_seqs = []  # (index, sequence) of cluster representatives
    
    for i, seq in enumerate(sequences):
        assigned = False
        for rep_idx, rep_seq in rep_seqs:
            identity = compute_sequence_identity(seq, rep_seq)
            if identity >= threshold:
                cluster_ids[i] = rep_idx
                assigned = True
                break
        if not assigned:
            cluster_ids[i] = i
            rep_seqs.append((i, seq))
    
    return cluster_ids


def select_top_n_diverse(
    df: pd.DataFrame,
    n: int = 20,
    max_per_biome: int = 6,
    identity_threshold: float = 0.50
) -> pd.DataFrame:
    """Select top-N candidates with real diversity enforcement.
    
    Review fix 3: Uses sequence clustering (identity threshold) to ensure
    no two near-identical sequences end up in the top-N.
    max_per_biome provides additional biome diversity.
    
    Steps:
    1. Filter to eligible tiers
    2. Sort by priority (label rank + esm2_score + hemolysis risk)
    3. Cluster sequences by identity (threshold=0.50)
    4. Select: take highest-ranked representative of each cluster,
       respecting max_per_biome constraint
    """
    eligible_tiers = {"Tier-1 Lead", "Tier-1 Lead (risk-flagged)", "Tier-2 Exploratory"}
    eligible = df[df["final_decision_label"].isin(eligible_tiers)].copy()
    
    if len(eligible) == 0:
        log.warning("No eligible candidates for ColabFold selection")
        return pd.DataFrame()
    
    # Sort by priority
    eligible = eligible.reset_index(drop=True)
    eligible["_sort_key"] = eligible.apply(
        lambda row: (
            LABEL_PRIORITY.get(row.get("final_decision_label", "Hold"), 99),
            -float(row.get("ranking_score_raw") or row.get("esm2_score") or 0),
            float(row.get("hemopi2_prob") or row.get("hemopi3_svm_prob") or 0.5)
        ),
        axis=1
    )
    eligible = eligible.sort_values("_sort_key").reset_index(drop=True)
    eligible = eligible.drop("_sort_key", axis=1)
    
    # Cluster by sequence identity
    seqs = eligible["sequence"].fillna("").tolist() if "sequence" in eligible.columns else [""] * len(eligible)
    cluster_ids = cluster_by_identity(seqs, threshold=identity_threshold)
    eligible["_cluster_id"] = cluster_ids
    
    log.info(f"Sequence clustering: {len(eligible)} candidates → {len(set(cluster_ids))} clusters "
             f"(identity threshold: {identity_threshold:.0%})")
    
    # Select: one representative per cluster (highest priority = already sorted first),
    # enforcing max_per_biome
    seen_clusters = set()
    biome_counts = {}
    selected = []
    biome_col = "biome" if "biome" in eligible.columns else "source"
    
    for _, row in eligible.iterrows():
        cluster = row["_cluster_id"]
        biome = str(row.get(biome_col, "unknown"))
        biome_count = biome_counts.get(biome, 0)
        
        if cluster in seen_clusters:
            continue  # skip: cluster already represented
        if biome_count >= max_per_biome:
            continue  # skip: biome quota full
        
        selected.append(row)
        seen_clusters.add(cluster)
        biome_counts[biome] = biome_count + 1
        
        if len(selected) >= n:
            break
    
    result = pd.DataFrame(selected)
    if "_cluster_id" in result.columns:
        result = result.drop("_cluster_id", axis=1)
    
    log.info(f"Selected {len(result)} diverse candidates for ColabFold "
             f"({len(seen_clusters)} clusters, {len(biome_counts)} biomes represented)")
    return result


def run_tier1_ranking(
    risk_scored_csv: str,
    output_dir: str,
    run_id: str = "combined"
) -> dict:
    """Run tier-1 ranking on risk-scored candidates.
    
    Args:
        risk_scored_csv: path to candidates_risk_scored.csv
        output_dir: where to write outputs
        run_id: identifier for this ranking run
    
    Returns:
        stats dict with tier counts
    """
    log.info(f"Loading risk-scored candidates from {risk_scored_csv}")
    df = pd.read_csv(risk_scored_csv)
    log.info(f"Ranking {len(df)} candidates")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Compute 4 axes
    df["axis1_plausibility"] = df.apply(score_axis1_plausibility, axis=1)
    df["axis2_safety"] = df.apply(score_axis2_safety, axis=1)
    df["axis3_feasibility"] = df.apply(score_axis3_feasibility, axis=1)
    df["axis4_structure"] = df.apply(score_axis4_structure, axis=1)
    
    # Decision label
    df["final_decision_label"] = df.apply(
        lambda row: assign_decision_label(
            row["axis1_plausibility"], row["axis2_safety"], row["axis3_feasibility"]
        ),
        axis=1
    )
    
    df["review_status"] = "pending"
    df["selected_for_colabfold"] = False
    
    # Save tier1 master
    master_path = os.path.join(output_dir, "candidates_tier1_master.csv")
    df.to_csv(master_path, index=False)
    log.info(f"Saved tier1 master: {master_path}")
    
    # Select top-20 for ColabFold
    top20 = select_top_n_diverse(df, n=20, max_per_biome=6)
    if len(top20) > 0:
        top20_path = os.path.join(output_dir, "top20_for_colabfold.csv")
        top20.to_csv(top20_path, index=False)
        # Mark selected
        if "candidate_id" in df.columns:
            df.loc[df["candidate_id"].isin(top20["candidate_id"]), "selected_for_colabfold"] = True
            df.to_csv(master_path, index=False)
        log.info(f"Saved top-20 for ColabFold: {top20_path}")
    
    # Generate summary report
    label_counts = df["final_decision_label"].value_counts().to_dict()
    axis1_counts = df["axis1_plausibility"].value_counts().to_dict()
    axis2_counts = df["axis2_safety"].value_counts().to_dict()
    
    report_lines = [
        f"# Tier-1 Ranking Summary — {run_id}",
        f"",
        f"**Total candidates ranked:** {len(df)}",
        f"",
        f"## Decision Label Distribution",
        f"",
    ]
    for label, count in sorted(label_counts.items(), key=lambda x: LABEL_PRIORITY.get(x[0], 99)):
        pct = 100 * count / len(df)
        report_lines.append(f"- **{label}:** {count} ({pct:.1f}%)")
    
    report_lines += [
        f"",
        f"## Axis Summaries",
        f"",
        f"**Axis 1 (Plausibility):** " + " | ".join(f"{k}: {v}" for k, v in axis1_counts.items()),
        f"**Axis 2 (Safety):** " + " | ".join(f"{k}: {v}" for k, v in axis2_counts.items()),
        f"",
        f"## Top 10 Candidates (by decision label + ESM2 score)",
        f"",
    ]
    
    # Top 10 table
    # Use whichever score column is available
    score_col = "ranking_score_raw" if "ranking_score_raw" in df.columns else ("esm2_score" if "esm2_score" in df.columns else ("amp_score" if "amp_score" in df.columns else "composite_score"))
    top_candidates = df.sort_values(
        by=["final_decision_label", score_col],
        key=lambda col: col.map(LABEL_PRIORITY) if col.name == "final_decision_label" else col,
        ascending=[True, False]
    ).head(10)
    
    report_lines.append("| Candidate | Biome | Decision | Axis1 | Axis2 | Axis3 | ESM2 | HemoPI-p |")
    report_lines.append("|-----------|-------|----------|-------|-------|-------|------|----------|")
    
    biome_col = "biome" if "biome" in top_candidates.columns else "source"
    cid_col = "candidate_id" if "candidate_id" in top_candidates.columns else "id"
    
    for _, row in top_candidates.iterrows():
        cid = row.get(cid_col, "?")
        biome = row.get(biome_col, "?")
        label = row.get("final_decision_label", "?")
        a1 = row.get("axis1_plausibility", "?")
        a2 = row.get("axis2_safety", "?")
        a3 = row.get("axis3_feasibility", "?")
        esm = f"{row.get('esm2_score', row.get('amp_score', row.get('composite_score', 0))):.3f}"
        hemo_val = row.get('hemopi2_prob', row.get('hemopi3_svm_prob', None))
        hemo = f"{hemo_val:.3f}" if pd.notna(hemo_val) else "N/A"
        report_lines.append(f"| {cid} | {biome} | {label} | {a1} | {a2} | {a3} | {esm} | {hemo} |")
    
    if len(top20) > 0:
        report_lines += [f"", f"## Top-20 Selected for ColabFold", f"", f"Total selected: {len(top20)}"]
    
    report_path = os.path.join(output_dir, "tier1_summary.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    log.info(f"Saved tier1 summary report: {report_path}")
    
    stats = {
        "total": len(df),
        "label_counts": label_counts,
        "axis1": axis1_counts,
        "axis2": axis2_counts,
        "selected_for_colabfold": len(top20),
    }
    return stats
