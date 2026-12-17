"""QC/Audit checks for each pipeline stage output.

Each check returns (passed: bool, report: str).
"""
import os
import pandas as pd


def qc_candidates_csv(csv_path: str, min_count: int = 1) -> tuple[bool, str]:
    """Basic QC: file exists, has rows, mandatory columns present."""
    if not os.path.exists(csv_path):
        return False, f"File not found: {csv_path}"
    
    df = pd.read_csv(csv_path)
    issues = []
    
    if len(df) < min_count:
        issues.append(f"Only {len(df)} rows (expected >= {min_count})")
    
    if len(df) == 0:
        return False, "Empty file"
    
    # Check for required columns
    for col in ["candidate_id", "sequence", "biome"]:
        if col not in df.columns:
            issues.append(f"Missing mandatory column: {col}")
    
    # Check null rates
    if "sequence" in df.columns:
        null_seqs = df["sequence"].isna().sum()
        if null_seqs > 0:
            issues.append(f"{null_seqs} null sequences")
    
    # Check sequence lengths
    if "sequence" in df.columns and "length_aa" in df.columns:
        length_mismatch = df[df["sequence"].str.len() != df["length_aa"]]
        if len(length_mismatch) > 0:
            issues.append(f"{len(length_mismatch)} length_aa mismatches with actual sequence length")
    
    if issues:
        return False, " | ".join(issues)
    return True, f"OK: {len(df)} candidates, {len(df.columns)} columns"


def qc_risk_scoring(csv_path: str) -> tuple[bool, str]:
    """QC for risk_scoring output."""
    ok, msg = qc_candidates_csv(csv_path)
    if not ok:
        return ok, msg
    
    df = pd.read_csv(csv_path)
    issues = []
    warnings = []
    
    # Hemopi is required but may come from SVM v1 minimal model (acceptable for screening)
    for col in ["hemopi3_svm_prob", "hemopi3_svm_pred"]:
        if col not in df.columns:
            issues.append(f"Missing: {col}")
        else:
            null_count = df[col].isna().sum()
            if null_count > 0:
                total = len(df)
                pct = 100.0 * null_count / total
                if null_count == total:
                    issues.append(f"ALL nulls in {col} — no HemoPI predictions generated")
                else:
                    warnings.append(f"{null_count}/{total} nulls in {col} ({pct:.1f}%) — partial coverage")
    
    if "hemopi3_svm_prob" in df.columns:
        valid = df["hemopi3_svm_prob"].dropna()
        if len(valid) > 0:
            out_of_range = valid[(valid < 0) | (valid > 1)]
            if len(out_of_range) > 0:
                issues.append(f"{len(out_of_range)} hemopi3 probs out of [0,1]")
    
    if issues:
        return False, " | ".join(issues)
    
    msg = f"OK: {len(df)} candidates risk-scored"
    if warnings:
        msg += f" (warnings: {'; '.join(warnings)})"
    return True, msg


def qc_tier1_ranking(csv_path: str) -> tuple[bool, str]:
    """QC for tier1_ranking output."""
    ok, msg = qc_candidates_csv(csv_path)
    if not ok:
        return ok, msg
    
    df = pd.read_csv(csv_path)
    issues = []
    
    for col in ["axis1_plausibility", "axis2_safety", "axis3_feasibility", "final_decision_label"]:
        if col not in df.columns:
            issues.append(f"Missing: {col}")
    
    if "final_decision_label" in df.columns:
        valid_labels = {"Tier-1 Lead", "Tier-1 Lead (risk-flagged)", "Tier-2 Exploratory", "Hold", "Reject"}
        invalid = df[~df["final_decision_label"].isin(valid_labels)]
        if len(invalid) > 0:
            issues.append(f"{len(invalid)} invalid decision labels")
    
    if issues:
        return False, " | ".join(issues)
    return True, f"OK: {len(df)} candidates ranked"
