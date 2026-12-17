"""Gating rules: validate candidates have required fields before expensive stages.

Gate A: before risk_scoring
Gate B: before colabfold_selection (hemolysis + aggregation done)
Gate C: before tier2_ranking (colabfold done)
Gate D: before expert_packet (all fields + review_status ok)

Mandatory review fix: Gates prüfen NICHT NUR Spaltenexistenz,
sondern auch Null/NaN Vollständigkeit für kritische Felder.
"""
import pandas as pd


GATE_A_REQUIRED = ["candidate_id", "run_id", "biome", "sequence", "length_aa",
                   "esm2_score", "net_charge", "novelty_tier"]

GATE_B_REQUIRED = GATE_A_REQUIRED + [
    "hemopi3_svm_prob", "hemopi3_svm_pred", "toxinpred2_score", "toxinpred2_pred",
    "aggregation_risk", "solubility_pred", "synthesis_feasibility"
]

GATE_C_REQUIRED = GATE_B_REQUIRED + ["plddt_mean", "ptm", "membrane_proxy_de"]

GATE_D_REQUIRED = GATE_C_REQUIRED + [
    "axis1_plausibility", "axis2_safety", "axis3_feasibility", "final_decision_label"
]

# Fields that MUST be non-null/non-empty for rows entering each gate
GATE_NONNULL = {
    "A": ["candidate_id", "biome", "sequence", "length_aa"],
    "B": ["candidate_id", "biome", "sequence", "length_aa",
          "hemopi3_svm_prob", "hemopi3_svm_pred",
          "aggregation_risk", "synthesis_feasibility"],
    "C": ["candidate_id", "biome", "sequence", "length_aa",
          "hemopi3_svm_prob", "hemopi3_svm_pred", "plddt_mean"],
    "D": ["candidate_id", "biome", "sequence", "length_aa",
          "hemopi3_svm_prob", "hemopi3_svm_pred", "plddt_mean",
          "axis1_plausibility", "axis2_safety", "axis3_feasibility",
          "final_decision_label"],
}


def check_gate(df: pd.DataFrame, gate: str) -> tuple:
    """Check if all candidates pass the gate.
    Returns (ok: bool, issues: list[str]).
    """
    gate_map = {"A": GATE_A_REQUIRED, "B": GATE_B_REQUIRED,
                "C": GATE_C_REQUIRED, "D": GATE_D_REQUIRED}
    required = gate_map.get(gate, GATE_A_REQUIRED)
    nonnull = GATE_NONNULL.get(gate, [])
    issues = []

    if len(df) == 0:
        return False, ["Empty dataframe — no candidates"]

    # 1. Required columns exist
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")

    # 2. Non-null completeness for critical fields (review fix)
    for col in nonnull:
        if col not in df.columns:
            issues.append(f"Required non-null column missing entirely: {col}")
            continue
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            pct = 100.0 * null_count / len(df)
            issues.append(
                f"'{col}': {null_count}/{len(df)} null ({pct:.1f}%) — "
                f"Gate {gate} requires non-null for all rows"
            )

    # 3. Empty strings in key string columns
    for col in ["candidate_id", "biome", "sequence"]:
        if col in df.columns:
            empty = int((df[col].fillna("").str.strip() == "").sum())
            if empty > 0:
                issues.append(f"'{col}': {empty} empty strings")

    # 4. Sequence validity (amino acids only)
    if "sequence" in df.columns:
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        invalid = df[df["sequence"].fillna("").apply(
            lambda s: len(s) == 0 or not all(c in valid_aa for c in str(s).upper())
        )]
        if len(invalid) > 0:
            issues.append(f"{len(invalid)} candidates have invalid/empty sequences")

    # 5. Length bounds (8-70aa)
    if "length_aa" in df.columns:
        out = df[(df["length_aa"].fillna(0) < 8) | (df["length_aa"].fillna(0) > 70)]
        if len(out) > 0:
            issues.append(f"{len(out)} candidates outside length 8-70aa")

    # 6. Probability ranges
    for prob_col in ["hemopi3_svm_prob", "toxinpred2_score"]:
        if prob_col in df.columns:
            valid_rows = df[df[prob_col].notna()]
            if len(valid_rows) > 0:
                out_of_range = valid_rows[
                    (valid_rows[prob_col] < 0) | (valid_rows[prob_col] > 1)
                ]
                if len(out_of_range) > 0:
                    issues.append(f"{len(out_of_range)} values in '{prob_col}' outside [0, 1]")

    # 7. Gate D: review_status != failed
    if gate == "D" and "review_status" in df.columns:
        failed = df[df["review_status"] == "failed"]
        if len(failed) > 0:
            issues.append(f"{len(failed)} candidates have review_status=failed")

    return len(issues) == 0, issues
