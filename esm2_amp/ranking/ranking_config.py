"""
Ranking configuration with explicit gate documentation.

P0.2 from Pipeline Improvement Plan (2026-03-28).
All gates are now explicit, documented, and versioned.
"""

RANKING_VERSION = "2.0.0"  # Bumped from implicit v1

# --- Axis1: Discovery Plausibility ---
# NOTE: These are HARD GATES despite the "soft scoring" claim upstream.
# The physicochemical module is soft, but tiering re-introduces hard thresholds.
AXIS1_GATES = {
    "high": {
        "esm2_score_min": 0.85,
        "charge_min": 4,
        "hydrophobic_moment_min": 0.45,  # Eisenberg scale
        "doc": "All three must be met for 'high' plausibility"
    },
    "medium": {
        "esm2_score_min": 0.75,
        "charge_min": 2,
        "hydrophobic_moment_min": 0.35,
        "alt_path": "esm2 >= 0.80 AND charge >= 3 (hydrophobicity waived)",
        "doc": "Primary path OR alternative path"
    },
    "low": {
        "doc": "Everything that doesn't meet medium threshold"
    }
}

# --- Axis2: Safety ---
AXIS2_GATES = {
    "low": {"hemopi3_prob_max": 0.50, "doc": "Non-hemolytic prediction"},
    "moderate": {"hemopi3_prob_max": 0.75, "doc": "Uncertain hemolytic risk"},
    "high": {"doc": "Predicted hemolytic (>0.75)"},
    "unknown": {"doc": "Missing hemolysis data - MUST be flagged, not silently 'low'"}
}

# --- Axis3: Feasibility ---
# P0.2 change: Axis3 now INFORMS but does NOT hard-gate.
# Old behavior: axis3="difficult" → "Hold"
# New behavior: axis3="difficult" → flag appended, does not block Tier-1
AXIS3_BEHAVIOR = "flag_only"  # Changed from "gate" to "flag_only"

AXIS3_GATES = {
    "easy": {"length_max": 25, "doc": "Short, no aggregation risk, synthesis feasible"},
    "moderate": {"doc": "Default bucket"},
    "difficult": {"length_min": 40, "doc": "Long OR high aggregation OR difficult synthesis. FLAGS but does not reject."},
}

# --- Axis4: Structure ---
# P0.2 change: Axis4 is PRIORITY-ONLY, never gates.
AXIS4_BEHAVIOR = "priority_only"  # Never blocks candidates

# --- Decision Matrix ---
# Explicit: which axis combinations lead to which labels
DECISION_RULES = """
Axis1=high, Axis2=low → Tier-1 Lead
Axis1=high, Axis2=low, Axis3=difficult → Tier-1 Lead (feasibility-flagged)
Axis1=high, Axis2=moderate → Tier-1 Lead (risk-flagged)
Axis1=high, Axis2=high → Tier-2 Exploratory
Axis1=high, Axis2=unknown → Tier-1 Lead (risk-unknown)  # NEW: explicit unknown handling
Axis1=medium, Axis2=low → Tier-2 Exploratory
Axis1=medium, Axis2=moderate → Hold
Axis1=medium, Axis2=high/unknown → Hold
Axis1=low → Reject
"""

# --- Missingness handling ---
MISSING_VALUE_POLICY = {
    "hemopi2_prob": {"fill": -1.0, "flag": True, "axis2_default": "unknown"},
    "toxinpred2_score": {"fill": -1.0, "flag": True, "note": "96.7% missing - effectively non-functional"},
    "toxinpred2_pred": {"fill": "unknown", "flag": True},
    "aggregation_risk": {"fill": "unknown", "flag": True},
    "solubility_pred": {"fill": "unknown", "flag": True},
    "synthesis_feasibility": {"fill": "unknown", "flag": True},
}
