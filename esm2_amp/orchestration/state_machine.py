"""State machine for pipeline stage transitions.

Enforces valid transitions and prerequisite checks.
"""

# Ordered stage sequence
STAGE_ORDER = [
    "ingestion", "smorf_extraction", "esm_scoring", "filtering", "novelty",
    "risk_scoring", "tier1_ranking", "colabfold_selection", "colabfold_execution",
    "tier2_ranking", "deep_validation", "expert_packet"
]

# Prerequisite: each stage requires these prior stages to be done
STAGE_PREREQUISITES = {
    "ingestion": [],
    "smorf_extraction": ["ingestion"],
    "esm_scoring": ["smorf_extraction"],
    "filtering": ["esm_scoring"],
    "novelty": ["filtering"],
    "risk_scoring": ["novelty"],
    "tier1_ranking": ["risk_scoring"],
    "colabfold_selection": ["tier1_ranking"],
    "colabfold_execution": ["colabfold_selection"],
    "tier2_ranking": ["colabfold_execution"],
    "deep_validation": ["tier2_ranking"],
    "expert_packet": ["deep_validation"],
}

VALID_TRANSITIONS = {
    "pending":      {"running", "skipped"},
    "running":      {"done", "failed", "needs_review"},
    "done":         {"running"},  # reruns allowed
    "failed":       {"pending", "running"},
    "needs_review": {"pending", "done"},
    "skipped":      {"pending"},
    "blocked":      {"pending"},
}


class StateMachineError(Exception):
    pass


def check_prerequisites(manifest: dict, stage: str) -> tuple[bool, str]:
    """Returns (ok, reason). Raises if prereqs not met."""
    prereqs = STAGE_PREREQUISITES.get(stage, [])
    for prereq in prereqs:
        status = manifest["stages"].get(prereq, "pending")
        if status not in {"done", "skipped"}:
            return False, f"Prerequisite stage '{prereq}' is '{status}' (need: done/skipped)"
    return True, "ok"


def can_transition(current_status: str, new_status: str) -> bool:
    return new_status in VALID_TRANSITIONS.get(current_status, set())


def transition(manifest: dict, stage: str, new_status: str) -> dict:
    current = manifest["stages"].get(stage, "pending")
    if not can_transition(current, new_status):
        raise StateMachineError(
            f"Invalid transition for stage '{stage}': {current} → {new_status}. "
            f"Valid: {VALID_TRANSITIONS.get(current, set())}"
        )
    manifest["stages"][stage] = new_status
    return manifest


def next_pending_stage(manifest: dict) -> str | None:
    """Return the next stage that can be run (prereqs met, status=pending)."""
    for stage in STAGE_ORDER:
        status = manifest["stages"].get(stage, "pending")
        if status == "pending":
            ok, _ = check_prerequisites(manifest, stage)
            if ok:
                return stage
    return None
