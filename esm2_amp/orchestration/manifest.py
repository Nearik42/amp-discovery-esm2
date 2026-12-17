"""Run manifest loading, saving, and updating.

Every pipeline run is tracked by a run_manifest.json.
This module provides safe load/save/update operations.
"""
import json
import os
from datetime import datetime


VALID_STAGES = [
    "ingestion", "smorf_extraction", "esm_scoring", "filtering", "novelty",
    "risk_scoring", "tier1_ranking", "colabfold_selection", "colabfold_execution",
    "tier2_ranking", "deep_validation", "expert_packet"
]


def get_manifest_path(project_root: str, run_id: str) -> str:
    return os.path.join(project_root, "runs", run_id, "run_manifest.json")


def load_manifest(project_root: str, run_id: str) -> dict:
    path = get_manifest_path(project_root, run_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Manifest not found: {path}")
    with open(path) as f:
        return json.load(f)


def save_manifest(project_root: str, manifest: dict) -> None:
    run_id = manifest["run_id"]
    path = get_manifest_path(project_root, run_id)
    manifest["audit"]["updated_at"] = datetime.utcnow().isoformat() + "Z"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def update_stage(manifest: dict, stage: str, status: str, notes: str = None) -> dict:
    """Update a stage status. status in: pending running done failed needs_review skipped blocked"""
    assert stage in VALID_STAGES, f"Unknown stage: {stage}"
    assert status in {"pending","running","done","failed","needs_review","skipped","blocked"}
    manifest["stages"][stage] = status
    if notes:
        manifest["audit"]["notes"].append({"stage": stage, "status": status, "note": notes,
                                           "ts": datetime.utcnow().isoformat() + "Z"})
    return manifest


def update_counts(manifest: dict, **kwargs) -> dict:
    for k, v in kwargs.items():
        manifest["counts"][k] = v
    return manifest


def update_artifact(manifest: dict, key: str, path: str) -> dict:
    manifest["artifacts"][key] = path
    return manifest


def get_stage_status(manifest: dict, stage: str) -> str:
    return manifest["stages"].get(stage, "pending")


def get_run_processed_dir(project_root: str, run_id: str) -> str:
    d = os.path.join(project_root, "runs", run_id, "processed")
    os.makedirs(d, exist_ok=True)
    return d


def get_run_reports_dir(project_root: str, run_id: str) -> str:
    d = os.path.join(project_root, "runs", run_id, "reports")
    os.makedirs(d, exist_ok=True)
    return d
