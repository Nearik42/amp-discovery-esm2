from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.orthogonal_lead_audit import main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_orthogonal_audit_blocks_unsafe_and_requires_append_only(tmp_path: Path) -> None:
    top = tmp_path / "top.csv"
    homology = tmp_path / "homology.csv"
    consensus = tmp_path / "consensus.csv"
    master = tmp_path / "master.csv"
    out = tmp_path / "out"

    write_csv(
        top,
        ["v4_rank", "candidate_id", "biome", "length", "original_score_v43", "shuffled_p95"],
        [
            {"v4_rank": "1", "candidate_id": "supported", "biome": "x", "length": "20", "original_score_v43": "0.9", "shuffled_p95": "0.2"},
            {"v4_rank": "2", "candidate_id": "unsafe", "biome": "x", "length": "20", "original_score_v43": "0.8", "shuffled_p95": "0.2"},
        ],
    )
    write_csv(
        homology,
        ["candidate_id", "homology_status", "best_identity", "sequence"],
        [
            {"candidate_id": "supported", "homology_status": "NOVEL_BY_CURRENT_REFS", "best_identity": "0.1", "sequence": "AAAA"},
            {"candidate_id": "unsafe", "homology_status": "NOVEL_BY_CURRENT_REFS", "best_identity": "0.1", "sequence": "CCCC"},
        ],
    )
    write_csv(
        consensus,
        ["candidate_id", "macrel_prob", "macrel_amp", "consensus", "hemopi2_prob", "safety_flag"],
        [
            {"candidate_id": "supported", "macrel_prob": "0.7", "macrel_amp": "True", "consensus": "1", "hemopi2_prob": "0.2", "safety_flag": "SAFE"},
            {"candidate_id": "unsafe", "macrel_prob": "0.1", "macrel_amp": "False", "consensus": "0", "hemopi2_prob": "0.8", "safety_flag": "FLAGGED"},
        ],
    )
    write_csv(
        master,
        [
            "candidate_id",
            "sequence",
            "hemopi3_svm_prob",
            "hemopi3_svm_pred",
            "high_hemolysis_risk",
            "toxinpred2_score",
            "toxinpred2_pred",
            "aggregation_risk",
            "agg_score",
            "solubility_pred",
            "synthesis_feasibility",
            "net_charge",
            "hydrophobicity",
        ],
        [
            {
                "candidate_id": "supported",
                "sequence": "AAAA",
                "hemopi3_svm_prob": "0.1",
                "hemopi3_svm_pred": "NON-HEMOLYTIC",
                "high_hemolysis_risk": "False",
                "toxinpred2_score": "0.1",
                "toxinpred2_pred": "Non-Toxin",
                "aggregation_risk": "LOW",
                "agg_score": "0.0",
                "solubility_pred": "GOOD",
                "synthesis_feasibility": "MODERATE",
                "net_charge": "4",
                "hydrophobicity": "0.1",
            },
            {
                "candidate_id": "unsafe",
                "sequence": "CCCC",
                "hemopi3_svm_prob": "0.7",
                "hemopi3_svm_pred": "HEMOLYTIC",
                "high_hemolysis_risk": "True",
                "toxinpred2_score": "0.8",
                "toxinpred2_pred": "Toxin",
                "aggregation_risk": "HIGH",
                "agg_score": "0.4",
                "solubility_pred": "MODERATE",
                "synthesis_feasibility": "DIFFICULT",
                "net_charge": "1",
                "hydrophobicity": "0.7",
            },
        ],
    )

    args = [
        "--top-candidates",
        str(top),
        "--homology",
        str(homology),
        "--consensus",
        str(consensus),
        "--master-candidates",
        str(master),
        "--output-root",
        str(out),
        "--run-id",
        "unit_orthogonal_gate_v2",
    ]
    assert main(args) == 0

    result_path = out / "unit_orthogonal_gate_v2/orthogonal_lead_validation.csv"
    rows = list(csv.DictReader(result_path.open()))
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["supported"]["priority_class"] == "PRIORITY_LEAD_CURRENT_SIGNALS"
    assert by_id["unsafe"]["priority_class"] == "HOLD_SAFETY_REVIEW"
    assert "hemopi2_flagged" in by_id["unsafe"]["blockers"]

    manifest = json.loads((out / "unit_orthogonal_gate_v2/manifest.json").read_text())
    assert manifest["candidate_count"] == 2
    assert manifest["priority_counts"]["HOLD_SAFETY_REVIEW"] == 1
    assert (out / "unit_orthogonal_gate_v2/input_candidate_snapshots.json").exists()

    with pytest.raises(FileExistsError):
        main(args)
