from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.complete_tier_a_developability import main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_tier_a_developability_completion_is_append_only(tmp_path: Path) -> None:
    tier_a = tmp_path / "tier_a.csv"
    out = tmp_path / "out"
    fields = [
        "lead_rank",
        "candidate_id",
        "tier",
        "biome",
        "sequence",
        "original_score_v43",
        "shuffled_p95",
        "macrel_prob",
        "hemopi2_prob",
        "safety_status",
        "blockers",
    ]
    write_csv(
        tier_a,
        fields,
        [
            {
                "lead_rank": "1",
                "candidate_id": "soluble",
                "tier": "TIER_A_REVIEW",
                "biome": "test",
                "sequence": "KKRSGDTSK",
                "original_score_v43": "0.9",
                "shuffled_p95": "0.1",
                "macrel_prob": "0.7",
                "hemopi2_prob": "0.2",
                "safety_status": "SAFETY_PASS_CURRENT_SIGNALS",
                "blockers": "",
            },
            {
                "lead_rank": "2",
                "candidate_id": "hydrophobic",
                "tier": "TIER_A_REVIEW",
                "biome": "test",
                "sequence": "LLLLLVVVVVFFFFF",
                "original_score_v43": "0.8",
                "shuffled_p95": "0.2",
                "macrel_prob": "0.8",
                "hemopi2_prob": "0.8",
                "safety_status": "SAFETY_REVIEW_BLOCK",
                "blockers": "hemopi2_flagged",
            },
        ],
    )
    args = [
        "--tier-a-candidates",
        str(tier_a),
        "--output-root",
        str(out),
        "--run-id",
        "unit_developability",
    ]
    assert main(args) == 0
    rows = list(csv.DictReader((out / "unit_developability/tier_a_developability_completion.csv").open()))
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["soluble"]["local_developability_call"] == "LOCAL_DEVELOPABILITY_PASS"
    assert by_id["hydrophobic"]["local_developability_call"] == "LOCAL_DEVELOPABILITY_REVIEW"

    manifest = json.loads((out / "unit_developability/manifest.json").read_text())
    assert manifest["candidate_count"] == 2
    assert manifest["local_developability_call_counts"]["LOCAL_DEVELOPABILITY_REVIEW"] == 1

    with pytest.raises(FileExistsError):
        main(args)
