from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.build_tiered_lead_queue import main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_tiered_lead_queue_prioritizes_support_and_preserves_append_only(tmp_path: Path) -> None:
    top = tmp_path / "top.csv"
    orthogonal = tmp_path / "orthogonal.csv"
    homology = tmp_path / "homology.csv"
    audit = tmp_path / "audit.csv"
    out = tmp_path / "out"

    write_csv(
        top,
        ["v4_rank", "candidate_id", "biome", "length", "original_score_v43", "shuffled_p95"],
        [
            {"v4_rank": "1", "candidate_id": "supported", "biome": "hot", "length": "20", "original_score_v43": "0.9", "shuffled_p95": "0.1"},
            {"v4_rank": "2", "candidate_id": "safe", "biome": "cold", "length": "21", "original_score_v43": "0.8", "shuffled_p95": "0.2"},
            {"v4_rank": "3", "candidate_id": "weak_homology", "biome": "cold", "length": "22", "original_score_v43": "0.95", "shuffled_p95": "0.1"},
        ],
    )
    write_csv(
        orthogonal,
        [
            "candidate_id",
            "sequence",
            "homology_status",
            "orthogonal_amp_support",
            "priority_class",
            "safety_status",
            "developability_status",
            "macrel_prob",
            "macrel_amp",
            "hemopi2_prob",
            "blockers",
        ],
        [
            {
                "candidate_id": "supported",
                "sequence": "AAAA",
                "homology_status": "NOVEL_BY_CURRENT_REFS",
                "orthogonal_amp_support": "AMP_SUPPORT_PRESENT",
                "priority_class": "ORTHOGONAL_SUPPORT_BUT_REVIEW_REQUIRED",
                "safety_status": "SAFETY_REVIEW_BLOCK",
                "developability_status": "DEVELOPABILITY_INCOMPLETE",
                "macrel_prob": "0.7",
                "macrel_amp": "True",
                "hemopi2_prob": "0.6",
                "blockers": "hemopi2_flagged",
            },
            {
                "candidate_id": "safe",
                "sequence": "CCCC",
                "homology_status": "NOVEL_BY_CURRENT_REFS",
                "orthogonal_amp_support": "NO_INDEPENDENT_AMP_SUPPORT",
                "priority_class": "HOLD_NO_ORTHOGONAL_AMP_SUPPORT",
                "safety_status": "SAFETY_PASS_CURRENT_SIGNALS",
                "developability_status": "DEVELOPABILITY_INCOMPLETE",
                "macrel_prob": "0.1",
                "macrel_amp": "False",
                "hemopi2_prob": "0.1",
                "blockers": "",
            },
            {
                "candidate_id": "weak_homology",
                "sequence": "DDDD",
                "homology_status": "WEAK_HOMOLOGY_NOTE",
                "orthogonal_amp_support": "AMP_SUPPORT_PRESENT",
                "priority_class": "ORTHOGONAL_SUPPORT_BUT_REVIEW_REQUIRED",
                "safety_status": "SAFETY_PASS_CURRENT_SIGNALS",
                "developability_status": "DEVELOPABILITY_PASS_CURRENT_SIGNALS",
                "macrel_prob": "0.8",
                "macrel_amp": "True",
                "hemopi2_prob": "0.1",
                "blockers": "",
            },
        ],
    )
    write_csv(
        homology,
        ["candidate_id", "homology_status", "sequence"],
        [
            {"candidate_id": "supported", "homology_status": "NOVEL_BY_CURRENT_REFS", "sequence": "AAAA"},
            {"candidate_id": "safe", "homology_status": "NOVEL_BY_CURRENT_REFS", "sequence": "CCCC"},
            {"candidate_id": "weak_homology", "homology_status": "WEAK_HOMOLOGY_NOTE", "sequence": "DDDD"},
        ],
    )
    write_csv(audit, ["candidate_id", "sequence"], [])

    args = [
        "--top-candidates",
        str(top),
        "--orthogonal",
        str(orthogonal),
        "--homology",
        str(homology),
        "--audit-inputs",
        str(audit),
        "--output-root",
        str(out),
        "--run-id",
        "unit_lead_queue",
    ]
    assert main(args) == 0

    rows = list(csv.DictReader((out / "unit_lead_queue/tiered_lead_queue.csv").open()))
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["supported"]["tier"] == "TIER_A_REVIEW"
    assert by_id["safe"]["tier"] == "TIER_B_SAFETY_PASS_REVIEW"
    assert by_id["weak_homology"]["tier"] == "TIER_D_HOMOLOGY_REVIEW"
    assert rows[0]["candidate_id"] == "supported"

    shortlist = list(csv.DictReader((out / "unit_lead_queue/provisional_data_completion_shortlist.csv").open()))
    assert [row["candidate_id"] for row in shortlist] == ["supported"]
    tier_a = list(csv.DictReader((out / "unit_lead_queue/tier_a_review_candidates.csv").open()))
    assert [row["candidate_id"] for row in tier_a] == ["supported"]
    assert ">supported|tier=TIER_A_REVIEW|rank=1|biome=hot" in (
        out / "unit_lead_queue/tier_a_review_sequences.fasta"
    ).read_text()

    manifest = json.loads((out / "unit_lead_queue/manifest.json").read_text())
    assert manifest["tier_counts"]["TIER_A_REVIEW"] == 1
    assert manifest["tier_counts"]["TIER_D_HOMOLOGY_REVIEW"] == 1

    with pytest.raises(FileExistsError):
        main(args)
