from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.build_hemolysis_consensus_policy import build, parse_args


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_hemolysis_consensus_keeps_discordant_candidates_in_expanded_review(tmp_path: Path) -> None:
    safety = tmp_path / "safety.csv"
    hemo = tmp_path / "hemo.csv"
    safe_review = tmp_path / "safe_review.csv"
    out = tmp_path / "out"

    write_csv(
        safety,
        [
            "lead_rank",
            "candidate_id",
            "biome",
            "sequence",
            "length_aa",
            "hemopi2_prob",
            "hemopi2_pred",
            "toxinpred3_pred",
            "safety_flag",
        ],
        [
            {
                "lead_rank": "1",
                "candidate_id": "strict",
                "biome": "cold",
                "sequence": "KKRAGLVAA",
                "length_aa": "9",
                "hemopi2_prob": "0.1",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "toxinpred3_pred": "Non-Toxin",
                "safety_flag": "SAFE",
            },
            {
                "lead_rank": "2",
                "candidate_id": "discordant",
                "biome": "hot",
                "sequence": "MGSGSAKTSGEKRD",
                "length_aa": "14",
                "hemopi2_prob": "0.2",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "toxinpred3_pred": "Non-Toxin",
                "safety_flag": "SAFE",
            },
            {
                "lead_rank": "3",
                "candidate_id": "blocked",
                "biome": "hot",
                "sequence": "MRRR",
                "length_aa": "4",
                "hemopi2_prob": "0.8",
                "hemopi2_pred": "HEMOLYTIC",
                "toxinpred3_pred": "Non-Toxin",
                "safety_flag": "FLAGGED",
            },
        ],
    )
    write_csv(
        hemo,
        [
            "lead_rank",
            "candidate_id",
            "biome",
            "sequence",
            "hemopi2_prob",
            "hemopi2_pred",
            "hemopi3_svm_aac_v2_prob",
            "hemopi3_svm_aac_v2_pred",
            "final_safety_flag",
        ],
        [
            {
                "lead_rank": "1",
                "candidate_id": "strict",
                "biome": "cold",
                "sequence": "KKRAGLVAA",
                "hemopi2_prob": "0.1",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "hemopi3_svm_aac_v2_prob": "0.1",
                "hemopi3_svm_aac_v2_pred": "NON-HEMOLYTIC",
                "final_safety_flag": "SAFE",
            },
            {
                "lead_rank": "2",
                "candidate_id": "discordant",
                "biome": "hot",
                "sequence": "MGSGSAKTSGEKRD",
                "hemopi2_prob": "0.2",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "hemopi3_svm_aac_v2_prob": "0.8",
                "hemopi3_svm_aac_v2_pred": "HEMOLYTIC",
                "final_safety_flag": "SAFE",
            },
            {
                "lead_rank": "3",
                "candidate_id": "blocked",
                "biome": "hot",
                "sequence": "MRRR",
                "hemopi2_prob": "0.8",
                "hemopi2_pred": "HEMOLYTIC",
                "hemopi3_svm_aac_v2_prob": "0.9",
                "hemopi3_svm_aac_v2_pred": "HEMOLYTIC",
                "final_safety_flag": "FLAGGED",
            },
        ],
    )
    write_csv(
        safe_review,
        ["candidate_id", "final_review_class", "manual_review_flags"],
        [
            {"candidate_id": "strict", "final_review_class": "PRIORITY_1_REVIEW_PACKET", "manual_review_flags": ""},
            {
                "candidate_id": "discordant",
                "final_review_class": "PRIORITY_2_HEMOLYSIS_DISCORDANCE_REVIEW",
                "manual_review_flags": "HEMOPI3_DISCORDANT_REVIEW",
            },
        ],
    )

    args = parse_args(
        [
            "--safety-recheck",
            str(safety),
            "--hemolysis-comparison",
            str(hemo),
            "--safe-priority-review",
            str(safe_review),
            "--output-root",
            str(out),
            "--run-id",
            "unit_hemolysis_consensus",
        ]
    )
    manifest = build(args)
    assert manifest["review_pool_counts"] == {
        "EXPANDED_REVIEW_PACKET": 1,
        "SAFETY_HOLD": 1,
        "STRICT_REVIEW_PACKET": 1,
    }

    rows = list(csv.DictReader((out / "unit_hemolysis_consensus/tier_a_hemolysis_consensus_policy.csv").open()))
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["strict"]["review_pool"] == "STRICT_REVIEW_PACKET"
    assert by_id["discordant"]["review_pool"] == "EXPANDED_REVIEW_PACKET"
    assert by_id["blocked"]["review_pool"] == "SAFETY_HOLD"
    expanded_fasta = (out / "unit_hemolysis_consensus/expanded_review_packet_sequences.fasta").read_text()
    assert ">strict" in expanded_fasta
    assert ">discordant" in expanded_fasta
    assert ">blocked" not in expanded_fasta
    assert json.loads((out / "unit_hemolysis_consensus/manifest.json").read_text())["run_id"] == (
        "unit_hemolysis_consensus"
    )

    with pytest.raises(FileExistsError):
        build(args)
