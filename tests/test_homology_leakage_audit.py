from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.homology_leakage_audit import main, ungapped_best_hit


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{rid}\n{seq}\n" for rid, seq in records))


def test_ungapped_best_hit_tracks_shifted_full_candidate() -> None:
    identity, candidate_coverage, ref_coverage, matches, aligned = ungapped_best_hit(
        "KKLLRR",
        "MMAAKKLLRRGG",
    )
    assert identity == 1.0
    assert candidate_coverage == 1.0
    assert ref_coverage == pytest.approx(0.5)
    assert matches == 6
    assert aligned == 6


def test_homology_audit_flags_training_leakage_and_missing_external_refs(tmp_path: Path) -> None:
    top = tmp_path / "top.csv"
    review = tmp_path / "review.csv"
    candidates = tmp_path / "candidates.csv"
    refs = tmp_path / "refs"
    output = tmp_path / "out"

    fields = ["candidate_id", "biome", "length", "counterfactual_verdict", "original_score_v43"]
    write_csv(
        top,
        fields,
        [
            {
                "candidate_id": "cand_train",
                "biome": "test",
                "length": "6",
                "counterfactual_verdict": "PASS_COUNTERFACTUAL",
                "original_score_v43": "0.9",
            }
        ],
    )
    write_csv(
        review,
        fields,
        [
            {
                "candidate_id": "cand_novel",
                "biome": "test",
                "length": "8",
                "counterfactual_verdict": "REVIEW_PARTIAL",
                "original_score_v43": "0.7",
            }
        ],
    )
    write_csv(
        candidates,
        ["candidate_id", "sequence"],
        [
            {"candidate_id": "cand_train", "sequence": "KKLLRR"},
            {"candidate_id": "cand_novel", "sequence": "ACDEFGHI"},
        ],
    )

    write_fasta(refs / "train.fasta", [("train_exact", "AAAKKLLRRTTT")])
    write_fasta(refs / "apd3.fasta", [("known_other", "VVVVVVVV")])

    from scripts import homology_leakage_audit as audit

    old_refs = audit.DEFAULT_REFERENCE_PATHS
    old_missing = audit.EXPECTED_EXTERNAL_REFS
    audit.DEFAULT_REFERENCE_PATHS = [
        ("training_v4_3_train", refs / "train.fasta"),
        ("apd3", refs / "apd3.fasta"),
    ]
    audit.EXPECTED_EXTERNAL_REFS = ["dbAMP", "CAMP"]
    try:
        assert (
            main(
                [
                    "--top-candidates",
                    str(top),
                    "--review-candidates",
                    str(review),
                    "--candidate-sequences",
                    str(candidates),
                    "--output-root",
                    str(output),
                    "--run-id",
                    "unit_homology_gate_v2",
                ]
            )
            == 0
        )
    finally:
        audit.DEFAULT_REFERENCE_PATHS = old_refs
        audit.EXPECTED_EXTERNAL_REFS = old_missing

    with (output / "unit_homology_gate_v2/candidate_homology_leakage.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["cand_train"]["homology_status"] == "TRAINING_LEAKAGE_BLOCK"
    assert by_id["cand_novel"]["homology_status"] == "NOVEL_BY_CURRENT_REFS"

    manifest = json.loads((output / "unit_homology_gate_v2/manifest.json").read_text())
    assert manifest["reference_databases"]["dbAMP"]["status"] == "not_available_in_local_repo"
    assert manifest["homology_status_counts"]["TRAINING_LEAKAGE_BLOCK"] == 1

    with pytest.raises(FileExistsError):
        main(
            [
                "--top-candidates",
                str(top),
                "--review-candidates",
                str(review),
                "--candidate-sequences",
                str(candidates),
                "--output-root",
                str(output),
                "--run-id",
                "unit_homology_gate_v2",
            ]
        )
