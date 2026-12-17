from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.build_counterfactual_audit_trail import main

FIELDS = [
    "run",
    "rank",
    "candidate_id",
    "biome",
    "length",
    "source_score",
    "original_score_v43",
    "reversed_score",
    "charge_neutralized_score",
    "hydrophobicity_disrupted_score",
    "helixbreaker_score",
    "terminal_trunc_score",
    "shuffled_n",
    "shuffled_mean",
    "shuffled_median",
    "shuffled_p95",
    "shuffled_max",
    "shuffled_pct_above_broad_0_41",
    "shuffled_pct_above_precision_0_50",
    "n_destructive_drop_ge_0_20",
    "counterfactual_verdict",
]


def write_input_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def sample_rows() -> list[dict[str, str]]:
    base = {
        "reversed_score": "0.10",
        "charge_neutralized_score": "0.20",
        "hydrophobicity_disrupted_score": "0.10",
        "helixbreaker_score": "0.20",
        "terminal_trunc_score": "0.30",
        "shuffled_n": "8",
        "shuffled_mean": "0.12",
        "shuffled_median": "0.12",
        "shuffled_max": "0.16",
        "shuffled_pct_above_broad_0_41": "0.0",
        "shuffled_pct_above_precision_0_50": "0.0",
        "n_destructive_drop_ge_0_20": "5",
    }
    return [
        {
            **base,
            "run": "final_decision_table_top5",
            "rank": "1",
            "candidate_id": "old_bad",
            "biome": "hot_springs",
            "length": "36",
            "source_score": "0.99",
            "original_score_v43": "0.93",
            "shuffled_p95": "0.84",
            "counterfactual_verdict": "FAIL_COMPOSITION_LIKE",
        },
        {
            **base,
            "run": "all332_top100_by_esm2_score",
            "rank": "42",
            "candidate_id": "new_good",
            "biome": "HotSprings",
            "length": "46",
            "source_score": "0.95",
            "original_score_v43": "0.94",
            "shuffled_p95": "0.16",
            "counterfactual_verdict": "PASS_COUNTERFACTUAL",
        },
    ]


def test_build_counterfactual_audit_is_append_only(tmp_path: Path) -> None:
    forensic_dir = tmp_path / "forensics"
    rows = sample_rows()
    write_input_csv(forensic_dir / "combined_counterfactual_summary.csv", rows)
    write_input_csv(forensic_dir / "counterfactual_pass_candidates.csv", [rows[1]])
    (forensic_dir / "manifest.json").write_text("{}\n")

    args = [
        "--forensic-dir",
        str(forensic_dir),
        "--audit-root",
        str(tmp_path / "audits"),
        "--ledger-path",
        str(tmp_path / "ledger/candidates_history.jsonl"),
        "--ranking-dir",
        str(tmp_path / "ranking"),
        "--audit-id",
        "20260505T000000Z_candidate_rebuild_v1",
    ]
    assert main(args) == 0

    ledger_lines = (tmp_path / "ledger/candidates_history.jsonl").read_text().strip().splitlines()
    assert len(ledger_lines) == 2
    ledger_events = [json.loads(line) for line in ledger_lines]
    assert {e["event_type"] for e in ledger_events} == {
        "legacy_candidate_deprecated",
        "candidate_promoted_to_ranking_v4_pool",
    }

    with (tmp_path / "ranking/top_candidates_v1.csv").open(newline="") as f:
        ranked = list(csv.DictReader(f))
    assert [r["candidate_id"] for r in ranked] == ["new_good"]

    with pytest.raises(FileExistsError):
        main(args)


def test_build_counterfactual_audit_can_append_new_ranking_version(tmp_path: Path) -> None:
    forensic_dir = tmp_path / "forensics"
    rows = sample_rows()
    write_input_csv(forensic_dir / "combined_counterfactual_summary.csv", rows)
    write_input_csv(forensic_dir / "counterfactual_pass_candidates.csv", [rows[1]])
    (forensic_dir / "manifest.json").write_text("{}\n")

    base_args = [
        "--forensic-dir",
        str(forensic_dir),
        "--audit-root",
        str(tmp_path / "audits"),
        "--ledger-path",
        str(tmp_path / "ledger/candidates_history.jsonl"),
        "--ranking-dir",
        str(tmp_path / "ranking"),
    ]
    assert main(base_args + ["--audit-id", "20260505T000000Z_candidate_rebuild_v1"]) == 0
    assert main(
        base_args
        + [
            "--audit-id",
            "20260505T010000Z_candidate_rebuild_v2",
            "--ranking-version",
            "v2",
        ]
    ) == 0

    assert (tmp_path / "ranking/top_candidates_v1.csv").exists()
    assert (tmp_path / "ranking/top_candidates_v2.csv").exists()
    changelog = (tmp_path / "ranking/CHANGELOG.md").read_text()
    assert "20260505T000000Z_candidate_rebuild_v1" in changelog
    assert "20260505T010000Z_candidate_rebuild_v2" in changelog


def test_build_counterfactual_audit_uses_manifest_source_run_fallback(tmp_path: Path) -> None:
    forensic_dir = tmp_path / "forensics"
    rows = sample_rows()
    for row in rows:
        row.pop("run")
    write_input_csv(forensic_dir / "combined_counterfactual_summary.csv", rows)
    write_input_csv(forensic_dir / "counterfactual_pass_candidates.csv", [rows[1]])
    (forensic_dir / "manifest.json").write_text(
        json.dumps({"candidate_counterfactuals": {"source_run": "master_all_biomes_universe_v4"}})
        + "\n"
    )

    assert (
        main(
            [
                "--forensic-dir",
                str(forensic_dir),
                "--audit-root",
                str(tmp_path / "audits"),
                "--ledger-path",
                str(tmp_path / "ledger/candidates_history.jsonl"),
                "--ranking-dir",
                str(tmp_path / "ranking"),
                "--audit-id",
                "20260505T020000Z_master_all_biomes_v4",
            ]
        )
        == 0
    )

    with (tmp_path / "ranking/top_candidates_v1.csv").open(newline="") as f:
        ranked = list(csv.DictReader(f))
    assert ranked[0]["source_run"] == "master_all_biomes_universe_v4"

    report = (tmp_path / "audits/20260505T020000Z_master_all_biomes_v4/AUDIT_REPORT.md").read_text()
    assert "`master_all_biomes_universe_v4`: 2 candidates" in report
