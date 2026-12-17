from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.build_manual_orf_contig_review import build, parse_args


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_manual_orf_contig_review_blocks_leads_with_boundary_context(tmp_path: Path) -> None:
    packet = tmp_path / "packet.csv"
    out = tmp_path / "out"
    fields = [
        "packet_rank",
        "packet_track",
        "candidate_id",
        "lead_rank",
        "biome",
        "sequence",
        "length",
        "orf_header_status",
        "orf_metadata_source_file",
        "orf_metadata_line",
        "orf_start_nt",
        "orf_end_nt",
        "orf_strand",
        "orf_partial",
        "orf_start_type",
        "orf_rbs_motif",
        "orf_rbs_spacer",
        "orf_gc_cont",
        "contig_length_nt",
        "contig_coverage",
        "contig_context_flags",
        "orf_boundary_flags",
        "hemopi2_pred",
        "hemopi3_svm_aac_v2_pred",
        "hepad_vote_call",
        "local_developability_call",
        "aggregation_risk",
        "solubility_pred",
        "synthesis_feasibility",
        "counterfactual_margin",
        "orthogonal_amp_support",
        "homology_status",
        "source_occurrence_rows",
        "source_file_count_local",
        "remaining_manual_review_flags",
    ]
    write_csv(
        packet,
        fields,
        [
            {
                "packet_rank": "1",
                "packet_track": "PRIMARY_LOCAL_REVIEW_CANDIDATE",
                "candidate_id": "lead5",
                "lead_rank": "5",
                "biome": "hot",
                "sequence": "M" * 43,
                "length": "43",
                "orf_header_status": "ORF_METADATA_FOUND_LOCAL_FASTA",
                "orf_metadata_source_file": "runs/a/staging/smorfs.fasta",
                "orf_metadata_line": "10",
                "orf_start_nt": "2",
                "orf_end_nt": "130",
                "orf_strand": "-1",
                "orf_partial": "10",
                "orf_start_type": "TTG",
                "orf_rbs_motif": "AGGAGG",
                "orf_rbs_spacer": "3-4bp",
                "orf_gc_cont": "0.620",
                "contig_length_nt": "669",
                "contig_coverage": "1.4",
                "contig_context_flags": "LOW_CONTIG_COVERAGE_REVIEW;SHORT_CONTIG_CONTEXT_REVIEW",
                "orf_boundary_flags": "PARTIAL_ORF_10_REVIEW;NON_ATG_START_TTG_REVIEW;ORF_NEAR_CONTIG_START_REVIEW",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "hemopi3_svm_aac_v2_pred": "HEMOLYTIC",
                "hepad_vote_call": "HEPAD_NON_HEMOLYTIC_BY_MAJORITY",
                "local_developability_call": "LOCAL_DEVELOPABILITY_PASS",
                "aggregation_risk": "LOW",
                "solubility_pred": "MODERATE",
                "synthesis_feasibility": "MODERATE",
                "counterfactual_margin": "0.2",
                "orthogonal_amp_support": "AMP_SUPPORT_PRESENT",
                "homology_status": "NOVEL_BY_CURRENT_REFS",
                "source_occurrence_rows": "7",
                "source_file_count_local": "7",
                "remaining_manual_review_flags": "HEMOPI3_DISCORDANT_REVIEW",
            },
            {
                "packet_rank": "2",
                "packet_track": "SECONDARY_DEVELOPABILITY_REVIEW",
                "candidate_id": "lead6",
                "lead_rank": "6",
                "biome": "hot",
                "sequence": "A" * 39,
                "length": "39",
                "orf_header_status": "ORF_METADATA_FOUND_LOCAL_FASTA",
                "orf_metadata_source_file": "runs/b/staging/smorfs.fasta",
                "orf_metadata_line": "20",
                "orf_start_nt": "1",
                "orf_end_nt": "117",
                "orf_strand": "-1",
                "orf_partial": "10",
                "orf_start_type": "ATG",
                "orf_rbs_motif": "GGAG",
                "orf_rbs_spacer": "5-10bp",
                "orf_gc_cont": "0.598",
                "contig_length_nt": "519",
                "contig_coverage": "1.2",
                "contig_context_flags": "LOW_CONTIG_COVERAGE_REVIEW;SHORT_CONTIG_CONTEXT_REVIEW",
                "orf_boundary_flags": "PARTIAL_ORF_10_REVIEW;ORF_NEAR_CONTIG_START_REVIEW",
                "hemopi2_pred": "NON-HEMOLYTIC",
                "hemopi3_svm_aac_v2_pred": "HEMOLYTIC",
                "hepad_vote_call": "HEPAD_NON_HEMOLYTIC_BY_MAJORITY",
                "local_developability_call": "LOCAL_DEVELOPABILITY_REVIEW",
                "aggregation_risk": "MODERATE",
                "solubility_pred": "MODERATE",
                "synthesis_feasibility": "MODERATE",
                "counterfactual_margin": "0.1",
                "orthogonal_amp_support": "AMP_SUPPORT_PRESENT",
                "homology_status": "NOVEL_BY_CURRENT_REFS",
                "source_occurrence_rows": "7",
                "source_file_count_local": "7",
                "remaining_manual_review_flags": "LOW_CATIONICITY_REVIEW",
            },
        ],
    )

    args = parse_args(
        [
            "--local-review-packet",
            str(packet),
            "--output-root",
            str(out),
            "--run-id",
            "unit_manual_orf",
        ]
    )
    manifest = build(args)

    assert manifest["external_sequence_submission"] is False
    assert manifest["local_funnel_closure_call"] == "LOCAL_FUNNEL_COMPLETE_ZERO_WETLAB_READY"
    assert manifest["manual_orf_contig_class_counts"] == {
        "MANUAL_ORF_CONTIG_BLOCK_PRIMARY": 1,
        "MANUAL_ORF_CONTIG_BLOCK_SECONDARY": 1,
    }
    rows = list(csv.DictReader((out / "unit_manual_orf/manual_orf_contig_review_v1.csv").open()))
    assert rows[0]["candidate_id"] == "lead5"
    assert rows[0]["coding_nt_status"] == "CODING_SPAN_MATCHES_PEPTIDE_LENGTH"
    assert rows[0]["assay_packet_decision"] == "NO_ASSAY_PACKET_LOCAL_ORF_CONTIG_BLOCK_PRIMARY"
    assert "PARTIAL_ORF_BOUNDARY_BLOCK" in rows[0]["review_blockers"]
    assert rows[1]["manual_orf_contig_class"] == "MANUAL_ORF_CONTIG_BLOCK_SECONDARY"
    assert json.loads((out / "unit_manual_orf/manifest.json").read_text())["method"][
        "no_external_sequence_submission"
    ]

    with pytest.raises(FileExistsError):
        build(args)
