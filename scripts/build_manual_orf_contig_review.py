#!/usr/bin/env python3
"""Build a local manual ORF/contig review for lead #5/#6.

This append-only gate uses only local review-packet metadata. It deliberately
does not submit candidate sequences to external services and does not infer
missing nucleotide context beyond the available smORF headers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]

DEFAULT_LOCAL_REVIEW_PACKET = (
    PROJECT
    / "results/local_review_packets/20260506T214500Z_local_review_packet_v1/local_review_packet_v1.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "results/manual_orf_contig_review"
DEFAULT_LEAD_RANKS = ["5", "6"]


def utc_run_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_manual_orf_contig_review_v1"


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = -1.0) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def split_flags(*values: str) -> list[str]:
    flags: list[str] = []
    for value in values:
        for part in str(value).split(";"):
            part = part.strip()
            if part and part not in flags:
                flags.append(part)
    return flags


def coding_nt(row: dict[str, str]) -> int | str:
    start = as_int(row.get("orf_start_nt"))
    end = as_int(row.get("orf_end_nt"))
    if start < 0 or end < 0:
        return ""
    return abs(end - start) + 1


def coding_nt_status(row: dict[str, str]) -> str:
    span = coding_nt(row)
    length_aa = as_int(row.get("length"))
    if span == "" or length_aa < 0:
        return "CODING_SPAN_UNKNOWN_LOCAL_REVIEW"
    expected = length_aa * 3
    if span == expected:
        return "CODING_SPAN_MATCHES_PEPTIDE_LENGTH"
    return f"CODING_SPAN_MISMATCH_REVIEW_expected_{expected}_observed_{span}"


def review_blockers(row: dict[str, str]) -> list[str]:
    flags = split_flags(
        row.get("orf_boundary_flags", ""),
        row.get("contig_context_flags", ""),
        row.get("remaining_manual_review_flags", ""),
    )
    blockers: list[str] = []
    if row.get("orf_header_status") != "ORF_METADATA_FOUND_LOCAL_FASTA":
        blockers.append("NO_COMPLETE_LOCAL_ORF_METADATA_BLOCK")
    if any(flag.startswith("PARTIAL_ORF_") for flag in flags):
        blockers.append("PARTIAL_ORF_BOUNDARY_BLOCK")
    if any(flag.startswith("ORF_NEAR_CONTIG_") for flag in flags):
        blockers.append("ORF_TOUCHES_CONTIG_BOUNDARY_BLOCK")
    if "LOW_CONTIG_COVERAGE_REVIEW" in flags:
        blockers.append("LOW_CONTIG_COVERAGE_BLOCK")
    if "SHORT_CONTIG_CONTEXT_REVIEW" in flags:
        blockers.append("SHORT_CONTIG_CONTEXT_BLOCK")
    if any(flag.startswith("NON_ATG_START_") for flag in flags):
        blockers.append("NON_ATG_START_REVIEW")
    if coding_nt_status(row).startswith("CODING_SPAN_MISMATCH"):
        blockers.append("CODING_SPAN_MISMATCH_BLOCK")
    if row.get("packet_track") == "SECONDARY_DEVELOPABILITY_REVIEW":
        blockers.append("SECONDARY_DEVELOPABILITY_REVIEW_NOT_PRIMARY")
    return blockers


def manual_class(row: dict[str, str], blockers: list[str]) -> str:
    if not blockers:
        return "MANUAL_ORF_CONTIG_REVIEW_PASS_NOT_WETLAB_READY"
    if row.get("packet_track") == "PRIMARY_LOCAL_REVIEW_CANDIDATE":
        return "MANUAL_ORF_CONTIG_BLOCK_PRIMARY"
    if row.get("packet_track") == "SECONDARY_DEVELOPABILITY_REVIEW":
        return "MANUAL_ORF_CONTIG_BLOCK_SECONDARY"
    return "MANUAL_ORF_CONTIG_BLOCK"


def assay_packet_decision(row: dict[str, str], cls: str) -> str:
    if cls == "MANUAL_ORF_CONTIG_REVIEW_PASS_NOT_WETLAB_READY":
        return "MAY_PREPARE_MANUAL_ASSAY_DESIGN_DRAFT_STILL_NOT_WETLAB_READY"
    if row.get("packet_track") == "PRIMARY_LOCAL_REVIEW_CANDIDATE":
        return "NO_ASSAY_PACKET_LOCAL_ORF_CONTIG_BLOCK_PRIMARY"
    return "NO_ASSAY_PACKET_LOCAL_ORF_CONTIG_BLOCK_SECONDARY"


def closure_call(rows: list[dict[str, Any]]) -> str:
    if any(row["assay_packet_decision"].startswith("MAY_PREPARE") for row in rows):
        return "LOCAL_FUNNEL_OPEN_MANUAL_ASSAY_DRAFT_ONLY"
    return "LOCAL_FUNNEL_COMPLETE_ZERO_WETLAB_READY"


def review_note(row: dict[str, str], blockers: list[str]) -> str:
    observed = [
        f"lead_rank={row.get('lead_rank')}",
        f"packet_track={row.get('packet_track')}",
        f"orf={row.get('orf_start_nt')}..{row.get('orf_end_nt')} strand={row.get('orf_strand')}",
        f"partial={row.get('orf_partial')}",
        f"start_type={row.get('orf_start_type')}",
        f"contig_length_nt={row.get('contig_length_nt')}",
        f"contig_coverage={row.get('contig_coverage')}",
    ]
    if blockers:
        return "Local metadata is insufficient for assay promotion: " + ", ".join(observed)
    return "Local metadata has no ORF/contig blocker, but wetlab readiness still requires manual assay design and laboratory validation."


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    lead_ranks = {str(rank) for rank in args.lead_ranks}
    source_rows = [row for row in read_csv(args.local_review_packet) if str(row.get("lead_rank", "")) in lead_ranks]
    if len(source_rows) != len(lead_ranks):
        found = sorted({row.get("lead_rank", "") for row in source_rows})
        raise ValueError(f"Expected lead ranks {sorted(lead_ranks)}, found {found}")

    rows: list[dict[str, Any]] = []
    for source in sorted(source_rows, key=lambda row: as_int(row.get("lead_rank"), default=999999)):
        blockers = review_blockers(source)
        cls = manual_class(source, blockers)
        rows.append(
            {
                "manual_review_rank": 0,
                "manual_orf_contig_class": cls,
                "assay_packet_decision": assay_packet_decision(source, cls),
                "wetlab_status": "NOT_WETLAB_READY",
                "candidate_id": source.get("candidate_id", ""),
                "packet_rank": source.get("packet_rank", ""),
                "lead_rank": source.get("lead_rank", ""),
                "packet_track": source.get("packet_track", ""),
                "biome": source.get("biome", ""),
                "sequence": source.get("sequence", ""),
                "length_aa": source.get("length", ""),
                "external_sequence_submission": "FALSE",
                "orf_header_status": source.get("orf_header_status", ""),
                "orf_metadata_source_file": source.get("orf_metadata_source_file", ""),
                "orf_metadata_line": source.get("orf_metadata_line", ""),
                "orf_start_nt": source.get("orf_start_nt", ""),
                "orf_end_nt": source.get("orf_end_nt", ""),
                "orf_strand": source.get("orf_strand", ""),
                "orf_partial": source.get("orf_partial", ""),
                "orf_start_type": source.get("orf_start_type", ""),
                "orf_rbs_motif": source.get("orf_rbs_motif", ""),
                "orf_rbs_spacer": source.get("orf_rbs_spacer", ""),
                "orf_gc_cont": source.get("orf_gc_cont", ""),
                "coding_nt_observed": coding_nt(source),
                "coding_nt_status": coding_nt_status(source),
                "contig_length_nt": source.get("contig_length_nt", ""),
                "contig_coverage": source.get("contig_coverage", ""),
                "contig_context_flags": source.get("contig_context_flags", ""),
                "orf_boundary_flags": source.get("orf_boundary_flags", ""),
                "hemopi2_pred": source.get("hemopi2_pred", ""),
                "hemopi3_svm_aac_v2_pred": source.get("hemopi3_svm_aac_v2_pred", ""),
                "hepad_vote_call": source.get("hepad_vote_call", ""),
                "local_developability_call": source.get("local_developability_call", ""),
                "aggregation_risk": source.get("aggregation_risk", ""),
                "solubility_pred": source.get("solubility_pred", ""),
                "synthesis_feasibility": source.get("synthesis_feasibility", ""),
                "counterfactual_margin": source.get("counterfactual_margin", ""),
                "orthogonal_amp_support": source.get("orthogonal_amp_support", ""),
                "homology_status": source.get("homology_status", ""),
                "source_occurrence_rows": source.get("source_occurrence_rows", ""),
                "source_file_count_local": source.get("source_file_count_local", ""),
                "review_blockers": ";".join(blockers) if blockers else "NO_LOCAL_ORF_CONTIG_BLOCKERS",
                "remaining_manual_review_flags": source.get("remaining_manual_review_flags", ""),
                "manual_review_note": review_note(source, blockers),
            }
        )
    for index, row in enumerate(rows, start=1):
        row["manual_review_rank"] = index
    return rows


def write_report(path: Path, run_id: str, rows: list[dict[str, Any]], final_call: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {path}")
    class_counts = Counter(str(row["manual_orf_contig_class"]) for row in rows)
    lines = [
        "# Manual ORF/Contig Review v1",
        "",
        f"- Run ID: `{run_id}`",
        "- Scope: lead #5 and #6 from the local review packet.",
        "- External sequence submission: `FALSE`.",
        "- Input evidence: local smORF-header metadata and local review-packet provenance only.",
        f"- Closure call: `{final_call}`.",
        "",
        "## Summary",
        "",
    ]
    for key, count in sorted(class_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.extend(["", "## Candidate Decisions", ""])
    for row in rows:
        lines.append(
            "- Lead #{lead_rank} `{candidate_id}`: `{manual_orf_contig_class}`; "
            "assay=`{assay_packet_decision}`, wetlab=`{wetlab_status}`, "
            "ORF=`{orf_start_nt}..{orf_end_nt}` strand=`{orf_strand}`, "
            "partial=`{orf_partial}`, start=`{orf_start_type}`, "
            "contig=`{contig_length_nt} nt` cov=`{contig_coverage}`, "
            "blockers=`{review_blockers}`".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Lead #5 remains the best internal review track, but the local ORF/contig metadata does not support promotion into an assay-ready packet.",
            "- Lead #6 remains secondary and is also blocked by ORF/contig context plus developability review.",
            "- This closes the local computational/review funnel as `0 wetlab-ready` unless new wetlab, assembly, read-mapping, or manually recovered contig evidence is added append-only.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or utc_run_id()
    out_dir = args.output_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing manual review directory: {out_dir}")

    rows = build_rows(args)
    final_call = closure_call(rows)
    csv_path = out_dir / "manual_orf_contig_review_v1.csv"
    report_path = out_dir / "MANUAL_ORF_CONTIG_REVIEW_V1.md"
    manifest_path = out_dir / "manifest.json"

    for row in rows:
        row["local_funnel_closure_call"] = final_call

    write_csv(csv_path, rows, list(rows[0].keys()) if rows else [])
    manifest = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "external_sequence_submission": False,
        "candidate_count": len(rows),
        "lead_ranks_reviewed": [str(rank) for rank in args.lead_ranks],
        "manual_orf_contig_class_counts": dict(
            sorted(Counter(row["manual_orf_contig_class"] for row in rows).items())
        ),
        "assay_packet_decision_counts": dict(sorted(Counter(row["assay_packet_decision"] for row in rows).items())),
        "wetlab_status_counts": dict(sorted(Counter(row["wetlab_status"] for row in rows).items())),
        "local_funnel_closure_call": final_call,
        "inputs_sha256": {display_path(args.local_review_packet): sha256_file(args.local_review_packet)},
        "outputs": [display_path(report_path), display_path(csv_path), display_path(manifest_path)],
        "method": {
            "scope": "Local manual ORF/contig metadata review for lead #5/#6.",
            "no_external_sequence_submission": True,
            "promotion_policy": "No candidate is wetlab-ready unless ORF/contig blockers are resolved with new append-only evidence.",
            "local_evidence_limit": "No full nucleotide contig sequence was required or submitted; decisions use existing local smORF metadata.",
        },
    }
    write_report(report_path, run_id, rows, final_call)
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-review-packet", type=Path, default=DEFAULT_LOCAL_REVIEW_PACKET)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--lead-ranks", nargs="*", default=DEFAULT_LEAD_RANKS)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(
        "OK: manual ORF/contig review "
        f"{manifest['run_id']} classes={manifest['manual_orf_contig_class_counts']} "
        f"closure={manifest['local_funnel_closure_call']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
