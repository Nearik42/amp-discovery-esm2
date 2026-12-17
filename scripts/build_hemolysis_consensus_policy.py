#!/usr/bin/env python3
"""Build an append-only hemolysis consensus policy artifact for Tier A."""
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

DEFAULT_SAFETY_RECHECK = (
    PROJECT
    / "results/safety_recheck/20260506T000500Z_tier_a_external_safety_recheck_hemopi2_pathfix_predaware/tier_a_safety_recheck_scored.csv"
)
DEFAULT_HEMOLYSIS_COMPARISON = (
    PROJECT
    / "results/hemolysis_tool_audit/20260506T001500Z_hemolysis_tool_resolution_v4_tier_a/tier_a_hemolysis_tool_comparison.csv"
)
DEFAULT_SAFE_PRIORITY_REVIEW = (
    PROJECT
    / "results/final_lead_review/20260506T014000Z_tier_a_safe_priority_review_v4/tier_a_safe_priority_review.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "results/hemolysis_consensus"


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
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
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index_by_candidate(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row.get("candidate_id", ""): row for row in rows if row.get("candidate_id")}


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite hemolysis consensus artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite hemolysis consensus artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_fasta(path: Path, rows: list[dict[str, Any]], label_key: str = "review_pool") -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite hemolysis consensus FASTA: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for row in rows:
        lines.append(
            ">{candidate_id}|lead_rank={lead_rank}|{label_key}={label}|biome={biome}".format(
                label_key=label_key,
                label=row.get(label_key, ""),
                **row,
            )
        )
        lines.append(str(row.get("sequence", "")))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def consensus_call(hemopi2_pred: str, hemopi3_pred: str, final_safety_flag: str) -> tuple[str, str, str]:
    if final_safety_flag == "FLAGGED" or hemopi2_pred == "HEMOLYTIC":
        return (
            "PRIMARY_HEMOPI2_BLOCKED",
            "SAFETY_HOLD",
            "hold_due_to_primary_hemopi2_hemolytic_call",
        )
    if hemopi2_pred == "NON-HEMOLYTIC" and hemopi3_pred == "NON-HEMOLYTIC":
        return (
            "H2_PRIMARY_SAFE_H3_SUPPORTS",
            "STRICT_REVIEW_PACKET",
            "manual_sequence_review_and_external_spot_checks",
        )
    if hemopi2_pred == "NON-HEMOLYTIC" and hemopi3_pred == "HEMOLYTIC":
        return (
            "H2_PRIMARY_SAFE_H3_DISCORDANT",
            "EXPANDED_REVIEW_PACKET",
            "external_hemolysis_consensus_spot_check_required",
        )
    return (
        "HEMOLYSIS_UNRESOLVED",
        "SAFETY_REVIEW_HOLD",
        "resolve_missing_or_unrecognized_hemolysis_predictions",
    )


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    safety_rows = read_csv(args.safety_recheck)
    hemo = index_by_candidate(read_csv(args.hemolysis_comparison))
    safe_review = index_by_candidate(read_csv(args.safe_priority_review))
    rows: list[dict[str, Any]] = []
    for safety in safety_rows:
        candidate_id = safety.get("candidate_id", "")
        hemo_row = hemo.get(candidate_id, {})
        review_row = safe_review.get(candidate_id, {})
        h2_pred = hemo_row.get("hemopi2_pred") or safety.get("hemopi2_pred", "")
        h3_pred = hemo_row.get("hemopi3_svm_aac_v2_pred", "")
        final_safety_flag = hemo_row.get("final_safety_flag") or safety.get("safety_flag", "")
        consensus, review_pool, next_action = consensus_call(h2_pred, h3_pred, final_safety_flag)
        rows.append(
            {
                "lead_rank": safety.get("lead_rank", ""),
                "candidate_id": candidate_id,
                "biome": safety.get("biome", ""),
                "sequence": safety.get("sequence", ""),
                "length": safety.get("length_aa", ""),
                "hemopi2_prob": hemo_row.get("hemopi2_prob") or safety.get("hemopi2_prob", ""),
                "hemopi2_pred": h2_pred,
                "hemopi3_svm_aac_v2_prob": hemo_row.get("hemopi3_svm_aac_v2_prob", ""),
                "hemopi3_svm_aac_v2_pred": h3_pred,
                "toxinpred3_pred": safety.get("toxinpred3_pred", ""),
                "primary_safety_flag": final_safety_flag,
                "hemolysis_consensus_call": consensus,
                "review_pool": review_pool,
                "previous_safe_priority_class": review_row.get("final_review_class", ""),
                "manual_review_flags": review_row.get("manual_review_flags", ""),
                "next_action": next_action,
            }
        )
    rows.sort(key=lambda row: (pool_order(str(row["review_pool"])), int(row["lead_rank"] or 999999)))
    return rows


def pool_order(pool: str) -> int:
    return {
        "STRICT_REVIEW_PACKET": 1,
        "EXPANDED_REVIEW_PACKET": 2,
        "SAFETY_REVIEW_HOLD": 8,
        "SAFETY_HOLD": 9,
    }.get(pool, 99)


def write_report(path: Path, run_id: str, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite hemolysis consensus report: {path}")
    pool_counts = Counter(str(row["review_pool"]) for row in rows)
    call_counts = Counter(str(row["hemolysis_consensus_call"]) for row in rows)
    strict = [row for row in rows if row["review_pool"] == "STRICT_REVIEW_PACKET"]
    expanded = [row for row in rows if row["review_pool"] == "EXPANDED_REVIEW_PACKET"]

    lines = [
        "# Tier A Hemolysis Consensus Policy",
        "",
        f"- Run ID: `{run_id}`",
        f"- Scope: {len(rows)} Tier A candidates.",
        "- Policy: HemoPI2 is the primary automated hemolysis gate; HemoPI3-SVM AAC v2 is a conservative comparator and discordance signal.",
        "- Interpretation: this artifact expands review triage; it does not promote any peptide to wetlab-ready status.",
        "",
        "## Summary",
        "",
    ]
    for key, count in sorted(pool_counts.items()):
        lines.append(f"- `{key}`: {count}")
    for key, count in sorted(call_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.extend(
        [
            "",
            "## Why HemoPI2 Is Primary Here",
            "",
            "- HemoPI2 is the newer Raghava/IIITD successor to HemoPI and models hemolytic peptide classification from experimentally measured HC50-style data.",
            "- It has a local PyPI/standalone route, so it is reproducible in our pipeline after the venv PATH fix.",
            "- HemoPI3 is older and our local canonical comparator is AAC-only. It is useful for conservative disagreement detection, but it is not strong enough to silently kill HemoPI2-safe candidates.",
            "",
            "## Review Pools",
            "",
            "### Strict review packet",
        ]
    )
    for row in strict:
        lines.append(
            "- #{lead_rank} `{candidate_id}`: HemoPI2={hemopi2_prob}/{hemopi2_pred}, "
            "HemoPI3={hemopi3_svm_aac_v2_prob}/{hemopi3_svm_aac_v2_pred}".format(**row)
        )
    lines.append("")
    lines.append("### Expanded review packet")
    for row in expanded:
        flags = row.get("manual_review_flags") or "none"
        lines.append(
            "- #{lead_rank} `{candidate_id}`: HemoPI2={hemopi2_prob}/{hemopi2_pred}, "
            "HemoPI3={hemopi3_svm_aac_v2_prob}/{hemopi3_svm_aac_v2_pred}, flags=`{flags}`".format(
                flags=flags,
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## External Spot-Check Recommendation",
            "",
            "- Run HAPPENN where sequence length is in or near its validated range, especially for HemoPI2-safe/HemoPI3-discordant candidates.",
            "- Add HemoNet/HemoDL/HEPAD only as documented consensus signals if they can be run reproducibly or manually snapshotted.",
            "- Do not collapse the pool back to two candidates until an independent hemolysis consensus supports that.",
            "",
            "## Sources",
            "",
            "- HemoPI2: https://www.nature.com/articles/s42003-025-07615-w",
            "- HemoPI/HemoPI-3: https://www.nature.com/articles/srep22843",
            "- HAPPENN: https://www.nature.com/articles/s41598-020-67701-3",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_tier_a_hemolysis_consensus_policy"
    out_dir = args.output_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing hemolysis consensus directory: {out_dir}")

    rows = build_rows(args)
    strict_rows = [row for row in rows if row["review_pool"] == "STRICT_REVIEW_PACKET"]
    expanded_rows = [row for row in rows if row["review_pool"] == "EXPANDED_REVIEW_PACKET"]
    review_rows = strict_rows + expanded_rows

    all_csv = out_dir / "tier_a_hemolysis_consensus_policy.csv"
    review_csv = out_dir / "hemopi2_safe_expanded_review_packet.csv"
    strict_fasta = out_dir / "strict_review_packet_sequences.fasta"
    expanded_fasta = out_dir / "expanded_review_packet_sequences.fasta"
    report = out_dir / "TIER_A_HEMOLYSIS_CONSENSUS_POLICY.md"
    manifest_path = out_dir / "manifest.json"

    write_csv(all_csv, rows, list(rows[0].keys()) if rows else [])
    write_csv(review_csv, review_rows, list(rows[0].keys()) if rows else [])
    write_fasta(strict_fasta, strict_rows)
    write_fasta(expanded_fasta, review_rows)

    manifest = {
        "run_id": run_id,
        "generated_utc": utc_now().isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "inputs_sha256": {
            display_path(args.safety_recheck): sha256_file(args.safety_recheck),
            display_path(args.hemolysis_comparison): sha256_file(args.hemolysis_comparison),
            display_path(args.safe_priority_review): sha256_file(args.safe_priority_review),
        },
        "candidate_count": len(rows),
        "review_pool_counts": dict(sorted(Counter(str(row["review_pool"]) for row in rows).items())),
        "hemolysis_consensus_call_counts": dict(
            sorted(Counter(str(row["hemolysis_consensus_call"]) for row in rows).items())
        ),
        "outputs": [
            display_path(report),
            display_path(all_csv),
            display_path(review_csv),
            display_path(strict_fasta),
            display_path(expanded_fasta),
            display_path(manifest_path),
        ],
        "method": {
            "primary_gate": "HemoPI2",
            "secondary_discordance_signal": "canonical local HemoPI3-SVM AAC v2",
            "strict_review_packet": "HemoPI2 non-hemolytic and HemoPI3 non-hemolytic",
            "expanded_review_packet": "HemoPI2 non-hemolytic with HemoPI3 discordance retained for external spot-checks",
        },
    }
    write_report(report, run_id, rows, manifest)
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safety-recheck", type=Path, default=DEFAULT_SAFETY_RECHECK)
    parser.add_argument("--hemolysis-comparison", type=Path, default=DEFAULT_HEMOLYSIS_COMPARISON)
    parser.add_argument("--safe-priority-review", type=Path, default=DEFAULT_SAFE_PRIORITY_REVIEW)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(
        "OK: tier-a hemolysis consensus "
        f"{manifest['run_id']} pools={manifest['review_pool_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
