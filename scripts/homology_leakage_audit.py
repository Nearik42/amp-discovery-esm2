#!/usr/bin/env python3
"""Build an append-only homology leakage audit for counterfactual candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_TOP = PROJECT / "results/ranking_v4_counterfactual/top_candidates_v2.csv"
DEFAULT_REVIEW = PROJECT / "results/ranking_v4_counterfactual/review_candidates_v2.csv"
DEFAULT_CANDIDATES = PROJECT / "results/CANDIDATES/processed/candidates_all332_master.csv"
DEFAULT_CANDIDATE_SEQUENCE_SOURCES = [
    DEFAULT_CANDIDATES,
    PROJECT / "results/mlp_forensics/20260505T145500Z_candidate_rebuild_v2/all332_top100_by_esm2_score/candidate_counterfactual_variants.csv",
    PROJECT / "results/mlp_forensics/20260505T145500Z_candidate_rebuild_v2/ranking_v3_top50/candidate_counterfactual_variants.csv",
    PROJECT / "results/mlp_forensics/20260505T145500Z_candidate_rebuild_v2/final_decision_table_top5/candidate_counterfactual_variants.csv",
]
DEFAULT_OUTPUT_ROOT = PROJECT / "results/homology_leakage"

DEFAULT_REFERENCE_PATHS = [
    ("training_v4_3_train", PROJECT / "data/splits_v4.3/train.fasta"),
    ("training_v4_3_val", PROJECT / "data/splits_v4.3/val.fasta"),
    ("training_v4_3_test", PROJECT / "data/splits_v4.3/test.fasta"),
    ("apd3", PROJECT / "data/amp_dbs/apd3.fasta"),
    ("dramp_natural", PROJECT / "data/amp_dbs/dramp_natural.fasta"),
    ("dramp_general", PROJECT / "data/amp_dbs/dramp_general.fasta"),
    ("dbaasp", PROJECT / "data/external/dbaasp/dbaasp_all.fasta"),
    ("uniprot_amp_reviewed", PROJECT / "data/amp_dbs/uniprot_amp_reviewed.fasta"),
    ("uniprot_amp_all", PROJECT / "data/amp_dbs/uniprot_amp_all.fasta"),
]

EXPECTED_EXTERNAL_REFS = ["dbAMP", "CAMP"]
TRAINING_PREFIX = "training_"


@dataclass(frozen=True)
class SequenceRecord:
    source: str
    record_id: str
    sequence: str


@dataclass(frozen=True)
class AlignmentHit:
    source: str
    record_id: str
    identity: float
    candidate_coverage: float
    ref_coverage: float
    matched: int
    aligned: int
    ref_length: int


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def clean_sequence(seq: str) -> str:
    allowed = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(aa for aa in seq.upper() if aa in allowed)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing homology artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing homology artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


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


def parse_fasta(path: Path, source: str) -> list[SequenceRecord]:
    records: list[SequenceRecord] = []
    record_id: str | None = None
    seq_parts: list[str] = []
    with path.open() as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if record_id is not None:
                    seq = clean_sequence("".join(seq_parts))
                    if seq:
                        records.append(SequenceRecord(source, record_id, seq))
                record_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if record_id is not None:
        seq = clean_sequence("".join(seq_parts))
        if seq:
            records.append(SequenceRecord(source, record_id, seq))
    return records


def load_candidate_sequences(paths: Iterable[Path]) -> tuple[dict[str, str], dict[str, object]]:
    seqs: dict[str, str] = {}
    metadata: dict[str, object] = {}
    for path in paths:
        if not path.exists():
            metadata[display_path(path)] = {"status": "missing", "records": 0}
            continue
        loaded = 0
        for row in read_csv(path):
            cid = row.get("candidate_id") or row.get("id")
            seq = row.get("sequence") or row.get("peptide") or ""
            if cid and seq and cid not in seqs:
                seqs[cid] = clean_sequence(seq)
                loaded += 1
        metadata[display_path(path)] = {
            "status": "loaded",
            "records_loaded": loaded,
            "sha256": sha256_file(path),
        }
    return seqs, metadata


def ranking_candidates(top_path: Path, review_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for pool_name, path in [("PASS", top_path), ("REVIEW", review_path)]:
        for row in read_csv(path):
            cid = row.get("candidate_id", "")
            if cid in seen:
                continue
            seen.add(cid)
            normalized = dict(row)
            normalized["lead_pool"] = pool_name
            rows.append(normalized)
    return rows


def ungapped_best_hit(candidate: str, ref: str) -> tuple[float, float, float, int, int]:
    """Return best ungapped local identity and coverage values."""
    if not candidate or not ref:
        return 0.0, 0.0, 0.0, 0, 0

    best: tuple[float, float, float, int, int] = (0.0, 0.0, 0.0, 0, 0)
    cand_len = len(candidate)
    ref_len = len(ref)
    for offset in range(-ref_len + 1, cand_len):
        cand_start = max(0, offset)
        ref_start = max(0, -offset)
        aligned = min(cand_len - cand_start, ref_len - ref_start)
        if aligned <= 0:
            continue
        matches = sum(1 for i in range(aligned) if candidate[cand_start + i] == ref[ref_start + i])
        identity = matches / aligned
        candidate_coverage = aligned / cand_len
        ref_coverage = aligned / ref_len
        score = (identity * candidate_coverage, identity, candidate_coverage, matches, aligned)
        best_score = (best[0] * best[1], best[0], best[1], best[3], best[4])
        if score > best_score:
            best = (identity, candidate_coverage, ref_coverage, matches, aligned)
    return best


def best_reference_hit(candidate: str, refs: Iterable[SequenceRecord]) -> AlignmentHit | None:
    best: AlignmentHit | None = None
    for ref in refs:
        identity, cand_cov, ref_cov, matches, aligned = ungapped_best_hit(candidate, ref.sequence)
        hit = AlignmentHit(ref.source, ref.record_id, identity, cand_cov, ref_cov, matches, aligned, len(ref.sequence))
        if best is None:
            best = hit
            continue
        current_key = (hit.identity * hit.candidate_coverage, hit.identity, hit.candidate_coverage, hit.aligned)
        best_key = (best.identity * best.candidate_coverage, best.identity, best.candidate_coverage, best.aligned)
        if current_key > best_key:
            best = hit
    return best


def homology_status(hit: AlignmentHit | None) -> str:
    if hit is None:
        return "NO_REFERENCE_HIT"
    cluster_score = hit.identity * hit.candidate_coverage
    is_training = hit.source.startswith(TRAINING_PREFIX)
    if is_training and hit.identity >= 0.90 and hit.candidate_coverage >= 0.80:
        return "TRAINING_LEAKAGE_BLOCK"
    if hit.identity >= 0.90 and hit.candidate_coverage >= 0.80:
        return "KNOWN_OR_NEAR_KNOWN_REVIEW"
    if hit.identity >= 0.70 and hit.candidate_coverage >= 0.80:
        return "NEAR_HOMOLOG_REVIEW"
    if cluster_score >= 0.50:
        return "WEAK_HOMOLOGY_NOTE"
    return "NOVEL_BY_CURRENT_REFS"


def load_references(reference_paths: list[tuple[str, Path]]) -> tuple[list[SequenceRecord], dict[str, object]]:
    refs: list[SequenceRecord] = []
    metadata: dict[str, object] = {}
    for source, path in reference_paths:
        if not path.exists():
            metadata[source] = {"path": display_path(path), "status": "missing", "records": 0}
            continue
        records = parse_fasta(path, source)
        refs.extend(records)
        metadata[source] = {
            "path": display_path(path),
            "status": "loaded",
            "records": len(records),
            "sha256": sha256_file(path),
        }
    for missing in EXPECTED_EXTERNAL_REFS:
        metadata[missing] = {
            "status": "not_available_in_local_repo",
            "records": 0,
            "reason": "Reference requested by methodology gate but no local FASTA was present.",
        }
    return refs, metadata


def build_rows(
    candidates: list[dict[str, str]],
    candidate_sequences: dict[str, str],
    refs: list[SequenceRecord],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in candidates:
        cid = row.get("candidate_id", "")
        seq = candidate_sequences.get(cid, "")
        hit = best_reference_hit(seq, refs) if seq else None
        status = "MISSING_CANDIDATE_SEQUENCE" if not seq else homology_status(hit)
        out.append(
            {
                "lead_pool": row.get("lead_pool", ""),
                "candidate_id": cid,
                "biome": row.get("biome", ""),
                "length": row.get("length", "") or len(seq),
                "counterfactual_verdict": row.get("counterfactual_verdict", ""),
                "original_score_v43": row.get("original_score_v43", ""),
                "homology_status": status,
                "best_reference_source": hit.source if hit else "",
                "best_reference_id": hit.record_id if hit else "",
                "best_identity": round(hit.identity, 4) if hit else "",
                "candidate_coverage": round(hit.candidate_coverage, 4) if hit else "",
                "reference_coverage": round(hit.ref_coverage, 4) if hit else "",
                "matched_residues": hit.matched if hit else "",
                "aligned_residues": hit.aligned if hit else "",
                "reference_length": hit.ref_length if hit else "",
                "sequence": seq,
            }
        )
    return out


def write_report(path: Path, run_id: str, rows: list[dict[str, object]], metadata: dict[str, object], ranking_version: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing homology report: {path}")
    counts = Counter(str(r["homology_status"]) for r in rows)
    pool_counts = Counter(str(r["lead_pool"]) for r in rows)
    missing_refs = [name for name, meta in metadata.items() if isinstance(meta, dict) and meta.get("records") == 0]
    flagged = [r for r in rows if str(r["homology_status"]) != "NOVEL_BY_CURRENT_REFS"]
    lines = [
        "# Homology Leakage Audit",
        "",
        f"- Run ID: `{run_id}`",
        f"- Scope: append-only homology screen for `ranking_v4_counterfactual` {ranking_version} PASS + REVIEW candidates.",
        "- Interpretation: this is a conservative leakage/novelty gate, not AMP validation.",
        "",
        "## Candidate Counts",
        "",
    ]
    for pool, count in sorted(pool_counts.items()):
        lines.append(f"- `{pool}`: {count}")
    lines.extend(["", "## Homology Status Counts", ""])
    for status, count in sorted(counts.items()):
        lines.append(f"- `{status}`: {count}")
    lines.extend(["", "## Missing Reference Coverage", ""])
    for ref in sorted(missing_refs):
        lines.append(f"- `{ref}`")
    lines.extend(["", "## Flagged Candidates", ""])
    if flagged:
        for row in flagged[:25]:
            lines.append(
                "- `{candidate_id}`: `{homology_status}` vs `{best_reference_source}` "
                "`{best_reference_id}` identity={best_identity} coverage={candidate_coverage}".format(**row)
            )
    else:
        lines.append("- None under current local references and thresholds.")
    lines.extend(
        [
            "",
            "## Method",
            "",
            "- Uses ungapped sliding local identity with explicit candidate coverage.",
            "- Training leakage block: identity >= 0.90 and candidate coverage >= 0.80 against v4.3 train/val/test.",
            "- Known/near-known review: identity >= 0.90 and candidate coverage >= 0.80 against known AMP references.",
            "- Near-homolog review: identity >= 0.70 and candidate coverage >= 0.80.",
            "- This approximates cluster-aware screening for short peptides; MMseqs2 clustering remains the stronger follow-up gate.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_homology_gate_{args.ranking_version}"
    output_dir = args.output_root / run_id
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing homology audit directory: {output_dir}")

    refs, ref_metadata = load_references(DEFAULT_REFERENCE_PATHS)
    candidates = ranking_candidates(args.top_candidates, args.review_candidates)
    candidate_sequences, sequence_metadata = load_candidate_sequences(args.candidate_sequences)
    rows = build_rows(candidates, candidate_sequences, refs)

    fields = [
        "lead_pool",
        "candidate_id",
        "biome",
        "length",
        "counterfactual_verdict",
        "original_score_v43",
        "homology_status",
        "best_reference_source",
        "best_reference_id",
        "best_identity",
        "candidate_coverage",
        "reference_coverage",
        "matched_residues",
        "aligned_residues",
        "reference_length",
        "sequence",
    ]
    results_path = output_dir / "candidate_homology_leakage.csv"
    write_csv(results_path, rows, fields)
    write_report(output_dir / "HOMOLOGY_LEAKAGE_REPORT.md", run_id, rows, ref_metadata, args.ranking_version)

    input_hashes = {
        display_path(args.top_candidates): sha256_file(args.top_candidates),
        display_path(args.review_candidates): sha256_file(args.review_candidates),
    }
    for source_path in args.candidate_sequences:
        if source_path.exists():
            input_hashes[display_path(source_path)] = sha256_file(source_path)
    manifest = {
        "run_id": run_id,
        "generated_utc": utc_now().isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "ranking_version": args.ranking_version,
        "inputs_sha256": input_hashes,
        "candidate_sequence_sources": sequence_metadata,
        "reference_databases": ref_metadata,
        "candidate_counts": dict(sorted(Counter(str(r["lead_pool"]) for r in rows).items())),
        "homology_status_counts": dict(sorted(Counter(str(r["homology_status"]) for r in rows).items())),
        "outputs": [
            display_path(output_dir / "HOMOLOGY_LEAKAGE_REPORT.md"),
            display_path(results_path),
            display_path(output_dir / "manifest.json"),
        ],
        "method": {
            "alignment": "ungapped_sliding_local_identity_with_candidate_coverage",
            "training_leakage_block": "identity >= 0.90 and candidate_coverage >= 0.80 against v4.3 train/val/test",
            "known_or_near_known_review": "identity >= 0.90 and candidate_coverage >= 0.80 against AMP references",
            "near_homolog_review": "identity >= 0.70 and candidate_coverage >= 0.80",
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-candidates", type=Path, default=DEFAULT_TOP)
    parser.add_argument("--review-candidates", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument(
        "--candidate-sequences",
        type=Path,
        nargs="+",
        default=DEFAULT_CANDIDATE_SEQUENCE_SOURCES,
        help="One or more CSV files with candidate_id/id and sequence columns.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ranking-version", default="v2")
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    counts = manifest["homology_status_counts"]
    print(f"OK: homology audit {manifest['run_id']} status_counts={counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
