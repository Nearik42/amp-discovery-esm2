#!/usr/bin/env python3
"""Build append-only candidate audit artifacts from counterfactual forensics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_FORENSIC_DIR = PROJECT / "results/mlp_forensics/20260427T235453Z"
DEFAULT_AUDIT_ROOT = PROJECT / "results/audits"
DEFAULT_LEDGER = PROJECT / "results/candidate_ledger/candidates_history.jsonl"
DEFAULT_RANKING_DIR = PROJECT / "results/ranking_v4_counterfactual"


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def default_source_run_from_manifest(path: Path) -> str:
    try:
        manifest = json.loads(path.read_text())
    except Exception:
        return ""
    counterfactuals = manifest.get("candidate_counterfactuals", {})
    if isinstance(counterfactuals, dict):
        return str(counterfactuals.get("source_run", "") or "")
    return ""


def ensure_source_run(rows: list[dict[str, str]], source_run: str) -> list[dict[str, str]]:
    if not source_run:
        return rows
    normalized: list[dict[str, str]] = []
    for row in rows:
        if row.get("run"):
            normalized.append(row)
        else:
            normalized.append({**row, "run": source_run})
    return normalized


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ranking artifact: {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def versioned_csv_name(stem: str, ranking_version: str) -> str:
    return f"{stem}_{ranking_version}.csv"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit artifact: {path}")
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


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def score_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or "nan")
    except ValueError:
        return float("nan")


def event_id(audit_id: str, row: dict[str, str], event_type: str) -> str:
    raw = "|".join(
        [
            audit_id,
            event_type,
            row.get("run", ""),
            row.get("rank", ""),
            row.get("candidate_id", ""),
            row.get("counterfactual_verdict", ""),
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def existing_event_ids(ledger_path: Path) -> set[str]:
    if not ledger_path.exists():
        return set()
    ids: set[str] = set()
    with ledger_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("event_id"):
                ids.add(str(payload["event_id"]))
    return ids


def append_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = existing_event_ids(path)
    written = 0
    with path.open("a") as f:
        for row in rows:
            if row.get("event_id") in existing:
                continue
            f.write(json.dumps(row, sort_keys=True) + "\n")
            written += 1
    return written


def verdict_reason(row: dict[str, str]) -> str:
    verdict = row.get("counterfactual_verdict", "")
    original = row.get("original_score_v43", "")
    shuffled_p95 = row.get("shuffled_p95", "")
    shuffled_pct = row.get("shuffled_pct_above_precision_0_50", "")
    drops = row.get("n_destructive_drop_ge_0_20", "")
    if verdict == "PASS_COUNTERFACTUAL":
        return (
            f"v4.3 score {original}; shuffled p95 {shuffled_p95}; "
            f"shuffled >=0.5 {shuffled_pct}; destructive drops >=0.20: {drops}"
        )
    if verdict == "FAIL_COMPOSITION_LIKE":
        return f"Counterfactuals retain high score; shuffled p95 {shuffled_p95} against original {original}"
    if verdict == "NOT_MLP_POSITIVE":
        return f"v4.3 original score {original} is below precision threshold"
    if verdict == "REVIEW_SHUFFLE_SENSITIVE":
        return f"Many shuffled variants remain positive; shuffled >=0.5 {shuffled_pct}"
    return f"Partial counterfactual robustness only; shuffled p95 {shuffled_p95}; drops >=0.20: {drops}"


def build_events(rows: list[dict[str, str]], audit_id: str, timestamp: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for row in rows:
        run = row.get("run", "")
        verdict = row.get("counterfactual_verdict", "")
        event_type = "counterfactual_audit_verdict"
        status = verdict
        if run == "final_decision_table_top5" and verdict != "PASS_COUNTERFACTUAL":
            event_type = "legacy_candidate_deprecated"
            status = "DEPRECATED_BY_COUNTERFACTUAL_AUDIT"
        elif verdict == "PASS_COUNTERFACTUAL":
            event_type = "candidate_promoted_to_ranking_v4_pool"
            status = "ACTIVE_COUNTERFACTUAL_PASS"

        events.append(
            {
                "event_id": event_id(audit_id, row, event_type),
                "event_ts_utc": timestamp,
                "audit_id": audit_id,
                "event_type": event_type,
                "candidate_id": row.get("candidate_id", ""),
                "source_run": run,
                "legacy_rank": int(row.get("rank", "0") or 0),
                "biome": row.get("biome", ""),
                "length": int(row.get("length", "0") or 0),
                "source_score": row.get("source_score", ""),
                "original_score_v43": row.get("original_score_v43", ""),
                "counterfactual_verdict": verdict,
                "candidate_status": status,
                "rationale": verdict_reason(row),
                "history_policy": "append_only_no_legacy_result_deletion",
            }
        )
    return events


def sorted_pass_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    best_by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("counterfactual_verdict") != "PASS_COUNTERFACTUAL":
            continue
        cid = row.get("candidate_id", "")
        prev = best_by_id.get(cid)
        if prev is None or score_float(row, "original_score_v43") > score_float(prev, "original_score_v43"):
            best_by_id[cid] = row
    return sorted(
        best_by_id.values(),
        key=lambda r: (
            -score_float(r, "original_score_v43"),
            score_float(r, "shuffled_p95"),
            -score_float(r, "source_score"),
            r.get("candidate_id", ""),
        ),
    )


def sorted_review_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    review_rows = [
        r
        for r in rows
        if r.get("counterfactual_verdict", "").startswith("REVIEW")
        and score_float(r, "original_score_v43") >= 0.50
    ]
    return sorted(
        review_rows,
        key=lambda r: (
            score_float(r, "shuffled_pct_above_precision_0_50"),
            score_float(r, "shuffled_p95"),
            -score_float(r, "original_score_v43"),
            r.get("candidate_id", ""),
        ),
    )


def ranking_rows(rows: list[dict[str, str]], audit_id: str) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for idx, row in enumerate(sorted_pass_rows(rows), start=1):
        output.append(
            {
                "v4_rank": idx,
                "source_run": row.get("run", ""),
                "legacy_rank": row.get("rank", ""),
                "candidate_id": row.get("candidate_id", ""),
                "biome": row.get("biome", ""),
                "length": row.get("length", ""),
                "source_score": row.get("source_score", ""),
                "original_score_v43": row.get("original_score_v43", ""),
                "shuffled_p95": row.get("shuffled_p95", ""),
                "shuffled_pct_above_precision_0_50": row.get("shuffled_pct_above_precision_0_50", ""),
                "n_destructive_drop_ge_0_20": row.get("n_destructive_drop_ge_0_20", ""),
                "counterfactual_verdict": row.get("counterfactual_verdict", ""),
                "ranking_rationale": verdict_reason(row),
                "source_audit_id": audit_id,
            }
        )
    return output


def review_rows(rows: list[dict[str, str]], audit_id: str) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for idx, row in enumerate(sorted_review_rows(rows), start=1):
        output.append(
            {
                "review_rank": idx,
                "source_run": row.get("run", ""),
                "legacy_rank": row.get("rank", ""),
                "candidate_id": row.get("candidate_id", ""),
                "biome": row.get("biome", ""),
                "length": row.get("length", ""),
                "source_score": row.get("source_score", ""),
                "original_score_v43": row.get("original_score_v43", ""),
                "shuffled_p95": row.get("shuffled_p95", ""),
                "shuffled_pct_above_precision_0_50": row.get("shuffled_pct_above_precision_0_50", ""),
                "n_destructive_drop_ge_0_20": row.get("n_destructive_drop_ge_0_20", ""),
                "counterfactual_verdict": row.get("counterfactual_verdict", ""),
                "review_rationale": verdict_reason(row),
                "source_audit_id": audit_id,
            }
        )
    return output


def write_report(
    path: Path,
    audit_id: str,
    timestamp: str,
    forensic_dir: Path,
    rows: list[dict[str, str]],
    pass_count: int,
    review_count: int,
    ledger_events_written: int,
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit report: {path}")
    by_run = Counter(r.get("run", "") for r in rows)
    by_verdict = Counter(r.get("counterfactual_verdict", "") for r in rows)
    top5 = [r for r in rows if r.get("run") == "final_decision_table_top5"]
    top5_verdicts = Counter(r.get("counterfactual_verdict", "") for r in top5)
    lines = [
        "# Counterfactual Candidate Rebuild Audit",
        "",
        f"- Audit ID: `{audit_id}`",
        f"- Generated UTC: `{timestamp}`",
        "- Policy: append-only; historical rankings and forensic outputs are not deleted or rewritten.",
        "",
        "## Inputs",
        "",
        f"- `{display_path(forensic_dir / 'combined_counterfactual_summary.csv')}`",
        f"- `{display_path(forensic_dir / 'counterfactual_pass_candidates.csv')}`",
        f"- `{display_path(forensic_dir / 'manifest.json')}`",
        "",
        "## Verdict Counts",
        "",
    ]
    for verdict, count in sorted(by_verdict.items()):
        lines.append(f"- `{verdict}`: {count}")
    lines.extend(["", "## Source Runs", ""])
    for run, count in sorted(by_run.items()):
        lines.append(f"- `{run}`: {count} candidates")
    lines.extend(
        [
            "",
            "## Legacy Top-5 Finding",
            "",
            f"- Legacy Top-5 PASS_COUNTERFACTUAL: {top5_verdicts.get('PASS_COUNTERFACTUAL', 0)} / {len(top5)}",
            f"- Legacy Top-5 verdicts: {dict(sorted(top5_verdicts.items()))}",
            "- Interpretation: the old final top list is preserved as history but should not remain the active priority list.",
            "",
            "## New Artifacts",
            "",
            f"- PASS ranking candidates: {pass_count}",
            f"- REVIEW queue candidates: {review_count}",
            f"- Ledger events appended: {ledger_events_written}",
            "",
            "## Verification Position",
            "",
            "This audit is a red-flag and prioritization gate, not experimental validation.",
            "A PASS candidate remains an AMP-like hypothesis until additional homology leakage, stronger negative-control, calibration, orthogonal developability, toxicity, and wetlab checks are completed.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, object]:
    forensic_dir = args.forensic_dir
    audit_id = args.audit_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_candidate_rebuild_{args.ranking_version}"
    timestamp = utc_now().isoformat()
    audit_dir = args.audit_root / audit_id

    combined_path = forensic_dir / "combined_counterfactual_summary.csv"
    pass_path = forensic_dir / "counterfactual_pass_candidates.csv"
    old_manifest_path = forensic_dir / "manifest.json"

    default_source_run = default_source_run_from_manifest(old_manifest_path)
    combined = ensure_source_run(read_csv(combined_path), default_source_run)
    pass_candidates = ensure_source_run(read_csv(pass_path), default_source_run)
    events = build_events(combined, audit_id, timestamp)
    audit_events_path = audit_dir / "candidate_events.jsonl"
    audit_events_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_events_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit events: {audit_events_path}")
    audit_events_path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events))

    ledger_events_written = append_jsonl(args.ledger_path, events)

    ranked = ranking_rows(combined, audit_id)
    review_queue = review_rows(combined, audit_id)
    ranking_fields = list(ranked[0].keys()) if ranked else [
        "v4_rank", "source_run", "legacy_rank", "candidate_id", "biome", "length", "source_score",
        "original_score_v43", "shuffled_p95", "shuffled_pct_above_precision_0_50",
        "n_destructive_drop_ge_0_20", "counterfactual_verdict", "ranking_rationale", "source_audit_id",
    ]
    review_fields = list(review_queue[0].keys()) if review_queue else [
        "review_rank", "source_run", "legacy_rank", "candidate_id", "biome", "length", "source_score",
        "original_score_v43", "shuffled_p95", "shuffled_pct_above_precision_0_50",
        "n_destructive_drop_ge_0_20", "counterfactual_verdict", "review_rationale", "source_audit_id",
    ]
    top_candidates_name = versioned_csv_name("top_candidates", args.ranking_version)
    review_candidates_name = versioned_csv_name("review_candidates", args.ranking_version)
    write_csv(args.ranking_dir / top_candidates_name, ranked, ranking_fields)
    write_csv(args.ranking_dir / review_candidates_name, review_queue, review_fields)

    changelog = args.ranking_dir / "CHANGELOG.md"
    changelog.parent.mkdir(parents=True, exist_ok=True)
    changelog_entry = "\n".join(
        [
            f"## {audit_id}",
            "",
            "- Created append-only v4 ranking from counterfactual forensic pass candidates.",
            "- Preserved legacy ranking files and forensic outputs unchanged.",
            "- Legacy final Top-5 is deprecated as the active candidate priority list because it had 0 PASS_COUNTERFACTUAL candidates.",
            f"- `{top_candidates_name}` contains PASS_COUNTERFACTUAL candidates only.",
            f"- `{review_candidates_name}` contains v4.3-positive REVIEW candidates for manual follow-up.",
            "",
        ]
    )
    if changelog.exists():
        existing_changelog = changelog.read_text()
        if f"## {audit_id}" in existing_changelog:
            raise FileExistsError(f"Refusing to duplicate existing changelog entry: {audit_id}")
        changelog.write_text(existing_changelog.rstrip() + "\n\n" + changelog_entry)
    else:
        changelog.write_text("# ranking_v4_counterfactual Changelog\n\n" + changelog_entry)

    input_hashes = {
        display_path(combined_path): sha256_file(combined_path),
        display_path(pass_path): sha256_file(pass_path),
        display_path(old_manifest_path): sha256_file(old_manifest_path),
    }
    manifest = {
        "audit_id": audit_id,
        "generated_utc": timestamp,
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "source_forensic_dir": display_path(forensic_dir),
        "input_hashes_sha256": input_hashes,
        "input_row_counts": {
            "combined_counterfactual_summary": len(combined),
            "counterfactual_pass_candidates": len(pass_candidates),
        },
        "outputs": [
            display_path(audit_dir / "AUDIT_REPORT.md"),
            display_path(audit_dir / "candidate_events.jsonl"),
            display_path(audit_dir / "manifest.json"),
            display_path(args.ledger_path),
            display_path(args.ranking_dir / top_candidates_name),
            display_path(args.ranking_dir / review_candidates_name),
            display_path(args.ranking_dir / "CHANGELOG.md"),
        ],
        "verdict_counts": dict(sorted(Counter(r.get("counterfactual_verdict", "") for r in combined).items())),
        "ranking_version": args.ranking_version,
        "pass_candidates": len(ranked),
        "review_candidates": len(review_queue),
        "ledger_events_written": ledger_events_written,
    }
    write_report(
        audit_dir / "AUDIT_REPORT.md",
        audit_id,
        timestamp,
        forensic_dir,
        combined,
        len(ranked),
        len(review_queue),
        ledger_events_written,
    )
    write_json(audit_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forensic-dir", type=Path, default=DEFAULT_FORENSIC_DIR)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--ranking-dir", type=Path, default=DEFAULT_RANKING_DIR)
    parser.add_argument("--ranking-version", default="v1")
    parser.add_argument("--audit-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(
        "OK: audit {audit_id} wrote {pass_candidates} PASS candidates, "
        "{review_candidates} REVIEW candidates, {ledger_events_written} ledger events".format(**manifest)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
