#!/usr/bin/env python3
"""Build an append-only tiered lead queue from counterfactual validation gates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_TOP = PROJECT / "results/ranking_v4_counterfactual/top_candidates_v4_master_all_biomes.csv"
DEFAULT_ORTHOGONAL = (
    PROJECT
    / "results/orthogonal_validation/20260505T232000Z_orthogonal_gate_v4_master_all_biomes/orthogonal_lead_validation.csv"
)
DEFAULT_HOMOLOGY = (
    PROJECT
    / "results/homology_leakage/20260505T214000Z_homology_gate_v4_master_all_biomes/candidate_homology_leakage.csv"
)
DEFAULT_AUDIT_INPUTS = PROJECT / "audit_inputs/master_all_biomes_unique_v4_20260505.csv"
DEFAULT_OUTPUT_ROOT = PROJECT / "results/lead_queue"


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


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing lead queue artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing lead queue artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_fasta(path: Path, rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing lead queue artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for row in rows:
        seq = str(row.get("sequence", "")).strip()
        if not seq:
            continue
        lines.append(f">{row['candidate_id']}|tier={row['tier']}|rank={row['lead_rank']}|biome={row['biome']}")
        lines.append(seq)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def index_by_id(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row.get("candidate_id", ""): row for row in rows if row.get("candidate_id")}


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value or default)
    except ValueError:
        return default


def truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def missing_fields(row: dict[str, str], fields: list[str]) -> list[str]:
    return [field for field in fields if not str(row.get(field, "")).strip()]


SAFETY_FIELDS = [
    "hemopi2_prob",
    "consensus_safety_flag",
    "hemopi3_svm_prob",
    "hemopi3_svm_pred",
    "high_hemolysis_risk",
    "toxinpred2_score",
    "toxinpred2_pred",
]
DEVELOPABILITY_FIELDS = [
    "aggregation_risk",
    "agg_score",
    "solubility_pred",
    "synthesis_feasibility",
    "net_charge",
    "hydrophobicity",
]


def assign_tier(row: dict[str, str]) -> tuple[str, list[str]]:
    notes: list[str] = []
    homology = row.get("homology_status", "")
    priority = row.get("priority_class", "")
    safety = row.get("safety_status", "")
    support = row.get("orthogonal_amp_support", "")

    if homology and homology != "NOVEL_BY_CURRENT_REFS":
        notes.append("homology_not_fully_clear")
        return "TIER_D_HOMOLOGY_REVIEW", notes
    if priority == "ORTHOGONAL_SUPPORT_BUT_REVIEW_REQUIRED":
        notes.append("counterfactual_pass_with_independent_amp_support")
        return "TIER_A_REVIEW", notes
    if safety == "SAFETY_PASS_CURRENT_SIGNALS":
        notes.append("safety_pass_current_signals")
        if support != "AMP_SUPPORT_PRESENT":
            notes.append("needs_independent_amp_support")
        return "TIER_B_SAFETY_PASS_REVIEW", notes
    if safety == "SAFETY_REVIEW_BLOCK":
        notes.append("safety_review_block")
        return "TIER_C_SAFETY_HOLD", notes
    notes.append("no_independent_amp_support_or_incomplete_safety")
    return "TIER_C_NO_ORTHOGONAL_SUPPORT", notes


def next_actions(row: dict[str, str], tier: str) -> list[str]:
    actions: list[str] = []
    if tier == "TIER_D_HOMOLOGY_REVIEW":
        actions.append("rerun_homology_with_mmseqs2_cd_hit_dbamp_camp")
    if row.get("orthogonal_amp_support") != "AMP_SUPPORT_PRESENT":
        actions.append("obtain_independent_amp_support_or_deprioritize")
    if row.get("safety_status") == "SAFETY_REVIEW_BLOCK":
        actions.append("manual_safety_review_hemolysis_toxicity")
    if row.get("safety_status") == "SAFETY_INCOMPLETE":
        actions.append("complete_missing_safety_predictions")
    if row.get("developability_status") == "DEVELOPABILITY_INCOMPLETE":
        actions.append("complete_master_developability_row")
    if row.get("developability_status") == "DEVELOPABILITY_REVIEW":
        actions.append("manual_developability_review")
    if not actions:
        actions.append("manual_curator_review_before_wetlab_shortlist")
    return actions


def lead_score(row: dict[str, str], tier: str) -> float:
    score = {
        "TIER_A_REVIEW": 400.0,
        "TIER_B_SAFETY_PASS_REVIEW": 300.0,
        "TIER_C_SAFETY_HOLD": 200.0,
        "TIER_C_NO_ORTHOGONAL_SUPPORT": 150.0,
        "TIER_D_HOMOLOGY_REVIEW": 50.0,
    }.get(tier, 0.0)
    score += to_float(row.get("original_score_v43")) * 50.0
    score -= to_float(row.get("shuffled_p95")) * 20.0
    if truthy(row.get("macrel_amp")):
        score += 20.0
    if row.get("safety_status") == "SAFETY_PASS_CURRENT_SIGNALS":
        score += 15.0
    if row.get("developability_status") == "DEVELOPABILITY_PASS_CURRENT_SIGNALS":
        score += 10.0
    return round(score, 6)


def build_queue_rows(
    top_rows: list[dict[str, str]],
    orthogonal_by_id: dict[str, dict[str, str]],
    homology_by_id: dict[str, dict[str, str]],
    audit_by_id: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    queue_rows: list[dict[str, object]] = []
    gap_rows: list[dict[str, object]] = []
    for top in top_rows:
        cid = top.get("candidate_id", "")
        ortho = orthogonal_by_id.get(cid, {})
        homology = homology_by_id.get(cid, {})
        audit = audit_by_id.get(cid, {})
        merged = {**top, **ortho}
        if not merged.get("sequence"):
            merged["sequence"] = homology.get("sequence") or audit.get("sequence", "")
        if not merged.get("homology_status"):
            merged["homology_status"] = homology.get("homology_status", "")

        tier, tier_notes = assign_tier(merged)
        actions = next_actions(merged, tier)
        score = lead_score(merged, tier)
        safety_missing = missing_fields(merged, SAFETY_FIELDS)
        dev_missing = missing_fields(merged, DEVELOPABILITY_FIELDS)

        queue_rows.append(
            {
                "lead_rank": 0,
                "tier": tier,
                "lead_score": score,
                "candidate_id": cid,
                "biome": merged.get("biome", ""),
                "sequence": merged.get("sequence", ""),
                "length": merged.get("length", ""),
                "original_score_v43": merged.get("original_score_v43", ""),
                "shuffled_p95": merged.get("shuffled_p95", ""),
                "homology_status": merged.get("homology_status", ""),
                "orthogonal_amp_support": merged.get("orthogonal_amp_support", ""),
                "priority_class": merged.get("priority_class", ""),
                "safety_status": merged.get("safety_status", ""),
                "developability_status": merged.get("developability_status", ""),
                "macrel_prob": merged.get("macrel_prob", ""),
                "hemopi2_prob": merged.get("hemopi2_prob", ""),
                "blockers": merged.get("blockers", ""),
                "tier_notes": ";".join(tier_notes),
                "next_actions": ";".join(actions),
            }
        )
        gap_rows.append(
            {
                "candidate_id": cid,
                "tier": tier,
                "missing_safety_fields": ";".join(safety_missing),
                "missing_developability_fields": ";".join(dev_missing),
                "has_consensus_row": bool(merged.get("macrel_prob") or merged.get("hemopi2_prob")),
                "has_developability_row": not bool(dev_missing),
                "required_next_actions": ";".join(actions),
            }
        )

    queue_rows.sort(key=lambda row: (-float(row["lead_score"]), str(row["candidate_id"])))
    for idx, row in enumerate(queue_rows, start=1):
        row["lead_rank"] = idx
    tier_rank = {str(row["candidate_id"]): int(row["lead_rank"]) for row in queue_rows}
    gap_rows.sort(key=lambda row: tier_rank.get(str(row["candidate_id"]), 999999))
    return queue_rows, gap_rows


def write_report(path: Path, run_id: str, rows: list[dict[str, object]], gap_rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing lead queue report: {path}")
    tier_counts = Counter(str(row["tier"]) for row in rows)
    safety_counts = Counter(str(row["safety_status"]) for row in rows)
    amp_counts = Counter(str(row["orthogonal_amp_support"]) for row in rows)
    missing_dev = sum(1 for row in gap_rows if row["missing_developability_fields"])
    lines = [
        "# Tiered Lead Queue",
        "",
        f"- Run ID: `{run_id}`",
        f"- Scope: {len(rows)} `PASS_COUNTERFACTUAL` candidates from v4 master all-biomes.",
        "- Interpretation: review prioritization only; not AMP validation and not wetlab-ready status.",
        "",
        "## Summary",
        "",
        "### Tiers",
    ]
    for tier, count in sorted(tier_counts.items()):
        lines.append(f"- `{tier}`: {count}")
    lines.extend(["", "### Orthogonal AMP Support"])
    for key, count in sorted(amp_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.extend(["", "### Safety"])
    for key, count in sorted(safety_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.extend(["", f"- Candidates with incomplete developability fields: {missing_dev}/{len(rows)}", ""])

    lines.extend(["## Top Review Queue", ""])
    for row in rows[:20]:
        lines.append(
            "- #{lead_rank} `{candidate_id}` `{tier}` biome={biome} "
            "score={lead_score} AMP={orthogonal_amp_support} safety={safety_status} "
            "dev={developability_status} actions=`{next_actions}`".format(**row)
        )
    lines.extend(
        [
            "",
            "## Tier Semantics",
            "",
            "- `TIER_A_REVIEW`: counterfactual PASS with independent AMP support, but still blocked by safety or developability review.",
            "- `TIER_B_SAFETY_PASS_REVIEW`: current safety signals pass, but independent AMP support is missing or insufficient.",
            "- `TIER_C_SAFETY_HOLD`: safety review block is present.",
            "- `TIER_C_NO_ORTHOGONAL_SUPPORT`: no independent AMP support or incomplete safety evidence.",
            "- `TIER_D_HOMOLOGY_REVIEW`: homology is not fully clear under current references and must be rechecked before promotion.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_tiered_lead_queue_{args.ranking_version}"
    out_dir = args.output_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing lead queue directory: {out_dir}")

    top_rows = read_csv(args.top_candidates)
    orthogonal_rows = read_csv(args.orthogonal)
    homology_rows = read_csv(args.homology)
    audit_rows = read_csv(args.audit_inputs) if args.audit_inputs.exists() else []
    queue_rows, gap_rows = build_queue_rows(
        top_rows,
        index_by_id(orthogonal_rows),
        index_by_id(homology_rows),
        index_by_id(audit_rows),
    )

    queue_path = out_dir / "tiered_lead_queue.csv"
    gaps_path = out_dir / "developability_gap_audit.csv"
    tier_a_path = out_dir / "tier_a_review_candidates.csv"
    tier_a_fasta_path = out_dir / "tier_a_review_sequences.fasta"
    shortlist_path = out_dir / "provisional_data_completion_shortlist.csv"
    write_csv(queue_path, queue_rows, list(queue_rows[0].keys()) if queue_rows else [])
    write_csv(gaps_path, gap_rows, list(gap_rows[0].keys()) if gap_rows else [])
    tier_a = [row for row in queue_rows if row["tier"] == "TIER_A_REVIEW"]
    write_csv(tier_a_path, tier_a, list(queue_rows[0].keys()) if queue_rows else [])
    write_fasta(tier_a_fasta_path, tier_a)
    shortlist = tier_a[:5]
    write_csv(shortlist_path, shortlist, list(queue_rows[0].keys()) if queue_rows else [])
    write_report(out_dir / "TIERED_LEAD_QUEUE_REPORT.md", run_id, queue_rows, gap_rows)

    inputs = [args.top_candidates, args.orthogonal, args.homology]
    if args.audit_inputs.exists():
        inputs.append(args.audit_inputs)
    manifest = {
        "run_id": run_id,
        "generated_utc": utc_now().isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "ranking_version": args.ranking_version,
        "inputs_sha256": {display_path(path): sha256_file(path) for path in inputs},
        "candidate_count": len(queue_rows),
        "tier_counts": dict(sorted(Counter(str(row["tier"]) for row in queue_rows).items())),
        "safety_status_counts": dict(sorted(Counter(str(row["safety_status"]) for row in queue_rows).items())),
        "orthogonal_amp_support_counts": dict(sorted(Counter(str(row["orthogonal_amp_support"]) for row in queue_rows).items())),
        "developability_gap_count": sum(1 for row in gap_rows if row["missing_developability_fields"]),
        "outputs": [
            display_path(out_dir / "TIERED_LEAD_QUEUE_REPORT.md"),
            display_path(queue_path),
            display_path(gaps_path),
            display_path(tier_a_path),
            display_path(tier_a_fasta_path),
            display_path(shortlist_path),
            display_path(out_dir / "manifest.json"),
        ],
        "method": {
            "purpose": "Prioritize follow-up review work; no candidate is marked wetlab-ready by this queue.",
            "tier_a": "Counterfactual PASS with independent AMP support and no current homology review note.",
            "tier_b": "Current safety signals pass but independent AMP support is missing.",
            "tier_c": "Safety hold, missing support, or incomplete evidence.",
            "tier_d": "Homology not fully clear under current references.",
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-candidates", type=Path, default=DEFAULT_TOP)
    parser.add_argument("--orthogonal", type=Path, default=DEFAULT_ORTHOGONAL)
    parser.add_argument("--homology", type=Path, default=DEFAULT_HOMOLOGY)
    parser.add_argument("--audit-inputs", type=Path, default=DEFAULT_AUDIT_INPUTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ranking-version", default="v4_master_all_biomes")
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(f"OK: lead queue {manifest['run_id']} tier_counts={manifest['tier_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
