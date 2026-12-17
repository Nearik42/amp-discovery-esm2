#!/usr/bin/env python3
"""Build an append-only orthogonal validation audit for PASS candidates."""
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
DEFAULT_TOP = PROJECT / "results/ranking_v4_counterfactual/top_candidates_v2.csv"
DEFAULT_HOMOLOGY = PROJECT / "results/homology_leakage/20260505T153500Z_homology_gate_v2_complete_sequences/candidate_homology_leakage.csv"
DEFAULT_CONSENSUS = PROJECT / "results/consensus_esm2_macrel.csv"
DEFAULT_MASTER = PROJECT / "results/CANDIDATES/processed/candidates_all332_master.csv"
DEFAULT_OUT_ROOT = PROJECT / "results/orthogonal_validation"


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index_by_id(rows: list[dict[str, str]], key: str = "candidate_id") -> dict[str, dict[str, str]]:
    return {row.get(key, ""): row for row in rows if row.get(key)}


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


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing orthogonal artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing orthogonal artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def orthogonal_amp_support(consensus: dict[str, str]) -> str:
    macrel_amp = truthy(consensus.get("macrel_amp"))
    consensus_votes = int(float(consensus.get("consensus") or 0)) if consensus else 0
    if macrel_amp and consensus_votes >= 1:
        return "AMP_SUPPORT_PRESENT"
    return "NO_INDEPENDENT_AMP_SUPPORT"


def safety_status(consensus: dict[str, str], master: dict[str, str]) -> tuple[str, list[str]]:
    blockers: list[str] = []
    hemopi2 = to_float(consensus.get("hemopi2_prob")) if consensus else None
    if hemopi2 is not None and hemopi2 >= 0.50:
        blockers.append("hemopi2_flagged")
    if consensus.get("safety_flag") == "FLAGGED":
        blockers.append("consensus_safety_flagged")

    hemopi3 = to_float(master.get("hemopi3_svm_prob")) if master else None
    if hemopi3 is not None and hemopi3 >= 0.50:
        blockers.append("hemopi3_probability_ge_0_50")
    if (master.get("hemopi3_svm_pred") or "").upper() == "HEMOLYTIC":
        blockers.append("hemopi3_pred_hemolytic")
    if truthy(master.get("high_hemolysis_risk")):
        blockers.append("high_hemolysis_risk")

    toxin = to_float(master.get("toxinpred2_score")) if master else None
    if (master.get("toxinpred2_pred") or "").lower() == "toxin" and (toxin is None or toxin >= 0.50):
        blockers.append("toxinpred2_toxin")

    if blockers:
        return "SAFETY_REVIEW_BLOCK", blockers
    if hemopi2 is None and hemopi3 is None and toxin is None:
        return "SAFETY_INCOMPLETE", ["missing_pipeline_safety_columns"]
    return "SAFETY_PASS_CURRENT_SIGNALS", []


def developability_status(master: dict[str, str]) -> tuple[str, list[str]]:
    blockers: list[str] = []
    if not master:
        return "DEVELOPABILITY_INCOMPLETE", ["missing_master_candidate_row"]
    if (master.get("aggregation_risk") or "").upper() in {"HIGH", "MODERATE"}:
        blockers.append("aggregation_review")
    if (master.get("solubility_pred") or "").upper() not in {"GOOD", "SOLUBLE"}:
        blockers.append("solubility_not_good")
    if (master.get("synthesis_feasibility") or "").upper() in {"DIFFICULT", "UNKNOWN", ""}:
        blockers.append("synthesis_feasibility_review")
    if blockers:
        return "DEVELOPABILITY_REVIEW", blockers
    return "DEVELOPABILITY_PASS_CURRENT_SIGNALS", []


def priority_class(amp_support: str, safety: str, developability: str) -> str:
    if amp_support == "AMP_SUPPORT_PRESENT" and safety.startswith("SAFETY_PASS") and developability.startswith("DEVELOPABILITY_PASS"):
        return "PRIORITY_LEAD_CURRENT_SIGNALS"
    if amp_support == "AMP_SUPPORT_PRESENT":
        return "ORTHOGONAL_SUPPORT_BUT_REVIEW_REQUIRED"
    if safety == "SAFETY_REVIEW_BLOCK":
        return "HOLD_SAFETY_REVIEW"
    return "HOLD_NO_ORTHOGONAL_AMP_SUPPORT"


def build_rows(
    top_rows: list[dict[str, str]],
    homology_by_id: dict[str, dict[str, str]],
    consensus_by_id: dict[str, dict[str, str]],
    master_by_id: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    for top in top_rows:
        cid = top["candidate_id"]
        homology = homology_by_id.get(cid, {})
        consensus = consensus_by_id.get(cid, {})
        master = master_by_id.get(cid, {})
        amp_support = orthogonal_amp_support(consensus)
        safety, safety_blockers = safety_status(consensus, master)
        developability, developability_blockers = developability_status(master)
        blockers = safety_blockers + developability_blockers
        priority = priority_class(amp_support, safety, developability)
        rows.append(
            {
                "v4_rank": top.get("v4_rank", ""),
                "candidate_id": cid,
                "biome": top.get("biome", ""),
                "sequence": homology.get("sequence", master.get("sequence", "")),
                "length": top.get("length", ""),
                "original_score_v43": top.get("original_score_v43", ""),
                "shuffled_p95": top.get("shuffled_p95", ""),
                "homology_status": homology.get("homology_status", ""),
                "best_reference_identity": homology.get("best_identity", ""),
                "macrel_prob": consensus.get("macrel_prob", ""),
                "macrel_amp": consensus.get("macrel_amp", ""),
                "macrel_consensus_votes": consensus.get("consensus", ""),
                "hemopi2_prob": consensus.get("hemopi2_prob", ""),
                "consensus_safety_flag": consensus.get("safety_flag", ""),
                "hemopi3_svm_prob": master.get("hemopi3_svm_prob", ""),
                "hemopi3_svm_pred": master.get("hemopi3_svm_pred", ""),
                "high_hemolysis_risk": master.get("high_hemolysis_risk", ""),
                "toxinpred2_score": master.get("toxinpred2_score", ""),
                "toxinpred2_pred": master.get("toxinpred2_pred", ""),
                "aggregation_risk": master.get("aggregation_risk", ""),
                "agg_score": master.get("agg_score", ""),
                "solubility_pred": master.get("solubility_pred", ""),
                "synthesis_feasibility": master.get("synthesis_feasibility", ""),
                "net_charge": master.get("net_charge", ""),
                "hydrophobicity": master.get("hydrophobicity", ""),
                "orthogonal_amp_support": amp_support,
                "safety_status": safety,
                "developability_status": developability,
                "priority_class": priority,
                "blockers": ";".join(blockers),
            }
        )
        snapshots.append({"candidate_id": cid, "ranking_v2": top, "homology": homology, "consensus": consensus, "master_candidate": master})
    return rows, snapshots


def write_report(path: Path, run_id: str, rows: list[dict[str, object]], ranking_version: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing orthogonal report: {path}")
    priority_counts = Counter(str(r["priority_class"]) for r in rows)
    amp_counts = Counter(str(r["orthogonal_amp_support"]) for r in rows)
    safety_counts = Counter(str(r["safety_status"]) for r in rows)
    dev_counts = Counter(str(r["developability_status"]) for r in rows)
    lines = [
        "# Orthogonal Lead Validation Audit",
        "",
        f"- Run ID: `{run_id}`",
        f"- Scope: {len(rows)} `PASS_COUNTERFACTUAL` candidates from `ranking_v4_counterfactual` {ranking_version}.",
        "- Interpretation: prioritization and blocker gate only; not AMP validation.",
        "",
        "## Summary",
        "",
    ]
    for label, counts in [
        ("Orthogonal AMP support", amp_counts),
        ("Safety", safety_counts),
        ("Developability", dev_counts),
        ("Priority", priority_counts),
    ]:
        lines.append(f"### {label}")
        for key, value in sorted(counts.items()):
            lines.append(f"- `{key}`: {value}")
        lines.append("")
    lines.extend(["## Candidate Calls", ""])
    for row in rows:
        lines.append(
            "- rank {v4_rank} `{candidate_id}`: `{priority_class}`; "
            "MACREL={macrel_prob}/{macrel_amp}; HemoPI2={hemopi2_prob}; blockers=`{blockers}`".format(**row)
        )
    lines.extend(
        [
            "",
            "## Method",
            "",
            "- AMP consensus uses existing `results/consensus_esm2_macrel.csv` MACREL votes as an orthogonal model signal.",
            "- Safety combines HemoPI2 consensus flags, HemoPI3 SVM columns, and ToxinPred2 columns where locally available.",
            "- Developability combines aggregation risk, solubility prediction, and synthesis feasibility where locally available.",
            "- Missing source rows are treated as incomplete rather than silently passing.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_orthogonal_gate_{args.ranking_version}"
    out_dir = args.output_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing orthogonal audit directory: {out_dir}")

    top_rows = read_csv(args.top_candidates)
    homology_by_id = index_by_id(read_csv(args.homology))
    consensus_by_id = index_by_id(read_csv(args.consensus))
    master_by_id = index_by_id(read_csv(args.master_candidates)) if args.master_candidates.exists() else {}
    rows, snapshots = build_rows(top_rows, homology_by_id, consensus_by_id, master_by_id)

    fields = list(rows[0].keys()) if rows else []
    results_path = out_dir / "orthogonal_lead_validation.csv"
    snapshot_path = out_dir / "input_candidate_snapshots.json"
    write_csv(results_path, rows, fields)
    write_json(snapshot_path, {"run_id": run_id, "snapshots": snapshots})
    write_report(out_dir / "ORTHOGONAL_VALIDATION_REPORT.md", run_id, rows, args.ranking_version)

    input_hashes = {
        display_path(args.top_candidates): sha256_file(args.top_candidates),
        display_path(args.homology): sha256_file(args.homology),
        display_path(args.consensus): sha256_file(args.consensus),
    }
    if args.master_candidates.exists():
        input_hashes[display_path(args.master_candidates)] = sha256_file(args.master_candidates)

    manifest = {
        "run_id": run_id,
        "generated_utc": utc_now().isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "ranking_version": args.ranking_version,
        "inputs_sha256": input_hashes,
        "candidate_count": len(rows),
        "priority_counts": dict(sorted(Counter(str(r["priority_class"]) for r in rows).items())),
        "orthogonal_amp_support_counts": dict(sorted(Counter(str(r["orthogonal_amp_support"]) for r in rows).items())),
        "safety_status_counts": dict(sorted(Counter(str(r["safety_status"]) for r in rows).items())),
        "developability_status_counts": dict(sorted(Counter(str(r["developability_status"]) for r in rows).items())),
        "outputs": [
            display_path(out_dir / "ORTHOGONAL_VALIDATION_REPORT.md"),
            display_path(results_path),
            display_path(snapshot_path),
            display_path(out_dir / "manifest.json"),
        ],
        "method": {
            "amp_support": "MACREL amp=true and consensus>=1 from results/consensus_esm2_macrel.csv",
            "safety": "HemoPI2/HemoPI3/ToxinPred2 local columns; any positive signal becomes SAFETY_REVIEW_BLOCK",
            "developability": "aggregation, solubility, synthesis feasibility local columns; moderate/high/difficult becomes review",
            "wetlab_position": "No candidate is considered validated or wetlab-ready by this gate alone.",
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-candidates", type=Path, default=DEFAULT_TOP)
    parser.add_argument("--homology", type=Path, default=DEFAULT_HOMOLOGY)
    parser.add_argument("--consensus", type=Path, default=DEFAULT_CONSENSUS)
    parser.add_argument("--master-candidates", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--ranking-version", default="v2")
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(f"OK: orthogonal audit {manifest['run_id']} priority_counts={manifest['priority_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
