#!/usr/bin/env python3
"""Complete local developability heuristics for Tier A review candidates."""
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

DEFAULT_TIER_A = (
    PROJECT
    / "results/lead_queue/20260505T234000Z_tiered_lead_queue_v4_master_all_biomes/tier_a_review_candidates.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "results/developability_completion"


HYDROPHOBIC_AA = set("AILMFWVP")
SOLUBILITY_SCALE = {
    "A": 0.0,
    "C": -0.1,
    "D": 0.6,
    "E": 0.6,
    "F": -0.8,
    "G": 0.0,
    "H": 0.2,
    "I": -0.7,
    "K": 0.8,
    "L": -0.7,
    "M": -0.4,
    "N": 0.3,
    "P": 0.3,
    "Q": 0.3,
    "R": 0.8,
    "S": 0.1,
    "T": 0.0,
    "V": -0.5,
    "W": -0.9,
    "Y": -0.4,
}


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
        raise FileExistsError(f"Refusing to overwrite existing developability artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing developability artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def net_charge(sequence: str) -> float:
    seq = sequence.upper()
    return float(sum(1 for aa in seq if aa in "KR") - sum(1 for aa in seq if aa in "DE") + sum(0.5 for aa in seq if aa == "H"))


def hydrophobic_fraction(sequence: str) -> float:
    seq = sequence.upper()
    return round(sum(1 for aa in seq if aa in HYDROPHOBIC_AA) / max(len(seq), 1), 4)


def predict_aggregation_risk_local(sequence: str) -> dict[str, object]:
    """Mirror the repo's sequence-only aggregation heuristic without numpy/pandas imports."""
    seq = sequence.upper()
    current_stretch = 0
    max_h_stretch = 0
    h_stretches = 0
    for aa in seq:
        if aa in HYDROPHOBIC_AA:
            current_stretch += 1
            max_h_stretch = max(max_h_stretch, current_stretch)
        else:
            if current_stretch >= 4:
                h_stretches += 1
            current_stretch = 0
    if current_stretch >= 4:
        h_stretches += 1

    h_frac = hydrophobic_fraction(seq)
    charge = net_charge(seq)
    cys_frac = seq.count("C") / max(len(seq), 1)
    score = 0.0
    flags: list[str] = []
    if max_h_stretch >= 5:
        score += 0.4
        flags.append(f"long_hydrophobic_stretch_{max_h_stretch}")
    elif max_h_stretch >= 4:
        score += 0.2
        flags.append(f"hydrophobic_stretch_{max_h_stretch}")
    if h_frac > 0.6:
        score += 0.3
        flags.append(f"high_hydrophobic_frac_{h_frac:.2f}")
    elif h_frac > 0.5:
        score += 0.15
    if abs(charge) < 2:
        score += 0.2
        flags.append(f"low_net_charge_{charge:.1f}")
    if cys_frac > 0.1:
        score += 0.1
        flags.append(f"cysteine_rich_{cys_frac:.2f}")
    score = min(score, 1.0)
    if score >= 0.5:
        label = "HIGH"
    elif score >= 0.25:
        label = "MODERATE"
    else:
        label = "LOW"
    return {
        "aggregation_score": round(score, 3),
        "aggregation_risk": label,
        "max_hydrophobic_stretch": max_h_stretch,
        "hydrophobic_fraction": h_frac,
        "net_charge_agg": charge,
        "aggregation_flags": "|".join(flags),
    }


def predict_solubility_local(sequence: str) -> dict[str, object]:
    seq = sequence.upper()
    scores = [SOLUBILITY_SCALE.get(aa, 0.0) for aa in seq]
    mean_score = sum(scores) / len(scores) if scores else 0.0
    if mean_score > 0.1:
        label = "SOLUBLE"
    elif mean_score > -0.2:
        label = "MODERATE"
    else:
        label = "POOR"
    return {"solubility_score": round(mean_score, 3), "solubility_label": label}


def synthesis_feasibility(sequence: str, aggregation_risk: str, solubility_label: str) -> str:
    length = len(sequence)
    cys_count = sequence.upper().count("C")
    if length <= 25 and aggregation_risk == "LOW" and solubility_label in {"SOLUBLE", "MODERATE"} and cys_count <= 2:
        return "EASY"
    if length <= 45 and aggregation_risk != "HIGH" and solubility_label != "POOR" and cys_count <= 4:
        return "MODERATE"
    return "DIFFICULT"


def local_developability_call(aggregation_risk: str, solubility_label: str, synthesis: str) -> str:
    if aggregation_risk == "HIGH" or solubility_label == "POOR" or synthesis == "DIFFICULT":
        return "LOCAL_DEVELOPABILITY_REVIEW"
    if aggregation_risk == "LOW" and solubility_label in {"SOLUBLE", "MODERATE"} and synthesis in {"EASY", "MODERATE"}:
        return "LOCAL_DEVELOPABILITY_PASS"
    return "LOCAL_DEVELOPABILITY_REVIEW"


def build_rows(tier_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in tier_rows:
        seq = row.get("sequence", "").strip().upper()
        agg = predict_aggregation_risk_local(seq)
        sol = predict_solubility_local(seq)
        synth = synthesis_feasibility(seq, str(agg["aggregation_risk"]), str(sol["solubility_label"]))
        local_call = local_developability_call(str(agg["aggregation_risk"]), str(sol["solubility_label"]), synth)
        rows.append(
            {
                "lead_rank": row.get("lead_rank", ""),
                "candidate_id": row.get("candidate_id", ""),
                "tier": row.get("tier", ""),
                "biome": row.get("biome", ""),
                "sequence": seq,
                "length": len(seq),
                "original_score_v43": row.get("original_score_v43", ""),
                "shuffled_p95": row.get("shuffled_p95", ""),
                "macrel_prob": row.get("macrel_prob", ""),
                "hemopi2_prob": row.get("hemopi2_prob", ""),
                "existing_safety_status": row.get("safety_status", ""),
                "existing_blockers": row.get("blockers", ""),
                "local_net_charge": net_charge(seq),
                "local_hydrophobic_fraction": hydrophobic_fraction(seq),
                "aggregation_score": agg["aggregation_score"],
                "aggregation_risk": agg["aggregation_risk"],
                "max_hydrophobic_stretch": agg["max_hydrophobic_stretch"],
                "aggregation_flags": agg["aggregation_flags"],
                "solubility_score": sol["solubility_score"],
                "solubility_pred": sol["solubility_label"],
                "synthesis_feasibility": synth,
                "local_developability_call": local_call,
                "promotion_note": "still_requires_external_safety_and_manual_review",
            }
        )
    return rows


def write_report(path: Path, run_id: str, rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing developability report: {path}")
    call_counts = Counter(str(row["local_developability_call"]) for row in rows)
    agg_counts = Counter(str(row["aggregation_risk"]) for row in rows)
    sol_counts = Counter(str(row["solubility_pred"]) for row in rows)
    synth_counts = Counter(str(row["synthesis_feasibility"]) for row in rows)
    lines = [
        "# Tier A Developability Completion",
        "",
        f"- Run ID: `{run_id}`",
        f"- Scope: {len(rows)} Tier A review candidates.",
        "- Interpretation: local deterministic developability heuristics only; not external safety validation.",
        "",
        "## Summary",
        "",
        "### Local developability call",
    ]
    for key, count in sorted(call_counts.items()):
        lines.append(f"- `{key}`: {count}")
    lines.append("")
    for label, counts in [("Aggregation", agg_counts), ("Solubility", sol_counts), ("Synthesis", synth_counts)]:
        lines.append(f"### {label}")
        for key, count in sorted(counts.items()):
            lines.append(f"- `{key}`: {count}")
        lines.append("")
    lines.extend(["## Candidate Calls", ""])
    for row in rows:
        lines.append(
            "- #{lead_rank} `{candidate_id}`: `{local_developability_call}`; "
            "aggregation={aggregation_risk}, solubility={solubility_pred}, synthesis={synthesis_feasibility}, "
            "existing_safety={existing_safety_status}".format(**row)
        )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- HemoPI2/ToxinPred3 are not rerun by this artifact.",
            "- Existing safety blockers remain active.",
            "- Candidates still require external safety, homology completion with dbAMP/CAMP, and manual wetlab review before promotion.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def build(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}_tier_a_developability_completion"
    out_dir = args.output_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing developability completion directory: {out_dir}")

    tier_rows = read_csv(args.tier_a_candidates)
    rows = build_rows(tier_rows)
    output_path = out_dir / "tier_a_developability_completion.csv"
    write_csv(output_path, rows, list(rows[0].keys()) if rows else [])
    write_report(out_dir / "TIER_A_DEVELOPABILITY_COMPLETION_REPORT.md", run_id, rows)
    manifest = {
        "run_id": run_id,
        "generated_utc": utc_now().isoformat(),
        "git_commit": git_commit(),
        "history_policy": "append_only_no_legacy_result_deletion",
        "inputs_sha256": {display_path(args.tier_a_candidates): sha256_file(args.tier_a_candidates)},
        "candidate_count": len(rows),
        "local_developability_call_counts": dict(sorted(Counter(str(row["local_developability_call"]) for row in rows).items())),
        "aggregation_counts": dict(sorted(Counter(str(row["aggregation_risk"]) for row in rows).items())),
        "solubility_counts": dict(sorted(Counter(str(row["solubility_pred"]) for row in rows).items())),
        "synthesis_counts": dict(sorted(Counter(str(row["synthesis_feasibility"]) for row in rows).items())),
        "outputs": [
            display_path(out_dir / "TIER_A_DEVELOPABILITY_COMPLETION_REPORT.md"),
            display_path(output_path),
            display_path(out_dir / "manifest.json"),
        ],
        "method": {
            "aggregation": "Mirrors esm2_amp.screening.developability.predict_aggregation_risk without importing numpy/pandas.",
            "solubility": "Mirrors esm2_amp.screening.developability.predict_solubility without importing numpy/pandas.",
            "synthesis": "local heuristic based on length, aggregation, solubility, and cysteine count",
            "scope": "Tier A review candidates only; external safety tools are not rerun here.",
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier-a-candidates", type=Path, default=DEFAULT_TIER_A)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    manifest = build(parse_args(argv))
    print(f"OK: tier-a developability {manifest['run_id']} counts={manifest['local_developability_call_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
