#!/usr/bin/env python3
"""
Candidate-level counterfactual scoring for the ESM2-AMP MLP forensic pack.

Generates destructive/counterfactual variants of top candidates, embeds them with
ESM-2, scores with the v4.3 production MLP, and writes per-candidate robustness
summaries. CPU-only by default; no source data mutation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from load_production_model import load_production_model  # noqa: E402

AA = set("ACDEFGHIKLMNPQRSTVWY")
HYDRO_DISRUPT = str.maketrans({"L": "S", "I": "S", "V": "S", "F": "A", "W": "A", "Y": "A", "M": "S"})
CHARGE_NEUTRAL = str.maketrans({"K": "Q", "R": "Q", "H": "N"})

ESM_MODEL = None
ESM_TOKENIZER = None


def load_esm2(device: str = "cpu"):
    global ESM_MODEL, ESM_TOKENIZER
    if ESM_MODEL is not None:
        return
    log.info("Loading ESM-2 650M (%s)...", device)
    from transformers import AutoModel, AutoTokenizer
    ESM_TOKENIZER = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    ESM_MODEL = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D")
    ESM_MODEL.to(device)
    ESM_MODEL.eval()
    log.info("ESM-2 loaded.")


def mean_pool_residue_tokens(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool only real residue tokens, excluding padding and ESM special tokens."""
    residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
    residue_counts = residue_mask.sum(dim=1)
    if torch.any(residue_counts == 0):
        raise ValueError("Cannot pool an empty residue sequence")
    mask = residue_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / residue_counts.unsqueeze(-1).to(dtype=last_hidden_state.dtype)


def embed_sequences(sequences: List[str], batch_size: int = 8, device: str = "cpu") -> np.ndarray:
    load_esm2(device=device)
    all_embeddings = []
    t0 = time.time()
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        inputs = ESM_TOKENIZER(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=102,
            return_special_tokens_mask=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        special_tokens_mask = inputs.pop("special_tokens_mask")
        with torch.no_grad():
            outputs = ESM_MODEL(**inputs)
        embeddings = mean_pool_residue_tokens(
            outputs.last_hidden_state,
            inputs["attention_mask"],
            special_tokens_mask,
        )
        all_embeddings.append(embeddings.cpu().numpy())
        done = min(i + batch_size, len(sequences))
        if done == len(sequences) or done % max(batch_size * 10, 80) == 0:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            log.info("Embedded %d/%d sequences (%.2f seq/s)", done, len(sequences), rate)
    return np.vstack(all_embeddings)


def clean_seq(seq: str) -> str:
    return "".join(ch for ch in str(seq).upper().strip() if ch in AA)


def read_candidates(path: Path, limit: int, source_run: str) -> List[Dict[str, str]]:
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows in {path}")

    # Normalize common column names.
    out = []
    for idx, row in enumerate(rows[:limit], start=1):
        seq = clean_seq(row.get("sequence") or row.get("Sequence") or "")
        if not seq:
            continue
        cid = row.get("candidate_id") or row.get("id") or row.get("ID") or row.get("Candidate") or f"candidate_{idx:03d}"
        biome = row.get("biome") or row.get("Biome") or "unknown"
        source_score = row.get("ranking_score_raw") or row.get("esm2_score") or row.get("ESM2_Score") or row.get("amp_score") or ""
        out.append({
            "run": source_run,
            "rank": str(idx),
            "candidate_id": cid,
            "biome": biome,
            "sequence": seq,
            "length": str(len(seq)),
            "source_score": str(source_score),
        })
    return out


def shuffled(seq: str, rng: random.Random) -> str:
    chars = list(seq)
    # Avoid accidentally returning identical sequence for short/repetitive candidates if possible.
    for _ in range(20):
        rng.shuffle(chars)
        s = "".join(chars)
        if s != seq:
            return s
    return "".join(chars)


def helixbreaker(seq: str) -> str:
    chars = list(seq)
    if not chars:
        return seq
    # Replace every ~7th residue starting near the middle with P/G, preserving length.
    for pos in range(4, len(chars), 7):
        chars[pos] = "P" if chars[pos] != "P" else "G"
    return "".join(chars)


def terminal_trunc(seq: str) -> str:
    if len(seq) <= 12:
        return seq
    trim = max(2, round(len(seq) * 0.1))
    return seq[trim:-trim] if len(seq) - 2 * trim >= 6 else seq


def variants_for_candidate(row: Dict[str, str], n_shuffles: int, seed: int) -> List[Dict[str, str]]:
    seq = row["sequence"]
    rng = random.Random(seed + int(hashlib.md5(row["candidate_id"].encode()).hexdigest()[:8], 16))
    variants = [
        {**row, "variant_type": "original", "variant_index": "0", "variant_sequence": seq},
        {**row, "variant_type": "reversed", "variant_index": "0", "variant_sequence": seq[::-1]},
        {**row, "variant_type": "charge_neutralized", "variant_index": "0", "variant_sequence": seq.translate(CHARGE_NEUTRAL)},
        {**row, "variant_type": "hydrophobicity_disrupted", "variant_index": "0", "variant_sequence": seq.translate(HYDRO_DISRUPT)},
        {**row, "variant_type": "helixbreaker", "variant_index": "0", "variant_sequence": helixbreaker(seq)},
        {**row, "variant_type": "terminal_trunc", "variant_index": "0", "variant_sequence": terminal_trunc(seq)},
    ]
    for i in range(n_shuffles):
        variants.append({**row, "variant_type": "shuffled", "variant_index": str(i), "variant_sequence": shuffled(seq, rng)})
    return variants


def score_variants(variants: List[Dict[str, str]], batch_size: int, device: str) -> List[Dict[str, str]]:
    seqs = [v["variant_sequence"] for v in variants]
    embeddings = embed_sequences(seqs, batch_size=batch_size, device=device)
    model, threshold_broad, threshold_precision = load_production_model()
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.FloatTensor(embeddings))).numpy()
    for v, p in zip(variants, probs):
        v["score_v43"] = f"{float(p):.6f}"
        v["above_broad_0_41"] = str(bool(float(p) >= threshold_broad))
        v["above_precision_0_50"] = str(bool(float(p) >= threshold_precision))
    return variants


def quantile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.quantile(np.asarray(values), q))


def summarize(scored: List[Dict[str, str]]) -> List[Dict[str, object]]:
    by_id: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in scored:
        by_id[row["candidate_id"]].append(row)
    summaries: List[Dict[str, object]] = []
    for cid, rows in by_id.items():
        base = rows[0]
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["variant_type"]].append(float(r["score_v43"]))
        orig = by_type["original"][0]
        shuf = by_type.get("shuffled", [])
        destructive_types = ["reversed", "charge_neutralized", "hydrophobicity_disrupted", "helixbreaker", "terminal_trunc"]
        destructive_scores = {t: by_type[t][0] for t in destructive_types if by_type.get(t)}
        n_destructive_drop_02 = sum(1 for s in destructive_scores.values() if orig - s >= 0.20)
        shuffled_max = max(shuf) if shuf else float("nan")
        shuffled_p95 = quantile(shuf, 0.95) if shuf else float("nan")
        shuffled_pct_prec = float(np.mean(np.asarray(shuf) >= 0.50)) if shuf else float("nan")
        shuffled_pct_broad = float(np.mean(np.asarray(shuf) >= 0.41)) if shuf else float("nan")

        # Conservative classification: this is a plausibility tier, not biology.
        if orig < 0.50:
            verdict = "NOT_MLP_POSITIVE"
        elif (not np.isnan(shuffled_p95)) and shuffled_p95 < 0.50 and destructive_scores.get("reversed", 1) < 0.50 and n_destructive_drop_02 >= 2:
            verdict = "PASS_COUNTERFACTUAL"
        elif (not np.isnan(shuffled_p95)) and shuffled_p95 >= orig - 0.05:
            verdict = "FAIL_COMPOSITION_LIKE"
        elif shuffled_pct_prec >= 0.50:
            verdict = "REVIEW_SHUFFLE_SENSITIVE"
        else:
            verdict = "REVIEW_PARTIAL"

        summaries.append({
            "rank": int(base["rank"]),
            "candidate_id": cid,
            "biome": base["biome"],
            "length": int(base["length"]),
            "source_score": base.get("source_score", ""),
            "original_score_v43": round(orig, 6),
            "reversed_score": round(destructive_scores.get("reversed", float("nan")), 6),
            "charge_neutralized_score": round(destructive_scores.get("charge_neutralized", float("nan")), 6),
            "hydrophobicity_disrupted_score": round(destructive_scores.get("hydrophobicity_disrupted", float("nan")), 6),
            "helixbreaker_score": round(destructive_scores.get("helixbreaker", float("nan")), 6),
            "terminal_trunc_score": round(destructive_scores.get("terminal_trunc", float("nan")), 6),
            "shuffled_n": len(shuf),
            "shuffled_mean": round(float(np.mean(shuf)), 6) if shuf else None,
            "shuffled_median": round(float(np.median(shuf)), 6) if shuf else None,
            "shuffled_p95": round(shuffled_p95, 6) if shuf else None,
            "shuffled_max": round(shuffled_max, 6) if shuf else None,
            "shuffled_pct_above_broad_0_41": round(shuffled_pct_broad, 4) if shuf else None,
            "shuffled_pct_above_precision_0_50": round(shuffled_pct_prec, 4) if shuf else None,
            "n_destructive_drop_ge_0_20": n_destructive_drop_02,
            "counterfactual_verdict": verdict,
        })
    return sorted(summaries, key=lambda r: int(r["rank"]))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, input_csv: Path, summaries: List[Dict[str, object]], n_shuffles: int) -> None:
    counts = defaultdict(int)
    for r in summaries:
        counts[str(r["counterfactual_verdict"])] += 1
    lines = [
        "# Candidate Counterfactual Scoring Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Input candidates: `{input_csv.relative_to(PROJECT) if input_csv.is_relative_to(PROJECT) else input_csv}`",
        f"Candidates scored: **{len(summaries)}**",
        f"Shuffles per candidate: **{n_shuffles}**",
        "",
        "## Verdict Counts",
        "",
    ]
    for k in sorted(counts):
        lines.append(f"- **{k}:** {counts[k]}")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `PASS_COUNTERFACTUAL`: original remains high while shuffled/reversed/destructive variants drop materially. This is the strongest offline evidence for sequence-specific signal.",
        "- `REVIEW_PARTIAL`: some destructive variants drop, but evidence is incomplete or shuffled variants remain borderline.",
        "- `REVIEW_SHUFFLE_SENSITIVE`: many shuffled variants still score above precision threshold; composition sensitivity likely.",
        "- `FAIL_COMPOSITION_LIKE`: shuffled distribution stays essentially as high as original. Treat as composition-driven AMP-like hypothesis only.",
        "- `NOT_MLP_POSITIVE`: production v4.3 no longer scores the original above precision threshold.",
        "",
        "## Top Rows",
        "",
        "| Rank | Candidate | Original | Shuf p95 | Shuf %≥0.50 | Reversed | Charge-neutral | Hydro-disrupt | Verdict |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in summaries[:30]:
        lines.append(
            f"| {r['rank']} | `{r['candidate_id']}` | {r['original_score_v43']} | {r['shuffled_p95']} | {r['shuffled_pct_above_precision_0_50']} | {r['reversed_score']} | {r['charge_neutralized_score']} | {r['hydrophobicity_disrupted_score']} | {r['counterfactual_verdict']} |"
        )
    lines.extend([
        "",
        "## Claim Policy",
        "",
        "Counterfactual pass/fail is still not wet-lab validation. It only tells us whether the MLP score behaves like a sequence-sensitive signal rather than a pure composition artefact.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=PROJECT / "results" / "ranking_v3" / "top50_candidates.csv")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--shuffles", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--source-run",
        default=None,
        help="Stable source-run label to stamp into audit-compatible summary rows.",
    )
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    out_dir = args.out_dir
    if out_dir is None:
        packs = sorted((PROJECT / "results" / "mlp_forensics").glob("*/"))
        if not packs:
            raise SystemExit("No forensic pack directory found. Run mlp_forensic_pack.py first or pass --out-dir.")
        out_dir = packs[-1]
    out_dir.mkdir(parents=True, exist_ok=True)

    source_run = args.source_run or args.input.stem
    candidates = read_candidates(args.input, args.limit, source_run)
    log.info("Loaded %d candidates from %s", len(candidates), args.input)
    variants: List[Dict[str, str]] = []
    for row in candidates:
        variants.extend(variants_for_candidate(row, args.shuffles, args.seed))
    log.info("Generated %d variants (%d candidates × %d-ish variants)", len(variants), len(candidates), args.shuffles + 6)

    t0 = time.time()
    scored = score_variants(variants, batch_size=args.batch_size, device=args.device)
    elapsed = time.time() - t0
    summaries = summarize(scored)

    write_csv(out_dir / "candidate_counterfactual_variants.csv", scored)
    write_csv(out_dir / "candidate_counterfactual_summary.csv", summaries)
    write_csv(out_dir / "combined_counterfactual_summary.csv", summaries)
    write_csv(
        out_dir / "counterfactual_pass_candidates.csv",
        [r for r in summaries if r.get("counterfactual_verdict") == "PASS_COUNTERFACTUAL"],
    )
    write_report(out_dir / "CANDIDATE_COUNTERFACTUAL_REPORT.md", args.input, summaries, args.shuffles)

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest["candidate_counterfactuals"] = {
        "input": str(args.input.relative_to(PROJECT) if args.input.is_relative_to(PROJECT) else args.input),
        "source_run": source_run,
        "limit": args.limit,
        "candidates_scored": len(candidates),
        "shuffles_per_candidate": args.shuffles,
        "variants_scored": len(scored),
        "elapsed_s": round(elapsed, 1),
        "verdict_counts": dict(sorted({str(k): sum(1 for r in summaries if r["counterfactual_verdict"] == k) for k in set(r["counterfactual_verdict"] for r in summaries)}.items())),
    }
    manifest["files"] = sorted(p.name for p in out_dir.iterdir())
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(manifest["candidate_counterfactuals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
