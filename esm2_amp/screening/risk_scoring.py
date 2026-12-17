"""Risk scoring stage: ToxinPred3 + HemoPI2 for all candidates.

Runs hemolysis prediction (HemoPI2, ESM2-t6 embeddings) and general
toxicity prediction (ToxinPred3, hybrid model) for every candidate.

Outputs candidates_risk_scored.csv with added columns:
  hemopi2_prob, hemopi2_pred,
  toxinpred3_score, toxinpred3_pred,
  has_nonstandard_aa, safety_flag, x_substituted

Safety stack version: 2.1.0
  - ToxinPred3 (hybrid model, AUROC 0.98) 
  - HemoPI2 (ESM2-t6 embeddings)
  - Non-standard amino acid handling with X→A substitution
  - HemoPI3 AAC helpers retained for append-only audit/fallback comparison
"""
import csv
import os
import json
import logging
import subprocess
import tempfile
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SAFETY_STACK_VERSION = "2.1.0"
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
NONSTANDARD_AAS = set("XBZUOJ")
HEMOLYSIS_THRESHOLD = 0.5   # HemoPI2 default
TOXICITY_THRESHOLD = 0.5    # ToxinPred3 default

# Venv paths for isolated tool environments
TOXINPRED3_VENV = os.path.join(os.path.dirname(__file__), "..", "..", "venvs", "toxinpred3")
HEMOPI2_VENV = os.path.join(os.path.dirname(__file__), "..", "..", "venvs", "hemopi2")


def _env_with_venv_first(venv_path: str) -> dict[str, str]:
    """Return an environment where unqualified child `python` resolves to the tool venv.

    HemoPI2's CLI shells out to helper scripts using the bare command `python`.
    Without this PATH prefix those helpers run under the host interpreter and miss
    package dependencies such as pandas.
    """
    env = os.environ.copy()
    venv_bin = os.path.join(os.path.abspath(venv_path), "bin")
    if os.path.isdir(venv_bin):
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    return env


# ---------------------------------------------------------------------------
# Non-standard amino acid detection
# ---------------------------------------------------------------------------

def flag_nonstandard_aa(sequence: str) -> bool:
    """Return True if sequence contains non-standard amino acids (X, B, Z, U, O, J)."""
    return bool(NONSTANDARD_AAS.intersection(sequence.upper()))


def compute_aac(sequence: str) -> dict[str, float]:
    """Compute amino-acid composition over the 20 canonical residues.

    Kept for backward-compatible HemoPI3-SVM checks and legacy safety tests.
    Non-canonical residues are ignored in the denominator.
    """
    seq = (sequence or "").upper()
    canonical = [aa for aa in seq if aa in AMINO_ACIDS]
    denom = float(len(canonical))
    if denom == 0:
        return {aa: 0.0 for aa in AMINO_ACIDS}
    return {aa: canonical.count(aa) / denom for aa in AMINO_ACIDS}


def sequences_to_aac_matrix(sequences: list[str]) -> np.ndarray:
    """Return an AAC feature matrix in canonical `AMINO_ACIDS` order."""
    return np.array(
        [[compute_aac(seq)[aa] for aa in AMINO_ACIDS] for seq in sequences],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# ToxinPred3 wrapper (replaces ToxinPred2)
# ---------------------------------------------------------------------------

def _get_toxinpred3_python() -> str:
    """Get path to ToxinPred3 venv python, falling back to system."""
    venv_python = os.path.join(os.path.abspath(TOXINPRED3_VENV), "bin", "python3")
    if os.path.exists(venv_python):
        return venv_python
    return "python3"


def _run_toxinpred3_cli(sequences: list[str], project_root: str, batch_size: int = 500) -> dict:
    """Run ToxinPred3 via CLI using isolated venv.

    Uses hybrid model (-m 2) for best accuracy (AUROC 0.98).

    Args:
        sequences: list of peptide sequences
        project_root: project root for temp dir
        batch_size: sequences per CLI call

    Returns:
        dict: {sequence: (score, prediction)} where prediction is "Toxin"/"Non-Toxin"
    """
    results = {}
    total = len(sequences)
    python_bin = _get_toxinpred3_python()

    for batch_start in range(0, total, batch_size):
        batch = sequences[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size

        with tempfile.TemporaryDirectory(prefix="toxinpred3_") as tmpdir:
            # ToxinPred3 hybrid model (-m 2) = ML + MERCI motifs (AUROC 0.98)
            # NOTE: ToxinPred3 writes temp files (seq.aac, Sequence_1, etc.) in CWD
            # NOTE: Single-sequence batches crash (np.loadtxt 1D bug). Pad with dummy if needed.
            padded = list(batch)
            if len(batch) == 1:
                padded.append("AAAAAAAAAAAAAAAAAAAA")  # dummy 20-AA padding sequence
                log.debug("Padded single sequence batch with dummy for ToxinPred3 compatibility")

            input_fasta = os.path.join(tmpdir, "input.fasta")
            output_csv = os.path.join(tmpdir, "output.csv")

            with open(input_fasta, "w") as f:
                for i, seq in enumerate(padded):
                    f.write(f">seq_{batch_start + i}\n{seq}\n")

            cmd = [
                python_bin, "-m", "toxinpred3.python_scripts.toxinpred3",
                "-i", input_fasta,
                "-o", output_csv,
                "-t", str(TOXICITY_THRESHOLD),
                "-m", "2",  # hybrid model (best accuracy)
                "-d", "2",  # display all
            ]

            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=300,
                    cwd=tmpdir,  # CRITICAL: TP3 writes temp files in CWD
                    env=_env_with_venv_first(TOXINPRED3_VENV),
                )
            except subprocess.TimeoutExpired:
                log.error(f"ToxinPred3 batch {batch_num}/{total_batches} timed out")
                continue
            except FileNotFoundError:
                log.error(f"ToxinPred3 not found. Install via: scripts/setup_safety_venvs.sh")
                raise

            if proc.returncode != 0:
                log.error(f"ToxinPred3 batch {batch_num}/{total_batches} failed: {proc.stderr[:500]}")
                continue

            # Parse output CSV — Hybrid model outputs: Subject, ML Score, MERCI Score Pos/Neg, Hybrid Score, Prediction, PPV
            # IMPORTANT: TP3 Subject = FASTA header (seq_0, seq_1...), NOT the sequence itself.
            # We need to map back to the actual sequence using the index.
            # Build index→seq map from padded list
            idx_to_seq = {f"seq_{batch_start + i}": seq for i, seq in enumerate(padded)}
            
            if os.path.exists(output_csv):
                with open(output_csv) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        subject = row.get("Subject", "")
                        # Map FASTA header back to actual sequence
                        actual_seq = idx_to_seq.get(subject, "")
                        # Skip padding dummy
                        if actual_seq == "AAAAAAAAAAAAAAAAAAAA":
                            continue
                        # Hybrid model: use Hybrid Score; ML model: use ML Score
                        score = float(row.get("Hybrid Score", row.get("ML Score", 0)))
                        pred = row.get("Prediction", "Non-Toxin")
                        if actual_seq:
                            results[actual_seq] = (score, pred)

            log.info(f"ToxinPred3 batch {batch_num}/{total_batches}: {len(batch)} seqs → {len(results)} total results")

    return results


# ---------------------------------------------------------------------------
# HemoPI2 wrapper (replaces HemoPI3-SVM)
# ---------------------------------------------------------------------------

def _get_hemopi2_python() -> str:
    """Get path to HemoPI2 venv python, falling back to system."""
    venv_python = os.path.join(os.path.abspath(HEMOPI2_VENV), "bin", "python3")
    if os.path.exists(venv_python):
        return venv_python
    return "python3"


def _run_hemopi2(sequences: list[str], batch_size: int = 200) -> dict:
    """Run HemoPI2 (ESM2-t6 embeddings) via CLI from isolated venv.

    Args:
        sequences: list of peptide sequences
        batch_size: sequences per CLI call

    Returns:
        dict: {sequence: (prob, prediction)} where prediction is "HEMOLYTIC"/"NON-HEMOLYTIC"
    """
    results = {}
    total = len(sequences)
    python_bin = _get_hemopi2_python()

    for batch_start in range(0, total, batch_size):
        batch = sequences[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size

        with tempfile.TemporaryDirectory(prefix="hemopi2_") as tmpdir:
            input_fasta = os.path.join(tmpdir, "input.fasta")

            with open(input_fasta, "w") as f:
                for i, seq in enumerate(batch):
                    f.write(f">seq_{batch_start + i}\n{seq}\n")

            # HemoPI2 requires -wd (working directory) and writes output there
            work_dir = os.path.join(tmpdir, "work")
            os.makedirs(work_dir, exist_ok=True)
            output_name = "output.csv"

            cmd = [
                python_bin, "-m", "hemopi2.python_scripts.hemopi2_classification",
                "-i", input_fasta,
                "-o", output_name,
                "-wd", work_dir,
                "-m", "1",   # Model 1: RF (default, fast)
                "-d", "2",   # Display all
            ]

            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=600,
                    cwd=tmpdir,
                    env=_env_with_venv_first(HEMOPI2_VENV),
                )
            except subprocess.TimeoutExpired:
                log.error(f"HemoPI2 batch {batch_num}/{total_batches} timed out")
                continue
            except FileNotFoundError:
                log.error("HemoPI2 not found. Install via: scripts/setup_safety_venvs.sh")
                raise

            if proc.returncode != 0:
                log.error(f"HemoPI2 batch {batch_num}/{total_batches} failed: {proc.stderr[:500]}")
                continue

            # HemoPI2 writes output to work_dir/output_name
            # IMPORTANT: HemoPI2 truncates sequences >40 AA in its Sequence column,
            # so we MUST map back via SeqID (FASTA header = seq_N) to the actual sequence.
            idx_to_seq = {f"seq_{batch_start + i}": seq for i, seq in enumerate(batch)}
            
            actual_output = os.path.join(work_dir, output_name)
            if os.path.exists(actual_output):
                with open(actual_output) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        seq_id = row.get("SeqID", "")
                        actual_seq = idx_to_seq.get(seq_id, "")
                        # HemoPI2 output columns: SeqID, Sequence, ML Score, Prediction
                        prob = float(row.get("ML Score", row.get("Hemolytic_Prob", 0)))
                        pred_raw = row.get("Prediction", "")
                        # Normalize prediction to HEMOLYTIC/NON-HEMOLYTIC
                        if pred_raw.lower().startswith("non"):
                            pred = "NON-HEMOLYTIC"
                        elif pred_raw.lower().startswith("hemo"):
                            pred = "HEMOLYTIC"
                        else:
                            pred = "HEMOLYTIC" if prob >= HEMOLYSIS_THRESHOLD else "NON-HEMOLYTIC"
                        if actual_seq:
                            results[actual_seq] = (prob, pred)

            log.info(f"HemoPI2 batch {batch_num}/{total_batches}: {len(batch)} seqs → {len(results)} total results")

    return results


# ---------------------------------------------------------------------------
# Main risk scoring
# ---------------------------------------------------------------------------

def run_risk_scoring(
    candidates_csv: str,
    output_csv: str,
    project_root: str,
    hemolysis_threshold: float = HEMOLYSIS_THRESHOLD,
    toxicity_threshold: float = TOXICITY_THRESHOLD,
    run_id: str = "unknown_run"
) -> dict:
    """Main risk scoring function.

    Uses ToxinPred3 (hybrid, AUROC 0.98) + HemoPI2 (ESM2-t6) as primary tools.
    Non-standard AA sequences (X/B/Z) get X→A substitution and are scored with
    SAFE_X_SUBSTITUTED / FLAGGED_X_SUBSTITUTED flags.

    Args:
        candidates_csv: path to candidates CSV
        output_csv: where to write candidates_risk_scored.csv
        project_root: project root directory
        hemolysis_threshold: flag above this probability as high hemolysis risk
        toxicity_threshold: flag above this score as toxic
        run_id: run identifier

    Returns:
        stats dict with counts
    """
    log.info(f"Loading candidates from {candidates_csv}")
    df = pd.read_csv(candidates_csv)
    log.info(f"Loaded {len(df)} candidates | safety_stack v{SAFETY_STACK_VERSION}")

    # Add safety stack version
    df["safety_stack_version"] = SAFETY_STACK_VERSION

    # Primary cache: check for precomputed all-266 predictions
    primary_cache = os.path.join(project_root, "results/processed/risk_predictions_all266.json")
    all_preds = {}
    if os.path.exists(primary_cache):
        log.info(f"Loading precomputed risk predictions from {primary_cache}")
        with open(primary_cache) as f_cache:
            all_preds = json.load(f_cache)
        log.info(f"Found {len(all_preds)} precomputed predictions")

    # Normalize column names
    col_map = {
        "id": "candidate_id",
        "source": "biome",
        "score": "esm2_score",
        "hydrophobic_frac": "hydrophobic_fraction",
        "mu_h": "hydrophobic_moment",
    }
    for old, new in col_map.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)

    if "candidate_id" not in df.columns:
        df["candidate_id"] = df.index.map(lambda i: f"CAND_{i:06d}")
    if "length_aa" not in df.columns and "sequence" in df.columns:
        df["length_aa"] = df["sequence"].str.len()
    if "run_id" not in df.columns:
        df["run_id"] = run_id

    # ---- Non-standard amino acid flagging ----
    if "sequence" in df.columns:
        df["has_nonstandard_aa"] = df["sequence"].apply(flag_nonstandard_aa)
        n_nonstandard = df["has_nonstandard_aa"].sum()
        if n_nonstandard > 0:
            log.warning(f"{n_nonstandard} sequences contain non-standard amino acids (X/B/Z/U/O/J)")
    else:
        df["has_nonstandard_aa"] = False

    # ---- HemoPI2 predictions (primary) ----
    hemopi2_probs = [None] * len(df)
    hemopi2_preds = [None] * len(df)

    if "sequence" in df.columns:
        # Separate standard vs non-standard sequences
        standard_mask = ~df["has_nonstandard_aa"]
        standard_seqs = df.loc[standard_mask, "sequence"].tolist()

        # Try primary cache first (by candidate_id)
        cid_col = "candidate_id"
        cache_hits = 0
        for idx, row in df.iterrows():
            cid = str(row.get(cid_col, ""))
            if cid in all_preds and "hemopi2_prob" in all_preds[cid]:
                hemopi2_probs[idx] = all_preds[cid]["hemopi2_prob"]
                hemopi2_preds[idx] = all_preds[cid]["hemopi2_pred"]
                cache_hits += 1

        needs_hemopi2 = [i for i, p in enumerate(hemopi2_probs)
                         if p is None and not df.iloc[i]["has_nonstandard_aa"]]

        if needs_hemopi2:
            seqs_to_predict = [df.iloc[i]["sequence"] for i in needs_hemopi2]
            try:
                hemopi2_results = _run_hemopi2(seqs_to_predict)
                for i, seq in zip(needs_hemopi2, seqs_to_predict):
                    if seq in hemopi2_results:
                        prob, pred = hemopi2_results[seq]
                        hemopi2_probs[i] = prob
                        hemopi2_preds[i] = pred
                log.info(f"HemoPI2: predicted {len(hemopi2_results)}/{len(seqs_to_predict)} sequences")
            except Exception as e:
                log.error(f"HemoPI2 failed: {e}")
                raise  # HemoPI2 is required — no legacy fallback

        # Handle non-standard AA sequences (X substitution)
        for i in range(len(df)):
            if df.iloc[i]["has_nonstandard_aa"]:
                original_seq = df.iloc[i]["sequence"]
                # Substitute X with A (Alanin)
                substituted_seq = original_seq.replace('X', 'A')
                
                try:
                    # Run HemoPI2 on substituted sequence
                    substituted_results = _run_hemopi2([substituted_seq])
                    if substituted_seq in substituted_results:
                        prob, pred = substituted_results[substituted_seq]
                        hemopi2_probs[i] = prob
                        # Mark as X-substituted variant
                        if pred == "HEMOLYTIC":
                            hemopi2_preds[i] = "FLAGGED_X_SUBSTITUTED"
                        else:
                            hemopi2_preds[i] = "SAFE_X_SUBSTITUTED"
                    else:
                        hemopi2_probs[i] = None
                        hemopi2_preds[i] = "UNKNOWN_SAFETY"
                except Exception as e:
                    log.warning(f"X-substitution HemoPI2 failed for sequence {i}: {e}")
                    hemopi2_probs[i] = None
                    hemopi2_preds[i] = "UNKNOWN_SAFETY"

    df["hemopi2_prob"] = hemopi2_probs
    df["hemopi2_pred"] = hemopi2_preds



    # ---- ToxinPred3 predictions (primary) ----
    tp3_scores = [None] * len(df)
    tp3_preds = [None] * len(df)

    if "sequence" in df.columns:
        # Try primary cache first
        for idx, row in df.iterrows():
            cid = str(row.get("candidate_id", ""))
            if cid in all_preds and "toxinpred3_score" in all_preds[cid]:
                tp3_scores[idx] = all_preds[cid]["toxinpred3_score"]
                tp3_preds[idx] = all_preds[cid]["toxinpred3_pred"]

        needs_tp3 = [i for i, s in enumerate(tp3_scores)
                     if s is None and not df.iloc[i]["has_nonstandard_aa"]]

        if needs_tp3:
            seqs_to_predict = [df.iloc[i]["sequence"] for i in needs_tp3]
            try:
                tp3_results = _run_toxinpred3_cli(seqs_to_predict, project_root)
                for i, seq in zip(needs_tp3, seqs_to_predict):
                    if seq in tp3_results:
                        score, pred = tp3_results[seq]
                        tp3_scores[i] = score
                        tp3_preds[i] = pred
                log.info(f"ToxinPred3: predicted {len(tp3_results)}/{len(seqs_to_predict)} sequences")
            except Exception as e:
                log.error(f"ToxinPred3 CLI failed: {e}. Toxicity scoring INCOMPLETE.")
                raise  # Toxicity is a required gate

        # Handle non-standard AA sequences (X substitution)
        for i in range(len(df)):
            if df.iloc[i]["has_nonstandard_aa"]:
                original_seq = df.iloc[i]["sequence"]
                # Substitute X with A (Alanin)
                substituted_seq = original_seq.replace('X', 'A')
                
                try:
                    # Run ToxinPred3 on substituted sequence
                    substituted_results = _run_toxinpred3_cli([substituted_seq], project_root)
                    if substituted_seq in substituted_results:
                        score, pred = substituted_results[substituted_seq]
                        tp3_scores[i] = score
                        # Mark as X-substituted variant
                        if pred == "Toxin":
                            tp3_preds[i] = "FLAGGED_X_SUBSTITUTED"
                        else:
                            tp3_preds[i] = "SAFE_X_SUBSTITUTED"
                    else:
                        tp3_scores[i] = None
                        tp3_preds[i] = "UNKNOWN_SAFETY"
                except Exception as e:
                    log.warning(f"X-substitution ToxinPred3 failed for sequence {i}: {e}")
                    tp3_scores[i] = None
                    tp3_preds[i] = "UNKNOWN_SAFETY"

    df["toxinpred3_score"] = tp3_scores
    df["toxinpred3_pred"] = tp3_preds



    # ---- X-substituted marker ----
    df["x_substituted"] = df.apply(
        lambda row: (
            str(row.get("hemopi2_pred") or "").endswith("_X_SUBSTITUTED") or
            str(row.get("toxinpred3_pred") or "").endswith("_X_SUBSTITUTED")
        ), axis=1
    )

    # ---- Safety flag summary ----
    df["safety_flag"] = df.apply(_compute_safety_flag, axis=1,
                                 hemolysis_threshold=hemolysis_threshold,
                                 toxicity_threshold=toxicity_threshold)

    # Write output
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)

    stats = {
        "total": len(df),
        "safety_stack_version": SAFETY_STACK_VERSION,
        "hemopi2_scored": int(pd.Series(hemopi2_probs).notna().sum()),
        "hemopi2_hemolytic": int((df["hemopi2_pred"] == "HEMOLYTIC").sum()),
        "hemopi2_non_hemolytic": int((df["hemopi2_pred"] == "NON-HEMOLYTIC").sum()),
        "tp3_scored": int(pd.Series(tp3_scores).notna().sum()),
        "tp3_toxic": int((df["toxinpred3_pred"] == "Toxin").sum()),
        "tp3_non_toxic": int((df["toxinpred3_pred"] == "Non-Toxin").sum()),
        "nonstandard_aa": int(df["has_nonstandard_aa"].sum()),
        "unknown_safety": int((df["safety_flag"] == "UNKNOWN_SAFETY").sum()),
        "safe": int((df["safety_flag"] == "SAFE").sum()),
        "flagged": int((df["safety_flag"] == "FLAGGED").sum()),
    }
    log.info(f"Risk scoring complete: {stats}")
    return stats


def _compute_safety_flag(row, hemolysis_threshold: float, toxicity_threshold: float) -> str:
    """Compute overall safety flag for a candidate."""
    hemopi2_pred = row.get("hemopi2_pred", "")
    tp3_pred = row.get("toxinpred3_pred", "")
    
    # Handle X-substituted predictions
    if hemopi2_pred in ["SAFE_X_SUBSTITUTED", "FLAGGED_X_SUBSTITUTED"] or tp3_pred in ["SAFE_X_SUBSTITUTED", "FLAGGED_X_SUBSTITUTED"]:
        if hemopi2_pred == "FLAGGED_X_SUBSTITUTED" or tp3_pred == "FLAGGED_X_SUBSTITUTED":
            return "FLAGGED_X_SUBSTITUTED"
        else:
            return "SAFE_X_SUBSTITUTED"
    
    # Traditional logic for standard sequences
    if row.get("has_nonstandard_aa", False):
        return "UNKNOWN_SAFETY"

    hemopi2_prob = row.get("hemopi2_prob")
    tp3_score = row.get("toxinpred3_score")

    # If either tool couldn't score, flag as unknown
    if hemopi2_prob is None or tp3_score is None or pd.isna(hemopi2_prob) or pd.isna(tp3_score):
        return "UNKNOWN_SAFETY"

    hemopi2_prob = float(hemopi2_prob)
    tp3_score = float(tp3_score)
    if (
        hemopi2_pred == "HEMOLYTIC"
        or tp3_pred == "Toxin"
        or hemopi2_prob >= hemolysis_threshold
        or tp3_score >= toxicity_threshold
    ):
        return "FLAGGED"

    return "SAFE"
