"""Validation layer: secondary toxicity/safety tools for consensus scoring.

Phase 2 stubs — these wrap external tools that are not yet fully integrated:
  - ToxiPep (GGCL7/ToxiPep, conda env required)
  - VISH-Pred (Gradio web interface — TODO: scraping wrapper)
  - AmpLyze (code not yet released — TODO)

Each wrapper returns: {seq_id: {tool_score, tool_pred, tool_confidence}}
"""
import logging
import os
import subprocess
import tempfile
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ToxiPep (git clone GGCL7/ToxiPep, conda env)
# ---------------------------------------------------------------------------

TOXIPEP_REPO = "https://github.com/GGCL7/ToxiPep.git"
TOXIPEP_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "external", "ToxiPep")
TOXIPEP_CONDA_ENV = "toxipep"


def run_toxipep(sequences: list[tuple[str, str]]) -> dict:
    """Run ToxiPep on a batch of (seq_id, sequence) tuples.

    Requires:
      - git clone https://github.com/GGCL7/ToxiPep.git into external/ToxiPep
      - conda env 'toxipep' with ToxiPep dependencies

    Returns:
        dict: {seq_id: {"tool_score": float, "tool_pred": str, "tool_confidence": float}}
    """
    # Check if ToxiPep is installed
    predict_script = os.path.join(os.path.abspath(TOXIPEP_DIR), "predict.py")
    if not os.path.exists(predict_script):
        log.warning(
            f"ToxiPep not installed. Clone repo:\n"
            f"  git clone {TOXIPEP_REPO} {TOXIPEP_DIR}\n"
            f"  conda create -n {TOXIPEP_CONDA_ENV} python=3.9\n"
            f"  conda activate {TOXIPEP_CONDA_ENV} && pip install -r requirements.txt"
        )
        return {}

    with tempfile.TemporaryDirectory(prefix="toxipep_") as tmpdir:
        input_fasta = os.path.join(tmpdir, "input.fasta")
        output_file = os.path.join(tmpdir, "output.csv")

        with open(input_fasta, "w") as f:
            for seq_id, seq in sequences:
                f.write(f">{seq_id}\n{seq}\n")

        cmd = [
            "conda", "run", "-n", TOXIPEP_CONDA_ENV,
            "python", predict_script,
            "--input", input_fasta,
            "--output", output_file,
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            log.error(f"ToxiPep error: {e}")
            return {}

        if proc.returncode != 0:
            log.error(f"ToxiPep failed: {proc.stderr[:500]}")
            return {}

        results = {}
        if os.path.exists(output_file):
            try:
                df = pd.read_csv(output_file)
                for _, row in df.iterrows():
                    sid = str(row.get("ID", row.get("id", "")))
                    results[sid] = {
                        "tool_score": float(row.get("Score", row.get("score", 0))),
                        "tool_pred": str(row.get("Prediction", row.get("prediction", "unknown"))),
                        "tool_confidence": float(row.get("Confidence", row.get("confidence", 0))),
                    }
            except Exception as e:
                log.error(f"Error parsing ToxiPep output: {e}")

        return results


# ---------------------------------------------------------------------------
# VISH-Pred (Gradio web interface — stub only)
# ---------------------------------------------------------------------------

# TODO: VISH-Pred is only available as a Gradio web app.
# A proper integration would use gradio_client to call the hosted interface.
# Blocked: need stable Gradio URL and rate-limit handling.

def run_vish_pred(sequences: list[tuple[str, str]]) -> dict:
    """Run VISH-Pred on a batch of (seq_id, sequence) tuples.

    TODO: Not yet implemented. VISH-Pred is a Gradio-based web tool.
    Integration requires gradio_client and a stable hosted endpoint.

    Returns:
        dict: {seq_id: {"tool_score": float, "tool_pred": str, "tool_confidence": float}}
    """
    log.warning("VISH-Pred integration is a stub — not yet implemented")
    return {}


# ---------------------------------------------------------------------------
# AmpLyze (code not yet released — stub only)
# ---------------------------------------------------------------------------

# TODO: AmpLyze is announced but source code not yet public.
# Monitor: https://github.com/... (placeholder)

def run_amplyze(sequences: list[tuple[str, str]]) -> dict:
    """Run AmpLyze on a batch of (seq_id, sequence) tuples.

    TODO: Not yet implemented. AmpLyze code has not been released.

    Returns:
        dict: {seq_id: {"tool_score": float, "tool_pred": str, "tool_confidence": float}}
    """
    log.warning("AmpLyze integration is a stub — code not yet released")
    return {}


# ---------------------------------------------------------------------------
# Consensus from validation layer
# ---------------------------------------------------------------------------

VALIDATION_TOOLS = {
    "toxipep": run_toxipep,
    "vish_pred": run_vish_pred,
    "amplyze": run_amplyze,
}


def run_validation_layer(
    df: pd.DataFrame,
    sequence_col: str = "sequence",
    id_col: str = "candidate_id",
    tools: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Run all available validation tools and add consensus columns.

    Args:
        df: DataFrame with sequence and id columns
        sequence_col: column name for sequences
        id_col: column name for candidate IDs
        tools: list of tool names to run (default: all)

    Returns:
        DataFrame with added validation columns per tool + consensus
    """
    df = df.copy()
    tools = tools or list(VALIDATION_TOOLS.keys())

    sequences = [(str(row[id_col]), str(row[sequence_col])) for _, row in df.iterrows()]
    id_to_idx = {str(row[id_col]): idx for idx, row in df.iterrows()}

    tool_results = {}
    for tool_name in tools:
        if tool_name not in VALIDATION_TOOLS:
            log.warning(f"Unknown validation tool: {tool_name}")
            continue

        log.info(f"Running validation tool: {tool_name}")
        result = VALIDATION_TOOLS[tool_name](sequences)
        tool_results[tool_name] = result

        # Add columns for this tool
        scores = []
        preds = []
        for _, row in df.iterrows():
            sid = str(row[id_col])
            if sid in result:
                scores.append(result[sid].get("tool_score"))
                preds.append(result[sid].get("tool_pred"))
            else:
                scores.append(None)
                preds.append(None)

        df[f"val_{tool_name}_score"] = scores
        df[f"val_{tool_name}_pred"] = preds

    # Consensus: count available tool votes
    val_score_cols = [f"val_{t}_score" for t in tools if f"val_{t}_score" in df.columns]
    val_pred_cols = [f"val_{t}_pred" for t in tools if f"val_{t}_pred" in df.columns]

    if val_score_cols:
        df["val_tools_available"] = df[val_score_cols].notna().sum(axis=1)
        df["val_consensus_score"] = df[val_score_cols].mean(axis=1, skipna=True)
    else:
        df["val_tools_available"] = 0
        df["val_consensus_score"] = None

    log.info(f"Validation layer complete. Tools run: {list(tool_results.keys())}")
    return df
