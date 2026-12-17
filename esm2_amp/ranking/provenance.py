"""
Provenance tracking for ranking runs.

P0.3 from Pipeline Improvement Plan (2026-03-28).
Every re-ranking logs: input hash, config version, output diff.
"""
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def compute_file_hash(path: str) -> str:
    """SHA256 of file contents."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def create_provenance_record(
    input_csv: str,
    output_csv: str,
    config_version: str,
    ranking_params: dict = None,
) -> dict:
    """Create a provenance record for a ranking run."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ranking_version": config_version,
        "input_file": input_csv,
        "input_hash": compute_file_hash(input_csv),
        "output_file": output_csv,
        "output_hash": compute_file_hash(output_csv) if Path(output_csv).exists() else "pending",
        "params": ranking_params or {},
    }
    return record


def save_provenance(record: dict, provenance_dir: str = "results/provenance"):
    """Append provenance record to log."""
    Path(provenance_dir).mkdir(parents=True, exist_ok=True)
    
    ts = record["timestamp"].replace(":", "").replace("-", "")[:15]
    path = Path(provenance_dir) / f"ranking_{ts}.json"
    
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)
    
    # Also append to central log
    log_path = Path(provenance_dir) / "ranking_log.jsonl"
    with open(log_path, 'a') as f:
        f.write(json.dumps(record) + '\n')
    
    logger.info(f"Provenance saved: {path}")
    return path
