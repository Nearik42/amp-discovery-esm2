#!/usr/bin/env python3
"""ESMFold batch prediction for all Tier-1 candidates."""
import sys, os, time, logging, csv, torch
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

FASTA_IN = sys.argv[1] if len(sys.argv) > 1 else "results/tier1_all402_for_esmfold.fasta"
OUT_DIR  = sys.argv[2] if len(sys.argv) > 2 else "results/esmfold_all402"
REPORT   = sys.argv[3] if len(sys.argv) > 3 else "results/esmfold_all402_results.csv"

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# Load sequences
seqs = []
with open(FASTA_IN) as f:
    name, seq = None, []
    for line in f:
        line = line.strip()
        if line.startswith(">"):
            if name: seqs.append((name, "".join(seq)))
            name, seq = line[1:], []
        else:
            seq.append(line)
    if name: seqs.append((name, "".join(seq)))

log.info(f"Loaded {len(seqs)} sequences")

# Check already done
done_ids = set()
if Path(REPORT).exists():
    for r in csv.DictReader(open(REPORT)):
        done_ids.add(r['id'])
    log.info(f"Already done: {len(done_ids)}, remaining: {len(seqs)-len(done_ids)}")

log.info("Loading ESMFold model...")
t0 = time.time()
from esm.pretrained import esmfold_v1
model = esmfold_v1().eval()
if torch.cuda.is_available():
    model = model.cuda()
    log.info("GPU mode")
else:
    log.info("CPU mode (will be slower)")
log.info(f"Model ready in {time.time()-t0:.1f}s")

def parse_pdb(pdb_str):
    atom_lines = [l for l in pdb_str.split("\n") if l.startswith("ATOM") and " CA " in l]
    plddt_vals = []
    for l in atom_lines:
        try: plddt_vals.append(float(l[60:66]))
        except: pass
    mean_plddt = sum(plddt_vals)/len(plddt_vals) if plddt_vals else 0.0
    helix_lines = [l for l in pdb_str.split("\n") if l.startswith("HELIX")]
    helix_res = sum(int(hl[33:37])-int(hl[21:25])+1 for hl in helix_lines if len(hl)>=37)
    total = len(atom_lines)
    helix_frac = helix_res / total if total > 0 else 0.0
    return mean_plddt, helix_frac, total

# Open CSV for append
mode = 'a' if Path(REPORT).exists() else 'w'
fieldnames = ["rank","id","seq","length","plddt","helix_frac","helix_pct","pdb"]
with open(REPORT, mode, newline='') as csvf:
    w = csv.DictWriter(csvf, fieldnames=fieldnames, extrasaction='ignore')
    if mode == 'w':
        w.writeheader()
    
    for i, (name, seq) in enumerate(seqs, 1):
        if name in done_ids:
            continue
        t_start = time.time()
        try:
            with torch.no_grad():
                output = model.infer_pdb(seq)
            safe_name = name.replace('/', '_').replace(' ', '_')[:80]
            pdb_path = str(Path(OUT_DIR) / f"{i:03d}_{safe_name}.pdb")
            with open(pdb_path, 'w') as f:
                f.write(output)
            plddt, helix_frac, n_res = parse_pdb(output)
            elapsed = time.time() - t_start
            log.info(f"[{i}/{len(seqs)}] pLDDT={plddt:.1f} helix={helix_frac*100:.0f}% {elapsed:.1f}s | {name[:40]}")
            w.writerow({"rank": i, "id": name, "seq": seq, "length": len(seq),
                        "plddt": round(plddt,2), "helix_frac": round(helix_frac,3),
                        "helix_pct": round(helix_frac*100,1), "pdb": pdb_path})
            csvf.flush()
        except Exception as e:
            log.error(f"[{i}/{len(seqs)}] ERROR: {e}")

log.info("DONE")
