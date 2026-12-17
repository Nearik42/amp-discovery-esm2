#!/usr/bin/env python3
"""
Build v4 negatives: Replace shuffled/composition with biologically realistic negatives.

Strategy:
1. KEEP from v3: toxin_venom, signal_peptide, hormone, cell_penetrating, escape_non_amp
2. KEEP from v2_mixed_neg: cationic_non_amp, transmembrane_frag, signal_peptide_frag,
   swissprot_short, swissprot_subseq (real biology)
3. REMOVE: shuffled_amp, composition_matched (artificial, high FPR on external benchmarks)
4. REPLACE with: SwissProt length-matched proteins + neuropeptides
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
random.seed(42)
np.random.seed(42)


def parse_fasta(path):
    records = []
    header, parts = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(parts)))
                header = line[1:]
                parts = []
            else:
                parts.append(line.upper())
    if header:
        records.append((header, "".join(parts)))
    return records


def seq_hash(seq):
    return hashlib.md5(seq.encode()).hexdigest()[:12]


def build_v2_subcat_lookup():
    """Build hash → subcategory mapping from v2 negatives."""
    v2_negs = {}
    for split in ["train", "val", "test"]:
        path = PROJECT / "data" / "splits_v2" / f"{split}_neg.fasta"
        if not path.exists():
            continue
        for hdr, seq in parse_fasta(path):
            h = seq_hash(seq)
            if "SHUFFLED" in hdr or "shuffled" in hdr:
                cat = "shuffled_amp"
            elif "COMP" in hdr or "composition" in hdr:
                cat = "composition_matched"
            elif "SHORT" in hdr or "ShortProtein" in hdr:
                cat = "swissprot_short"
            elif "SUBSEQ" in hdr or "Subsequence" in hdr:
                cat = "swissprot_subseq"
            elif "SP_" in hdr.split()[0] or "signal_peptide" in hdr:
                cat = "signal_peptide_frag"
            elif "TM_" in hdr.split()[0] or "transmembrane" in hdr:
                cat = "transmembrane_frag"
            elif "CATIONIC" in hdr or "cationic" in hdr:
                cat = "cationic_non_amp"
            else:
                cat = "v2_other"
            v2_negs[h] = cat
    print(f"  v2 neg lookup: {len(v2_negs)} entries")
    return v2_negs


def load_exclusion_seqs():
    """Load all positive + ESCAPE sequences for overlap check."""
    import csv
    seqs = set()
    
    # Positives from v3
    for split in ["train", "val", "test"]:
        recs = parse_fasta(PROJECT / "data" / "splits_v3" / f"{split}.fasta")
        labels_path = PROJECT / "data" / "splits_v3" / f"{split}_labels.tsv"
        with open(labels_path) as f:
            for line in f:
                if line.startswith("seq_id"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[1] == "positive":
                    seqs.add(parts[0])
        for hdr, seq in recs:
            sid = hdr.split()[0]
            if sid in seqs:
                seqs.add(seq)  # add the actual sequence
    
    # AMP databases
    for amp_file in (PROJECT / "data" / "amp_dbs").glob("*.fasta"):
        for _, seq in parse_fasta(amp_file):
            seqs.add(seq)
    
    # ESCAPE
    csv_path = PROJECT / "data" / "benchmark" / "escape_test" / "Test.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                seq = row["Sequence"].upper().strip()
                if seq:
                    seqs.add(seq)
    
    print(f"  Exclusion set: {len(seqs)} sequences")
    return seqs


def sample_swissprot(n_needed, exclude_seqs, existing_neg_seqs):
    """Sample SwissProt proteins, excluding AMPs and overlaps."""
    sp_path = PROJECT / "data" / "negatives" / "uniprot_sprot.fasta"
    
    exclude_keywords = ["antimicrobial", "defensin", "cathelicidin", "bacteriocin",
                        "antifungal", "antiviral", "antibiotic"]
    
    candidates = []
    for hdr, seq in parse_fasta(sp_path):
        if len(seq) < 10 or len(seq) > 250:
            continue
        if seq in exclude_seqs or seq in existing_neg_seqs:
            continue
        if any(kw in hdr.lower() for kw in exclude_keywords):
            continue
        candidates.append((hdr, seq))
    
    print(f"  SwissProt candidates: {len(candidates)}")
    random.shuffle(candidates)
    return candidates[:n_needed]


def main():
    print("=" * 70)
    print("Building v4 Negatives")
    print("=" * 70)
    
    # 1. Build v2 subcategory mapping
    print("\n1. Building v2_mixed_neg subcategory lookup...")
    v2_subcat = build_v2_subcat_lookup()
    
    # 2. Load exclusion sets
    print("\n2. Loading exclusion sets...")
    exclude_seqs = load_exclusion_seqs()
    
    # 3. Parse v3 training data
    print("\n3. Parsing v3 training data...")
    v3_train = parse_fasta(PROJECT / "data" / "splits_v3" / "train.fasta")
    v3_labels = {}
    with open(PROJECT / "data" / "splits_v3" / "train_labels.tsv") as f:
        for line in f:
            if line.startswith("seq_id"):
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                v3_labels[parts[0]] = {
                    "label": 1 if parts[1] == "positive" else 0,
                    "category": parts[3]
                }
    
    # 4. Classify and partition
    print("\n4. Classifying negatives...")
    positives = []
    neg_keep = []
    neg_remove = []
    
    remove_subcats = {"shuffled_amp", "composition_matched"}
    
    for hdr, seq in v3_train:
        sid = hdr.split()[0]
        info = v3_labels.get(sid, {})
        label = info.get("label", -1)
        cat = info.get("category", "unknown")
        
        if label == 1:
            positives.append((hdr, seq, cat))
        elif label == 0:
            if cat == "v2_mixed_neg":
                h = seq_hash(seq)
                subcat = v2_subcat.get(h, "v2_unknown")
                if subcat in remove_subcats:
                    neg_remove.append((hdr, seq, subcat))
                else:
                    neg_keep.append((hdr, seq, f"v2_{subcat}"))
            else:
                neg_keep.append((hdr, seq, cat))
    
    keep_counts = Counter(cat for _, _, cat in neg_keep)
    remove_counts = Counter(cat for _, _, cat in neg_remove)
    
    print(f"\n  Positives: {len(positives)}")
    print(f"  Negatives KEEP ({sum(keep_counts.values())}):")
    for k, v in sorted(keep_counts.items(), key=lambda x: -x[1]):
        print(f"    {k}: {v}")
    print(f"  Negatives REMOVE ({sum(remove_counts.values())}):")
    for k, v in sorted(remove_counts.items(), key=lambda x: -x[1]):
        print(f"    {k}: {v}")
    
    # 5. Calculate replacements needed
    n_keep = len(neg_keep)
    n_removed = len(neg_remove)
    target_neg = n_keep + n_removed  # maintain same total
    n_needed = target_neg - n_keep
    
    print(f"\n5. Replacement plan:")
    print(f"  Kept: {n_keep}")
    print(f"  Removed: {n_removed}")
    print(f"  Need to replace: {n_needed}")
    
    # 6. Sample replacements
    existing_neg_seqs = {seq for _, seq, _ in neg_keep}
    
    print(f"\n6. Sampling replacements...")
    
    # 70% SwissProt general, 30% neuropeptides (hard negatives)
    n_swissprot = int(n_needed * 0.7)
    n_neuropeptide = n_needed - n_swissprot
    
    sp_negs = sample_swissprot(n_swissprot, exclude_seqs, existing_neg_seqs)
    for hdr, seq in sp_negs:
        neg_keep.append((f"v4_swissprot|{seq_hash(seq)}", seq, "v4_swissprot"))
        existing_neg_seqs.add(seq)
    print(f"  Added {len(sp_negs)} SwissProt negatives")
    
    # Neuropeptides
    neuro_path = PROJECT / "data" / "external" / "hard_negatives" / "uniprot_neuropeptides.fasta"
    neuro_recs = parse_fasta(neuro_path)
    neuro_candidates = [
        (h, s) for h, s in neuro_recs
        if s not in exclude_seqs and s not in existing_neg_seqs and 10 <= len(s) <= 250
    ]
    random.shuffle(neuro_candidates)
    neuro_sampled = neuro_candidates[:n_neuropeptide]
    for hdr, seq in neuro_sampled:
        neg_keep.append((f"v4_neuropeptide|{seq_hash(seq)}", seq, "v4_neuropeptide"))
    print(f"  Added {len(neuro_sampled)} neuropeptides")
    
    # 7. Final stats
    final_counts = Counter(cat for _, _, cat in neg_keep)
    
    print(f"\n{'='*70}")
    print(f"v4 FINAL NEGATIVE COMPOSITION (Train)")
    print(f"{'='*70}")
    for k, v in sorted(final_counts.items(), key=lambda x: -x[1]):
        pct = v / sum(final_counts.values()) * 100
        print(f"  {k:30s}: {v:5d} ({pct:5.1f}%)")
    print(f"  {'TOTAL':30s}: {sum(final_counts.values()):5d}")
    print(f"  Positives:                      {len(positives):5d}")
    print(f"  Pos:Neg ratio:                  1:{sum(final_counts.values())/len(positives):.2f}")
    
    # 8. Save
    outdir = PROJECT / "data" / "negatives_v4"
    outdir.mkdir(parents=True, exist_ok=True)
    
    with open(outdir / "train_negatives.fasta", "w") as f:
        for hdr, seq, cat in neg_keep:
            f.write(f">{hdr} category={cat}\n{seq}\n")
    
    with open(outdir / "removed_negatives.fasta", "w") as f:
        for hdr, seq, cat in neg_remove:
            f.write(f">{hdr} removed_reason={cat}\n{seq}\n")
    
    # Save positives too (unchanged from v3)
    with open(outdir / "train_positives.fasta", "w") as f:
        for hdr, seq, cat in positives:
            f.write(f">{hdr} category={cat}\n{seq}\n")
    
    manifest = {
        "strategy": "v4_biological_negatives",
        "description": "Replaced shuffled/composition with SwissProt + neuropeptides. "
                       "Biological negatives preserved (toxin, signal_peptide, TM, cationic, swissprot).",
        "removed": dict(remove_counts),
        "removed_reason": "Artificial sequences (shuffled/composition) cause high FPR on external benchmarks",
        "added": {
            "v4_swissprot": final_counts.get("v4_swissprot", 0),
            "v4_neuropeptide": final_counts.get("v4_neuropeptide", 0),
        },
        "final_composition": dict(final_counts),
        "total_negatives": sum(final_counts.values()),
        "total_positives": len(positives),
        "pos_neg_ratio": round(sum(final_counts.values()) / len(positives), 3),
    }
    with open(outdir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\n📁 Saved to {outdir}/")
    print(f"✅ Done.")


if __name__ == "__main__":
    main()
