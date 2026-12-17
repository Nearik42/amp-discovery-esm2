#!/usr/bin/env python3
"""
v4.3 Verification Suite (reviewer requirements):
1. Per-category FP report on v2_test negatives
2. Multi-seed training (3 seeds) to check robustness
3. Full artifact generation for review
"""
import hashlib, json, logging, random, time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter, defaultdict
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger(__name__)
PROJECT = Path(__file__).resolve().parents[1]

class FocalLoss(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x, y):
        bce = nn.functional.binary_cross_entropy_with_logits(x, y, reduction="none")
        pt = torch.exp(-bce); return ((1-pt)**2 * bce).mean()

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1280,512),nn.ReLU(),nn.Dropout(0.3),
                                  nn.Linear(512,128),nn.ReLU(),nn.Dropout(0.2),
                                  nn.Linear(128,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def parse_fasta(path):
    records=[]; h,p=None,[]
    with open(path) as f:
        for l in f:
            l=l.strip()
            if l.startswith(">"): 
                if h: records.append((h,"".join(p)))
                h=l[1:];p=[]
            else: p.append(l.upper())
    if h: records.append((h,"".join(p)))
    return records

def shash(s): return hashlib.md5(s.encode()).hexdigest()[:12]


def train_with_seed(seed, embdir):
    """Train v4.3 with a specific seed, return model + threshold."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    
    Xt = torch.FloatTensor(np.load(embdir / "train_X.npy"))
    yt = torch.FloatTensor(np.load(embdir / "train_y.npy"))
    Xv = torch.FloatTensor(np.load(embdir / "val_X.npy"))
    yv = torch.FloatTensor(np.load(embdir / "val_y.npy"))
    ww = np.load(embdir / "train_sample_weights.npy")
    
    sampler = WeightedRandomSampler(ww, len(ww), replacement=True)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=256, sampler=sampler)
    
    model = MLP(); crit = FocalLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5, min_lr=1e-6)
    
    best_auc, best_ep, pat = 0, 0, 0
    best_state = None
    
    for ep in range(1, 201):
        model.train()
        for Xb, yb in loader:
            opt.zero_grad(); l = crit(model(Xb), yb); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vp = torch.sigmoid(model(Xv)).numpy()
        vauc = roc_auc_score(yv.numpy(), vp); sched.step(1-vauc)
        if vauc > best_auc:
            best_auc = vauc; best_ep = ep; pat = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else: pat += 1
        if pat >= 20: break
    
    model.load_state_dict(best_state); model.eval()
    
    # Threshold sweep
    with torch.no_grad(): vp = torch.sigmoid(model(Xv)).numpy()
    best_t, best_f1 = 0.5, 0
    for t in np.arange(0.3, 0.7, 0.01):
        f = f1_score(yv.numpy(), (vp >= t).astype(int))
        if f > best_f1: best_f1 = f; best_t = round(t, 2)
    
    return model, best_t, best_ep, best_auc


def per_category_fp_report(model, threshold):
    """Score v2_test negatives per subcategory."""
    log.info("\n=== Per-Category FP Report (v2_test negatives) ===")
    
    # Load v2_test embeddings + labels
    Xv2 = torch.FloatTensor(np.load(PROJECT / "embeddings_benchmark" / "v2_test" / "X.npy"))
    yv2 = np.load(PROJECT / "embeddings_benchmark" / "v2_test" / "y.npy")
    ids_v2 = json.load(open(PROJECT / "embeddings_benchmark" / "v2_test" / "ids.json"))
    
    with torch.no_grad():
        probs = torch.sigmoid(model(Xv2)).numpy()
    
    # Map v2_test to categories from original fasta headers
    neg_cats = {}
    for split in ["test"]:
        for hdr, seq in parse_fasta(PROJECT / "data" / "benchmark" / "v2_test" / f"{split}_neg.fasta"):
            sid = hdr.split()[0]
            if "SHUFFLED" in hdr: neg_cats[sid] = "shuffled"
            elif "COMP" in hdr: neg_cats[sid] = "composition"
            elif "SHORT" in hdr or "ShortProtein" in hdr: neg_cats[sid] = "swissprot_short"
            elif "SUBSEQ" in hdr: neg_cats[sid] = "swissprot_subseq"
            elif "SP_" in sid or "signal_peptide" in hdr: neg_cats[sid] = "signal_peptide"
            elif "TM_" in sid or "transmembrane" in hdr: neg_cats[sid] = "transmembrane"
            elif "CATIONIC" in hdr: neg_cats[sid] = "cationic"
            else: neg_cats[sid] = "other_neg"
    
    # Group FP by category
    cat_stats = defaultdict(lambda: {"n": 0, "fp": 0, "scores": []})
    for i, sid in enumerate(ids_v2):
        if yv2[i] == 0:  # negative
            cat = neg_cats.get(sid, "unknown")
            cat_stats[cat]["n"] += 1
            cat_stats[cat]["scores"].append(probs[i])
            if probs[i] >= threshold:
                cat_stats[cat]["fp"] += 1
    
    report = {}
    log.info(f"  {'Category':>20s} {'N':>5s} {'FP':>5s} {'FPR':>7s} {'Mean Score':>10s}")
    log.info("  " + "-" * 52)
    for cat in sorted(cat_stats.keys(), key=lambda c: -cat_stats[c]["n"]):
        s = cat_stats[cat]
        fpr = s["fp"] / s["n"] if s["n"] > 0 else 0
        mean_sc = np.mean(s["scores"]) if s["scores"] else 0
        report[cat] = {"n": s["n"], "fp": s["fp"], "fpr": round(fpr, 4), "mean_score": round(float(mean_sc), 4)}
        log.info(f"  {cat:>20s} {s['n']:5d} {s['fp']:5d} {fpr:7.1%} {mean_sc:10.3f}")
    
    return report


def decoy_per_category(model, threshold):
    """Break down decoy FPR by shuffled vs composition."""
    log.info("\n=== Decoy Stress-Test Per Category ===")
    
    v3he = {}
    for sp in ["train", "val", "test"]:
        recs = parse_fasta(PROJECT / "data" / "splits_v3" / f"{sp}.fasta")
        X3 = np.load(PROJECT / "embeddings_v3" / f"{sp}_X.npy")
        i3 = json.load(open(PROJECT / "embeddings_v3" / f"{sp}_ids.json"))
        i2i = {s: i for i, s in enumerate(i3)}
        for h, s in recs:
            sid = h.split()[0]
            if sid in i2i: v3he[hashlib.md5(s.encode()).hexdigest()[:12]] = X3[i2i[sid]]
    
    drecs = parse_fasta(PROJECT / "data" / "negatives_v4" / "removed_negatives.fasta")
    cats_data = defaultdict(list)
    for hdr, seq in drecs:
        hh = hashlib.md5(seq.encode()).hexdigest()[:12]
        if hh in v3he:
            cat = "shuffled" if "shuffled" in hdr.lower() else "composition"
            cats_data[cat].append(v3he[hh])
    
    report = {}
    for cat, embs in sorted(cats_data.items()):
        X = torch.FloatTensor(np.stack(embs))
        with torch.no_grad():
            probs = torch.sigmoid(model(X)).numpy()
        fpr = float((probs >= threshold).mean())
        fpr_05 = float((probs >= 0.5).mean())
        report[cat] = {"n": len(embs), "FPR_valT": round(fpr, 4), "FPR_0.5": round(fpr_05, 4), 
                       "mean_score": round(float(probs.mean()), 4)}
        log.info(f"  {cat}: n={len(embs)}, FPR@ValT={fpr:.1%}, FPR@0.5={fpr_05:.1%}, mean={probs.mean():.3f}")
    
    return report


def main():
    embdir = PROJECT / "embeddings_v4.3"
    outdir = PROJECT / "results" / "v4.3_verification"
    outdir.mkdir(parents=True, exist_ok=True)
    
    # ── Multi-Seed Training ──
    seeds = [42, 123, 777]
    seed_results = []
    
    log.info("=" * 70)
    log.info("MULTI-SEED ROBUSTNESS CHECK")
    log.info("=" * 70)
    
    for seed in seeds:
        log.info(f"\n--- Seed {seed} ---")
        t0 = time.time()
        model, thresh, best_ep, best_auc = train_with_seed(seed, embdir)
        elapsed = time.time() - t0
        log.info(f"  Trained in {elapsed:.0f}s, best epoch: {best_ep}, val AUC: {best_auc:.4f}, threshold: {thresh}")
        
        # ESCAPE
        Xe = torch.FloatTensor(np.load(PROJECT / "embeddings_benchmark" / "escape" / "X.npy"))
        ye = np.load(PROJECT / "embeddings_benchmark" / "escape" / "y.npy")
        valid = ~torch.isnan(Xe).any(dim=1).numpy(); Xe = Xe[valid]; ye = ye[valid]
        with torch.no_grad(): pe = torch.sigmoid(model(Xe)).numpy()
        escape_auc = roc_auc_score(ye, pe)
        
        # v2_test
        Xv2 = torch.FloatTensor(np.load(PROJECT / "embeddings_benchmark" / "v2_test" / "X.npy"))
        yv2 = np.load(PROJECT / "embeddings_benchmark" / "v2_test" / "y.npy")
        with torch.no_grad(): pv2 = torch.sigmoid(model(Xv2)).numpy()
        v2_mcc = matthews_corrcoef(yv2, (pv2 >= 0.5).astype(int))
        
        # Decoy
        v3he = {}
        for sp in ["train", "val", "test"]:
            recs = parse_fasta(PROJECT / "data" / "splits_v3" / f"{sp}.fasta")
            X3 = np.load(PROJECT / "embeddings_v3" / f"{sp}_X.npy")
            i3 = json.load(open(PROJECT / "embeddings_v3" / f"{sp}_ids.json"))
            i2i = {s: i for i, s in enumerate(i3)}
            for h, s in recs:
                sid = h.split()[0]
                if sid in i2i: v3he[hashlib.md5(s.encode()).hexdigest()[:12]] = X3[i2i[sid]]
        drecs = parse_fasta(PROJECT / "data" / "negatives_v4" / "removed_negatives.fasta")
        dX = []
        for hdr, seq in drecs:
            hh = hashlib.md5(seq.encode()).hexdigest()[:12]
            if hh in v3he: dX.append(v3he[hh])
        Xd = torch.FloatTensor(np.stack(dX))
        with torch.no_grad(): pd = torch.sigmoid(model(Xd)).numpy()
        decoy_fpr = float((pd >= 0.5).mean())
        
        result = {
            "seed": seed, "best_epoch": best_ep, "val_auc": round(best_auc, 4),
            "threshold": thresh,
            "escape_auc": round(escape_auc, 4),
            "v2_test_mcc": round(v2_mcc, 4),
            "decoy_fpr": round(decoy_fpr, 4),
            "pass_escape": escape_auc >= 0.955,
            "pass_v2test": v2_mcc >= 0.60,
            "pass_decoy": decoy_fpr <= 0.331,
        }
        result["all_pass"] = result["pass_escape"] and result["pass_v2test"] and result["pass_decoy"]
        seed_results.append(result)
        
        log.info(f"  ESCAPE AUC: {escape_auc:.4f} {'✅' if result['pass_escape'] else '❌'}")
        log.info(f"  v2_test MCC: {v2_mcc:.4f} {'✅' if result['pass_v2test'] else '❌'}")
        log.info(f"  Decoy FPR: {decoy_fpr:.1%} {'✅' if result['pass_decoy'] else '❌'}")
        log.info(f"  → {'ALL PASS' if result['all_pass'] else 'FAILED'}")
        
        # Save model for seed 42 (canonical)
        if seed == 42:
            torch.save({"state_dict": model.state_dict(), "epoch": best_ep,
                        "hidden_dims": [512, 128], "dropout_rates": [0.3, 0.2],
                        "seed": seed, "threshold": thresh}, 
                       PROJECT / "models" / "mlp_v4.3_best.pt")
            canonical_model = model
            canonical_thresh = thresh
    
    # ── Summary ──
    log.info("\n" + "=" * 70)
    log.info("MULTI-SEED SUMMARY")
    log.info("=" * 70)
    log.info(f"  {'Seed':>6s} {'ESCAPE':>8s} {'v2_MCC':>8s} {'Decoy':>8s} {'Pass':>6s}")
    for r in seed_results:
        log.info(f"  {r['seed']:6d} {r['escape_auc']:8.4f} {r['v2_test_mcc']:8.4f} {r['decoy_fpr']:8.1%} {'✅' if r['all_pass'] else '❌':>6s}")
    
    all_pass = all(r["all_pass"] for r in seed_results)
    n_pass = sum(1 for r in seed_results if r["all_pass"])
    log.info(f"\n  {n_pass}/{len(seeds)} seeds passed ALL criteria")
    log.info(f"  {'🏆 ROBUST — all seeds pass' if all_pass else '⚠️ NOT ROBUST — some seeds fail'}")
    
    # ── Per-Category FP Report (using canonical seed 42 model) ──
    cat_report = per_category_fp_report(canonical_model, canonical_thresh)
    decoy_report = decoy_per_category(canonical_model, canonical_thresh)
    
    # ── Save everything ──
    full_report = {
        "multi_seed": seed_results,
        "all_seeds_pass": all_pass,
        "per_category_fp_v2test": cat_report,
        "decoy_per_category": decoy_report,
        "canonical_seed": 42,
        "canonical_threshold": canonical_thresh,
    }
    
    with open(outdir / "verification_report.json", "w") as f:
        json.dump(full_report, f, indent=2)
    
    log.info(f"\n📊 Saved: {outdir}/verification_report.json")
    log.info("✅ Verification complete.")


if __name__ == "__main__":
    main()
