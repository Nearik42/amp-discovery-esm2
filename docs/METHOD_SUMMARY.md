# Method summary

## Aim

An audit-first computational triage of antimicrobial peptide candidates from metagenomes. The
audit snapshot of May 2026 asks a narrow question: which of the historical candidates survive
stricter local validation gates?

## Stages in this snapshot

1. Candidate universe: all candidates from earlier biome runs, deduplicated by sequence
   (2,474 unique candidates).
2. Scoring with ESM-2 and the MLP classifier v4.3 (see `MODEL_CARD.md`).
3. Counterfactual audit: residue-only mean pooling and 30 shuffled versions per candidate,
   plus destructive variants (hydrophobic and charge substitutions, terminal truncation).
4. Append-only candidate ledger and ranking snapshots.
5. Homology and leakage screen against the training splits and the AMP references available
   locally.
6. Independent AMP predictors, developability and safety gates.
7. Safety recheck of the top tier with HemoPI2 and ToxinPred3.
8. Hemolysis consensus policy across HemoPI2 and HemoPI3.
9. Local HEPAD hemolysis spot check as a review signal.
10. Final local review and manual review of the ORF and contig evidence.

## Policies

- Earlier artefacts are kept; audit outputs are append-only.
- No candidate sequence was sent to an external web service on this review path.
- HemoPI2 is the primary hemolysis gate.
- HemoPI3-SVM (amino-acid composition) is a discordance warning, not a veto.
- HEPAD is a review and discordance signal, not a veto.
- Computational evidence alone cannot make a candidate ready for lab testing.
