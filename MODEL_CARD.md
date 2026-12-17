# Model card: ESM-2 AMP classifier v4.3

## Summary

| | |
|---|---|
| Task | Score a peptide of 10 to 50 amino acids for antimicrobial-peptide likeness |
| Backbone | ESM-2 650M (`facebook/esm2_t33_650M_UR50D`), frozen, mean-pooled final layer, 1,280 dimensions |
| Head | MLP 1280 -> 512 -> 128 -> 1, ReLU, dropout 0.3 and 0.2, 721,665 trainable parameters |
| Loss and optimiser | Focal loss (alpha 1.0, gamma 2.0), Adam (learning rate 1e-3, weight decay 1e-5) |
| Accepted | 2026-04-04, seed 42, epoch 30 |
| Weights | Not included in this repository |
| Intended use | Ranking metagenomic peptides for further computational review |
| Not for | Claims of antimicrobial activity, potency, safety or therapeutic use |

## Training data

- Positives: 9,305 AMPs from DRAMP, dbAMP, APD3 and CAMP.
- Negatives: about 7,300. About 60 % biological (UniProt / Swiss-Prot non-AMP proteins, signal
  peptides, transmembrane segments) and about 40 % artificial (shuffled AMPs and
  composition-matched random sequences).
- Split: cluster-aware at 40 % identity (CD-HIT), stratified by source database.

## Frozen benchmarks

These sets are never used for training or threshold selection and are never changed.

| Benchmark | Size | Metric | v4.3 | v3.1b (fallback) | v2 |
|---|---|---|---|---|---|
| ESCAPE external set | 12,920 | ROC-AUC | 0.968 | 0.955 | 0.830 |
| ESCAPE external set | 12,920 | PR-AUC | 0.753 | 0.676 | 0.338 |
| Internal holdout | 2,295 | MCC | 0.664 | 0.664 | 0.697 |
| Internal holdout | 2,295 | ROC-AUC | 0.908 | 0.908 | 0.931 |
| Shuffled and composition decoys | 965 | False positive rate at 0.5 | 27.5 % | 33.1 % | 18.2 % |

## Acceptance protocol

A new version must meet all of the following, measured on the frozen benchmarks:

1. ESCAPE ROC-AUC at least 0.955
2. Internal holdout MCC at least 0.60
3. Decoy false positive rate at 0.5 at most 33.1 %
4. At least three training seeds, all passing
5. False positives reviewed per decoy category

Bars 1 and 3 are the scores of v3.1b, the production model when this protocol was written before
v4.3 was trained, so a new model had to at least match it; bar 2 sits below v3.1b's 0.664.

The threshold is chosen on the validation split only. The decoy stress test
(`scripts/guardrail_decoy_test.py`) runs after every training.

### Seeds

| Seed | ESCAPE ROC-AUC | Holdout MCC | Decoy FPR |
|---|---|---|---|
| 42 | 0.9678 | 0.6640 | 27.5 % |
| 123 | 0.9694 | 0.6563 | 31.9 % |
| 777 | 0.9659 | 0.6567 | 25.7 % |

## Thresholds

| Mode | Threshold | Use |
|---|---|---|
| Broad screening | 0.41 (chosen on validation) | Maximise recall, accept more false positives |
| Shortlist | 0.50 | Balanced precision and recall |
| Precision | 0.60 and above | Final ranking |

## Known weaknesses

| Decoy category | FPR at 0.5 | n | Note |
|---|---|---|---|
| Shuffled AMPs | 33.5 % | 541 | Mean-pooled embeddings encode composition more than order. Shuffles keep the composition, so their embeddings stay close. An MLP head cannot fix this; it needs an order-aware model. |
| Swiss-Prot subsequences | 42.3 % | 26 | Small group; fragments that overlap AMP-like regions. |
| Short Swiss-Prot proteins | 28.7 % | 261 | Short proteins share feature space with AMPs. |
| Composition-matched random | 19.8 % | 424 | Improved from 22.4 % in v3.1b. |
| Signal peptides | 5.8 % | 86 | Well separated. |
| Transmembrane segments | 5.8 % | 86 | Well separated. |

The composition weakness is the reason for the shuffle audit of all candidates (see the README):
699 of 2,474 candidates scored no better than shuffled versions of themselves.

Further open points:

- The external benchmark measures separation of known AMPs from known non-AMPs. It says little
  about the false positive rate on metagenomic ORFs, where true AMPs are rare.
- Calibration of the scores has not been audited; treat them as ranks, not probabilities.

## Version history

| Version | Date | ESCAPE ROC-AUC | Holdout MCC | Decoy FPR | Status |
|---|---|---|---|---|---|
| v2 | 2026-03 | 0.830 | 0.697 | 18.2 % | Superseded |
| v3.1a | 2026-03 | 0.953 | 0.685 | 39.6 % | Failed decoy test |
| v3.1b | 2026-03 | 0.955 | 0.664 | 33.1 % | Fallback |
| v4.0 | 2026-04-04 | 0.974 | 0.538 | 82.3 % | Failed decoy test and holdout |
| v4.1 | 2026-04-04 | 0.971 | 0.591 | 60.3 % | Failed decoy test and holdout |
| v4.2 | 2026-04-04 | 0.969 | 0.641 | 33.9 % | Failed decoy test by 0.8 points |
| v4.3 | 2026-04-04 | 0.968 | 0.664 | 27.5 % | Accepted |

Lesson from v4.0 and v4.1: removing the artificial negatives raised the external score and
destroyed decoy robustness. Composition-matched decoys are a necessary training signal. v4.3
uses 60 % biological and 40 % artificial negatives.
