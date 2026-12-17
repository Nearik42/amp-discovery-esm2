# Changelog

Each release is one commit exported from the private development repository.

## v0.1.1 (2026-12-17)

Documentation only; code and data unchanged.

- README: short note on why this project exists.
- README and MODEL_CARD: origin of the acceptance bars (scores of the previous production model
  v3.1b, written down before v4.3 was trained).

## v0.1 (2026-12-17)

First public release.

- Package `esm2_amp/`: small ORF mining, MLP classifier and XGBoost baseline, novelty screen,
  developability and safety scoring, ranking, stage gates.
- Training and acceptance scripts for model v4.3: negatives, multi-seed verification, decoy
  stress test, model loader.
- Audit scripts of the May 2026 snapshot: counterfactual variants, audit ledger, homology and
  leakage check, independent predictors, review tiers, developability, hemolysis consensus,
  ORF and contig review, with their tests.
- Model card, method summary, results summary, claims and limitations, reproducibility map.
- Candidate review table with random IDs and no sequences.
