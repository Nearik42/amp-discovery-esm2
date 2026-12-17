# Reproducibility map

This release contains the code of each audit stage and its tests, not the inputs. The table
lists what each stage reads, in the order the snapshot was built.

| Step | Script | Needs |
|---|---|---|
| 1 | `scripts/build_v4_negatives.py` | AMP and Swiss-Prot sequences from the public databases |
| 2 | `scripts/v4.3_verification.py` | ESM-2 embeddings of the training splits and frozen benchmarks |
| 3 | `scripts/guardrail_decoy_test.py` | Decoy set and the trained model |
| 4 | `scripts/mlp_candidate_counterfactuals.py` | Candidate table, ESM-2 650M, model checkpoint |
| 5 | `scripts/build_counterfactual_audit_trail.py` | Output of step 4 |
| 6 | `scripts/homology_leakage_audit.py` | Output of step 5, training splits, AMP reference sets |
| 7 | `scripts/orthogonal_lead_audit.py` | Output of step 6, independent AMP and safety predictor scores |
| 8 | `scripts/build_tiered_lead_queue.py` | Output of step 7 |
| 9 | `scripts/complete_tier_a_developability.py` | Top tier of step 8 |
| 10 | `scripts/build_hemolysis_consensus_policy.py` | HemoPI2 and HemoPI3 scores of the top tier |
| 11 | `scripts/build_manual_orf_contig_review.py` | ORF calls and contig metadata of the review candidates |

`scripts/load_production_model.py` loads the accepted model; run directly, it also checks the
MD5 hash of the checkpoint. The package `esm2_amp/` holds the mining, scoring, screening and
ranking code that produced the candidates in the first place.

## What is not included

- Model checkpoints and ESM-2 embeddings.
- Training databases and frozen benchmark sets (see the licence table in the README).
- Metagenome assemblies and the small ORF sets mined from them.
- Run outputs, manifests and source hashes of the audit artefacts. They are kept in the private
  repository, where each stage writes a manifest of its inputs and outputs.
- Candidate sequences.

## Caveats

- Reproducing the candidate scoring needs the model checkpoint, the local datasets and the
  historical run outputs.
- Hemolysis and toxicity predictors run in separate environments because of conflicting
  dependency versions.
