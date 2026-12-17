# Antimicrobial peptide discovery with ESM-2

**Why this project.** I use research on open data to practise end-to-end automation in fields I had no background in. Here it was microbiology: from the literature and public metagenomes to protein-language-model embeddings, a trained and frozen classifier, filters and structure prediction, with every claim checked against what the data can support.

Antimicrobial peptides (AMPs) are short proteins that many organisms use to kill bacteria, and
they are studied as a source of new antibiotics against resistant strains. This project searches
public metagenomes from extreme environments for small open reading frames that a protein
language model scores as AMP-like, and then tries hard to rule each candidate out.

All results are computational predictions. No candidate has been synthesised or tested in a
lab, and the current review chain ends with zero candidates ready for lab testing.

## About this repository

This is the curated public release. Development happens in a private repository (about 150
commits since March 2026) that also holds planning notes, review records, run outputs, model
checkpoints and raw data. Releases here are produced from it by a scripted export: an allowlist
of files, then a gate that checks for credentials, host details, internal names, candidate
sequences and file sizes before anything is committed. Each release is one commit with a tag and
an entry in [CHANGELOG.md](CHANGELOG.md).

Release v0.1 contains the scoring and audit code behind the May 2026 audit snapshot, the model
card, and the summary of that audit. Candidate sequences are not published; the candidate table
uses random IDs.

## Method

```
MGnify metagenome assemblies -> small ORFs, 10 to 50 amino acids (pyrodigal)
  -> ESM-2 650M embedding, mean-pooled -> MLP classifier (AMP score)
  -> novelty against known AMPs and training data (MMseqs2)
  -> biophysical and safety filters (charge, hydrophobicity, aggregation, hemolysis, toxicity)
  -> structure prediction (ESMFold, ColabFold for a shortlist) -> ranking
  -> audit: shuffled-sequence controls, homology and leakage check, independent AMP predictors,
     hemolysis consensus, manual ORF and contig review
```

**Classifier.** The frozen ESM-2 model (650M parameters) turns each peptide into a
1,280-dimensional vector, averaged over residues. A small MLP (1280 -> 512 -> 128 -> 1) trained
on about 9,300 known AMPs from public databases and about 7,300 negatives predicts AMP
likeness. The negatives are 60 % biological (non-AMP proteins, signal peptides, transmembrane
segments) and 40 % artificial (shuffled AMPs and composition-matched random sequences).

**Frozen benchmarks.** Every model version is scored on three benchmarks that are never used
for training, and is accepted only if it meets all three bars set in advance:

| Benchmark | Metric | Bar | Model v4.3 |
|---|---|---|---|
| ESCAPE external set, 12,920 sequences | ROC-AUC | at least 0.955 | 0.968 |
| Internal holdout, 2,295 sequences | MCC | at least 0.60 | 0.664 |
| Shuffled and composition decoys, 965 sequences | False positive rate at 0.5 | at most 33.1 % | 27.5 % |

The ESCAPE and decoy bars are the scores of v3.1b, the production model when the protocol was
written before v4.3 was trained, so a new model had to at least match it; the holdout bar of
0.60 sits below v3.1b's 0.664.

Three training seeds all pass. Two earlier versions scored higher on the external set but
failed the decoy test badly (false positive rates of 82 % and 60 %), because they had been
trained with few or no artificial negatives. Details are in [MODEL_CARD.md](MODEL_CARD.md).

**Known weakness.** Mean-pooled embeddings encode which amino acids a peptide contains much more
than their order. A shuffled AMP keeps its composition and often keeps its score: one in three
shuffled decoys still scores above 0.5. This is a limit of the embedding approach, not of the
MLP, and it shaped the audit below.

## Results so far

| Stage | When | Outcome |
|---|---|---|
| Mining and scoring | March 2026 | Candidates from hot springs, permafrost, deep-sea vent and abyssal plain metagenomes |
| Model v4.3 | April 2026 | Accepted on all three frozen benchmarks |
| Audit of all candidates | May 2026 | 2,474 unique candidates, 5 local review candidates, 0 ready for lab testing |
| Order-aware model v5 | June to July 2026 | Preparation stopped at the benchmark: see below |

**Audit.** Each of the 2,474 unique candidates was scored against 30 shuffled versions of
itself. A real AMP signal should drop when the order is destroyed. 699 candidates scored like
their shuffles and were rejected as composition artefacts, 1,233 did not score as AMP-positive in
the rescoring, 407 were inconclusive and 135 passed. The 135 went through homology and leakage
checks, independent AMP predictors, developability and safety predictors. 17 reached the top
review tier, 12 of them were flagged as likely hemolytic, and five remained for manual review. Manual review of the ORF and
contig evidence for the strongest two found partial ORFs at the contig edge and low assembly
coverage, which blocks both. The historical top candidates did not survive the stricter checks.

The full funnel is in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md), the five review
candidates in [data/candidate_review_table.csv](data/candidate_review_table.csv).

**Next model.** The planned fix for the composition bias is an order-aware model. Before training
it, the evaluation was to be fixed in advance. An interim audit in July 2026 found that the
rebuilt benchmark could not support that plan: its splits were unbalanced (the test split was
larger than the training split) and the class of peptides confirmed inactive was empty in the
test split, because 749 of 751 peptides recorded as inactive were recorded as active against
another target organism. The plan was revised to use only metrics the data can support. The
benchmark repair and the v5 model have not been done.

## How the work is organised

- **Human lead (me).** I set the questions and the acceptance bars, approve every compute spend
  and any contact outside the project, and accept or reject results.
- **Builder agents** (Claude, Anthropic) write the code, run the analyses and write the reports.
- **Reviewer agents** (GPT models from OpenAI) review independently: the plan before work
  starts and the model before it is accepted.

Rules that came out of the project:

- A model is promoted only if it meets every acceptance bar on the frozen benchmarks, with three
  seeds. The decoy test runs after every training.
- Audit outputs are append-only. Earlier results are never overwritten, so a reversed verdict
  stays visible.
- No candidate sequence was sent to an external web service during the audit. Only local copies
  of the predictors were used.
- A failed tool is recorded as failed. One hemolysis predictor could not be reproduced locally
  and is documented as blocked rather than given a substitute score.

Reviews set some of these rules. The three-seed check for v4.3 and the completeness checks in
the stage gates were reviewer requirements, and the plan for the next model went through two
review rounds before work started.

## Code

| Path | Purpose |
|---|---|
| `esm2_amp/mining/` | Small ORF calling from assemblies |
| `esm2_amp/classifier/` | MLP classifier and XGBoost baseline |
| `esm2_amp/novelty/` | Novelty screen with MMseqs2 |
| `esm2_amp/screening/` | Developability, hemolysis and toxicity scoring |
| `esm2_amp/ranking/` | Ranking with diversity selection and provenance records |
| `esm2_amp/orchestration/` | Stage gates, state machine, manifests |
| `scripts/build_v4_negatives.py` | Artificial and biological negatives |
| `scripts/v4.3_verification.py` | Multi-seed training and benchmark scoring of v4.3 |
| `scripts/guardrail_decoy_test.py` | Decoy stress test run after every training |
| `scripts/load_production_model.py` | Loads the accepted model with its thresholds |
| `scripts/mlp_candidate_counterfactuals.py` | Shuffled and destructive variants of each candidate |
| `scripts/build_counterfactual_audit_trail.py` | Append-only ledger of audit verdicts |
| `scripts/homology_leakage_audit.py` | Homology and training-leakage check |
| `scripts/orthogonal_lead_audit.py` | Independent AMP and safety predictors |
| `scripts/build_tiered_lead_queue.py` | Review tiers |
| `scripts/complete_tier_a_developability.py` | Developability for the top tier |
| `scripts/build_hemolysis_consensus_policy.py` | Hemolysis consensus across predictors |
| `scripts/build_manual_orf_contig_review.py` | ORF and contig evidence review |
| `scripts/esmfold_batch.py` | Structure prediction with ESMFold |
| `tests/` | Tests for the audit stages |

The code is published as it ran in the private repository, with machine-specific paths made
relative. Comments are partly in German; comments marked "review fix" record changes made after a
reviewer finding.

### Running it

Requirements: Python 3.10 or later.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest tests
```

The tests run on small synthetic inputs. The full pipeline needs the training databases, the
metagenome assemblies and the model checkpoint, none of which are included. ESM-2 needs about
14 GB of memory. Hemolysis and toxicity predictors (HemoPI2, HemoPI3, ToxinPred3, HEPAD) are
installed separately in their own environments.
[docs/REPRODUCIBILITY_MAP.md](docs/REPRODUCIBILITY_MAP.md) lists what is needed for each stage.

## Data and licences

This repository contains no third-party data. The only data file,
`data/candidate_review_table.csv`, is derived from our own pipeline output and is released under
the repository licence. It contains no sequences and no assembly or contig identifiers.

The pipeline uses the following sources. Their terms apply to anyone who downloads them; we
redistribute none of them.

| Source | Use | Terms |
|---|---|---|
| MGnify / ENA metagenome assemblies | Candidate mining | Public archive data, EMBL-EBI terms of use |
| APD3, DRAMP, dbAMP, CAMP | AMP positives | Set by each provider; dbAMP is free for academic use; check each before redistribution |
| UniProt / Swiss-Prot | Biological negatives | CC BY 4.0 |
| ESCAPE benchmark | Frozen external benchmark | Set by the authors |
| ESM-2 model weights | Embeddings | MIT |
| HemoPI2, HemoPI3, ToxinPred3, HEPAD | Safety predictors | Set by each tool's authors |

## Further reading

- [MODEL_CARD.md](MODEL_CARD.md): classifier, benchmarks, weaknesses, version history
- [docs/METHOD_SUMMARY.md](docs/METHOD_SUMMARY.md): audit stages and policies
- [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md): full audit funnel
- [docs/CLAIMS_AND_LIMITATIONS.md](docs/CLAIMS_AND_LIMITATIONS.md): what these results do and do not show
- [docs/REPRODUCIBILITY_MAP.md](docs/REPRODUCIBILITY_MAP.md): inputs and order of the stages

## Built with

[ESM-2](https://github.com/facebookresearch/esm) (Lin et al., Science 2023), PyTorch,
Hugging Face Transformers, [pyrodigal](https://github.com/althonos/pyrodigal),
[MMseqs2](https://github.com/soedinglab/MMseqs2), [ColabFold](https://github.com/sokrypton/ColabFold)
(Mirdita et al., Nature Methods 2022), Biopython, scikit-learn, XGBoost, pandas.

## License

MIT, see [LICENSE](LICENSE).
