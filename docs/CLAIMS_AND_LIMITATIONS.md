# Claims and limitations

## What these results show

- An append-only audit trail for an ESM-2 and MLP candidate pipeline.
- The historical top candidates were not robust under stricter counterfactual and safety review.
- The review chain produced candidate hypotheses for review, not AMPs validated in a lab.
- The best remaining track needs manual ORF and contig review and an assay design before any
  synthesis or lab claim.
- One hemolysis predictor (HemoNet) could not be reproduced locally; it is documented as
  blocked instead of being given a substitute score.

## What they do not show

- No validated antibiotic has been found.
- No candidate is ready for lab testing.
- Nothing here supports a claim of therapeutic use, clinical relevance, safety or potency.
- HEPAD, HemoPI2, HemoPI3 and the MLP classifier are predictors, not proof of biological
  activity.

## Known limitations

- No lab validation has been done.
- The classifier needs its own audit: training data, leakage, architecture, calibration,
  external benchmarks and failure modes. Its main known weakness is composition bias (see
  `MODEL_CARD.md`).
- dbAMP and CAMP were not available as local references for the homology gate of this snapshot.
  They were added to the private repository in June 2026, after the snapshot.
- Cluster-aware novelty checks (MMseqs2, CD-HIT, BLASTp against all references) should be added
  before stronger novelty claims.
- HEPAD is a review signal, not a dose or potency model.
- HemoPI3-SVM is an older comparator and is used only as a discordance signal.
- Some ORF and contig evidence points to boundary, coverage and annotation artefacts.
- Candidate sequences are not published in this release. That is a deliberate disclosure
  decision; the public table uses random IDs.
