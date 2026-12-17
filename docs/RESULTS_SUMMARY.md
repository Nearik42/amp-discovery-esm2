
# Results Summary

## Master-All-Biomes Counterfactual Audit

- Candidates scored: 2474
- Shuffled controls per candidate: 30
- Variants scored: 89064
- PASS candidates: 135
- REVIEW candidates: 407

Verdict counts:

- `FAIL_COMPOSITION_LIKE`: 699
- `NOT_MLP_POSITIVE`: 1233
- `PASS_COUNTERFACTUAL`: 135
- `REVIEW_PARTIAL`: 369
- `REVIEW_SHUFFLE_SENSITIVE`: 38

## Homology / Leakage Gate

Candidate counts:

- `PASS`: 135
- `REVIEW`: 407

Homology status counts:

- `NOVEL_BY_CURRENT_REFS`: 531
- `WEAK_HOMOLOGY_NOTE`: 11

Known caveat: dbAMP and CAMP were not available as local FASTA references in
this repository snapshot. The manifest records those references as
`not_available_in_local_repo`.

## Orthogonal Validation

Candidate count: 135

Priority counts:

- `HOLD_NO_ORTHOGONAL_AMP_SUPPORT`: 34
- `HOLD_SAFETY_REVIEW`: 84
- `ORTHOGONAL_SUPPORT_BUT_REVIEW_REQUIRED`: 17

Independent AMP support counts:

- `AMP_SUPPORT_PRESENT`: 17
- `NO_INDEPENDENT_AMP_SUPPORT`: 118

## Tiered Lead Queue

Tier counts:

- `TIER_A_REVIEW`: 17
- `TIER_B_SAFETY_PASS_REVIEW`: 27
- `TIER_C_NO_ORTHOGONAL_SUPPORT`: 6
- `TIER_C_SAFETY_HOLD`: 83
- `TIER_D_HOMOLOGY_REVIEW`: 2

## Tier-A Developability

Local developability calls:

- `LOCAL_DEVELOPABILITY_PASS`: 11
- `LOCAL_DEVELOPABILITY_REVIEW`: 6

Aggregation risk:

- `HIGH`: 4
- `LOW`: 12
- `MODERATE`: 1

Solubility:

- `MODERATE`: 15
- `POOR`: 2

Synthesis feasibility:

- `DIFFICULT`: 5
- `EASY`: 2
- `MODERATE`: 10

## Tier-A Safety Recheck

Safety flag counts:

- `FLAGGED`: 12
- `SAFE`: 5

Risk scoring stats:

- `flagged`: 12
- `hemopi2_hemolytic`: 12
- `hemopi2_non_hemolytic`: 5
- `hemopi2_scored`: 17
- `nonstandard_aa`: 0
- `safe`: 5
- `safety_stack_version`: 2.1.0
- `total`: 17
- `tp3_non_toxic`: 17
- `tp3_scored`: 17
- `tp3_toxic`: 0
- `unknown_safety`: 0

## Hemolysis Consensus And Local HEPAD Spotcheck

HemoPI2/HemoPI3 review pool counts:

- `EXPANDED_REVIEW_PACKET`: 3
- `SAFETY_HOLD`: 12
- `STRICT_REVIEW_PACKET`: 2

HEPAD vote calls for the five HemoPI2-safe review candidates:

- `HEPAD_DISCORDANT_SINGLE_MODEL`: 1
- `HEPAD_HEMOLYTIC_BY_MAJORITY`: 2
- `HEPAD_NON_HEMOLYTIC_BY_MAJORITY`: 2

## Final Local Review State

Final local class counts:

- `LOCAL_ONLY_PRIORITY_1_REVIEW_PACKET`: 1
- `LOCAL_ONLY_PRIORITY_2_DEVELOPABILITY_REVIEW`: 1
- `LOCAL_ONLY_PRIORITY_2_HEMOLYSIS_DISCORDANCE_REVIEW`: 1
- `LOCAL_ONLY_SAFETY_HOLD_HEPAD_DISCORDANCE`: 2

Manual ORF/contig review:

- `MANUAL_ORF_CONTIG_BLOCK_PRIMARY`: 1
- `MANUAL_ORF_CONTIG_BLOCK_SECONDARY`: 1

Local review packet wetlab status:

- `NOT_WETLAB_READY`: 5

Manual ORF/contig review wetlab status:

- `NOT_WETLAB_READY`: 2

Bottom line: the local computational review chain has produced review
hypotheses and audit artifacts, not validated AMP leads. The current local
funnel closure is `LOCAL_FUNNEL_COMPLETE_ZERO_WETLAB_READY`.
