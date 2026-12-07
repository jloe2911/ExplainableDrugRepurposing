# Chapter 6 GNBR final semantic-exclusion policy

Protocol: `chapter6_corrected_v2_semantic_exclusion`

## Primary configuration

`primary_gnbr_t_and_equivalent_treatment_exclusion` excludes an edge only when its predicate is an explicitly target-equivalent treatment predicate (`GNBR::T`, or `Hetionet::CtD` where present) and its canonical Compound-to-Disease endpoints belong to validation or test.

Both the source forward edge and generated reverse edge are excluded. Training-pair and unrelated instances remain. `GNBR::Sa` (adverse-event context), `GNBR::J` (pathogenesis context), and ambiguous `GNBR::C` remain in the primary graph.

The seed-0 preflight removed 958 directed `GNBR::T` edges: 284 for 142 validation pairs and 674 for 337 test pairs. No Hetionet CtD edge was removed because this split has no exact overlap. The resulting graph has 10,948,680 directed edges and zero forward target, reverse target, GNBR::T, or Hetionet CtD held-out leakage.

## Sensitivity configuration

`sensitivity_plus_gnbr_c_exclusion` applies the primary policy and additionally excludes the one held-out `GNBR::C` relationship and its generated reverse. It has 10,948,678 directed edges. It is prepared for later evaluation and has not been trained.

## Decision

The semantic correction is complete and reproducible. The primary graph is methodologically ready for a seed-0 pilot. Hardware readiness is separate: use a CPU GCN-only seed-0 pilot on at least 32 GiB RAM (64 GiB preferred) after a measured forward/backward canary. Do not run full-graph GAT on the present 15.84 GiB RAM / 4 GiB GTX 1650 Ti host; use a larger-memory environment and validate peak memory first.

No model training was performed while establishing this policy.
