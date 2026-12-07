# Chapter 6 corrected real-data preflight report

No model training or optimization was performed.

## Partition and encoder

- Raw target rows: 4968
- Unique canonical target pairs: 4968
- Train / validation / test: 3577 / 397 / 994
- Protocol: `chapter6_corrected_v2_semantic_exclusion`
- Original directed edge count: 10949638
- Removed directed semantic-equivalent edges: 958 (validation 284; test 674)
- Primary encoder directed edge count: 10948680
- Encoder forward / reverse target edges: 3577 / 3577
- Validation forward/reverse overlap: 0 / 0
- Test forward/reverse overlap: 0 / 0

## Historical seed-0 comparison

- Historical test count: 994
- Corrected test count: 994
- Intersection: 212
- Historical-only: 782
- Corrected-only: 782
- Jaccard similarity: 0.119369369

The corrected experiment differs from the historical experiment in partitioning, training-graph construction, validation checkpoint and architecture selection, and evaluation protocol. Historical-versus-corrected scores therefore do not isolate leakage alone.

## Semantic assertions

- GNBR::T validation forward/reverse: 0 / 0
- GNBR::T test forward/reverse: 0 / 0
- Retained held-out GNBR::Sa / GNBR::J / GNBR::C pairs: 2 / 1 / 1
- Sensitivity encoder edges (GNBR::C overlap and reverse additionally removed): 10948678

The primary graph removes GNBR::T and any applicable Hetionet CtD edges only at validation/test endpoints. GNBR::Sa, GNBR::J, and GNBR::C remain context. The sensitivity graph additionally removes held-out GNBR::C endpoints and is prepared for evaluation only; it was not trained.

## Pre-exclusion overlap inventory

- `('Compound', 'GNBR::C::Compound:Disease', 'Disease')`: 1 exact held-out endpoint overlaps.
- `('Compound', 'GNBR::J::Compound:Disease', 'Disease')`: 1 exact held-out endpoint overlaps.
- `('Compound', 'GNBR::Sa::Compound:Disease', 'Disease')`: 2 exact held-out endpoint overlaps.
- `('Compound', 'GNBR::T::Compound:Disease', 'Disease')`: 479 exact held-out endpoint overlaps.

## Forward-pass feasibility

```json
{
  "attempted": false,
  "reason": "encoder has 10948680 edges, above resource-safe threshold 2000000"
}
```
