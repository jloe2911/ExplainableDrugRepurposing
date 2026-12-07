# Chapter 6 corrected implementation report

## Scope and preservation

The final correction is isolated to `chapter6_corrected/`, its tests, and Chapter 6 protocol/preflight documentation. Historical experiments, checkpoints, explanations, audit evidence, and thesis files were not modified. No training, optimization, checkpoint generation, commit, or push was performed.

## Implemented correction

- Protocol identifier: `chapter6_corrected_v2_semantic_exclusion`.
- The primary graph removes only validation/test endpoint-matched `GNBR::T` and applicable `Hetionet::CtD` edges, in forward and generated-reverse forms.
- Training-pair and unrelated instances remain. `GNBR::Sa`, `GNBR::J`, and `GNBR::C` remain in the primary graph.
- Assertions operate on canonical Compound-to-Disease endpoint pairs and explicit predicate semantics. They independently cover forward target, reverse target, validation semantic, and test semantic leakage.
- The prepared, untrained `sensitivity_plus_gnbr_c_exclusion` graph additionally removes the single held-out `GNBR::C` relationship and reverse.
- Checkpoint bundles, checkpoint manifests, and run manifests record the policy and validation/test directed-edge exclusion counts.

## Real-data preflight

The no-training preflight reproduced the expected seed-0 split and counts:

- Raw / unique target pairs: 4,968 / 4,968.
- Train / validation / test: 3,577 / 397 / 994.
- Original / primary encoder directed edges: 10,949,638 / 10,948,680.
- Excluded `GNBR::T` directed edges: 958: 284 for 142 validation pairs and 674 for 337 test pairs.
- Encoder forward / reverse target edges: 3,577 / 3,577.
- Forward/reverse target leakage: zero in validation and test.
- `GNBR::T` semantic leakage: zero in validation and test, in both directions.
- Hetionet CtD exact overlap: zero.
- Retained held-out `GNBR::Sa` / `GNBR::J` / `GNBR::C` pairs: 2 / 1 / 1.
- Sensitivity graph: 10,948,678 edges; its extra two removals are the `GNBR::C` forward/reverse forms.
- Filtered alternative availability: minimum 24,250; required 99.
- Full forward passes remained disabled because 10,948,680 edges exceed the resource-safe preflight threshold.

Machine-readable evidence is in `CHAPTER6_PREFLIGHT_RESULTS.json`; the split comparison remains in `CHAPTER6_SPLIT_COMPARISON.json`.

## Testing

On 2026-12-07, all 33 repository tests passed, including all 19 dedicated corrected-pipeline tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The system Python pytest installation was not used for the final result because it has an incompatible PyTorch/DGL GraphBolt combination. The repository's pinned `.venv` executed the complete unittest suite successfully.

## Readiness and resources

The semantic protocol and no-training preflight are reproducible and the primary graph is methodologically ready for a seed-0 pilot. The user has confirmed that the existing hardware successfully supports the intended full-graph experiments. Earlier recommendations to purchase hardware, change machines, restrict the pilot to a single architecture, or redesign the architectures are superseded and are not pilot blockers.

The verified full-graph GCN, GraphSAGE, and GAT implementations and established experimental design remain unchanged. The seed-0 pilot should use the existing hardware and the configuration documented in `CHAPTER6_CORRECTED_PROTOCOL.md`.

A training run should also use a committed, clean revision so its manifest identifies immutable code. This task intentionally did not commit.
