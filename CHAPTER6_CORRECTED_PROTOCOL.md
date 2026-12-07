# Chapter 6 corrected experimental protocol

Protocol identifier: `chapter6_corrected_v2_semantic_exclusion`

This protocol replaces the contaminated Chapter 6 experiment. Historical checkpoints and explanations remain historical evidence only. No corrected result exists until the corrected experiment is trained.

## Pair partition and encoder graph

The target relation is `('Compound', 'DRUGBANK::treats::Compound:Disease', 'Disease')`. Target rows are mapped to canonical `(compound_id, disease_id)` endpoints and deduplicated before splitting. A seed-specific local RNG shuffles the sorted unique pairs. The first 80% form the historical-style training pool; 10% of that pool is validation. Expected proportions are therefore 72% training, 8% validation, and 20% test.

Forward and reverse target edges are generated only after partitioning. The encoder contains both directions for training pairs and neither direction for validation or test pairs. Graph construction removes `GNBR::T` edges whose canonical endpoints are validation or test pairs, including each generated reverse edge. The same endpoint-semantic rule applies to `Hetionet::CtD` where present. Training-pair and unrelated `GNBR::T` edges remain. `GNBR::Sa`, `GNBR::J`, and `GNBR::C` remain in the primary graph.

Assertions independently fail on forward target leakage, reverse target leakage, validation semantic-treatment leakage, and test semantic-treatment leakage. They normalize generated reverse edges to canonical Compound-to-Disease endpoints rather than comparing edge IDs.

The primary configuration is `primary_gnbr_t_and_equivalent_treatment_exclusion`. The prepared, untrained sensitivity configuration is `sensitivity_plus_gnbr_c_exclusion`; it applies the primary exclusions and additionally removes the single held-out `GNBR::C` relationship and its generated reverse.

Each seed constructs one split, encoder graph, and 100-dimensional feature dictionary shared by GCN, GraphSAGE, and GAT.

## Training and negative sampling

The baseline retains two historical heterogeneous GNN layers, dot-product scoring, and Adam with learning rate `0.005` and weight decay `5e-4`. GCN uses `GraphConv`, GraphSAGE uses mean `SAGEConv`, and GAT uses one-head `GATConv`. Default training is 500 epochs for seeds `0 1 2 3 4`.

Each positive training pair receives five deterministically sampled corrupted-disease negatives without replacement. Diseases already paired with that compound in the **training partition only** are excluded. Validation and test labels are never consulted for training-negative generation. Sampling fails explicitly if fewer than five valid diseases remain.

Training loss is checked for finiteness and saved for every epoch. Validation metrics and pair-level records are saved at every validation checkpoint.

## Checkpoint and architecture selection

Within each architecture and seed, validation MRR is evaluated every ten epochs. The greatest validation MRR selects the checkpoint; an exact tie retains the earlier epoch. These checkpoints remain trained on the 72% training partition and are not refitted on the complete 80% pool.

After all predetermined seeds finish, the architecture with the greatest arithmetic mean validation MRR is selected. Exact ties use the fixed priority `GCN`, then `GraphSAGE`, then `GAT`. `architecture_selection.json` records inputs, means, criterion, tie rule, selected architecture, retained checkpoint paths, and confirmation that test metrics were unused. Only after this report is written is the selected architecture evaluated on each seed's test set.

## Evaluation

Validation and test encoding always use the training encoder graph. Held-out pairs are passed only to the independent scorer. For each positive pair, 99 alternative compounds are sampled without replacement and the true compound is appended. Other compounds known to treat that disease anywhere in the complete canonical target set are excluded. A SHA256-derived per-pair seed makes sampling independent of evaluation order and training RNG consumption.

Rank is one plus the number of scores strictly greater than the true score; equal scores share the best competition rank. Any NaN or infinite score fails evaluation. Outputs include MRR, Hits@1/5/10 and, per pair, canonical identifiers, internal IDs, true score, sampled rank, candidate count and internal candidate IDs, sampling seed, architecture, experiment seed, and checkpoint SHA256.

## Provenance

Every checkpoint stores the selected state, exact encoder graph and hash, exact feature tensors and hash, original node mappings and hash, split hashes and test membership, selected epoch/MRR, architecture, protocol identifier, semantic-exclusion policy, and validation/test excluded-edge counts.

Each manifest additionally records dataset SHA256, Git commit, full porcelain working-tree status, package versions, requested epochs, optimizer/configuration, actual encoder forward/reverse counts, zero-valued validation/test leakage counts, evaluation policy, filtered training-negative policy, model-parameter hash, and checkpoint SHA256. Graph hashes include node types, node counts, canonical relation types, edge order, and endpoints.

A run is immutable only when the recorded Git commit contains the implementation and `git_working_tree_status.clean` is true. The code does not commit or push automatically.

## Explanation preparation

`CorrectedExplanationInterface` verifies the checkpoint, graph, feature, and node-mapping hashes. A requested pair must belong to the saved test partition and must be absent from the encoder in both directions. The exact encoder graph, features, mappings, and selected weights are then used to reproduce the prediction score. `score_after_attribution` remains `null` because attribution is not implemented or executed in this preparation layer.

## Historical comparability boundary

The corrected seed-0 split is compared to the historical trusted checkpoint by canonical DRKG identifiers without forcing a match. The corrected experiment differs in partitioning, training-graph construction, validation checkpoint selection, architecture selection, and evaluation protocol. Historical-versus-corrected score differences therefore cannot isolate the effect of leakage alone.

## Commands

No-training real-data preflight:

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.preflight
```

Seed-0 500-epoch pilot (documented, not executed):

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.run_experiments `
  --data-path Input\DRKG\drkg.tsv `
  --output-dir Output\Chapter6Corrected\seed0_pilot_v2 `
  --models GCN `
  --seeds 0 `
  --epochs 500
```

Final predetermined multi-seed experiment:

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.run_experiments `
  --data-path Input\DRKG\drkg.tsv `
  --output-dir Output\Chapter6Corrected\run_v2 `
  --models GCN GraphSAGE GAT `
  --seeds 0 1 2 3 4 `
  --epochs 500
```

Output directories must not already exist.
