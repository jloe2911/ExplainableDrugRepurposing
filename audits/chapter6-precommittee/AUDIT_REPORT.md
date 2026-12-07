# Chapter 6 pre-committee reproducibility and leakage audit

Audit date: 2026-12-07
Repository/commit inspected: `8e49c668437f3019e425c64e996c86564117e3a1`
Scope: read-only inspection and inference from retained local artifacts; no model was trained, no checkpoint or explanation was overwritten, and no LLM API was called.

## Executive conclusion

The three retained checkpoints are, with high confidence, the checkpoints used for Table 6.1. The table is exactly reproducible to three decimals from them when the evaluator introduced in commit `66f9238cfbb5c8eab00896837fcf51ebd29cb213` is applied with its historical RNG sequence. The serialized contents and an independent reconstruction from `Input/DRKG/drkg.tsv` verify the stated 80/20 split, seed 0, 100-dimensional random features, and two GNN layers for every model. Five hundred epochs is consistent with the contemporaneous default but is not serialized and therefore remains inferred.

The performance experiment is nevertheless affected by two distinct and confirmed leakage mechanisms:

1. **Training leakage:** the split removed only forward `treats` edges. All 994/994 held-out endpoint pairs remained in the reverse `treats` relation during training.
2. **Evaluation leakage:** historical `_eval()` encoded `g_test`, which contains each held-out forward edge itself and its reverse counterpart. Thus every evaluated positive was available to message passing in both directions.

Using the same trained weights and rank candidates but encoding the training graph reduces MRR from 0.825 to 0.485 for GraphSAGE, 0.628 to 0.578 for GCN, and 0.447 to 0.368 for GAT. Removing the 994 held-out reverse edges reduces the diagnostic MRRs further to 0.450, 0.544, and 0.291. These are diagnostics only: they cannot undo the leakage that occurred while fitting the weights.

The Alzheimer explanation pipeline is not a faithful explanation of the historical prediction computation. It rebuilt a smaller graph, regenerated all features, removed six node types, changed the Alzheimer disease index from 803 to 33, and changed 4,886 of 4,919 shared disease indices. During each saliency computation the queried forward `treats` edge and its reverse were both present. The eight Alzheimer cases were the eight raw DRKG treatment rows remaining after filtering, not eight test predictions selected by correctness. Six are training relations; only Trazodone and Memantine are held out. Donepezil is a training relation, so the claim that it is a correctly predicted test relation is refuted.

## Methods and evidence boundary

The working tree was initially clean and already at the professor-inspected commit. `Input/` and `Output/` are excluded by `.gitignore:1-4`, so their filesystem times are supporting evidence rather than Git provenance. The DRKG input used here has SHA256 `e3ed4075a4490ccfdaece15adeb0d1711835b8aa1e177a7663083ae198cd08b9`.

The audit loaded only the three trusted local PyTorch objects, hashed files and tensor/graph contents, compared endpoint pairs rather than edge IDs, reconstructed the documented seed-0 split/features without training, and ran forward-only diagnostic inference. Scripts and machine-readable outputs are listed under [Reproduction](#reproduction).

Terminology in this report:

- **Verified** means directly established from serialized contents, exact hash equality, source/history, or a reproduced output.
- **Inferred** means strongly supported by paths, timestamps, defaults, and compatibility, but not embedded in the artifact.
- **Unverifiable** means the retained artifacts do not contain the required metadata or RNG/history record.

## 1. Historical provenance

### Checkpoint inventory

| Model | Path | SHA256 | Filesystem mtime (Europe/Luxembourg) | Table match |
|---|---|---|---|---|
| GraphSAGE | `Output/GNNModels/GraphSAGE_seed0` | `3941077a0b83182ebc81e9180e358bcd8011ebe9a1b2c9d8714ceb8fc404b6e9` | 2026-07-20 20:34:56 +02:00 | exact to 3 decimals |
| GCN | `Output/GNNModels/GCN_seed0` | `949bcd221daadaf36079eb621d148c6b9b402e98035168ab68d8ff1ac44c76b3` | 2026-07-20 18:51:37 +02:00 | exact to 3 decimals |
| GAT | `Output/GNNModels/GAT_seed0` | `f797a28f1b57283e8a31d036698976b39af31b823c8aff2b8b7a9888d61b1eac` | 2026-07-21 00:59:28 +02:00 | exact to 3 decimals |

Full sizes, state-dict hashes, feature hashes, graph hashes, and split hashes are in `checkpoint_inventory.csv`. All three objects are serialized `src.gnn.Model` wrappers. Their layer modules verify the claimed variants and two-layer, 100-to-100 architecture (`src/gnn.py:18-44`).

### Configuration verification

The serialized wrappers do not store a configuration object, seed, split fraction, epoch count, command line, source commit, or training log. Nonetheless:

- All three have exactly the same `g_train`, `g_test`, node-feature tensors, and held-out endpoint-set hash.
- Reconstructing the target pairs from the hashed DRKG input, applying NumPy seed 0 and the split logic at `src/gnn.py:139-153`, exactly reproduces each checkpoint's training and test endpoint sets.
- Replaying PyTorch seed 0 and 100-dimensional `torch.randn` in DGL node-type order exactly reproduces every feature tensor in all three checkpoints. Details are in `stated_config_verification.json`.
- The checkpoint feature dictionary hash is identical for all models: `4a6c33389f459ed20cf241791c8a81f0cb3357996d7a57fbe6dc9595b6c3fbcd`.
- The stated 500 epochs is the default in the historical implementation (`src/gnn.py:78-83`) and in the later CLI (`train_gnn.py:186-189`), but weights do not prove how many optimizer steps produced them. **Epoch count is inferred, not verified.**

### Implementation revision

The checkpoint mtimes precede the July 24 commit that added the current CLI and MRR/Hits@1 evaluator. The architecture and training loop are compatible with the implementation present since commit `54326f861576a6b6293ac415b15723d1a1074a21`; no retained checkpoint metadata selects an exact training commit.

The most plausible provenance chain is:

1. Train the three `_seed0` checkpoints with the near-final training implementation, seed 0, one shared graph/split/features object, and the 500-epoch default.
2. Apply the evaluator added on July 24 to the retained checkpoints. `train_gnn.py:118-146` loads each object and calls `_eval(seed=0)`.
3. `_eval()` seeds PyTorch, builds a five-negative graph, encodes `g_test`, and ranks each held-out edge (`src/gnn.py:100-125`). Reproducing the otherwise irrelevant negative-graph RNG consumption is necessary to reproduce the sampled candidates and the table.

Git also retains an unreachable pre-commit tree `412a71fd3b8e7cdaa1259a2fac49cd8113a2aa07` containing `src/gnn.py` blob `8a980ca6e4423985cafb6a8c046839f20938e984` and `src/utils.py` blob `b53510f3612d04e9adee99b69a37abc933ad9141`. That evaluator already used `g_test` and dot-product sampled ranks but did not seed within `_eval()`. This is useful historical evidence of the evaluator's development, but it does not supersede the exact reproducibility result from the inspected commit.

**Provenance finding:** checkpoint identity and evaluation revision are verified; exact training source revision and 500-epoch execution are inferred.

## 2. Training leakage

Exact canonical edge types:

- Forward: `('Compound', 'DRUGBANK::treats::Compound:Disease', 'Disease')`
- Reverse: `('Disease', 'rev_DRUGBANK::treats::Compound:Disease', 'Compound')`

| Model | Forward train edges | Held-out edges | Unique held-out pairs | In forward train | In reverse train | Cross-split duplicates |
|---|---:|---:|---:|---:|---:|---:|
| GraphSAGE | 3,974 | 994 | 994 | 0 (0.0%) | 994 (100.0%) | 0 |
| GCN | 3,974 | 994 | 994 | 0 (0.0%) | 994 (100.0%) | 0 |
| GAT | 3,974 | 994 | 994 | 0 (0.0%) | 994 (100.0%) | 0 |

The root cause is construction order. `train_gnn.py:66-76` creates the full graph, adds reverse edges, and then splits only the forward canonical edge type. `split_train_test()` removes test IDs from the forward relation in `g_train` and training IDs from the forward relation in `g_test`; it never removes corresponding reverse endpoints (`src/gnn.py:139-153`). Endpoint-set checks, not EID comparisons, establish the 100% reverse overlap.

There are no duplicate held-out target pairs, no duplicate forward pairs crossing the split, and no forward endpoint leakage. The professor's duplicate/forward-overlap concern is therefore refuted, while reverse-edge training leakage is confirmed.

## 3. Evaluation leakage and metric reproduction

Historical `_eval()` passes `self.g_test` as `pos_g` to the GNN at `src/gnn.py:107-111`. Since `g_test` contains the 994 held-out forward edges and the reverse relation was never split, message passing sees every evaluated pair in both directions. The positive scorer also scores edges already present in the encoder graph.

### Exact Table 6.1 reproduction

| Model | Graph | MRR | Hits@1 | Hits@5 | Hits@10 | Thesis rounds exactly? |
|---|---|---:|---:|---:|---:|---|
| GraphSAGE | historical `g_test` | 0.825280666 | 0.756539226 | 0.912474871 | 0.938631773 | yes |
| GCN | historical `g_test` | 0.628227353 | 0.497987926 | 0.794768631 | 0.862173021 | yes |
| GAT | historical `g_test` | 0.446829677 | 0.363179088 | 0.532193184 | 0.608651936 | yes |

The sampled-ranking protocol uses 99 sampled compound heads plus the true head (`src/utils.py:85-116`), not ranking against all compounds. It is also sensitive to an implementation detail: negative-graph sampling advances the same PyTorch RNG before `randperm` selects rank candidates.

### Diagnostic encoder graphs

| Model | Existing training graph | Training graph with 994 held-out reverse edges removed |
|---|---:|---:|
| GraphSAGE MRR / H@1 / H@5 / H@10 | 0.485 / 0.395 / 0.562 / 0.642 | 0.450 / 0.365 / 0.522 / 0.606 |
| GCN MRR / H@1 / H@5 / H@10 | 0.578 / 0.441 / 0.749 / 0.821 | 0.544 / 0.408 / 0.710 / 0.771 |
| GAT MRR / H@1 / H@5 / H@10 | 0.368 / 0.272 / 0.477 / 0.533 | 0.291 / 0.199 / 0.389 / 0.460 |

These comparisons keep the checkpoint weights, held-out pairs, and historical sampled candidate sequence fixed. They isolate graph-at-inference effects but **cannot repair training leakage**, because every checkpoint was optimized while all held-out reverse edges were present.

**Evaluation finding:** Table 6.1 is reproducible, but its evaluation graph is confirmed leaky and the metrics cannot be interpreted as clean held-out link-prediction performance.

## 4. Alzheimer explanation pipeline

### How the eight relations were selected

The historical notebook filtered out forward DrugBank treatment rows whose destination was not `Disease::MESH:D000544`, built a graph from the remainder, and called `get_imp_node_dicts()` over every remaining target edge. Its recorded output is `sal: 0` through `sal: 7`. The inspected workflow implements the same selection at `run_workflow.py:170-192` and enumerates every edge at `src/explain.py:154-172`. The LLM evidence later labels artifacts using the first matching raw rows (`run_workflow.py:284-297`). There is no rank, test-membership, or correctness filter.

The eight relations are Trazodone, Galantamine, Donepezil, Memantine, Methotrimeprazine, Florbetaben (18F), Florbetapir (18F), and Flutemetamol (18F), all to canonical Alzheimer identifier `Disease::MESH:D000544` with relation `DRUGBANK::treats::Compound:Disease`. Six are in training. Trazodone and Memantine are the only held-out pairs.

### Donepezil

- Canonical pair: `Compound::DB00843` -> `Disease::MESH:D000544`.
- Serialized split: one forward occurrence in `g_train`, zero in `g_test`; one reverse occurrence in `g_train`.
- Therefore it is **not a test relation**, and a claim that it was a correctly predicted test relation is refuted.
- No historical test rank exists for this checkpoint/split.
- Saliency file: `Output/Explainability/Alzheimer_seed0/imp_node_dict_2_sal.json`, SHA256 `b345e5082136b24fcf728a435088869d76dbb797a8a111ef465239d3e22b1103`.
- Attribution checkpoint: `Output/GNNModels/GraphSAGE_seed0` is strongly inferred from workflow defaults, directory names, and artifact timing, but the JSON does not embed a checkpoint path/hash, so this is not cryptographically verified.

### Memantine

- Canonical pair: `Compound::DB01043` -> `Disease::MESH:D000544`.
- Serialized split: zero forward occurrences in `g_train`, one in `g_test`; one reverse occurrence in `g_train`.
- It is a held-out relation, but it was leaked in reverse during training and in both directions during historical evaluation.
- With the exactly reproduced retained seed-0 evaluator it ranks 8 of 100 sampled candidates: Hits@10, but neither Hits@1 nor Hits@5. This is a reproducible diagnostic rank, not a clean rank.
- Saliency file: `Output/Explainability/Alzheimer_seed0/imp_node_dict_3_sal.json`, SHA256 `1c00db23450ad5868c3b31f6fbfb30cf9af7c65440aa423fe5ea01c7812361cf`.
- The GraphSAGE checkpoint attribution is inferred for the same reasons as Donepezil.

### Attribution graph mismatch and leakage

The saved attribution graph has SHA256 `ee6142cdb356b0194dadb95872a7925e3a2772028a8e0029a622e0b5c0f92882`; its mapping has SHA256 `ecb2935d12ae9ec66fa919574232da4d477666129dfe41ffbac998412686f95a`.

Confirmed differences from the checkpoint prediction graph:

- It includes only seven node types, while the checkpoint graph has thirteen. Anatomy, ATC, pharmacologic class, side effect, symptom, and taxonomy context are absent.
- It has 4,919 disease nodes rather than 5,103. Among shared disease identifiers, 4,886 indices changed. The Alzheimer index changed from 803 to 33. Compound indices happened to remain stable, including Donepezil 3968 and Memantine 2931.
- Every retained node-feature tensor differs from the checkpoint tensor; the disease feature shape also differs. `run_workflow.py:178-191` reseeds and regenerates features on the reconstructed graph rather than using `checkpoint.node_features`.
- The saved graph has eight forward and eight reverse Alzheimer treatment edges. For each explanation, `get_single_instance_graph()` removes the other seven forward edges but retains the queried forward edge and every reverse edge (`src/explain.py:36-47`). Thus both the exact target edge and its reverse are present during saliency.
- The prediction being attributed is consequently recomputed on a new graph, new features, shifted disease identities, and a different context. It is not the historical evaluation prediction.

The LLM results and judge outputs were inspected. They preserve entity/evidence text and model names but contain no checkpoint hash, split membership, rank, encoder-graph identity, or attribution provenance. The fluent biomedical explanations and judge scores therefore do not resolve the upstream provenance and leakage problems.

## 5. Concern classification

| Concern | Classification | Basis |
|---|---|---|
| The three models may have used different splits/features | **Refuted** | Identical graph/feature hashes; independent seed-0 reconstruction matches all three. |
| Held-out pairs leaked into forward training edges | **Refuted** | 0/994 for every model. |
| Duplicate target pairs crossed train/test | **Refuted** | No held-out duplicates or cross-split duplicate endpoints. |
| Held-out pairs leaked through reverse training edges | **Confirmed** | 994/994 (100%) for every model. |
| Historical evaluation encoded held-out edges | **Confirmed** | `_eval()` encodes `g_test`; all held-out forward and reverse edges are present. |
| Table 6.1 cannot be reproduced from retained checkpoints | **Refuted** | All three rows reproduce exactly to three decimals. |
| Table 6.1 represents clean held-out performance | **Refuted** | Confirmed training and evaluation leakage; large diagnostic degradation. |
| Exact training commit and 500 epochs are proven | **Unverifiable** | Not serialized or logged; only compatible defaults/history remain. |
| Donepezil is a correctly predicted test relation | **Refuted** | It is in training, not test. |
| Memantine is a correctly predicted test relation | **Partly verified / not clean** | It is held out and rank 8 under the retained evaluator, but it is leaked and “correct” requires an explicit cutoff. |
| Eight Alzheimer relations were identified as correct test predictions | **Refuted** | They are all eight raw Alzheimer treatment rows; six are training rows. |
| Attribution used the same graph/features as prediction | **Refuted** | Node types, disease mapping, features, and graph context differ. |
| Exact checkpoint for each saliency artifact is embedded | **Unverifiable** | GraphSAGE `_seed0` is strongly inferred; artifacts lack checkpoint metadata/hash. |

## 6. Minimum necessary corrective work (not executed)

1. **Rebuild the split by endpoint pair before adding reverse edges.** Deduplicate target endpoint pairs, assign each pair to exactly one partition, and construct each partition's forward and reverse target relations together. Assert zero forward and reverse overlap by endpoint pair.
2. **Retrain all three models from scratch.** At minimum repeat the stated seed-0 configuration; preferably add multiple predeclared seeds and report mean/variation. Existing weights cannot be corrected post hoc.
3. **Evaluate with a training-only encoder graph.** Neither held-out forward nor reverse target edges may be available to message passing. Freeze and document the candidate protocol, RNG streams, filtered negatives, tie handling, and whether ranking is sampled or exhaustive.
4. **Regenerate case-study predictions and attributions only after corrected training.** Select cases from the corrected held-out set using a declared rank cutoff. Compute attribution on the same node mapping, feature tensors, and leakage-free encoder graph used for prediction; do not insert the target edge or its reverse into the attribution graph.
5. **Write an immutable manifest per run.** Record Git commit, input hashes, command/config, package versions, seed(s), split endpoint hashes, checkpoint hashes, epoch count, evaluation graph hash, candidate protocol, and attribution checkpoint/graph/feature hashes.
6. **Revise Chapter 6.** Replace Table 6.1 with corrected results; state that the original values were exactly reproducible but affected by reverse-edge training leakage and test-graph message passing. Remove the “eight correctly predicted test relations” framing. Remove Donepezil as a test example for the historical split, and describe Memantine only according to a declared rank cutoff after corrected retraining. Treat current saliency/LLM explanations as invalid for claims about the historical predictor.

## Reproduction

Run from the repository root with the existing environment. The scripts write only within `audits/chapter6-precommittee/`.

```powershell
.\.venv\Scripts\python.exe audits\chapter6-precommittee\audit_checkpoints.py
.\.venv\Scripts\python.exe audits\chapter6-precommittee\verify_stated_config.py
.\.venv\Scripts\python.exe audits\chapter6-precommittee\audit_evaluation.py
.\.venv\Scripts\python.exe audits\chapter6-precommittee\audit_case_studies.py
```

Primary outputs:

- `checkpoint_inventory.csv` — paths, timestamps, artifact/state/graph/feature/split hashes and metadata boundary.
- `leakage_summary.csv` — requested endpoint-based counts and exact canonical edge types.
- `case_study_audit.csv` — all eight cases, split membership, indices, diagnostic ranks, and artifact hashes.
- `evaluation_diagnostics.csv` — exact historical reproduction and two encoder-graph diagnostics.
- `checkpoint_details.json` — auditable endpoint lists, including every held-out/reverse-overlap pair.
- `stated_config_verification.json` — independent seed/split/feature verification.
- `case_study_details.json` — mapping and feature comparisons plus per-case evidence.

Environment used for the audit: Python 3.12.7, PyTorch 2.3.0+cpu, DGL 2.2.1, NumPy 1.26.4, pandas 3.0.3.
