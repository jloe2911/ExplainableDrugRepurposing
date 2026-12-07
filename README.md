# Explainable Drug Repurposing

## Setup

1. Create and activate a local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install the Python dependencies:

```powershell
python -m pip install --force-reinstall -r requirements.txt
```

3. Download [DRKG](https://github.com/gnn4dr/DRKG) or use the following command:

```bash
wget https://dgl-data.s3-us-west-2.amazonaws.com/dataset/DRKG/drkg.tar.gz
```

4. Extract `drkg.tar.gz` to obtain `drkg.tsv`.

5. Place `drkg.tsv` at `Input/DRKG/drkg.tsv`. Vocabulary-enriched explanations
   and plots also use `DB_vocabulary.csv`, `MESH_vocabulary.tsv`,
   `HETIONET_vocabulary.tsv`, `NCBIGENE_vocabulary.tsv`, and
   `relation_glossary.tsv` in the same directory.

## Repository layout

- `train_gnn.py`: train GCN, GraphSAGE, or GAT models and write them to `Output/GNNModels`.
- `run_workflow.py`: resumable entry point for training, graph attribution,
  vocabulary-enriched plotting, LLM explanation, and LLM-as-a-judge evaluation.
- `src/`: graph construction, modeling, attribution, plotting, and LLM utilities.
- `tests/`: tests for vocabulary enrichment, evidence construction, and the
  LLM-judge rubric.
- `Input/` and `Output/`: local-only data and generated artifacts; these directories are intentionally ignored by Git.

## Command-line workflow

### Complete resumable workflow

Run training, graph explanation, vocabulary-enriched plotting, LLM explanation,
and LLM-as-a-judge from one entry point:

```powershell
python run_workflow.py
```

Existing model checkpoints, saliency dictionaries, and LLM results are reused
automatically. To regenerate selected stages:

```powershell
# Rerun only the LLM and judge calls
python run_workflow.py --rerun llm

# Rerun explanations, plots, and all downstream LLM results
python run_workflow.py --rerun explain plot llm

# Regenerate the entire workflow
python run_workflow.py --rerun all
```

Test the complete prompt and output handling without making paid API calls:

```powershell
python run_workflow.py --stages llm --dry-run --max-predictions 1
```

Use `--stages` to run only selected stages and `--max-predictions` for a small
experiment. Run `python run_workflow.py --help` for all dataset, checkpoint,
model, explanation, and output options.

#### Workflow stages

`run_workflow.py` executes four stages in pipeline order:

```text
DRKG data -> GNN training and evaluation -> graph attribution
          -> vocabulary-enriched subgraph plot
          -> LLM explanation -> LLM-as-a-judge evaluation
```

**1. `train`**

1. Read `Input/DRKG/drkg.tsv` and construct a heterogeneous DGL graph.
2. Add reverse edges and random 100-dimensional node features.
3. Create one shared 80/20 train/test split for all models trained in that run.
4. Train requested models whose checkpoint files are missing.
5. Save checkpoints under `Output/GNNModels/`.
6. Report MRR and Hits@1, Hits@5, and Hits@10 unless
   `--skip-evaluation` is specified.

The available models are `GCN`, `GraphSAGE`, and `GAT`. Existing
checkpoints are reused. `--rerun train` forces training, while
`--model-suffix _seed0` creates separate checkpoint names such as
`GCN_seed0` and preserves unsuffixed models.

**2. `explain`**

1. Load the checkpoint selected by `--explanation-model` and
   `--model-suffix` (`GraphSAGE_seed0` by default).
2. Build the disease-focused explanation graph; the default target is
   Alzheimer disease (`Disease::MESH:D000544`).
3. Compute node attribution using saliency (`sal`) or Integrated Gradients
   (`ig`).
4. Write `node_mapping.json`, `explanation_graph.bin`, and
   `imp_node_dict_<index>_<method>.json` under
   `Output/Explainability/Alzheimer_seed0/`.

Existing attribution JSON files are reused unless `--rerun explain` is used.
Use `--max-predictions N` to limit the number of target edges.

**3. `plot`**

1. Resolve internal attribution indices through `node_mapping.json`.
2. Apply the DrugBank, MeSH, Hetionet, NCBI Gene, and relation vocabularies.
3. Recover the selected explanatory DRKG edges among the influential nodes,
   excluding the target `treats` edge to avoid circular evidence.
4. Draw only the relations forming the selected explanatory subgraph.
5. Write labeled PNG files under
   `Output/Explainability/Alzheimer_seed0/Plots/`.

Existing plots are reused unless `--rerun plot` is used.

**4. `llm`**

1. Map the influential internal node indices to canonical DRKG identifiers and
   human-readable vocabulary names.
2. Supply the target prediction, attributed nodes, relation glossary, and only
   the selected explanatory-subgraph edges. These edges are selected using
   attributed endpoints but are not themselves edge attributions.
3. Ask the explainer LLM for a cautious natural-language explanation grounded
   only in the supplied named entities and explicit relations.
4. Ask the judge LLM to apply explicit 1–5 scoring anchors for overall quality,
   faithfulness, clarity, biomedical caution, evidence coverage, and relevance,
   and to return a verdict and revision suggestions.
5. Write one result per prediction under
   `Output/LLMExplanations/GraphSAGE_seed0/`.

Existing LLM results are reused unless `--rerun llm` is used. Live calls load
`OPENAI_API_KEY` from `.env`; `--dry-run` validates the stage without an API
call.

To keep the saved explanations unchanged and rerun only their judgements with
an independent model through OpenRouter, set `OPENROUTER_API_KEY` in `.env` and
run:

```powershell
python run_workflow.py --stages llm --judge-only `
  --judge-provider openrouter `
  --judge-model anthropic/claude-sonnet-5 `
  --prediction-indices 2 3
```

OpenRouter judge requests enforce zero-data retention, deny data collection,
and require an endpoint that supports the structured judgement schema.

Use distinct models for generation and judging:

```powershell
python run_workflow.py --stages llm `
  --explainer-model gpt-5.6-luna `
  --judge-model gpt-5.6-terra
```

> **Experiment provenance:** the current attribution filenames do not encode
> the checkpoint model, suffix, seed, or attribution parameters. After
> training a new checkpoint configuration, use a separate `--explanation-dir`
> and `--llm-output-dir`, or deliberately rerun the downstream stages. Do not
> treat previously saved explanations as results from a newly trained model.

#### Plotting an explanation

Run `python run_workflow.py --stages plot` to create vocabulary-enriched PNG
figures automatically. Use `--max-predictions N` for a smaller batch,
`--plot-max-edges N` to control figure density, and `--rerun plot` to replace
existing figures. The command reads `node_mapping.json` and the corresponding
`imp_node_dict_<index>_<method>.json` files from
`Output/Explainability/Alzheimer_seed0/`.

### Training only

Use the standalone training command when graph explanation and LLM stages are
not required:

```powershell
python train_gnn.py --mode both
```

Common options:

```powershell
# Train and evaluate all models
python train_gnn.py --mode both --epochs 500

# Evaluate saved models from Output/GNNModels without training
python train_gnn.py --mode eval --seed 0

# Train only one model
python train_gnn.py --mode train --models GCN --epochs 50

# Use model filenames such as GCN_50e, GraphSAGE_50e, or GAT_50e
python train_gnn.py --mode eval --model-suffix _50e
```

Available models are `GCN`, `GraphSAGE`, and `GAT`.

If a requested checkpoint is missing, `run_workflow.py` trains only the missing
model automatically:

```powershell
python run_workflow.py --stages train
```

## Tests

Run the regression tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

## Leakage-free Chapter 6 replacement

The corrected Chapter 6 implementation is documented in
`CHAPTER6_CORRECTED_PROTOCOL.md`. It deduplicates treatment endpoint pairs before
the deterministic 72/8/20 split, builds the encoder from training target pairs
only, and applies the documented semantic treatment-edge exclusions. GCN,
GraphSAGE, and GAT share the seed-0 split, graph, and 100-dimensional features;
each architecture selects its own checkpoint by validation MRR and receives a
separate held-out test evaluation with 99 filtered alternatives plus the true
compound.

The minimum corrected experiment intentionally uses seed 0 only. Its output can
replace the contaminated historical comparison, but it does not provide
multi-seed variability estimates.

After running the no-training preflight, launch the corrected experiment with:

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.run_experiments `
  --data-path Input\DRKG\drkg.tsv `
  --output-dir Output\Chapter6Corrected\seed0_all_architectures_v2 `
  --models GCN GraphSAGE GAT `
  --seeds 0 `
  --epochs 500
```

This command trains for 500 epochs and should be run only when the experiment is
explicitly authorized. The output includes independently traceable checkpoints,
pair-level rankings, per-model test metrics, and `test_metrics_comparison.json`.

## GNN performance metrics

The GNN evaluation computes rank-based link prediction metrics for reporting:

* Mean Reciprocal Rank (MRR)
* Hits@1
* Hits@5
* Hits@10

`Model._eval()` returns the metrics in paper-ready order:

```python
mrr, hits1, hits5, hits10 = model._eval()
print(f'MRR: {mrr:.3f}, hits@1: {hits1:.3f}, hits@5: {hits5:.3f}, hits@10: {hits10:.3f}')
```
