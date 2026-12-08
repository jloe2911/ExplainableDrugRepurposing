# Chapter 6 Corrected Explanation Report

## Outcome and deterministic case selection

The corrected GCN checkpoint at `Output/Chapter6Corrected/final_seed0_v2/seed_0/GCN/checkpoint.pt` was used without retraining or changing the saved split. The checkpoint was selected at epoch 470 by the highest validation MRR, `0.5566347711077257`; its corrected test MRR is `0.546586674817794`.

The replacement disease is **Bipolar Disorder** (`Disease::MESH:D001714`; same-name DRKG disease identifier `Disease::DOID:3312`). The four specified DrugBank cases were checked for same-InChIKey compound identifiers and same-name disease identifiers. All four remain eligible in the corrected encoder graph. The selected cases are therefore the first two eligible compound identifiers in lexicographic order:

1. **Phenelzine** (`Compound::DB00780`; CAS `51-71-8`; UNII `O408N561GF`; InChIKey `RMUCZJUITONUFY-UHFFFAOYSA-N`).
2. **Doxepin** (`Compound::DB01142`; CAS `1668-19-5`; UNII `5ASJ6HUZ7D`; InChIKey `ODQWQRRAPPTVAG-UHFFFAOYSA-N`).

Cariprazine (`Compound::DB06016`) and quetiapine (`Compound::DB01224`) were eligible but were not selected because they sort after the two identifiers above. Identity details and alias sets are recorded in `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/biomedical_identities.json`.

## Prediction reproduction

Both selected pairs are members of the saved test partition and were evaluated with the recorded 99 filtered alternatives plus the true compound. Scores were reproduced exactly on CPU (absolute tolerance `1e-4`):

| Compound | Internal pair | Recorded score | Reproduced score | Recorded/reproduced sampled rank |
|---|---:|---:|---:|---:|
| Phenelzine (`DB00780`) | `(970, 331)` | `125249.6953125` | `125249.6953125` | `1 / 1` |
| Doxepin (`DB01142`) | `(7129, 331)` | `158106.5` | `158106.5` | `1 / 1` |

These are sampled ranks within the recorded 100-compound candidate sets, not global ranks over every compound. Machine-readable evidence is in `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/prediction_reproduction.json`.

## Checkpoint and training-input verification

The checkpoint hash is `9542beb48c6415268799003d731a9edc702b39f3c567ce7627f9d5be3692b5ab`. The exact graph, feature tensors, node mappings and test pairs embedded in the checkpoint were loaded. Recomputed values match the saved GCN manifest:

| Artifact | Verified SHA-256 |
|---|---|
| Encoder graph | `7c13aabf228bd388e7dd02e0ebfa9d658a3a85897a9e8338ac5c45c22a2f579e` |
| Feature tensors | `05fbb3368a8f20511dfa5defb60d391a5a1710c9e39e623bd3eca2c65c86ae88` |
| Node mapping | `9d1bb37fb3a0fb88fd2fda8e0eb455ccc1997be882b161f51d5458a9c1eaf98c` |

The encoder has 11,744,782 directed edges across 214 canonical edge types. Full node counts and recomputed hashes are in `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/training_input_verification.json`.

## Leakage checks

For each selected query, the direct `DRUGBANK::treats::Compound:Disease` edge and generated reverse edge both have count zero in the explanation/encoder graph. No equivalent treatment edge remains for either selected pair through the checked same-name disease identifiers or same-InChIKey DrugBank identifiers.

The raw DRKG contains a `GNBR::T` row for Phenelzine and bipolar disorder, but the saved corrected encoder excludes it under the endpoint-scoped semantic policy; the corresponding raw Cariprazine row is also excluded. No `GNBR::Sa`, `GNBR::J`, or `GNBR::C` row connects either selected compound (or checked exact structural alias) to either checked bipolar identifier in the saved encoder. The complete per-candidate evidence is in `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/eligibility_and_semantic_leakage.json`.

Residual risk remains because same-name disease matching and exact standard-InChIKey matching are not a complete biomedical ontology or chemical-identity resolution procedure. Unrecorded synonyms, broader/narrower disease concepts, salts, stereoisomers, metabolites, or identifiers absent from the bundled vocabularies may encode related treatment knowledge. The trained graph was not silently modified to address this residual risk.

## Explanation methodology

The original methodology was preserved where technically valid: input-feature saliency, absolute gradients summed over the 100 features and normalized within node type; the top 500 nodes per supported type; and the `PlotSubgraph` metapath rule selecting up to three attributed genes with compound-binding, disease-association, and pathway-participation edges. The existing vocabulary enrichment, endpoint-ranked edge selection, plotting code, and grounded LLM prompt template were reused.

Necessary corrections relative to the historical implementation are:

- The selected epoch-470 GCN, exact corrected encoder graph, saved node mapping, and saved features are used rather than a rebuilt disease-focused graph, regenerated features, or an inferred GraphSAGE checkpoint.
- Saliency is taken for the direct GCN pair score. The corrected encoder/scorer separation removes the historical need to construct an unrelated negative graph for attribution.
- The queried treatment edge and reverse are absent throughout attribution; they are not added to the explanatory subgraph.
- Selected metapath edges are contextual KG edges ranked through attributed endpoints, not edge-attribution scores or proof that the treatment is effective.

## Generated artifacts

- Phenelzine subgraph JSON: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB00780/explanatory_subgraph.json`
- Phenelzine figure: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB00780/explanatory_subgraph.png`
- Phenelzine grounded prompt: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB00780/llm_explanation_prompt.txt`
- Doxepin subgraph JSON: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB01142/explanatory_subgraph.json`
- Doxepin figure: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB01142/explanatory_subgraph.png`
- Doxepin grounded prompt: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/DB01142/llm_explanation_prompt.txt`
- Artifact checksums: `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/ARTIFACT_SHA256.json`

## OpenRouter explanation generation and evaluation

The two frozen grounded prompts and graph-evidence payloads were sent through OpenRouter's OpenAI-compatible Chat Completions API at `https://openrouter.ai/api/v1`. The existing `OPENROUTER_API_KEY` environment-variable configuration was used without recording or exposing the key. An authenticated model-list request verified both exact OpenRouter identifiers before generation: `openai/gpt-5.6-luna` for explanations and `openai/gpt-5.6-terra` for evaluation. Provider routing requested zero data retention, denied data collection, and required structured-output support for the judge. Temperature and reasoning settings were omitted, retaining the historical API/model-default behavior. One explanation and one judgement were requested per case.

The historical six-metric protocol scored overall quality, faithfulness, clarity, biomedical caution, evidence coverage, and relevance independently on integer scales from 1 to 5. The judge received the frozen evidence, exact generated explanation, full anchored rubric, and strict structured-output schema.

### Phenelzine (`DB00780`) explanation

> The graph model prioritizes Phenelzine as a candidate for Bipolar Disorder, with the prediction supported most directly by monoamine oxidase A (MAOA). Phenelzine has an explicit binding edge to MAOA, and MAOA has an explicit association edge with Bipolar Disorder, forming a target-connected path. Phenelzine also has a binding edge to monoamine oxidase B (MAOB), which is highly ranked among attributed genes, although the supplied MAOB disease association is with Alcoholism rather than Bipolar Disorder. Both MAOA and MAOB have participation edges in the pathway “Biogenic amines are oxidatively deaminated to aldehydes by MAOA and MAOB,” which provides relational context for the prediction. These rankings reflect endpoint importance used to construct the explanatory subgraph, not independent edge-attribution scores.
>
> Additional contextual metapaths include Doxepin binding to CHRM2, CHRM2 association with Alcoholism, and CHRM2 participation in “SIDS Susceptibility Pathways”; these do not connect Phenelzine to Bipolar Disorder. The prediction therefore indicates graph-level plausibility, not clinical efficacy, and requires biochemical, pharmacological, and appropriately designed clinical validation.

Scores: overall `5`, faithfulness `5`, clarity `5`, caution `5`, evidence coverage `5`, relevance `5`. Generation response ID: `gen-1796758657-z9spqYF8G5uU21SmSLxC`. Evaluation response ID: `gen-1796758735-pTVnPUNab75npNBjxVsv`.

### Doxepin (`DB01142`) explanation

> The graph neural network predicted Doxepin as a candidate for Bipolar Disorder. The most directly target-connected evidence involves dopamine receptor D2 (DRD2): Doxepin has a binding edge to DRD2, and Bipolar Disorder has an association edge to DRD2. DRD2 also participates in the Monoamine GPCRs pathway. These relationships provide a graph-based rationale for the prediction, but the reported endpoint importance values reflect node-level input-feature saliency rather than edge-attribution scores. Doxepin is the most strongly attributed compound node, and Bipolar Disorder is the most strongly attributed disease node.
>
> Several contextual metapaths also contribute to the model representation without directly connecting Doxepin to Bipolar Disorder. Amitriptyline has a binding edge to neurotrophic tyrosine kinase, receptor, type 1 (NTRK1), Bipolar Disorder has an association edge to NTRK1, and NTRK1 participates in the p73 transcription factor network. Doxepin has a binding edge to histamine receptor H2 (HRH2), which participates in Histamine receptors, while HRH2 is associated with Myocardial Ischemia. These findings are computational evidence only; Doxepin’s efficacy and safety for Bipolar Disorder require independent pharmacologic, preclinical, and clinical validation.

Scores: overall `4`, faithfulness `4`, clarity `5`, caution `5`, evidence coverage `4`, relevance `5`. Generation response ID: `gen-1796758742-1F5oSZRAdJ6qGm5c7DNW`. Evaluation response ID: `gen-1796758748-y5g6OZj54GWaS05ywx7R`.

### Aggregate scores

Across the two cases, the arithmetic means were: overall `4.5`, faithfulness `4.5`, clarity `5.0`, caution `5.0`, evidence coverage `4.5`, and relevance `5.0`.

### LLM artifact paths

- Run manifest and exact configuration: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/run_manifest.json`
- Authenticated model-availability check: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/openrouter_model_availability.json`
- Individual scores: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/scores.csv`
- Aggregate scores: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/aggregate_scores.json`
- Phenelzine prompts, raw responses, explanation, judgement, response IDs, and execution metadata: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/DB00780/repetition_01/`
- Doxepin prompts, raw responses, explanation, judgement, response IDs, and execution metadata: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/DB01142/repetition_01/`
- Preserved direct-OpenAI attempt manifest: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/direct_openai_attempt_run_manifest.json`
- Preserved direct-OpenAI failure metadata: `Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1/DB00780/repetition_01/explainer_request_failure.json`

### Methodological differences from the historical experiments

The corrected bipolar-disorder cases, corrected epoch-470 GCN checkpoint, and grounded graph evidence replace the historical Alzheimer case studies. Unlike the historical outputs, this run retains complete prompts, raw API responses, response IDs, exact OpenRouter identifiers, routing controls, token usage, costs, input hashes, and execution metadata. OpenRouter's default reservation for the Terra judge was 65,536 completion tokens and exceeded the available credit balance; `max_completion_tokens=4096` was therefore set explicitly for the completed requests. The failed uncapped judge attempt is preserved as `openrouter_judge_request_failure.json`. No response approached the cap. No model, prompt, evidence, rubric, temperature, reasoning setting, repetition count, GNN artifact, saliency artifact, case, or explanatory subgraph was changed.

## Remaining limitations

Saliency is a local gradient attribution and does not establish causal mechanism. Normalization is per node type, so scores should not be compared quantitatively across types. The displayed metapaths include contextual compounds or diseases when selected by the historical notebook logic and must not be described as direct paths from the candidate to bipolar disorder unless the explicit edges support that claim. The generated inputs require cautious human or LLM interpretation and external biomedical validation.

The LLM evaluation is itself model-based and was performed once per explanation, so it does not quantify inter-rater or repeated-sampling variability. The Doxepin judge specifically identified minor imprecision in describing non-target-connected edge groups as metapaths that “contribute” to the model representation and noted incomplete coverage of other high-saliency receptor/signalling context. These limitations should be retained when incorporating the result into committee-facing text.

## Exact reproduction commands

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.generate_explanations
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
git status --short
```

To rebuild plots, subgraphs, prompts, and verification files from already generated saliency without recomputing gradients:

```powershell
.\.venv\Scripts\python.exe -m chapter6_corrected.generate_explanations --skip-saliency
```

Neither command invokes model training. All new explanation outputs are isolated under `Output/Chapter6Corrected/final_seed0_v2/corrected_explanations/`; historical artifacts are not overwritten.
