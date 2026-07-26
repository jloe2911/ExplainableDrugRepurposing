"""Run the complete GNN -> graph explanation -> LLM judge workflow.

Existing artifacts are reused by default. Use ``--rerun`` to regenerate one or
more stages deliberately.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from train_gnn import DEFAULT_ETYPE, MODEL_VARIANTS, evaluate_models, train_models


DEFAULT_NODE_TYPES = (
    "Gene",
    "Compound",
    "Disease",
    "Biological Process",
    "Molecular Function",
    "Cellular Component",
    "Pathway",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run training, saliency explanation, vocabulary-enriched plotting, "
            "natural-language explanation, and LLM-as-a-judge evaluation. "
            "Existing artifacts are reused."
        )
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("train", "explain", "plot", "llm"),
        default=["train", "explain", "plot", "llm"],
        help="Workflow stages to run, in pipeline order.",
    )
    parser.add_argument(
        "--rerun",
        nargs="+",
        choices=("train", "explain", "plot", "llm", "all"),
        default=[],
        help="Regenerate these stages even when their artifacts already exist.",
    )
    parser.add_argument("--data-path", type=Path, default=Path("Input/DRKG/drkg.tsv"))
    parser.add_argument("--model-dir", type=Path, default=Path("Output/GNNModels"))
    parser.add_argument(
        "--explanation-dir",
        type=Path,
        default=Path("Output/Explainability/Alzheimer_seed0"),
    )
    parser.add_argument(
        "--llm-output-dir",
        type=Path,
        default=Path("Output/LLMExplanations/GraphSAGE_seed0"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("Output/Explainability/Alzheimer_seed0/Plots"),
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_VARIANTS, default=list(MODEL_VARIANTS)
    )
    parser.add_argument(
        "--explanation-model", choices=MODEL_VARIANTS, default="GraphSAGE"
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--split", type=float, default=0.8)
    parser.add_argument("--node-features", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-suffix", default="_seed0")
    parser.add_argument(
        "--target-disease",
        default="Disease::MESH:D000544",
        help="Disease node retained for target treats edges (default: Alzheimer disease).",
    )
    parser.add_argument("--explanation-method", choices=("sal", "ig"), default="sal")
    parser.add_argument("--top-k-nodes", type=int, default=500)
    parser.add_argument("--evidence-max-nodes-per-type", type=int, default=20)
    parser.add_argument("--evidence-max-edges", type=int, default=40)
    parser.add_argument("--plot-max-edges", type=int, default=16)
    parser.add_argument(
        "--max-predictions",
        type=int,
        help="Only explain/judge the first N target edges; default processes all.",
    )
    parser.add_argument(
        "--prediction-indices",
        nargs="+",
        type=int,
        help="Only process these zero-based prediction artifact indices.",
    )
    parser.add_argument("--explainer-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument(
        "--judge-provider",
        choices=("openai", "openrouter"),
        default="openai",
        help="API provider used for judging (default: openai).",
    )
    parser.add_argument(
        "--judge-only",
        action="store_true",
        help="Rejudge saved LLM outputs without regenerating their explanations.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build deterministic LLM outputs without making API calls.",
    )
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def should_rerun(args, stage):
    return "all" in args.rerun or stage in args.rerun


def checkpoint_path(args, variant):
    return args.model_dir / f"{variant}{args.model_suffix}"


def run_training(args):
    missing = [
        variant
        for variant in args.models
        if not checkpoint_path(args, variant).exists()
    ]
    selected = list(args.models) if should_rerun(args, "train") else missing

    if selected:
        if not args.data_path.exists():
            raise FileNotFoundError(f"Training data not found: {args.data_path}")
        print(f"[train] Training: {', '.join(selected)}")
        train_args = SimpleNamespace(
            models=selected,
            data_path=args.data_path,
            etype=DEFAULT_ETYPE,
            split=args.split,
            node_features=args.node_features,
            output_dir=args.model_dir,
            model_suffix=args.model_suffix,
            epochs=args.epochs,
            seed=args.seed,
        )
        trained = train_models(train_args)
    else:
        trained = None
        print("[train] Reusing all requested model checkpoints.")

    if not args.skip_evaluation:
        evaluation_args = SimpleNamespace(
            models=list(args.models),
            output_dir=args.model_dir,
            model_suffix=args.model_suffix,
            seed=args.seed,
        )
        evaluate_models(evaluation_args, trained_models=trained)


def build_explanation_graph(args):
    import dgl
    import pandas as pd
    import torch
    from dgl import AddReverse

    from src.utils import add_node_features, get_edge_dict, get_node_dict

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    df = pd.read_csv(args.data_path, sep="\t", header=None).dropna()
    target_relation = DEFAULT_ETYPE[1]
    remove = df[(df[1] == target_relation) & (df[2] != args.target_disease)].index
    df = df.drop(index=remove)

    node_dict = get_node_dict(df)
    node_dict = {
        key: value for key, value in node_dict.items() if key in DEFAULT_NODE_TYPES
    }
    graph = dgl.heterograph(get_edge_dict(df, node_dict))
    graph = AddReverse()(graph)
    graph, _ = add_node_features(graph, n_node_features=args.node_features)
    return graph, node_dict


def expected_explanation_files(args):
    pattern = f"imp_node_dict_*_{args.explanation_method}.json"
    return sorted(args.explanation_dir.glob(pattern), key=artifact_index)


def artifact_index(path):
    match = re.search(r"imp_node_dict_(\d+)_", path.name)
    return int(match.group(1)) if match else sys.maxsize


def selected_judge_outputs(args):
    pattern = f"imp_node_dict_*_{args.explanation_method}.json"
    outputs = sorted(args.llm_output_dir.glob(pattern), key=artifact_index)
    if args.prediction_indices is not None:
        requested = set(args.prediction_indices)
        outputs = [path for path in outputs if artifact_index(path) in requested]
        found = {artifact_index(path) for path in outputs}
        missing = sorted(requested - found)
        if missing:
            raise FileNotFoundError(
                "No saved LLM result found for prediction index/indices: "
                + ", ".join(map(str, missing))
            )
    elif args.max_predictions is not None:
        outputs = outputs[: args.max_predictions]
    if not outputs:
        raise FileNotFoundError(f"No saved LLM results found in {args.llm_output_dir}")
    return outputs


def run_explanations(args):
    existing = expected_explanation_files(args)
    if existing and not should_rerun(args, "explain"):
        print(
            f"[explain] Reusing {len(existing)} {args.explanation_method} "
            f"artifact(s) from {args.explanation_dir}."
        )
        return
    if not args.data_path.exists():
        raise FileNotFoundError(f"Explanation data not found: {args.data_path}")

    import dgl
    import torch
    from dgl.data.utils import save_graphs
    import src.explain as explain

    model_file = checkpoint_path(args, args.explanation_model)
    if not model_file.exists():
        raise FileNotFoundError(f"Explanation model not found: {model_file}")

    graph, node_dict = build_explanation_graph(args)
    args.explanation_dir.mkdir(parents=True, exist_ok=True)
    with (args.explanation_dir / "node_mapping.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(node_dict, file)
    save_graphs(str(args.explanation_dir / "explanation_graph.bin"), [graph])

    explain.load_explanation_model(model_file)
    edge_count = graph.num_edges(DEFAULT_ETYPE)
    if args.max_predictions is not None:
        edge_count = min(edge_count, args.max_predictions)
        target_edge_count = graph.num_edges(DEFAULT_ETYPE)
        if edge_count < target_edge_count:
            graph = dgl.remove_edges(
                graph,
                torch.arange(edge_count, target_edge_count),
                etype=DEFAULT_ETYPE,
            )
    print(
        f"[explain] Generating {edge_count} {args.explanation_method} explanation(s)."
    )
    explain.get_imp_node_dicts(
        graph,
        DEFAULT_ETYPE,
        args.explanation_method,
        list(DEFAULT_NODE_TYPES),
        args.top_k_nodes,
        output_dir=args.explanation_dir,
    )


def inverse_mapping(node_dict):
    return {
        ntype: {int(node_id): label for label, node_id in mapping.items()}
        for ntype, mapping in node_dict.items()
    }


def prediction_targets(args, count, data=None):
    """Recover target labels in the same insertion order used to build the graph."""
    import pandas as pd

    df = (
        data
        if data is not None
        else pd.read_csv(args.data_path, sep="\t", header=None).dropna()
    )
    rows = df[(df[1] == DEFAULT_ETYPE[1]) & (df[2] == args.target_disease)]
    return [
        {"source": str(row[0]), "relation": str(row[1]), "destination": str(row[2])}
        for _, row in rows.iloc[:count].iterrows()
    ]


def prepare_explanation_evidence(args):
    from src.llm_explain import (
        NOTEBOOK_METAPATH_RELATIONS,
        attach_induced_subgraph_edges,
        evidence_from_imp_node_dict,
        load_json,
        select_notebook_metapath_edges,
    )
    from src.vocabulary import (
        load_drkg_entity_names,
        load_drkg_relation_metadata,
    )

    artifacts = expected_explanation_files(args)
    if args.max_predictions is not None:
        artifacts = artifacts[: args.max_predictions]
    if not artifacts:
        raise FileNotFoundError(
            f"No explanation artifacts found in {args.explanation_dir}"
        )
    mapping_path = args.explanation_dir / "node_mapping.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Node mapping not found: {mapping_path}")
    if not args.data_path.exists():
        raise FileNotFoundError(f"DRKG data not found: {args.data_path}")

    import pandas as pd

    data = pd.read_csv(args.data_path, sep="\t", header=None).dropna()
    targets = prediction_targets(args, len(artifacts), data=data)
    node_mapping = load_json(mapping_path)
    vocabulary_dir = args.data_path.parent
    required_vocabularies = (
        "DB_vocabulary.csv",
        "MESH_vocabulary.tsv",
        "HETIONET_vocabulary.tsv",
        "NCBIGENE_vocabulary.tsv",
        "relation_glossary.tsv",
    )
    missing_vocabularies = [
        vocabulary_dir / filename
        for filename in required_vocabularies
        if not (vocabulary_dir / filename).exists()
    ]
    if missing_vocabularies:
        missing = ", ".join(str(path) for path in missing_vocabularies)
        raise FileNotFoundError(f"DRKG vocabulary file(s) not found: {missing}")
    entity_names = load_drkg_entity_names(vocabulary_dir)
    relation_metadata = load_drkg_relation_metadata(vocabulary_dir)
    notebook_graph_rows = list(
        data[data[1].isin(NOTEBOOK_METAPATH_RELATIONS)].itertuples(
            index=False,
            name=None,
        )
    )

    prepared = []
    selected_identifiers = set()
    for position, artifact in enumerate(artifacts):
        target = targets[position] if position < len(targets) else {}
        raw_explanation = load_json(artifact)
        evidence = evidence_from_imp_node_dict(
            raw_explanation,
            target_prediction=target,
            max_nodes_per_type=args.evidence_max_nodes_per_type,
            node_mapping=node_mapping,
            entity_names=entity_names,
        )
        full_evidence = evidence_from_imp_node_dict(
            raw_explanation,
            target_prediction=target,
            max_nodes_per_type=args.top_k_nodes,
            node_mapping=node_mapping,
            entity_names=entity_names,
        )
        metapath_edges = select_notebook_metapath_edges(
            full_evidence,
            notebook_graph_rows,
            entity_names=entity_names,
            relation_metadata=relation_metadata,
        )
        metapath_identifiers = {
            identifier
            for edge in metapath_edges
            for identifier in (
                edge["source_identifier"],
                edge["destination_identifier"],
            )
        }
        existing_identifiers = {
            node["identifier"]
            for node in evidence["important_nodes"]
            if node.get("identifier")
        }
        evidence["important_nodes"].extend(
            node
            for node in full_evidence["important_nodes"]
            if node.get("identifier") in metapath_identifiers
            and node.get("identifier") not in existing_identifiers
        )
        unresolved_target_roles = [
            role
            for role in ("source", "destination")
            if evidence["target_prediction"].get(role)
            and evidence["target_prediction"].get(f"{role}_name")
            == evidence["target_prediction"].get(role)
        ]
        if unresolved_target_roles:
            roles = ", ".join(unresolved_target_roles)
            raise RuntimeError(
                f"Could not resolve target {roles} through DRKG vocabularies "
                f"for {artifact}."
            )
        selected_identifiers.update(
            node["identifier"]
            for node in evidence["important_nodes"]
            if node.get("identifier")
        )
        selected_identifiers.update(
            identifier
            for identifier in (
                evidence["target_prediction"].get("source"),
                evidence["target_prediction"].get("destination"),
            )
            if identifier
        )
        prepared.append((artifact, evidence, metapath_edges))

    induced_rows = data[
        data[0].isin(selected_identifiers) & data[2].isin(selected_identifiers)
    ]
    graph_rows = list(induced_rows.itertuples(index=False, name=None))
    return [
        (
            artifact,
            attach_induced_subgraph_edges(
                evidence,
                graph_rows,
                entity_names=entity_names,
                relation_metadata=relation_metadata,
                max_edges=args.evidence_max_edges,
                selected_explanatory_edges=metapath_edges,
            ),
        )
        for artifact, evidence, metapath_edges in prepared
    ]


def run_plots(args, prepared_evidence):
    from src.plot import plot_explanation_evidence

    args.plot_dir.mkdir(parents=True, exist_ok=True)
    generated = reused = 0
    for artifact, evidence in prepared_evidence:
        output = args.plot_dir / f"{artifact.stem}.png"
        if output.exists() and not should_rerun(args, "plot"):
            reused += 1
            continue
        plot_explanation_evidence(
            evidence,
            output,
            max_edges=args.plot_max_edges,
            seed=args.seed,
        )
        generated += 1
        print(f"[plot] Wrote {output}")
    print(f"[plot] Generated {generated}; reused {reused} existing plot(s).")


def run_llm(args, prepared_evidence):
    from src.llm_explain import (
        DryRunClient,
        OpenAIResponsesClient,
        OpenRouterChatClient,
        explain_and_judge,
        load_json,
        rejudge_result,
        save_result,
    )

    args.llm_output_dir.mkdir(parents=True, exist_ok=True)
    if args.judge_only:
        if args.dry_run:
            judge = DryRunClient(args.judge_model)
        elif args.judge_provider == "openrouter":
            if not os.getenv("OPENROUTER_API_KEY"):
                raise RuntimeError(
                    "OPENROUTER_API_KEY is required for an OpenRouter judge."
                )
            judge = OpenRouterChatClient(args.judge_model)
        else:
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for an OpenAI judge.")
            judge = OpenAIResponsesClient(args.judge_model)

        updated_results = []
        for artifact, _ in prepared_evidence:
            output = args.llm_output_dir / artifact.name
            if not output.exists():
                raise FileNotFoundError(
                    f"Judge-only mode requires an existing LLM result: {output}"
                )
            updated_results.append((output, rejudge_result(load_json(output), judge)))
            print(f"[judge] Evaluated {output}")
        for output, result in updated_results:
            save_result(result, output)
            print(f"[judge] Wrote {output}")
        print(f"[judge] Regenerated {len(updated_results)} judgement(s).")
        return

    if args.dry_run:
        explainer = DryRunClient(args.explainer_model)
        judge = DryRunClient(args.judge_model)
    else:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required unless --dry-run is used.")
        explainer = OpenAIResponsesClient(args.explainer_model)
        judge = OpenAIResponsesClient(args.judge_model)

    generated = reused = 0
    for artifact, evidence in prepared_evidence:
        output = args.llm_output_dir / artifact.name
        if output.exists() and not should_rerun(args, "llm"):
            reused += 1
            continue
        result = explain_and_judge(evidence, explainer, judge)
        save_result(result, output)
        generated += 1
        print(f"[llm] Wrote {output}")
    print(f"[llm] Generated {generated}; reused {reused} existing result(s).")


def main():
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_args()
    if "train" in args.stages:
        run_training(args)
    if "explain" in args.stages:
        run_explanations(args)
    prepared_evidence = None
    if "plot" in args.stages or ("llm" in args.stages and not args.judge_only):
        prepared_evidence = prepare_explanation_evidence(args)
    elif "llm" in args.stages and args.judge_only:
        prepared_evidence = [(output, None) for output in selected_judge_outputs(args)]
    if "plot" in args.stages:
        run_plots(args, prepared_evidence)
    if "llm" in args.stages:
        run_llm(args, prepared_evidence)
    print("Workflow complete.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
