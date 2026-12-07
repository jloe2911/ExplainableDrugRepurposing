from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch

from .evaluation import RankingResult, evaluate_sampled_ranking
from .graphs import build_encoder_graph
from .models import Chapter6GNN, negative_pairs, training_positive_index
from .protocol import (
    FORWARD_ETYPE, PRIMARY_CONFIGURATION, PROTOCOL_ID, SEMANTIC_EXCLUSION_POLICY,
    assert_encoder_graph_leakage_free, assert_semantic_leakage_free, graph_hash,
    initialize_features, node_mapping_hash, split_pairs, tensor_dict_hash,
)
from .provenance import (
    build_manifest, git_commit, git_working_tree_status, sha256_file, write_manifest,
)

ARCHITECTURES = ("GCN", "GraphSAGE", "GAT")
EVALUATION_POLICY = {
    "encoder_graph": "training partition only",
    "candidate_protocol": "99 filtered alternative compounds plus true compound",
    "known_positive_filter": "all canonical target pairs",
    "candidate_rng": "SHA256-derived per-pair seed",
    "tie_handling": "strict greater-than; equal scores share rank",
}
TRAINING_NEGATIVE_POLICY = {
    "corruption": "disease/tail", "negatives_per_positive": 5,
    "exclusion_labels": "training partition only", "replacement": False,
    "insufficient_candidates": "fail explicitly",
    "rng": "dedicated seeded torch.Generator",
}


def load_drkg(path: Path):
    frame = pd.read_csv(path, sep="\t", header=None, names=("source", "relation", "destination")).dropna()
    mappings: dict[str, dict[str, int]] = {}
    for row in frame.itertuples(index=False):
        for label in (str(row.source), str(row.destination)):
            ntype = label.split("::", 1)[0]
            typed = mappings.setdefault(ntype, {})
            if label not in typed:
                typed[label] = len(typed)
    non_target: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    targets = []
    for row in frame.itertuples(index=False):
        source, relation, destination = str(row.source), str(row.relation), str(row.destination)
        source_type, destination_type = source.split("::", 1)[0], destination.split("::", 1)[0]
        etype = (source_type, relation, destination_type)
        pair = (mappings[source_type][source], mappings[destination_type][destination])
        if etype == FORWARD_ETYPE:
            targets.append(pair)
        else:
            non_target[etype].append(pair)
            non_target[(destination_type, "rev_" + relation, source_type)].append((pair[1], pair[0]))
    return mappings, non_target, targets


def known_positive_index(pairs):
    result = defaultdict(set)
    for compound, disease in pairs:
        result[disease].add(compound)
    return result


def inverse_mappings(mappings):
    return {ntype: {index: label for label, index in values.items()} for ntype, values in mappings.items()}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def result_payload(result: RankingResult, checkpoint_identifier: str) -> dict:
    records = [dict(record, checkpoint_identifier=checkpoint_identifier) for record in result.records]
    return {"metrics": result.metrics(), "pairs": records}


def train_one(args, architecture, seed, graph, features, split, evaluation_positives, inverse):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dgl.seed(seed)
    model = Chapter6GNN(architecture, graph.etypes, args.feature_dimension)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    negative_rng = torch.Generator(device="cpu").manual_seed(seed + 10_000)
    training_positives = training_positive_index(split.train)
    best_state, best_metric, best_epoch, best_validation = None, float("-inf"), None, None
    loss_history, validation_history = [], []
    train_compounds = torch.tensor([pair[0] for pair in split.train], dtype=torch.int64)
    train_diseases = torch.tensor([pair[1] for pair in split.train], dtype=torch.int64)
    for epoch in range(1, args.epochs + 1):
        model.train()
        embeddings = model.encode(graph, features)
        positive = model.score_pairs(embeddings, train_compounds, train_diseases)
        neg_compounds, neg_diseases = negative_pairs(
            split.train, graph.num_nodes("Disease"), negative_rng,
            k=5, positive_index=training_positives,
        )
        negative = model.score_pairs(embeddings, neg_compounds, neg_diseases)
        loss = (1 - positive.unsqueeze(1) + negative.reshape(len(split.train), -1)).clamp(min=0).mean()
        loss_value = float(loss.detach().cpu())
        if not math.isfinite(loss_value):
            raise ValueError(f"non-finite training loss at epoch {epoch}")
        loss_history.append({"epoch": epoch, "loss": loss_value})
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % args.validate_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                validation_embeddings = model.encode(graph, features)
                result = evaluate_sampled_ranking(
                    validation_embeddings, split.validation, evaluation_positives,
                    seed + 20_000, args.alternatives, inverse, architecture,
                    experiment_seed=seed,
                )
            metrics = result.metrics()
            validation_history.append({"epoch": epoch, **metrics})
            if metrics["MRR"] > best_metric:
                best_metric, best_epoch, best_validation = float(metrics["MRR"]), epoch, result
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_epoch, best_metric, best_validation, loss_history, validation_history


def select_architecture(validation_mrrs: dict[str, list[float]], models) -> dict:
    priority = [name for name in ARCHITECTURES if name in models]
    means = {name: float(np.mean(validation_mrrs[name])) for name in priority}
    selected = min(priority, key=lambda name: (-means[name], priority.index(name)))
    return {
        "selected_architecture": selected,
        "selection_criterion": "highest arithmetic mean of per-seed validation MRR",
        "tie_breaking": f"fixed priority order: {priority}",
        "test_metrics_used_for_selection": False,
        "refit_on_complete_training_pool": False,
        "per_architecture": {
            name: {"validation_mrr_by_seed": validation_mrrs[name], "mean_validation_mrr": means[name]}
            for name in priority
        },
    }


def run(args):
    mappings, non_target, raw_targets = load_drkg(args.data_path)
    inverse = inverse_mappings(mappings)
    num_nodes = {ntype: len(values) for ntype, values in mappings.items()}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    validation_mrrs = {model: [] for model in args.models}
    checkpoint_paths: dict[tuple[int, str], Path] = {}
    splits, evaluation_indices, per_seed_provenance = {}, {}, {}
    for seed in args.seeds:
        split = split_pairs(raw_targets, seed, args.train_pool_fraction, args.validation_fraction_of_pool)
        graph, semantic_exclusion_counts = build_encoder_graph(
            non_target, num_nodes, split, PRIMARY_CONFIGURATION
        )
        assert_encoder_graph_leakage_free(graph, split)
        assert_semantic_leakage_free(graph, split)
        features = initialize_features(num_nodes, args.feature_dimension, seed)
        evaluation_positives = known_positive_index(split.train + split.validation + split.test)
        splits[seed], evaluation_indices[seed] = split, evaluation_positives
        split_dir = args.output_dir / f"seed_{seed}"
        split_dir.mkdir()
        write_json(split_dir / "split.json", {
            "seed": seed, "hashes": split.hashes,
            "counts": {name: len(getattr(split, name)) for name in ("train", "validation", "test")},
            "pairs": {name: getattr(split, name) for name in ("train", "validation", "test")},
            "canonical_pairs": {
                name: [[inverse["Compound"][c], inverse["Disease"][d]] for c, d in getattr(split, name)]
                for name in ("train", "validation", "test")
            },
        })
        for architecture in args.models:
            model, selected_epoch, validation_mrr, validation_result, losses, validation_history = train_one(
                args, architecture, seed, graph, features, split, evaluation_positives, inverse
            )
            validation_mrrs[architecture].append(validation_mrr)
            model_dir = split_dir / architecture
            model_dir.mkdir()
            checkpoint_path = model_dir / "checkpoint.pt"
            bundle = {
                "model_architecture": architecture,
                "model_state_dict": model.state_dict(),
                "encoder_graph": graph,
                "encoder_graph_sha256": graph_hash(graph),
                "features": features,
                "feature_tensors_sha256": tensor_dict_hash(features),
                "node_mappings": mappings,
                "node_mapping_sha256": node_mapping_hash(mappings),
                "split_hashes": split.hashes,
                "test_pairs": split.test,
                "selected_epoch": selected_epoch,
                "selected_validation_mrr": validation_mrr,
                "evaluation_protocol_identifier": PROTOCOL_ID,
                "semantic_exclusion_policy": SEMANTIC_EXCLUSION_POLICY,
                "semantic_exclusion_counts": semantic_exclusion_counts,
            }
            torch.save(bundle, checkpoint_path)
            checkpoint_id = sha256_file(checkpoint_path)
            checkpoint_paths[(seed, architecture)] = checkpoint_path
            write_json(model_dir / "training_loss_history.json", losses)
            write_json(model_dir / "validation_history.json", validation_history)
            write_json(model_dir / "validation_evaluation.json", result_payload(validation_result, checkpoint_id))
            config = {
                "optimizer": "Adam", "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "negative_samples_per_positive": 5,
                "feature_dimension": args.feature_dimension, "gnn_layers": 2,
            }
            validation = {
                "selection_metric": "MRR", "selected_epoch": selected_epoch,
                "selected_validation_mrr": validation_mrr, "validate_every": args.validate_every,
            }
            manifest = build_manifest(
                root=Path.cwd(), dataset_path=args.data_path, architecture=architecture,
                seed=seed, feature_seed=seed, split=split, epochs=args.epochs,
                state_dict=model.state_dict(), checkpoint_path=checkpoint_path,
                training_configuration=config, validation_configuration=validation,
                encoder_graph=graph, features=features, node_mappings=mappings,
                evaluation_policy=EVALUATION_POLICY,
                training_negative_sampling_policy=TRAINING_NEGATIVE_POLICY,
                selected_epoch=selected_epoch, selected_validation_mrr=validation_mrr,
                semantic_exclusion_policy=SEMANTIC_EXCLUSION_POLICY,
                semantic_exclusion_counts=semantic_exclusion_counts,
            )
            write_manifest(model_dir / "manifest.json", manifest)
            if seed not in per_seed_provenance:
                per_seed_provenance[seed] = {
                    key: manifest[key] for key in (
                        "encoder_graph_sha256", "feature_tensors_sha256",
                        "node_mapping_sha256", "split_hashes",
                        "encoder_target_edge_counts", "leakage_counts",
                        "semantic_exclusion_policy", "semantic_exclusion_counts",
                    )
                }

    selection = select_architecture(validation_mrrs, args.models)
    selected = selection["selected_architecture"]
    selection["retained_checkpoint_paths"] = [
        checkpoint_paths[(seed, selected)].relative_to(args.output_dir).as_posix() for seed in args.seeds
    ]
    selection["predetermined_seeds"] = list(args.seeds)
    write_json(args.output_dir / "architecture_selection.json", selection)
    write_json(args.output_dir / "run_manifest.json", {
        "git_commit": git_commit(Path.cwd()),
        "git_working_tree_status": git_working_tree_status(Path.cwd()),
        "input_dataset_sha256": sha256_file(args.data_path),
        "evaluation_protocol_identifier": PROTOCOL_ID,
        "models": list(args.models),
        "predetermined_seeds": list(args.seeds),
        "architecture_selection": selection,
        "evaluation_policy": EVALUATION_POLICY,
        "training_negative_sampling_policy": TRAINING_NEGATIVE_POLICY,
        "semantic_exclusion_policy": SEMANTIC_EXCLUSION_POLICY,
        "per_seed_provenance": per_seed_provenance,
    })

    for seed in args.seeds:
        checkpoint_path = checkpoint_paths[(seed, selected)]
        bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = Chapter6GNN(selected, bundle["encoder_graph"].etypes, args.feature_dimension)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()
        with torch.no_grad():
            embeddings = model.encode(bundle["encoder_graph"], bundle["features"])
            test_result = evaluate_sampled_ranking(
                embeddings, splits[seed].test, evaluation_indices[seed],
                seed + 30_000, args.alternatives, inverse, selected,
                sha256_file(checkpoint_path), experiment_seed=seed,
            )
        write_json(
            checkpoint_path.parent / "test_evaluation.json",
            result_payload(test_result, sha256_file(checkpoint_path)),
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Leakage-free Chapter 6 experiments")
    parser.add_argument("--data-path", type=Path, default=Path("Input/DRKG/drkg.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Output/Chapter6Corrected/run_v1"))
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--feature-dimension", type=int, default=100)
    parser.add_argument("--train-pool-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction-of-pool", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--alternatives", type=int, default=99)
    return parser.parse_args(argv)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
