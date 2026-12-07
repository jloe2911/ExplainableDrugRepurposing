from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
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
    build_manifest, git_commit, git_working_tree_status, sha256_file,
    validate_final_manifest, write_manifest,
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


def validate_experiment_configuration(args) -> None:
    """Keep the corrected replacement experiment at its predeclared minimum scope."""
    if list(args.seeds) != [0]:
        raise ValueError("the corrected Chapter 6 experiment is predeclared for seed 0 only")
    if tuple(args.models) != ARCHITECTURES:
        raise ValueError(f"the corrected Chapter 6 experiment requires all architectures: {ARCHITECTURES}")


def test_evaluation_plan(checkpoint_paths, seeds, models):
    """Return every independently selected checkpoint that must receive test evaluation."""
    return tuple(
        (seed, architecture, checkpoint_paths[(seed, architecture)])
        for seed in seeds
        for architecture in models
    )


def validation_improves(candidate_mrr: float, best_mrr: float) -> bool:
    """Use validation only; strict improvement preserves the earlier epoch on ties."""
    return candidate_mrr > best_mrr


def format_elapsed(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def report_progress(message: str) -> None:
    """Emit one log-friendly progress line immediately."""
    print(message, flush=True)


def train_one(args, architecture, seed, graph, features, split, evaluation_positives, inverse):
    architecture_started = time.monotonic()
    report_progress(
        f"[{architecture}] Starting architecture | seed={seed} | epochs={args.epochs}"
    )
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
        validation_mrr = None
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
            validation_mrr = float(metrics["MRR"])
            validation_history.append({"epoch": epoch, **metrics})
            if validation_improves(validation_mrr, best_metric):
                best_metric, best_epoch, best_validation = float(metrics["MRR"]), epoch, result
                best_state = copy.deepcopy(model.state_dict())
        progress = (
            f"[{architecture}] Epoch {epoch}/{args.epochs} | loss={loss_value:.6f}"
        )
        if validation_mrr is not None:
            progress += f" | validation_MRR={validation_mrr:.6f}"
        progress += f" | elapsed={format_elapsed(time.monotonic() - architecture_started)}"
        report_progress(progress)
    model.load_state_dict(best_state)
    report_progress(
        f"[{architecture}] Finished architecture | selected_epoch={best_epoch} "
        f"| best_validation_MRR={best_metric:.6f} "
        f"| elapsed={format_elapsed(time.monotonic() - architecture_started)}"
    )
    return model, best_epoch, best_metric, best_validation, loss_history, validation_history


def run(args):
    run_started = time.monotonic()
    validate_experiment_configuration(args)
    mappings, non_target, raw_targets = load_drkg(args.data_path)
    inverse = inverse_mappings(mappings)
    num_nodes = {ntype: len(values) for ntype, values in mappings.items()}
    args.output_dir.mkdir(parents=True, exist_ok=False)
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

    comparison = []
    for seed, architecture, checkpoint_path in test_evaluation_plan(
        checkpoint_paths, args.seeds, args.models
    ):
        checkpoint_id = sha256_file(checkpoint_path)
        bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = Chapter6GNN(architecture, bundle["encoder_graph"].etypes, args.feature_dimension)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()
        with torch.no_grad():
            embeddings = model.encode(bundle["encoder_graph"], bundle["features"])
            test_result = evaluate_sampled_ranking(
                embeddings, splits[seed].test, evaluation_indices[seed],
                seed + 30_000, args.alternatives, inverse, architecture,
                checkpoint_id, experiment_seed=seed,
            )
        test_path = checkpoint_path.parent / "test_evaluation.json"
        write_json(test_path, result_payload(test_result, checkpoint_id))
        metrics = test_result.metrics()
        comparison.append({
            "architecture": architecture,
            "seed": seed,
            "selected_epoch": bundle["selected_epoch"],
            "selected_validation_mrr": bundle["selected_validation_mrr"],
            "checkpoint_sha256": checkpoint_id,
            **{name: metrics[name] for name in ("MRR", "Hits@1", "Hits@5", "Hits@10")},
        })
        manifest_path = checkpoint_path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["test_evaluation_sha256"] = sha256_file(test_path)
        manifest["test_metrics"] = metrics
        manifest["test_results_used_for_selection"] = False
        validate_final_manifest(manifest)
        write_manifest(manifest_path, manifest)

    comparison_payload = {
        "evaluation_protocol_identifier": PROTOCOL_ID,
        "test_results_used_for_checkpoint_selection": False,
        "rows": comparison,
    }
    write_json(args.output_dir / "test_metrics_comparison.json", comparison_payload)
    write_json(args.output_dir / "run_manifest.json", {
        "git_commit": git_commit(Path.cwd()),
        "git_working_tree_status": git_working_tree_status(Path.cwd()),
        "input_dataset_sha256": sha256_file(args.data_path),
        "evaluation_protocol_identifier": PROTOCOL_ID,
        "models": list(args.models),
        "predetermined_seeds": list(args.seeds),
        "checkpoint_selection": {
            "scope": "independent within each architecture",
            "criterion": "highest validation MRR; earliest epoch wins exact ties",
            "test_metrics_used": False,
        },
        "test_metrics_comparison_sha256": sha256_file(args.output_dir / "test_metrics_comparison.json"),
        "evaluation_policy": EVALUATION_POLICY,
        "training_negative_sampling_policy": TRAINING_NEGATIVE_POLICY,
        "semantic_exclusion_policy": SEMANTIC_EXCLUSION_POLICY,
        "per_seed_provenance": per_seed_provenance,
    })
    report_progress(
        "Corrected Chapter 6 experiment complete | "
        f"architectures={','.join(args.models)} | seeds={','.join(map(str, args.seeds))} "
        f"| elapsed={format_elapsed(time.monotonic() - run_started)} "
        f"| output={args.output_dir}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Leakage-free Chapter 6 experiments")
    parser.add_argument("--data-path", type=Path, default=Path("Input/DRKG/drkg.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Output/Chapter6Corrected/run_v1"))
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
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
