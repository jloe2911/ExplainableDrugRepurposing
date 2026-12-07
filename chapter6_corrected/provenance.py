from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Mapping

import dgl
import numpy as np
import torch

from .protocol import (
    FORWARD_ETYPE, REVERSE_ETYPE, PROTOCOL_ID, PairSplit, graph_hash,
    node_mapping_hash, tensor_dict_hash,
)

REQUIRED_MANIFEST_FIELDS = {
    "git_commit", "input_dataset_sha256", "model_architecture", "seed",
    "training_configuration", "validation_configuration", "training_epochs",
    "feature_initialization_seed", "split_hashes", "forward_target_edge_counts",
    "reverse_target_edge_counts", "model_parameter_sha256", "checkpoint_sha256",
    "versions", "evaluation_protocol_identifier",
    "git_working_tree_status", "encoder_graph_sha256", "feature_tensors_sha256",
    "node_mapping_sha256", "encoder_target_edge_counts", "leakage_counts",
    "evaluation_policy", "training_negative_sampling_policy", "selected_epoch",
    "selected_validation_mrr",
    "semantic_exclusion_policy", "semantic_exclusion_counts",
}
REQUIRED_FINAL_MANIFEST_FIELDS = REQUIRED_MANIFEST_FIELDS | {
    "test_evaluation_sha256", "test_metrics", "test_results_used_for_selection",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def git_working_tree_status(root: Path) -> dict:
    output = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=root, text=True
    )
    lines = output.splitlines()
    return {"clean": not lines, "porcelain_v1": lines}


def model_parameter_hash(state_dict: Mapping[str, torch.Tensor]) -> str:
    return tensor_dict_hash(state_dict)


def build_manifest(
    *, root: Path, dataset_path: Path, architecture: str, seed: int,
    feature_seed: int, split: PairSplit, epochs: int, state_dict,
    checkpoint_path: Path, training_configuration: dict,
    validation_configuration: dict, encoder_graph, features, node_mappings,
    evaluation_policy: dict, training_negative_sampling_policy: dict,
    selected_epoch: int, selected_validation_mrr: float,
    semantic_exclusion_policy: dict, semantic_exclusion_counts: dict,
) -> dict:
    forward_src, forward_dst = encoder_graph.edges(etype=FORWARD_ETYPE, form="uv")
    reverse_src, reverse_dst = encoder_graph.edges(etype=REVERSE_ETYPE, form="uv")
    forward_pairs = set(zip(forward_src.tolist(), forward_dst.tolist()))
    reverse_pairs = set(zip(reverse_dst.tolist(), reverse_src.tolist()))
    validation_pairs, test_pairs = set(split.validation), set(split.test)
    manifest = {
        "git_commit": git_commit(root),
        "git_working_tree_status": git_working_tree_status(root),
        "input_dataset_sha256": sha256_file(dataset_path),
        "model_architecture": architecture,
        "seed": seed,
        "training_configuration": training_configuration,
        "validation_configuration": validation_configuration,
        "training_epochs": epochs,
        "feature_initialization_seed": feature_seed,
        "split_hashes": split.hashes,
        "forward_target_edge_counts": {name: len(getattr(split, name)) for name in ("train", "validation", "test")},
        "reverse_target_edge_counts": {name: len(getattr(split, name)) for name in ("train", "validation", "test")},
        "model_parameter_sha256": model_parameter_hash(state_dict),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "encoder_graph_sha256": graph_hash(encoder_graph),
        "feature_tensors_sha256": tensor_dict_hash(features),
        "node_mapping_sha256": node_mapping_hash(node_mappings),
        "encoder_target_edge_counts": {
            "forward": int(encoder_graph.num_edges(FORWARD_ETYPE)),
            "reverse": int(encoder_graph.num_edges(REVERSE_ETYPE)),
        },
        "leakage_counts": {
            "validation_forward": len(forward_pairs & validation_pairs),
            "validation_reverse": len(reverse_pairs & validation_pairs),
            "test_forward": len(forward_pairs & test_pairs),
            "test_reverse": len(reverse_pairs & test_pairs),
        },
        "evaluation_policy": evaluation_policy,
        "training_negative_sampling_policy": training_negative_sampling_policy,
        "selected_epoch": selected_epoch,
        "selected_validation_mrr": selected_validation_mrr,
        "semantic_exclusion_policy": semantic_exclusion_policy,
        "semantic_exclusion_counts": semantic_exclusion_counts,
        "versions": {"python": platform.python_version(), "pytorch": torch.__version__, "dgl": dgl.__version__, "numpy": np.__version__},
        "evaluation_protocol_identifier": PROTOCOL_ID,
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: Mapping) -> None:
    missing = REQUIRED_MANIFEST_FIELDS - set(manifest)
    if missing:
        raise ValueError(f"checkpoint manifest missing fields: {sorted(missing)}")


def validate_final_manifest(manifest: Mapping) -> None:
    missing = REQUIRED_FINAL_MANIFEST_FIELDS - set(manifest)
    if missing:
        raise ValueError(f"final checkpoint manifest missing fields: {sorted(missing)}")
    if manifest["test_results_used_for_selection"] is not False:
        raise ValueError("test results must not be used for checkpoint selection")


def write_manifest(path: Path, manifest: Mapping) -> None:
    validate_manifest(manifest)
    path.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
