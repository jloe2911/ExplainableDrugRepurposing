"""Read-only inventory and endpoint-based leakage audit for Chapter 6 checkpoints.

This script never trains or saves a model.  It reads the three local serialized
Model objects and writes compact CSV/JSON evidence only below this directory.
Run from the repository root with the repository virtual environment.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "Output" / "GNNModels"
sys.path.insert(0, str(ROOT))

# Importing defines the classes required by torch.load for these trusted local files.
import src.gnn  # noqa: E402,F401

CHECKPOINTS = ("GraphSAGE_seed0", "GCN_seed0", "GAT_seed0")
FORWARD = (
    "Compound",
    "DRUGBANK::treats::Compound:Disease",
    "Disease",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def tensor_dict_digest(values: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(values):
        digest.update(key.encode())
        digest.update(tensor_digest(values[key]).encode())
    return digest.hexdigest()


def edge_pairs(graph, etype) -> list[tuple[int, int]]:
    src, dst = graph.edges(etype=etype, form="uv")
    return list(zip(src.tolist(), dst.tolist()))


def pair_digest(pairs: list[tuple[int, int]], *, sorted_pairs: bool) -> str:
    digest = hashlib.sha256()
    values = sorted(pairs) if sorted_pairs else pairs
    for src, dst in values:
        digest.update(int(src).to_bytes(8, "little", signed=True))
        digest.update(int(dst).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def graph_digest(graph) -> str:
    digest = hashlib.sha256()
    for etype in sorted(graph.canonical_etypes):
        digest.update(repr(tuple(etype)).encode())
        digest.update(pair_digest(edge_pairs(graph, etype), sorted_pairs=False).encode())
    return digest.hexdigest()


def identify_variant(wrapper) -> str:
    conv = type(next(iter(wrapper.model.conv1.mods.values()))).__name__
    return {"SAGEConv": "GraphSAGE", "GraphConv": "GCN", "GATConv": "GAT"}.get(
        conv, conv
    )


def find_reverse_etype(graph, forward):
    candidates = [
        etype
        for etype in graph.canonical_etypes
        if etype[0] == forward[2]
        and etype[2] == forward[0]
        and etype[1].endswith(forward[1])
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one reverse etype for {forward}; got {candidates}")
    return candidates[0]


def pct(numerator: int, denominator: int) -> str:
    return f"{100.0 * numerator / denominator:.6f}" if denominator else ""


def main() -> None:
    inventory = []
    leakage = []
    detailed = {}

    for filename in CHECKPOINTS:
        path = MODEL_DIR / filename
        stat = path.stat()
        try:
            wrapper = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            wrapper = torch.load(path, map_location="cpu")

        variant = identify_variant(wrapper)
        forward = tuple(wrapper.etype2pred)
        if forward != FORWARD:
            raise RuntimeError(f"Unexpected target etype in {filename}: {forward}")
        reverse = find_reverse_etype(wrapper.g_train, forward)

        train_pairs = edge_pairs(wrapper.g_train, forward)
        heldout_pairs = edge_pairs(wrapper.g_test, forward)
        reverse_pairs_raw = edge_pairs(wrapper.g_train, reverse)
        # Reverse edge endpoints are Disease->Compound; normalize to Compound->Disease.
        reverse_pairs = [(compound, disease) for disease, compound in reverse_pairs_raw]
        train_counter = Counter(train_pairs)
        heldout_counter = Counter(heldout_pairs)
        reverse_counter = Counter(reverse_pairs)
        heldout_unique = set(heldout_pairs)
        crossing_forward = heldout_unique.intersection(train_counter)
        crossing_reverse = heldout_unique.intersection(reverse_counter)
        duplicate_heldout = {pair for pair, count in heldout_counter.items() if count > 1}
        crossing_duplicate_occurrences = sum(
            heldout_counter[pair] for pair in crossing_forward
        )

        state_digest = tensor_dict_digest(wrapper.model.state_dict())
        feature_digest = tensor_dict_digest(wrapper.node_features)
        train_graph_digest = graph_digest(wrapper.g_train)
        test_graph_digest = graph_digest(wrapper.g_test)
        split_digest = pair_digest(list(heldout_unique), sorted_pairs=True)
        feature_dims = sorted({int(value.shape[1]) for value in wrapper.node_features.values()})
        layers = sum(hasattr(wrapper.model, name) for name in ("conv1", "conv2"))

        inventory.append(
            {
                "model": variant,
                "checkpoint_path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(path),
                "bytes": stat.st_size,
                "filesystem_mtime_local": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
                "serialized_wrapper_class": f"{type(wrapper).__module__}.{type(wrapper).__name__}",
                "inferred_variant": variant,
                "target_etype": repr(forward),
                "reverse_target_etype": repr(reverse),
                "node_feature_dimensions": ";".join(map(str, feature_dims)),
                "gnn_layers": layers,
                "state_dict_sha256": state_digest,
                "node_features_sha256": feature_digest,
                "train_graph_sha256": train_graph_digest,
                "test_graph_sha256": test_graph_digest,
                "heldout_unique_pair_set_sha256": split_digest,
                "seed_metadata_serialized": "absent",
                "split_fraction_metadata_serialized": "absent",
                "epoch_metadata_serialized": "absent",
                "implementation_commit_metadata_serialized": "absent",
                "provenance_status": "content verified; training revision/seed/epochs inferred",
            }
        )
        leakage.append(
            {
                "model": variant,
                "forward_target_etype": repr(forward),
                "reverse_target_etype": repr(reverse),
                "training_forward_edge_count": len(train_pairs),
                "heldout_edge_count": len(heldout_pairs),
                "heldout_unique_pair_count": len(heldout_unique),
                "heldout_pairs_in_training_forward_count": len(crossing_forward),
                "heldout_pairs_in_training_forward_percent": pct(
                    len(crossing_forward), len(heldout_unique)
                ),
                "heldout_pairs_in_training_reverse_count": len(crossing_reverse),
                "heldout_pairs_in_training_reverse_percent": pct(
                    len(crossing_reverse), len(heldout_unique)
                ),
                "heldout_duplicate_pair_count": len(duplicate_heldout),
                "cross_split_duplicate_pair_count": len(crossing_forward),
                "cross_split_heldout_edge_occurrences": crossing_duplicate_occurrences,
            }
        )
        detailed[variant] = {
            "forward_etype": list(forward),
            "reverse_etype": list(reverse),
            "heldout_unique_pairs": sorted([list(pair) for pair in heldout_unique]),
            "crossing_forward_pairs": sorted([list(pair) for pair in crossing_forward]),
            "crossing_reverse_pairs": sorted([list(pair) for pair in crossing_reverse]),
            "heldout_duplicate_pairs": sorted(
                [list(pair) + [heldout_counter[pair]] for pair in duplicate_heldout]
            ),
        }
        del wrapper
        gc.collect()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("checkpoint_inventory.csv", inventory),
        ("leakage_summary.csv", leakage),
    ):
        with (AUDIT_DIR / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (AUDIT_DIR / "checkpoint_details.json").open("w", encoding="utf-8") as handle:
        json.dump(detailed, handle, indent=2)

    print(json.dumps({"inventory": inventory, "leakage": leakage}, indent=2))


if __name__ == "__main__":
    main()
