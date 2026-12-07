"""Verify seed-0 split and feature generation without training a model."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import src.gnn  # noqa: E402,F401


FORWARD = (
    "Compound",
    "DRUGBANK::treats::Compound:Disease",
    "Disease",
)


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def scan_data(path):
    mapping = {}
    target_labels = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3 or not all(fields):
                continue
            source, relation, destination = fields
            for label in (source, destination):
                ntype = label.split("::", 1)[0]
                typed = mapping.setdefault(ntype, {})
                if label not in typed:
                    typed[label] = len(typed)
            if relation == FORWARD[1] and source.startswith("Compound::") and destination.startswith("Disease::"):
                target_labels.append((source, destination))
    target_pairs = [
        (mapping[FORWARD[0]][source], mapping[FORWARD[2]][destination])
        for source, destination in target_labels
    ]
    return mapping, target_pairs


def main():
    mapping, target_pairs = scan_data(ROOT / "Input" / "DRKG" / "drkg.tsv")
    np.random.seed(0)
    permutation = np.random.permutation(len(target_pairs))
    train_size = int(len(target_pairs) * 0.8)
    test_size = len(target_pairs) - train_size
    expected_test_set = {target_pairs[index] for index in permutation[:test_size]}
    expected_train_set = {target_pairs[index] for index in permutation[test_size:]}

    torch.manual_seed(0)
    expected_features = {
        ntype: torch.randn(len(mapping[ntype]), 100) for ntype in sorted(mapping)
    }
    output = {
        "raw_target_edge_count": len(target_pairs),
        "expected_train_count_seed0_split_0_8": train_size,
        "expected_test_count_seed0_split_0_8": test_size,
        "models": {},
    }
    for model_name in ("GraphSAGE", "GCN", "GAT"):
        path = ROOT / "Output" / "GNNModels" / f"{model_name}_seed0"
        try:
            wrapper = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            wrapper = torch.load(path, map_location="cpu")
        train_src, train_dst = wrapper.g_train.edges(etype=FORWARD, form="uv")
        test_src, test_dst = wrapper.g_test.edges(etype=FORWARD, form="uv")
        actual_train = set(zip(train_src.tolist(), train_dst.tolist()))
        actual_test = set(zip(test_src.tolist(), test_dst.tolist()))
        feature_types = {}
        for ntype, actual in wrapper.node_features.items():
            expected = expected_features[ntype]
            feature_types[ntype] = {
                "equal": bool(torch.equal(actual.detach().cpu(), expected)),
                "actual_sha256": tensor_digest(actual),
                "expected_sha256": tensor_digest(expected),
            }
        output["models"][model_name] = {
            "train_pair_set_matches_seed0": actual_train == expected_train_set,
            "test_pair_set_matches_seed0": actual_test == expected_test_set,
            "all_node_feature_tensors_match_seed0": all(
                item["equal"] for item in feature_types.values()
            ),
            "feature_types": feature_types,
        }
    (AUDIT_DIR / "stated_config_verification.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
