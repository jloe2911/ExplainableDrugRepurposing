from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import dgl
import torch

from .protocol import (
    FORWARD_ETYPE, REVERSE_ETYPE, graph_hash, node_mapping_hash, pair_hash,
    tensor_dict_hash,
)
from .provenance import sha256_file, validate_manifest


def remove_query_edges(graph, pair: tuple[int, int]):
    """Return a graph with every forward and reverse occurrence of the query removed."""
    compound, disease = pair
    result = graph
    for etype, wanted_src, wanted_dst in (
        (FORWARD_ETYPE, compound, disease), (REVERSE_ETYPE, disease, compound)
    ):
        src, dst, eids = result.edges(etype=etype, form="all")
        remove = eids[(src == wanted_src) & (dst == wanted_dst)]
        if len(remove):
            result = dgl.remove_edges(result, remove, etype=etype)
    return result


@dataclass(frozen=True)
class ExplanationContext:
    checkpoint_sha256: str
    graph_sha256: str
    feature_sha256: str
    target_pair_sha256: str
    score_before_attribution: float
    score_after_attribution: float | None


class CorrectedExplanationInterface:
    """Provenance-checked preparation layer; it deliberately does not run attribution."""
    def __init__(self, checkpoint_path: Path, manifest_path: Path):
        self.checkpoint_path = checkpoint_path
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest(self.manifest)
        actual = sha256_file(checkpoint_path)
        if actual != self.manifest["checkpoint_sha256"]:
            raise ValueError("checkpoint hash does not match manifest")
        self.bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.node_mappings = self.bundle["node_mappings"]

    def load_model(self):
        from .models import Chapter6GNN

        features = self.bundle["features"]
        dimension = next(iter(features.values())).shape[1]
        model = Chapter6GNN(
            self.bundle["model_architecture"],
            self.bundle["encoder_graph"].etypes,
            dimension,
        )
        model.load_state_dict(self.bundle["model_state_dict"])
        model.eval()
        return model

    def prepare(self, pair: tuple[int, int]) -> tuple[object, dict[str, torch.Tensor], ExplanationContext]:
        model = self.load_model()
        if pair not in {tuple(value) for value in self.bundle.get("test_pairs", ())}:
            raise ValueError("requested explanation pair is not in the saved test partition")
        graph = self.bundle["encoder_graph"]
        features = self.bundle["features"]
        forward_src, forward_dst = graph.edges(etype=FORWARD_ETYPE, form="uv")
        reverse_src, reverse_dst = graph.edges(etype=REVERSE_ETYPE, form="uv")
        forward = set(zip(forward_src.tolist(), forward_dst.tolist()))
        reverse = set(zip(reverse_dst.tolist(), reverse_src.tolist()))
        if pair in forward or pair in reverse:
            raise ValueError("queried held-out pair exists in the encoder graph")
        with torch.no_grad():
            embeddings = model.encode(graph, features)
            score = float(model.score_pairs(embeddings, torch.tensor([pair[0]]), torch.tensor([pair[1]])).item())
        stored_graph_hash = self.bundle.get("encoder_graph_sha256")
        if not stored_graph_hash:
            raise ValueError("checkpoint lacks encoder graph hash")
        if stored_graph_hash != graph_hash(self.bundle["encoder_graph"]):
            raise ValueError("checkpoint encoder graph hash does not match graph")
        if self.manifest["encoder_graph_sha256"] != stored_graph_hash:
            raise ValueError("manifest encoder graph hash does not match checkpoint")
        feature_digest = tensor_dict_hash(features)
        if self.manifest["feature_tensors_sha256"] != feature_digest:
            raise ValueError("manifest feature hash does not match checkpoint")
        mapping_digest = node_mapping_hash(self.node_mappings)
        if self.manifest["node_mapping_sha256"] != mapping_digest:
            raise ValueError("manifest node-mapping hash does not match checkpoint")
        context = ExplanationContext(
            checkpoint_sha256=self.manifest["checkpoint_sha256"],
            graph_sha256=graph_hash(graph),
            feature_sha256=feature_digest,
            target_pair_sha256=pair_hash([pair]),
            score_before_attribution=score,
            score_after_attribution=None,
        )
        return graph, features, context
