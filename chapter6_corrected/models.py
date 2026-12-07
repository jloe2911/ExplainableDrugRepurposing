from __future__ import annotations

import dgl
import dgl.function as fn
import torch
from dgl.nn import GATConv, GraphConv, HeteroGraphConv, SAGEConv


class DotPredictor(torch.nn.Module):
    def forward(self, graph, embeddings, etype):
        with graph.local_scope():
            graph.ndata["h"] = embeddings
            graph.apply_edges(fn.u_dot_v("h", "h", "score"), etype=etype)
            return graph.edges[etype].data["score"].reshape(-1)


class Chapter6GNN(torch.nn.Module):
    """Historical two-layer definitions, with explicit encoder/scorer separation."""
    def __init__(self, architecture: str, etypes, dimension: int = 100):
        super().__init__()
        conv = {
            "GraphSAGE": lambda: SAGEConv(dimension, dimension, "mean"),
            "GCN": lambda: GraphConv(dimension, dimension),
            "GAT": lambda: GATConv(dimension, dimension, 1),
        }.get(architecture)
        if conv is None:
            raise ValueError(f"unsupported architecture: {architecture}")
        self.architecture = architecture
        self.conv1 = HeteroGraphConv({etype: conv() for etype in etypes})
        self.conv2 = HeteroGraphConv({etype: conv() for etype in etypes})
        self.predictor = DotPredictor()

    def encode(self, encoder_graph, features):
        return self.conv2(encoder_graph, self.conv1(encoder_graph, features))

    def score_pairs(self, embeddings, compounds, diseases):
        heads = embeddings["Compound"].reshape(embeddings["Compound"].shape[0], -1)
        tails = embeddings["Disease"].reshape(embeddings["Disease"].shape[0], -1)
        return (heads[compounds] * tails[diseases]).sum(dim=-1)


def training_positive_index(train_pairs):
    index: dict[int, set[int]] = {}
    for compound, disease in train_pairs:
        index.setdefault(int(compound), set()).add(int(disease))
    return index


def negative_pairs(
    train_pairs,
    num_diseases: int,
    generator: torch.Generator,
    k: int = 5,
    positive_index=None,
):
    """Corrupt tails while excluding only known training positives."""
    positives = training_positive_index(train_pairs) if positive_index is None else positive_index
    compounds, diseases = [], []
    for compound, _ in train_pairs:
        blocked = positives.get(int(compound), set())
        available_count = num_diseases - len(blocked)
        if available_count < k:
            raise ValueError(
                f"compound {compound} has only {available_count} available negative diseases; need {k}"
            )
        chosen = []
        chosen_set = set()
        while len(chosen) < k:
            candidate = int(torch.randint(0, num_diseases, (1,), generator=generator).item())
            if candidate not in blocked and candidate not in chosen_set:
                chosen.append(candidate)
                chosen_set.add(candidate)
        compounds.extend([int(compound)] * k)
        diseases.extend(chosen)
    return torch.tensor(compounds, dtype=torch.int64), torch.tensor(diseases, dtype=torch.int64)
