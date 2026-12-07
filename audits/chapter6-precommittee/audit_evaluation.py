"""Evaluate existing checkpoints on historical and diagnostic encoder graphs.

No training, optimizer, backward pass, checkpoint write, or API call occurs.
The rank calculation is the evaluator introduced in commit 66f9238 (seeded
99-negative sampled head rank using dot products).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import dgl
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
FILES = {
    "GraphSAGE": "GraphSAGE_seed0",
    "GCN": "GCN_seed0",
    "GAT": "GAT_seed0",
}
TABLE = {
    "GraphSAGE": (0.825, 0.757, 0.912, 0.939),
    "GCN": (0.628, 0.498, 0.795, 0.862),
    "GAT": (0.447, 0.363, 0.532, 0.609),
}


def reverse_etype(graph):
    matches = [
        etype
        for etype in graph.canonical_etypes
        if etype[0] == FORWARD[2]
        and etype[2] == FORWARD[0]
        and etype[1].endswith(FORWARD[1])
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one reverse target etype; got {matches}")
    return matches[0]


def embeddings(wrapper, graph):
    wrapper.model.eval()
    with torch.no_grad():
        h = wrapper.model.conv1(graph, wrapper.node_features)
        return wrapper.model.conv2(graph, h)


def seeded_ranks(heldout_pairs, embed, seed=0):
    torch.manual_seed(seed)
    heads = embed[FORWARD[0]].reshape(embed[FORWARD[0]].shape[0], -1)
    tails = embed[FORWARD[2]].reshape(embed[FORWARD[2]].shape[0], -1)
    # Model._eval constructs a 5x negative graph after seeding and before ranking.
    # Its random destinations are not used in the embeddings, but the randint call
    # advances the RNG and therefore changes every subsequent sampled candidate set.
    torch.randint(0, tails.shape[0], (len(heldout_pairs) * 5,))
    ranks = []
    for true_head, true_tail in heldout_pairs:
        candidates = torch.randperm(heads.shape[0])
        candidates = candidates[candidates != true_head][:99]
        candidates = torch.cat([candidates, torch.tensor([true_head])])
        scores = torch.matmul(heads[candidates], tails[true_tail].reshape(-1, 1)).reshape(-1)
        ranks.append(int((scores > scores[-1]).sum().item() + 1))
    return ranks


def metrics(ranks):
    values = torch.tensor(ranks, dtype=torch.float32)
    return (
        float((1.0 / values).mean()),
        float((values <= 1).float().mean()),
        float((values <= 5).float().mean()),
        float((values <= 10).float().mean()),
    )


def cleaned_training_graph(wrapper, heldout_set):
    reverse = reverse_etype(wrapper.g_train)
    disease, compound, eids = wrapper.g_train.edges(etype=reverse, form="all")
    remove = [
        int(eid)
        for d, c, eid in zip(disease.tolist(), compound.tolist(), eids.tolist())
        if (c, d) in heldout_set
    ]
    return dgl.remove_edges(wrapper.g_train, torch.tensor(remove), etype=reverse), len(remove)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("historical_test_graph", "training_graph", "training_graph_reverse_cleaned"),
        default=("historical_test_graph", "training_graph", "training_graph_reverse_cleaned"),
    )
    args = parser.parse_args()
    rows = []
    all_ranks = {}

    for model_name in args.models:
        path = ROOT / "Output" / "GNNModels" / FILES[model_name]
        print(f"Loading {model_name}: {path}", flush=True)
        try:
            wrapper = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            wrapper = torch.load(path, map_location="cpu")
        heldout_src, heldout_dst = wrapper.g_test.edges(etype=FORWARD, form="uv")
        heldout_pairs = list(zip(heldout_src.tolist(), heldout_dst.tolist()))
        heldout_set = set(heldout_pairs)

        graphs = {}
        if "historical_test_graph" in args.modes:
            graphs["historical_test_graph"] = (wrapper.g_test, 0)
        if "training_graph" in args.modes:
            graphs["training_graph"] = (wrapper.g_train, 0)
        if "training_graph_reverse_cleaned" in args.modes:
            clean_graph, removed = cleaned_training_graph(wrapper, heldout_set)
            graphs["training_graph_reverse_cleaned"] = (clean_graph, removed)

        for mode in args.modes:
            graph, reverse_removed = graphs[mode]
            print(f"{model_name}: encoding {mode}", flush=True)
            h = embeddings(wrapper, graph)
            ranks = seeded_ranks(heldout_pairs, h, seed=0)
            result = metrics(ranks)
            reported = TABLE[model_name]
            rows.append(
                {
                    "model": model_name,
                    "encoder_graph": mode,
                    "reverse_heldout_edges_removed": reverse_removed,
                    "mrr": f"{result[0]:.9f}",
                    "hits_at_1": f"{result[1]:.9f}",
                    "hits_at_5": f"{result[2]:.9f}",
                    "hits_at_10": f"{result[3]:.9f}",
                    "round3_matches_table": str(
                        tuple(round(value, 3) for value in result) == reported
                    ).lower(),
                }
            )
            all_ranks[f"{model_name}:{mode}"] = ranks
            del h
            if mode == "training_graph_reverse_cleaned":
                del graph
            gc.collect()
        del wrapper
        gc.collect()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with (AUDIT_DIR / "evaluation_diagnostics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(all_ranks, AUDIT_DIR / "evaluation_ranks.pt")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
