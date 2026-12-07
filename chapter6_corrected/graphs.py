from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import dgl
import torch

from .protocol import (
    EQUIVALENT_TREATMENT_ETYPES, FORWARD_ETYPE, GNBR_C_ETYPE, PRIMARY_CONFIGURATION,
    REVERSE_ETYPE, SENSITIVITY_CONFIGURATION, PairSplit, assert_encoder_graph_leakage_free,
    assert_semantic_leakage_free, reverse_etype,
)


def _filter_heldout_semantic_edges(non_target_edges, split, configuration):
    if configuration not in (PRIMARY_CONFIGURATION, SENSITIVITY_CONFIGURATION):
        raise ValueError(f"unknown graph configuration: {configuration}")
    partitions = {"validation": set(split.validation), "test": set(split.test)}
    excluded_types = list(EQUIVALENT_TREATMENT_ETYPES)
    if configuration == SENSITIVITY_CONFIGURATION:
        excluded_types.append(GNBR_C_ETYPE)
    edge_data = {etype: list(pairs) for etype, pairs in non_target_edges.items()}
    report = {
        "configuration": configuration,
        "validation": 0,
        "test": 0,
        "total_directed_edges": 0,
        "by_relation": {},
    }
    for forward_etype in excluded_types:
        relation_counts = {"validation": 0, "test": 0, "total_directed_edges": 0}
        for etype, is_reverse in ((forward_etype, False), (reverse_etype(forward_etype), True)):
            kept = []
            for src, dst in edge_data.get(etype, []):
                pair = (dst, src) if is_reverse else (src, dst)
                partition = next((name for name, pairs in partitions.items() if pair in pairs), None)
                if partition is None:
                    kept.append((src, dst))
                else:
                    report[partition] += 1
                    relation_counts[partition] += 1
                    report["total_directed_edges"] += 1
                    relation_counts["total_directed_edges"] += 1
            if etype in edge_data:
                edge_data[etype] = kept
        report["by_relation"][forward_etype[1]] = relation_counts
    return edge_data, report


def build_encoder_graph(
    non_target_edges: Mapping[tuple[str, str, str], Sequence[tuple[int, int]]],
    num_nodes: Mapping[str, int],
    split: PairSplit,
    configuration: str = PRIMARY_CONFIGURATION,
):
    """Build a pair-split encoder and exclude held-out semantically equivalent edges."""
    edge_data, exclusion_report = _filter_heldout_semantic_edges(non_target_edges, split, configuration)
    train = list(split.train)
    edge_data[FORWARD_ETYPE] = train
    edge_data[REVERSE_ETYPE] = [(disease, compound) for compound, disease in train]
    tensors = {}
    for etype, pairs in edge_data.items():
        src, dst = zip(*pairs) if pairs else ((), ())
        tensors[etype] = (torch.tensor(src, dtype=torch.int64), torch.tensor(dst, dtype=torch.int64))
    graph = dgl.heterograph(tensors, num_nodes_dict=dict(num_nodes))
    return graph, exclusion_report


def synthetic_partition_graph(split: PairSplit, num_compounds: int, num_diseases: int):
    graph, _ = build_encoder_graph({}, {"Compound": num_compounds, "Disease": num_diseases}, split)
    assert_encoder_graph_leakage_free(graph, split)
    assert_semantic_leakage_free(graph, split)
    return graph


def target_pair_sets(graph) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    src, dst = graph.edges(etype=FORWARD_ETYPE, form="uv")
    rsrc, rdst = graph.edges(etype=REVERSE_ETYPE, form="uv")
    return set(zip(src.tolist(), dst.tolist())), set(zip(rdst.tolist(), rsrc.tolist()))
