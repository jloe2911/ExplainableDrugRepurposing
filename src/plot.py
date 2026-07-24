"""Plot vocabulary-enriched explanatory subgraphs."""

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx

from src.vocabulary import load_drkg_entity_names, short_entity_name


NODE_COLORS = {
    "Compound": "#F4D35E",
    "Disease": "#EE964B",
    "Gene": "#8FD694",
    "Pathway": "#7DB7E8",
    "Biological Process": "#C8A2C8",
    "Molecular Function": "#80CBC4",
    "Cellular Component": "#FFAB91",
}


def get_drug_disease_names(
    compound_id,
    disease_id,
    vocabulary_dir=Path("Input/DRKG"),
):
    """Resolve DrugBank and MeSH identifiers using the shared vocabulary loader."""
    names = load_drkg_entity_names(Path(vocabulary_dir))
    return names.get(compound_id, compound_id), names.get(disease_id, disease_id)


def _node_type(identifier: str) -> str:
    return identifier.split("::", 1)[0] if "::" in identifier else "Other"


def _plot_label(identifier: str, node_names: Mapping[str, str]) -> str:
    name = node_names.get(identifier, identifier)
    symbol_names = {identifier: name}
    return short_entity_name(identifier, symbol_names)


def _relation_plot_label(name: str, limit: int = 26) -> str:
    label = name.split(",", 1)[0].strip()
    if len(label) > limit:
        label = f"{label[: limit - 1].rstrip()}…"
    return label


def _column_positions(nodes, x, height=1.8):
    nodes = sorted(nodes)
    if not nodes:
        return {}
    if len(nodes) == 1:
        return {nodes[0]: (x, 0.0)}
    step = (2 * height) / (len(nodes) - 1)
    return {node: (x, height - index * step) for index, node in enumerate(nodes)}


def _target_path_layout(graph, source, destination, seed):
    if source not in graph or destination not in graph:
        return nx.spring_layout(graph, seed=seed, iterations=200)

    undirected = graph.to_undirected()
    source_neighbors = set(undirected.neighbors(source)) - {destination}
    destination_neighbors = set(undirected.neighbors(destination)) - {source}
    bridges = source_neighbors & destination_neighbors
    source_only = source_neighbors - bridges
    destination_only = destination_neighbors - bridges
    assigned = {source, destination} | bridges | source_only | destination_only
    remaining = set(graph.nodes) - assigned

    positions = {
        source: (-1.35, 0.0),
        destination: (1.35, 0.0),
    }
    positions.update(_column_positions(bridges, 0.0, height=1.55))
    positions.update(_column_positions(source_only, -2.4, height=1.55))
    positions.update(_column_positions(destination_only, 2.4, height=1.55))
    positions.update(_column_positions(remaining, 0.0, height=2.5))
    return positions


def plot_explanation_evidence(
    evidence: Mapping[str, Any],
    output_path: Path,
    max_edges: int = 35,
    seed: int = 0,
) -> None:
    """Plot explanatory paths and additional relations among their displayed nodes."""
    output_path = Path(output_path)
    explanatory_edges = list(
        evidence.get("explanatory_edges")
        or [
            edge
            for edge in evidence.get("important_edges", [])
            if edge.get("connects_target_path")
        ]
    )[: max(1, int(max_edges * 0.75))]

    if not explanatory_edges:
        explanatory_edges = list(evidence.get("important_edges", []))[:max_edges]

    explanatory_nodes = {
        identifier
        for edge in explanatory_edges
        for identifier in (
            str(edge["source_identifier"]),
            str(edge["destination_identifier"]),
        )
    }
    additional_candidates = list(evidence.get("additional_kg_edges", []))
    if not additional_candidates:
        additional_candidates = [
            edge
            for edge in evidence.get("important_edges", [])
            if not edge.get("connects_target_path")
        ]
    additional_edges = [
        edge
        for edge in additional_candidates
        if str(edge["source_identifier"]) in explanatory_nodes
        and str(edge["destination_identifier"]) in explanatory_nodes
    ][: max(0, max_edges - len(explanatory_edges))]

    target = evidence.get("target_prediction", {})
    target_nodes = {
        identifier
        for identifier in (target.get("source"), target.get("destination"))
        if identifier
    }

    graph = nx.DiGraph()
    node_names = {}
    for node in evidence.get("important_nodes", []):
        identifier = node.get("identifier")
        if identifier:
            node_names[str(identifier)] = str(node.get("name") or identifier)
    for role in ("source", "destination"):
        identifier = target.get(role)
        if identifier:
            node_names[str(identifier)] = str(target.get(f"{role}_name") or identifier)
    for edge in explanatory_edges + additional_edges:
        node_names[str(edge["source_identifier"])] = str(
            edge.get("source_name") or edge["source_identifier"]
        )
        node_names[str(edge["destination_identifier"])] = str(
            edge.get("destination_name") or edge["destination_identifier"]
        )

    relation_names_by_class = {"explanatory": {}, "additional": {}}
    for edge_class, class_edges in (
        ("explanatory", explanatory_edges),
        ("additional", additional_edges),
    ):
        for edge in class_edges:
            source = str(edge["source_identifier"])
            destination = str(edge["destination_identifier"])
            relation_name = _relation_plot_label(
                str(edge.get("relation_name") or edge["relation"])
            )
            graph.add_edge(source, destination, relation_name=relation_name)
            pair = (source, destination)
            relation_names_by_class[edge_class].setdefault(pair, [])
            if relation_name not in relation_names_by_class[edge_class][pair]:
                relation_names_by_class[edge_class][pair].append(relation_name)

    def compact_edge_labels(relation_names):
        return {
            pair: (
                labels[0] if len(labels) == 1 else f"{labels[0]} (+{len(labels) - 1})"
            )
            for pair, labels in relation_names.items()
        }

    explanatory_labels = compact_edge_labels(relation_names_by_class["explanatory"])
    additional_labels = compact_edge_labels(relation_names_by_class["additional"])

    def edge_pairs(class_edges):
        return [
            (
                str(edge["source_identifier"]),
                str(edge["destination_identifier"]),
            )
            for edge in class_edges
        ]

    explanatory_pairs = edge_pairs(explanatory_edges)
    additional_pairs = edge_pairs(additional_edges)

    if not graph:
        graph.add_nodes_from(target_nodes)
        graph.add_nodes_from(
            str(node["identifier"])
            for node in evidence.get("important_nodes", [])[:12]
            if node.get("identifier")
        )

    node_count = max(graph.number_of_nodes(), 1)
    figure_scale = min(18, max(11, 8 + node_count * 0.16))
    figure, axis = plt.subplots(figsize=(figure_scale, figure_scale * 0.72))
    target_source = target.get("source")
    target_destination = target.get("destination")
    if any("metapath_gene" in edge for edge in explanatory_edges):
        positions = nx.fruchterman_reingold_layout(
            graph,
            k=2.5,
            seed=seed,
            iterations=200,
        )
    else:
        positions = _target_path_layout(
            graph,
            target_source,
            target_destination,
            seed=seed,
        )

    for node_type in sorted({_node_type(node) for node in graph.nodes}):
        nodes = [node for node in graph.nodes if _node_type(node) == node_type]
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=nodes,
            node_color=NODE_COLORS.get(node_type, "#D3D3D3"),
            node_size=[1800 if node in target_nodes else 1050 for node in nodes],
            edgecolors=[
                "#B22222" if node in target_nodes else "#555555" for node in nodes
            ],
            linewidths=[2.5 if node in target_nodes else 0.8 for node in nodes],
            ax=axis,
        )

    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=explanatory_pairs,
        arrows=True,
        arrowsize=16,
        width=1.5,
        alpha=0.8,
        style="solid",
        connectionstyle="arc3,rad=0.04",
        ax=axis,
    )
    if additional_pairs:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=additional_pairs,
            arrows=True,
            arrowsize=16,
            width=1.2,
            alpha=0.7,
            style="dashed",
            edge_color="#555555",
            connectionstyle="arc3,rad=-0.10",
            ax=axis,
        )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={node: _plot_label(node, node_names) for node in graph.nodes},
        font_size=8,
        ax=axis,
    )
    if explanatory_labels:
        nx.draw_networkx_edge_labels(
            graph,
            positions,
            edge_labels=explanatory_labels,
            font_size=6,
            rotate=False,
            label_pos=0.48,
            ax=axis,
        )
    if additional_labels:
        nx.draw_networkx_edge_labels(
            graph,
            positions,
            edge_labels=additional_labels,
            font_size=6,
            font_color="#444444",
            rotate=False,
            label_pos=0.62,
            ax=axis,
        )

    legend_types = ("Compound", "Disease", "Gene", "Pathway")
    handles = [
        mpatches.Patch(color=NODE_COLORS.get(node_type, "#D3D3D3"), label=node_type)
        for node_type in legend_types
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#000000",
            linewidth=1.5,
            linestyle="-",
            label="Explanatory Subgraph",
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            color="#555555",
            linewidth=1.5,
            linestyle="--",
            label="Relations from KG (dashed lines)",
        )
    )
    if handles:
        axis.legend(
            handles=handles,
            loc="upper left",
            frameon=False,
            prop={"size": 8, "weight": "bold"},
        )

    source_name = (
        target.get("source_name") or target.get("source") or "candidate compound"
    )
    destination_name = (
        target.get("destination_name") or target.get("destination") or "target disease"
    )
    figure.suptitle(
        f"Explanatory Subgraph\n{source_name} → {destination_name}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    figure.text(
        0.5,
        0.015,
        "Solid lines form the explanatory subgraph; dashed lines show additional "
        "knowledge-graph relations among its nodes. Neither is an edge-attribution score.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    axis.axis("off")
    figure.tight_layout(rect=(0.0, 0.045, 1.0, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)
