"""Plot vocabulary-enriched explanatory subgraphs."""

from pathlib import Path
import textwrap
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

RELATION_COLORS = {
    "binding": "#3B6FB6",
    "association": "#C65D3A",
    "participation": "#2A9D8F",
    "other": "#555555",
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
    label = short_entity_name(identifier, symbol_names, limit=200)
    return "\n".join(textwrap.wrap(label, width=28, break_long_words=False))


def _relation_plot_label(name: str, limit: int = 26) -> str:
    label = name.split(",", 1)[0].strip()
    return "\n".join(textwrap.wrap(label, width=limit, break_long_words=False))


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


def _type_column_layout(graph, target_nodes, node_ranks):
    """Place entity types in columns and align metapath ranks across rows."""
    column_x = {
        "Compound": -3.0,
        "Gene": -1.0,
        "Pathway": 1.0,
        "Disease": 3.0,
    }
    grouped_nodes = {}
    for node in graph.nodes:
        grouped_nodes.setdefault(_node_type(node), []).append(node)

    def ranked_slot(rank):
        magnitude = (rank + 1) // 2
        return (1 if rank % 2 else -1) * magnitude * 1.45

    positions = {}
    for column_index, node_type in enumerate(sorted(grouped_nodes)):
        nodes = sorted(
            grouped_nodes[node_type],
            key=lambda node: (
                node not in target_nodes,
                node_ranks.get(node, float("inf")),
                str(node),
            ),
        )
        x = column_x.get(node_type, 4.5 + column_index)
        used_slots = set()
        for index, node in enumerate(nodes):
            if node in target_nodes:
                slot = 0.0
            elif node in node_ranks:
                slot = ranked_slot(int(node_ranks[node]))
            else:
                slot = ranked_slot(index + 1)
            while slot in used_slots:
                slot += 1.45
            used_slots.add(slot)
            positions[node] = (x, slot)
    return positions


def _relation_class(relation_name):
    normalized = relation_name.casefold()
    for relation_class in ("binding", "association", "participation"):
        if relation_class in normalized:
            return relation_class
    return "other"


def plot_explanation_evidence(
    evidence: Mapping[str, Any],
    output_path: Path,
    max_edges: int = 35,
    seed: int = 0,
) -> None:
    """Plot only the selected explanatory subgraph."""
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
    for edge in explanatory_edges:
        node_names[str(edge["source_identifier"])] = str(
            edge.get("source_name") or edge["source_identifier"]
        )
        node_names[str(edge["destination_identifier"])] = str(
            edge.get("destination_name") or edge["destination_identifier"]
        )

    for edge in explanatory_edges:
        source = str(edge["source_identifier"])
        destination = str(edge["destination_identifier"])
        relation_name = _relation_plot_label(
            str(edge.get("relation_name") or edge["relation"])
        )
        graph.add_edge(source, destination, relation_name=relation_name)

    relation_edge_pairs = {}
    for edge in explanatory_edges:
        pair = (
            str(edge["source_identifier"]),
            str(edge["destination_identifier"]),
        )
        relation_name = str(edge.get("relation_name") or edge["relation"])
        relation_edge_pairs.setdefault(_relation_class(relation_name), []).append(pair)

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
        node_ranks = {}
        for edge in explanatory_edges:
            rank = edge.get("metapath_gene_rank")
            if rank is None:
                continue
            for node in (
                str(edge["source_identifier"]),
                str(edge["destination_identifier"]),
            ):
                if node not in target_nodes:
                    node_ranks[node] = min(node_ranks.get(node, rank), rank)
        positions = _type_column_layout(graph, target_nodes, node_ranks)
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

    for relation_class, edge_pairs in relation_edge_pairs.items():
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=edge_pairs,
            arrows=True,
            arrowsize=16,
            width=1.7,
            alpha=0.85,
            edge_color=RELATION_COLORS[relation_class],
            style="solid",
            connectionstyle="arc3,rad=0.03",
            ax=axis,
        )
    plot_labels = {node: _plot_label(node, node_names) for node in graph.nodes}
    centered_labels = {
        node: label for node, label in plot_labels.items() if len(label) <= 10
    }
    nx.draw_networkx_labels(
        graph,
        positions,
        labels=centered_labels,
        font_size=8,
        ax=axis,
    )
    for node, label in plot_labels.items():
        if node in centered_labels:
            continue
        axis.annotate(
            label,
            xy=positions[node],
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
    legend_types = ("Compound", "Disease", "Gene", "Pathway")
    handles = [
        mpatches.Patch(color=NODE_COLORS.get(node_type, "#D3D3D3"), label=node_type)
        for node_type in legend_types
    ]
    relation_labels = {
        "binding": "Binding",
        "association": "Association",
        "participation": "Participation",
        "other": "Other relation",
    }
    handles.extend(
        Line2D(
            [0],
            [0],
            color=RELATION_COLORS[relation_class],
            linewidth=1.7,
            linestyle="-",
            label=relation_labels[relation_class],
        )
        for relation_class in relation_edge_pairs
    )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#B22222",
            markeredgewidth=2.5,
            markersize=9,
            label="Prediction endpoints",
        )
    )
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.04),
            ncol=min(4, len(handles)),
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
        y=0.94,
    )
    figure.text(
        0.5,
        0.012,
        "Edges form the selected explanatory subgraph and are selected using "
        "attributed endpoints; they are not edge-attribution scores.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    axis.axis("off")
    axis.margins(x=0.12, y=0.18)
    figure.tight_layout(rect=(0.02, 0.10, 0.98, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)
