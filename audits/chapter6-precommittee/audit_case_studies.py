"""Read-only audit of the eight Alzheimer saliency artifacts and case studies."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from dgl.data.utils import load_graphs


ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import src.gnn  # noqa: E402,F401


FORWARD = (
    "Compound",
    "DRUGBANK::treats::Compound:Disease",
    "Disease",
)
EXPLAIN_DIR = ROOT / "Output" / "Explainability" / "Alzheimer_seed0"
LLM_DIR = ROOT / "Output" / "LLMExplanations" / "GraphSAGE_seed0"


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


def build_full_node_mapping(path: Path):
    """Stream the TSV while reproducing src.utils.get_node_dict insertion order."""
    mapping = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\n\r").split("\t")
            if len(fields) != 3 or not all(fields):
                continue
            for label in (fields[0], fields[2]):
                ntype = label.split("::", 1)[0]
                typed = mapping.setdefault(ntype, {})
                if label not in typed:
                    typed[label] = len(typed)
    return mapping


def reverse_etype(graph):
    matches = [
        etype
        for etype in graph.canonical_etypes
        if etype[0] == FORWARD[2]
        and etype[2] == FORWARD[0]
        and etype[1].endswith(FORWARD[1])
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one reverse etype; got {matches}")
    return matches[0]


def pairs(graph, etype):
    src, dst = graph.edges(etype=etype, form="uv")
    return list(zip(src.tolist(), dst.tolist()))


def main() -> None:
    mapping_path = EXPLAIN_DIR / "node_mapping.json"
    explanation_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    full_mapping = build_full_node_mapping(ROOT / "Input" / "DRKG" / "drkg.tsv")
    graphs, _ = load_graphs(str(EXPLAIN_DIR / "explanation_graph.bin"))
    explanation_graph = graphs[0]

    checkpoint_path = ROOT / "Output" / "GNNModels" / "GraphSAGE_seed0"
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    train_pairs = Counter(pairs(checkpoint.g_train, FORWARD))
    test_pair_list = pairs(checkpoint.g_test, FORWARD)
    test_pairs = Counter(test_pair_list)
    reverse = reverse_etype(checkpoint.g_train)
    reverse_pairs = Counter((compound, disease) for disease, compound in pairs(checkpoint.g_train, reverse))

    ranks_path = AUDIT_DIR / "evaluation_ranks.pt"
    all_ranks = torch.load(ranks_path, weights_only=False) if ranks_path.exists() else {}
    historical_ranks = all_ranks.get("GraphSAGE:historical_test_graph", [])
    test_positions = {pair: index for index, pair in enumerate(test_pair_list)}

    target_forward = pairs(explanation_graph, FORWARD)
    target_reverse = reverse_etype(explanation_graph)
    target_reverse_pairs = Counter(
        (compound, disease)
        for disease, compound in pairs(explanation_graph, target_reverse)
    )

    mapping_comparison = {}
    for ntype, exp_values in explanation_mapping.items():
        full_values = full_mapping.get(ntype, {})
        common = set(exp_values).intersection(full_values)
        changed = sum(exp_values[label] != full_values[label] for label in common)
        mapping_comparison[ntype] = {
            "full_count": len(full_values),
            "explanation_count": len(exp_values),
            "common_count": len(common),
            "changed_index_count": changed,
        }

    feature_comparison = {}
    for ntype in checkpoint.node_features:
        exp_feature = (
            explanation_graph.nodes[ntype].data.get("h")
            if ntype in explanation_graph.ntypes
            else None
        )
        checkpoint_feature = checkpoint.node_features[ntype]
        feature_comparison[ntype] = {
            "checkpoint_shape": list(checkpoint_feature.shape),
            "explanation_shape": list(exp_feature.shape) if exp_feature is not None else None,
            "checkpoint_sha256": tensor_digest(checkpoint_feature),
            "explanation_sha256": tensor_digest(exp_feature) if exp_feature is not None else None,
            "tensor_equal": bool(
                exp_feature is not None
                and checkpoint_feature.shape == exp_feature.shape
                and torch.equal(checkpoint_feature, exp_feature)
            ),
        }

    rows = []
    for index in range(8):
        saliency_path = EXPLAIN_DIR / f"imp_node_dict_{index}_sal.json"
        llm_path = LLM_DIR / f"imp_node_dict_{index}_sal.json"
        llm = json.loads(llm_path.read_text(encoding="utf-8"))
        target = llm["evidence"]["target_prediction"]
        source = target["source"]
        destination = target["destination"]
        full_pair = (
            full_mapping[FORWARD[0]][source],
            full_mapping[FORWARD[2]][destination],
        )
        exp_pair = (
            explanation_mapping[FORWARD[0]][source],
            explanation_mapping[FORWARD[2]][destination],
        )
        position = test_positions.get(full_pair)
        rank = historical_ranks[position] if position is not None and historical_ranks else None
        rows.append(
            {
                "artifact_index": index,
                "case_name": target.get("source_name", ""),
                "compound_id": source,
                "disease_id": destination,
                "relation": target["relation"],
                "full_graph_compound_index": full_pair[0],
                "full_graph_disease_index": full_pair[1],
                "explanation_graph_compound_index": exp_pair[0],
                "explanation_graph_disease_index": exp_pair[1],
                "indices_match_full_graph": str(full_pair == exp_pair).lower(),
                "checkpoint_train_forward_occurrences": train_pairs[full_pair],
                "checkpoint_test_forward_occurrences": test_pairs[full_pair],
                "checkpoint_train_reverse_occurrences": reverse_pairs[full_pair],
                "retained_seed0_evaluator_rank_diagnostic": rank if rank is not None else "",
                "retained_seed0_evaluator_hits_at_1": (
                    str(rank <= 1).lower() if rank is not None else ""
                ),
                "retained_seed0_evaluator_hits_at_5": (
                    str(rank <= 5).lower() if rank is not None else ""
                ),
                "explanation_graph_forward_occurrences": Counter(target_forward)[exp_pair],
                "explanation_graph_reverse_occurrences": target_reverse_pairs[exp_pair],
                "saliency_checkpoint": "Output/GNNModels/GraphSAGE_seed0 (inferred, not embedded in artifact)",
                "saliency_sha256": sha256_file(saliency_path),
                "llm_result_sha256": sha256_file(llm_path),
            }
        )

    with (AUDIT_DIR / "case_study_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    details = {
        "checkpoint_path": checkpoint_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "explanation_graph_path": (EXPLAIN_DIR / "explanation_graph.bin")
        .relative_to(ROOT)
        .as_posix(),
        "explanation_graph_sha256": sha256_file(EXPLAIN_DIR / "explanation_graph.bin"),
        "node_mapping_sha256": sha256_file(mapping_path),
        "explanation_target_forward_edge_count": len(target_forward),
        "explanation_target_reverse_edge_count": explanation_graph.num_edges(target_reverse),
        "mapping_comparison": mapping_comparison,
        "feature_comparison": feature_comparison,
        "cases": rows,
    }
    (AUDIT_DIR / "case_study_details.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
