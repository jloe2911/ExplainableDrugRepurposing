from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .graphs import build_encoder_graph, target_pair_sets
from .models import Chapter6GNN
from .protocol import (
    FORWARD_ETYPE, GNBR_C_ETYPE, GNBR_T_ETYPE, PRIMARY_CONFIGURATION, PROTOCOL_ID,
    REVERSE_ETYPE, SENSITIVITY_CONFIGURATION, SEMANTIC_EXCLUSION_POLICY,
    assert_encoder_graph_leakage_free, assert_semantic_leakage_free, canonical_pairs,
    canonical_relation_pairs, graph_hash, initialize_features, reverse_etype,
    semantic_leakage_counts, tensor_dict_hash, split_pairs,
)
from .run_experiments import load_drkg, known_positive_index, write_json


def canonical_labels(pairs, mappings):
    compounds = {value: key for key, value in mappings["Compound"].items()}
    diseases = {value: key for key, value in mappings["Disease"].items()}
    return {(compounds[compound], diseases[disease]) for compound, disease in pairs}


def historical_comparison(audit_path: Path, corrected_pairs, mappings) -> dict:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    historical_internal = {tuple(pair) for pair in audit["GraphSAGE"]["heldout_unique_pairs"]}
    historical = canonical_labels(historical_internal, mappings)
    corrected = canonical_labels(corrected_pairs, mappings)
    intersection = historical & corrected
    union = historical | corrected
    return {
        "comparison_basis": "canonical DRKG compound and disease identifiers",
        "historical_source": audit_path.as_posix(),
        "historical_test_count": len(historical),
        "corrected_test_count": len(corrected),
        "intersection_count": len(intersection),
        "historical_only_count": len(historical - corrected),
        "corrected_only_count": len(corrected - historical),
        "jaccard_similarity": len(intersection) / len(union) if union else 1.0,
        "intersection_pairs": sorted([list(pair) for pair in intersection]),
        "historical_only_pairs": sorted([list(pair) for pair in historical - corrected]),
        "corrected_only_pairs": sorted([list(pair) for pair in corrected - historical]),
    }


def equivalent_relation_overlaps(non_target, heldout):
    heldout = set(heldout)
    findings = []
    for etype, pairs in sorted(non_target.items()):
        source_type, relation, destination_type = etype
        if source_type == "Compound" and destination_type == "Disease" and not relation.startswith("rev_"):
            overlap = set(pairs) & heldout
            if overlap:
                findings.append({
                    "canonical_etype": list(etype),
                    "heldout_exact_endpoint_overlap_count": len(overlap),
                    "assessment": "potential equivalent-treatment relation; retained for review",
                })
    return findings


def forward_pass_preflight(graph, features, max_edges: int):
    edge_count = int(graph.num_edges())
    if edge_count > max_edges:
        return {
            "attempted": False,
            "reason": f"encoder has {edge_count} edges, above resource-safe threshold {max_edges}",
        }
    results = {}
    for architecture in ("GCN", "GraphSAGE", "GAT"):
        try:
            torch.manual_seed(0)
            model = Chapter6GNN(architecture, graph.etypes, 100)
            model.eval()
            with torch.no_grad():
                embeddings = model.encode(graph, features)
            results[architecture] = {
                "success": True,
                "output_shapes": {key: list(value.shape) for key, value in embeddings.items()},
            }
        except Exception as exc:  # preflight must preserve the exact failure
            results[architecture] = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"attempted": True, "architectures": results}


def render_report(result: dict) -> str:
    split = result["partition"]
    overlap = result["historical_test_overlap"]
    leaks = result["heldout_overlap_counts"]
    exclusions = result["semantic_exclusion_counts"]
    lines = [
        "# Chapter 6 corrected real-data preflight report", "",
        "No model training or optimization was performed.", "",
        "## Partition and encoder", "",
        f"- Raw target rows: {result['raw_target_pair_count']}",
        f"- Unique canonical target pairs: {result['unique_target_pair_count']}",
        f"- Train / validation / test: {split['train']} / {split['validation']} / {split['test']}",
        f"- Protocol: `{result['evaluation_protocol_identifier']}`",
        f"- Original directed edge count: {result['original_encoder_edge_count']}",
        f"- Removed directed semantic-equivalent edges: {exclusions['total_directed_edges']} (validation {exclusions['validation']}; test {exclusions['test']})",
        f"- Primary encoder directed edge count: {result['resulting_encoder_edge_count']}",
        f"- Encoder forward / reverse target edges: {result['encoder_target_edge_counts']['forward']} / {result['encoder_target_edge_counts']['reverse']}",
        f"- Validation forward/reverse overlap: {leaks['validation_forward']} / {leaks['validation_reverse']}",
        f"- Test forward/reverse overlap: {leaks['test_forward']} / {leaks['test_reverse']}", "",
        "## Historical seed-0 comparison", "",
        f"- Historical test count: {overlap['historical_test_count']}",
        f"- Corrected test count: {overlap['corrected_test_count']}",
        f"- Intersection: {overlap['intersection_count']}",
        f"- Historical-only: {overlap['historical_only_count']}",
        f"- Corrected-only: {overlap['corrected_only_count']}",
        f"- Jaccard similarity: {overlap['jaccard_similarity']:.9f}", "",
        "The corrected experiment differs from the historical experiment in partitioning, training-graph construction, validation checkpoint and architecture selection, and evaluation protocol. Historical-versus-corrected scores therefore do not isolate leakage alone.", "",
        "## Semantic assertions", "",
        f"- GNBR::T validation forward/reverse: {result['semantic_leakage_counts']['GNBR::T::Compound:Disease']['validation_forward']} / {result['semantic_leakage_counts']['GNBR::T::Compound:Disease']['validation_reverse']}",
        f"- GNBR::T test forward/reverse: {result['semantic_leakage_counts']['GNBR::T::Compound:Disease']['test_forward']} / {result['semantic_leakage_counts']['GNBR::T::Compound:Disease']['test_reverse']}",
        f"- Retained held-out GNBR::Sa / GNBR::J / GNBR::C pairs: {result['retained_context_overlaps']['GNBR::Sa']} / {result['retained_context_overlaps']['GNBR::J']} / {result['retained_context_overlaps']['GNBR::C']}",
        f"- Sensitivity encoder edges (GNBR::C overlap and reverse additionally removed): {result['sensitivity_configuration']['encoder_edge_count']}", "",
        "The primary graph removes GNBR::T and any applicable Hetionet CtD edges only at validation/test endpoints. GNBR::Sa, GNBR::J, and GNBR::C remain context. The sensitivity graph additionally removes held-out GNBR::C endpoints and is prepared for evaluation only; it was not trained.", "",
        "## Pre-exclusion overlap inventory", "",
    ]
    equivalents = result["pre_exclusion_relation_overlaps"]
    if equivalents:
        lines.extend(
            f"- `{tuple(item['canonical_etype'])}`: {item['heldout_exact_endpoint_overlap_count']} exact held-out endpoint overlaps."
            for item in equivalents
        )
    else:
        lines.append("No alternative Compound-to-Disease relation type had exact endpoint overlap with corrected held-out treatment pairs.")
    lines.extend(["", "## Forward-pass feasibility", "", f"```json\n{json.dumps(result['forward_pass_check'], indent=2)}\n```", ""])
    return "\n".join(lines)


def run(args):
    mappings, non_target, raw_targets = load_drkg(args.data_path)
    split = split_pairs(raw_targets, seed=0)
    num_nodes = {ntype: len(values) for ntype, values in mappings.items()}
    original_edge_count = sum(len(pairs) for pairs in non_target.values()) + 2 * len(split.train)
    graph, exclusion_counts = build_encoder_graph(non_target, num_nodes, split, PRIMARY_CONFIGURATION)
    assert_encoder_graph_leakage_free(graph, split)
    assert_semantic_leakage_free(graph, split)
    sensitivity_graph, sensitivity_counts = build_encoder_graph(
        non_target, num_nodes, split, SENSITIVITY_CONFIGURATION
    )
    assert_encoder_graph_leakage_free(sensitivity_graph, split)
    assert_semantic_leakage_free(sensitivity_graph, split)
    features = initialize_features(num_nodes, 100, 0)
    forward, reverse = target_pair_sets(graph)
    validation, test = set(split.validation), set(split.test)
    comparison = historical_comparison(args.audit_details, split.test, mappings)
    positives = known_positive_index(split.train + split.validation + split.test)
    available = {
        f"{compound}:{disease}": graph.num_nodes("Compound") - 1 - len(positives.get(disease, set()) - {compound})
        for compound, disease in split.validation + split.test
    }
    retained_context = {}
    for label, relation in (
        ("GNBR::Sa", ("Compound", "GNBR::Sa::Compound:Disease", "Disease")),
        ("GNBR::J", ("Compound", "GNBR::J::Compound:Disease", "Disease")),
        ("GNBR::C", GNBR_C_ETYPE),
    ):
        retained_context[label] = len(canonical_relation_pairs(graph, relation) & (validation | test))
    result = {
        "preflight_only": True,
        "training_executed": False,
        "seed": 0,
        "evaluation_protocol_identifier": PROTOCOL_ID,
        "semantic_exclusion_policy": SEMANTIC_EXCLUSION_POLICY,
        "original_encoder_edge_count": original_edge_count,
        "resulting_encoder_edge_count": int(graph.num_edges()),
        "semantic_exclusion_counts": exclusion_counts,
        "semantic_leakage_counts": semantic_leakage_counts(graph, split),
        "retained_context_overlaps": retained_context,
        "sensitivity_configuration": {
            "identifier": SENSITIVITY_CONFIGURATION,
            "training_executed": False,
            "encoder_edge_count": int(sensitivity_graph.num_edges()),
            "semantic_exclusion_counts": sensitivity_counts,
            "gnbr_c_remaining_heldout_pairs": len(canonical_relation_pairs(sensitivity_graph, GNBR_C_ETYPE) & (validation | test)),
        },
        "raw_target_pair_count": len(raw_targets),
        "unique_target_pair_count": len(canonical_pairs(raw_targets)),
        "partition": {name: len(getattr(split, name)) for name in ("train", "validation", "test")},
        "invalid_or_empty_partitions": [name for name in ("train", "validation", "test") if not getattr(split, name)],
        "canonical_relation_types": {"forward": list(FORWARD_ETYPE), "reverse": list(REVERSE_ETYPE)},
        "encoder_target_edge_counts": {"forward": len(forward), "reverse": len(reverse)},
        "heldout_overlap_counts": {
            "validation_forward": len(validation & forward),
            "validation_reverse": len(validation & reverse),
            "test_forward": len(test & forward),
            "test_reverse": len(test & reverse),
        },
        "historical_test_overlap": comparison,
        "node_counts_by_type": num_nodes,
        "pre_exclusion_relation_overlaps": equivalent_relation_overlaps(non_target, validation | test),
        "encoder_graph_sha256": graph_hash(graph),
        "feature_tensors_sha256": tensor_dict_hash(features),
        "filtered_ranking_candidate_availability": {
            "required_alternatives": 99,
            "minimum_available_alternatives": min(available.values()) if available else 0,
            "maximum_available_alternatives": max(available.values()) if available else 0,
            "all_pairs_have_enough": bool(available) and min(available.values()) >= 99,
        },
        "forward_pass_check": forward_pass_preflight(graph, features, args.forward_pass_max_edges),
    }
    write_json(args.output_json, result)
    write_json(args.comparison_json, comparison)
    args.output_report.write_text(render_report(result), encoding="utf-8")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="No-training real-data Chapter 6 preflight")
    parser.add_argument("--data-path", type=Path, default=Path("Input/DRKG/drkg.tsv"))
    parser.add_argument("--audit-details", type=Path, default=Path("audits/chapter6-precommittee/checkpoint_details.json"))
    parser.add_argument("--output-json", type=Path, default=Path("CHAPTER6_PREFLIGHT_RESULTS.json"))
    parser.add_argument("--comparison-json", type=Path, default=Path("CHAPTER6_SPLIT_COMPARISON.json"))
    parser.add_argument("--output-report", type=Path, default=Path("CHAPTER6_PREFLIGHT_REPORT.md"))
    parser.add_argument("--forward-pass-max-edges", type=int, default=2_000_000)
    return parser.parse_args(argv)


def main():
    result = run(parse_args())
    print(json.dumps({
        "partition": result["partition"],
        "heldout_overlap_counts": result["heldout_overlap_counts"],
        "historical_test_overlap": {
            key: value for key, value in result["historical_test_overlap"].items() if not key.endswith("_pairs")
        },
        "forward_pass_check": result["forward_pass_check"],
    }, indent=2))


if __name__ == "__main__":
    main()
