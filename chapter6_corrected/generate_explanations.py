from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from src.llm_explain import (
    attach_induced_subgraph_edges,
    build_explanation_prompt,
    select_notebook_metapath_edges,
)
from src.plot import plot_explanation_evidence
from src.vocabulary import load_drkg_entity_names, load_drkg_relation_metadata

from .evaluation import competition_rank
from .explanation import CorrectedExplanationInterface
from .protocol import FORWARD_ETYPE, REVERSE_ETYPE, graph_hash, node_mapping_hash, tensor_dict_hash
from .provenance import sha256_file


DISEASE_IDENTIFIER = "Disease::MESH:D001714"
CANDIDATE_IDENTIFIERS = (
    "Compound::DB00780",
    "Compound::DB06016",
    "Compound::DB01224",
    "Compound::DB01142",
)
TARGET_RELATION = FORWARD_ETYPE[1]
EQUIVALENT_TREATMENT_RELATIONS = {
    TARGET_RELATION,
    "GNBR::T::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
}
RESIDUAL_CONTEXT_RELATIONS = {
    "GNBR::Sa::Compound:Disease",
    "GNBR::J::Compound:Disease",
    "GNBR::C::Compound:Disease",
}
EXPLANATION_NODE_TYPES = {
    "Gene",
    "Compound",
    "Disease",
    "Biological Process",
    "Molecular Function",
    "Cellular Component",
    "Pathway",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _inverse_mappings(mappings: Mapping[str, Mapping[str, int]]) -> dict[str, dict[int, str]]:
    return {
        node_type: {int(index): identifier for identifier, index in values.items()}
        for node_type, values in mappings.items()
    }


def _normalize_name(value: str) -> str:
    return " ".join(value.casefold().replace("-", " ").split())


def load_drugbank_records(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        return {
            f"Compound::{row['DrugBank ID'].strip()}": {
                key: (value or "").strip() for key, value in row.items()
            }
            for row in csv.DictReader(handle)
            if row.get("DrugBank ID")
        }


def identity_and_aliases(vocabulary_dir: Path) -> tuple[dict[str, Any], dict[str, set[str]]]:
    names = load_drkg_entity_names(vocabulary_dir)
    drugbank = load_drugbank_records(vocabulary_dir / "DB_vocabulary.csv")
    disease_name = names.get(DISEASE_IDENTIFIER, "Bipolar Disorder")
    disease_aliases = {
        identifier
        for identifier, name in names.items()
        if identifier.startswith("Disease::")
        and _normalize_name(name) == _normalize_name(disease_name)
    }
    disease_aliases.add(DISEASE_IDENTIFIER)

    identities: dict[str, Any] = {
        "disease": {
            "identifier": DISEASE_IDENTIFIER,
            "name": disease_name,
            "same_name_disease_identifiers": sorted(disease_aliases),
        },
        "compounds": {},
    }
    aliases: dict[str, set[str]] = {DISEASE_IDENTIFIER: disease_aliases}
    for identifier in CANDIDATE_IDENTIFIERS:
        record = drugbank[identifier]
        inchikey = record["Standard InChI Key"]
        same_structure = {
            other_identifier
            for other_identifier, other in drugbank.items()
            if inchikey and other["Standard InChI Key"] == inchikey
        }
        same_structure.add(identifier)
        aliases[identifier] = same_structure
        identities["compounds"][identifier] = {
            "identifier": identifier,
            "drugbank_id": identifier.rsplit("::", 1)[-1],
            "name": record["Common name"],
            "cas": record["CAS"],
            "unii": record["UNII"],
            "standard_inchi_key": inchikey,
            "same_inchikey_drugbank_identifiers": sorted(same_structure),
        }
    return identities, aliases


def scan_relation_aliases(
    data_path: Path, aliases: Mapping[str, set[str]]
) -> dict[str, list[dict[str, str]]]:
    disease_aliases = aliases[DISEASE_IDENTIFIER]
    compound_owner = {
        alias: canonical
        for canonical in CANDIDATE_IDENTIFIERS
        for alias in aliases[canonical]
    }
    matches = {canonical: [] for canonical in CANDIDATE_IDENTIFIERS}
    with data_path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3:
                continue
            source, relation, destination = row[:3]
            canonical = compound_owner.get(source)
            if canonical is not None and destination in disease_aliases:
                matches[canonical].append(
                    {"source": source, "relation": relation, "destination": destination}
                )
            canonical = compound_owner.get(destination)
            if canonical is not None and source in disease_aliases:
                matches[canonical].append(
                    {"source": source, "relation": relation, "destination": destination}
                )
    return matches


def build_eligibility(
    identities: Mapping[str, Any],
    relation_matches: Mapping[str, list[dict[str, str]]],
    test_records: Iterable[Mapping[str, Any]],
    encoder_graph,
    node_mappings: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    records = {
        str(record["compound_identifier"]): dict(record)
        for record in test_records
        if record["disease_identifier"] == DISEASE_IDENTIFIER
    }
    results = {}
    edge_sets = {}
    for canonical_etype in encoder_graph.canonical_etypes:
        if canonical_etype[1] not in EQUIVALENT_TREATMENT_RELATIONS | RESIDUAL_CONTEXT_RELATIONS:
            continue
        source_ids, destination_ids = encoder_graph.edges(etype=canonical_etype, form="uv")
        edge_sets[tuple(canonical_etype)] = set(zip(source_ids.tolist(), destination_ids.tolist()))

    def annotate(row: Mapping[str, str]) -> dict[str, Any]:
        source_type = row["source"].split("::", 1)[0]
        destination_type = row["destination"].split("::", 1)[0]
        canonical_etype = (source_type, row["relation"], destination_type)
        source_id = node_mappings.get(source_type, {}).get(row["source"])
        destination_id = node_mappings.get(destination_type, {}).get(row["destination"])
        present = (
            source_id is not None
            and destination_id is not None
            and (int(source_id), int(destination_id)) in edge_sets.get(canonical_etype, set())
        )
        return {**row, "present_in_corrected_encoder_graph": present}

    for identifier in CANDIDATE_IDENTIFIERS:
        record = records.get(identifier)
        annotated = [annotate(row) for row in relation_matches[identifier]]
        equivalent_raw = [
            row
            for row in annotated
            if row["relation"] in EQUIVALENT_TREATMENT_RELATIONS
            and not (
                row["source"] == identifier
                and row["relation"] == TARGET_RELATION
                and row["destination"] == DISEASE_IDENTIFIER
            )
        ]
        equivalent_present = [
            row
            for row in equivalent_raw
            if row["present_in_corrected_encoder_graph"]
        ]
        residual = [
            row
            for row in annotated
            if row["relation"] in RESIDUAL_CONTEXT_RELATIONS
            and row["present_in_corrected_encoder_graph"]
        ]
        eligible = record is not None and int(record["sampled_rank"]) == 1 and not equivalent_present
        results[identifier] = {
            "name": identities["compounds"][identifier]["name"],
            "held_out_test_record": record,
            "raw_equivalent_treatment_relations": equivalent_raw,
            "encoder_present_equivalent_treatment_relations": equivalent_present,
            "residual_context_relations_in_encoder": residual,
            "eligible": eligible,
            "exclusion_reason": None if eligible else (
                "not a recorded held-out rank-one case" if record is None or int(record["sampled_rank"]) != 1
                else "equivalent treatment relation remains in the corrected encoder graph"
            ),
        }
    selected = sorted(identifier for identifier, result in results.items() if result["eligible"])[:2]
    return {
        "criterion": (
            "Among the four specified bipolar-disorder held-out rank-one cases, exclude any "
            "case with an equivalent treatment relation across same-name disease identifiers or "
            "same-InChIKey DrugBank identifiers, then take the first two compound identifiers "
            "in lexicographic order."
        ),
        "cases": results,
        "selected_compound_identifiers": selected,
    }


def verify_bundle(interface: CorrectedExplanationInterface) -> dict[str, Any]:
    bundle = interface.bundle
    manifest = interface.manifest
    values = {
        "checkpoint_sha256": sha256_file(interface.checkpoint_path),
        "encoder_graph_sha256": graph_hash(bundle["encoder_graph"]),
        "feature_tensors_sha256": tensor_dict_hash(bundle["features"]),
        "node_mapping_sha256": node_mapping_hash(bundle["node_mappings"]),
    }
    expected = {
        key: manifest[key]
        for key in values
    }
    return {
        "actual": values,
        "manifest": expected,
        "all_match": values == expected,
        "selected_epoch": int(bundle["selected_epoch"]),
        "selected_validation_mrr": float(bundle["selected_validation_mrr"]),
        "graph_node_counts": {
            node_type: int(bundle["encoder_graph"].num_nodes(node_type))
            for node_type in bundle["encoder_graph"].ntypes
        },
        "graph_directed_edge_count": int(bundle["encoder_graph"].num_edges()),
        "canonical_edge_type_count": len(bundle["encoder_graph"].canonical_etypes),
    }


def reproduce_predictions(
    interface: CorrectedExplanationInterface,
    selected: Iterable[str],
    test_records: Iterable[Mapping[str, Any]],
    absolute_tolerance: float,
) -> dict[str, Any]:
    bundle = interface.bundle
    model = interface.load_model()
    inverse = _inverse_mappings(bundle["node_mappings"])
    records = {
        (record["compound_identifier"], record["disease_identifier"]): record
        for record in test_records
    }
    with torch.no_grad():
        embeddings = model.encode(bundle["encoder_graph"], bundle["features"])
    output = {}
    for identifier in selected:
        record = records[(identifier, DISEASE_IDENTIFIER)]
        candidates = [int(value) for value in record["candidate_compound_internal_ids"]]
        disease = int(record["disease_internal_id"])
        heads = embeddings["Compound"].reshape(embeddings["Compound"].shape[0], -1)
        tails = embeddings["Disease"].reshape(embeddings["Disease"].shape[0], -1)
        scores = torch.mv(heads[candidates], tails[disease]).detach().cpu().tolist()
        reproduced_score = float(scores[-1])
        reproduced_rank = competition_rank(scores, len(scores) - 1)
        compound = int(record["compound_internal_id"])
        query_pair = (compound, disease)
        forward_src, forward_dst = bundle["encoder_graph"].edges(etype=FORWARD_ETYPE, form="uv")
        reverse_src, reverse_dst = bundle["encoder_graph"].edges(etype=REVERSE_ETYPE, form="uv")
        direct_forward = bool(((forward_src == compound) & (forward_dst == disease)).any().item())
        direct_reverse = bool(((reverse_src == disease) & (reverse_dst == compound)).any().item())
        output[identifier] = {
            "compound_name": inverse["Compound"][compound],
            "query_internal_pair": list(query_pair),
            "recorded_score": float(record["true_pair_score"]),
            "reproduced_score": reproduced_score,
            "absolute_score_difference": abs(reproduced_score - float(record["true_pair_score"])),
            "score_within_tolerance": math.isclose(
                reproduced_score,
                float(record["true_pair_score"]),
                rel_tol=0.0,
                abs_tol=absolute_tolerance,
            ),
            "recorded_rank": int(record["sampled_rank"]),
            "reproduced_rank": int(reproduced_rank),
            "rank_matches": reproduced_rank == int(record["sampled_rank"]),
            "query_forward_edge_count": int(direct_forward),
            "query_reverse_edge_count": int(direct_reverse),
        }
    return output


def saliency_attribution(
    interface: CorrectedExplanationInterface,
    compound_identifier: str,
    top_k: int,
) -> tuple[dict[str, Any], float, float]:
    bundle = interface.bundle
    graph = bundle["encoder_graph"]
    mappings = bundle["node_mappings"]
    compound = int(mappings["Compound"][compound_identifier])
    disease = int(mappings["Disease"][DISEASE_IDENTIFIER])
    if (compound, disease) not in {tuple(value) for value in bundle.get("test_pairs", ())}:
        raise ValueError("requested explanation pair is not in the saved test partition")
    model = interface.load_model()
    features = {
        node_type: value.detach().clone().requires_grad_(True)
        for node_type, value in bundle["features"].items()
    }
    embeddings = model.encode(graph, features)
    score = model.score_pairs(
        embeddings,
        torch.tensor([compound], dtype=torch.int64),
        torch.tensor([disease], dtype=torch.int64),
    )[0]
    score.backward()
    inverse = _inverse_mappings(mappings)
    important_nodes = []
    raw = {}
    for node_type in sorted(EXPLANATION_NODE_TYPES):
        gradient = features[node_type].grad
        if gradient is None:
            continue
        values = gradient.detach().abs().sum(dim=1)
        maximum = float(values.max().item())
        scaled = values / maximum if maximum > 0 else values
        count = min(top_k, int(scaled.numel()))
        scores, indices = torch.topk(scaled, count, largest=True, sorted=True)
        rows = []
        for internal_id, importance in zip(indices.tolist(), scores.tolist()):
            if importance <= 0:
                continue
            identifier = inverse[node_type][int(internal_id)]
            row = {
                "type": node_type,
                "internal_id": int(internal_id),
                "identifier": identifier,
                "importance_score": float(importance),
            }
            rows.append(row)
            important_nodes.append(row)
        raw[node_type] = rows
    score_value = float(score.detach().item())
    return raw, score_value, score_value


def build_evidence(
    compound_identifier: str,
    identities: Mapping[str, Any],
    raw_attribution: Mapping[str, list[Mapping[str, Any]]],
    data_path: Path,
    vocabulary_dir: Path,
    evidence_nodes_per_type: int,
) -> dict[str, Any]:
    names = load_drkg_entity_names(vocabulary_dir)
    names[DISEASE_IDENTIFIER] = identities["disease"]["name"]
    names.update(
        {
            identifier: details["name"]
            for identifier, details in identities["compounds"].items()
        }
    )
    relations = load_drkg_relation_metadata(vocabulary_dir)
    important_nodes = []
    full_important_nodes = []
    for node_type in sorted(raw_attribution):
        enriched_nodes = []
        for node in raw_attribution[node_type]:
            enriched = dict(node)
            enriched["name"] = names.get(enriched["identifier"], enriched["identifier"])
            enriched_nodes.append(enriched)
        full_important_nodes.extend(enriched_nodes)
        important_nodes.extend(enriched_nodes[:evidence_nodes_per_type])
    target = {
        "source": compound_identifier,
        "source_name": identities["compounds"][compound_identifier]["name"],
        "relation": TARGET_RELATION,
        "destination": DISEASE_IDENTIFIER,
        "destination_name": identities["disease"]["name"],
    }
    full_preliminary = {
        "target_prediction": target,
        "important_nodes": full_important_nodes,
        "important_edges": [],
        "attribution_method": "input-feature saliency (absolute gradient summed over 100 features, normalized per node type)",
    }
    selected_identifiers = {node["identifier"] for node in full_important_nodes}
    selected_identifiers.update((compound_identifier, DISEASE_IDENTIFIER))
    metapath_rows = []
    induced_rows = []
    with data_path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3:
                continue
            source, relation, destination = row[:3]
            if source in selected_identifiers and destination in selected_identifiers:
                induced_rows.append((source, relation, destination))
                metapath_rows.append((source, relation, destination))
    metapath_edges = select_notebook_metapath_edges(
        full_preliminary,
        metapath_rows,
        entity_names=names,
        relation_metadata=relations,
    )
    metapath_identifiers = {
        identifier
        for edge in metapath_edges
        for identifier in (edge["source_identifier"], edge["destination_identifier"])
    }
    included = {node["identifier"] for node in important_nodes}
    important_nodes.extend(
        node
        for node in full_important_nodes
        if node["identifier"] in metapath_identifiers and node["identifier"] not in included
    )
    preliminary = dict(full_preliminary)
    preliminary["important_nodes"] = important_nodes
    return attach_induced_subgraph_edges(
        preliminary,
        induced_rows,
        entity_names=names,
        relation_metadata=relations,
        max_edges=40,
        selected_explanatory_edges=metapath_edges,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate corrected Chapter 6 GCN explanations without training.")
    parser.add_argument("--run-dir", type=Path, default=Path("Output/Chapter6Corrected/final_seed0_v2"))
    parser.add_argument("--data-path", type=Path, default=Path("Input/DRKG/drkg.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Output/Chapter6Corrected/final_seed0_v2/corrected_explanations"))
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--evidence-nodes-per-type", type=int, default=20)
    parser.add_argument("--score-absolute-tolerance", type=float, default=1e-4)
    parser.add_argument("--skip-saliency", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.run_dir / "seed_0" / "GCN" / "checkpoint.pt"
    manifest = args.run_dir / "seed_0" / "GCN" / "manifest.json"
    evaluation_path = args.run_dir / "seed_0" / "GCN" / "test_evaluation.json"
    vocabulary_dir = args.data_path.parent
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    interface = CorrectedExplanationInterface(checkpoint, manifest)
    identities, aliases = identity_and_aliases(vocabulary_dir)
    relation_matches = scan_relation_aliases(args.data_path, aliases)
    eligibility = build_eligibility(
        identities,
        relation_matches,
        evaluation["pairs"],
        interface.bundle["encoder_graph"],
        interface.bundle["node_mappings"],
    )
    _write_json(args.output_dir / "biomedical_identities.json", identities)
    _write_json(args.output_dir / "eligibility_and_semantic_leakage.json", eligibility)
    selected = eligibility["selected_compound_identifiers"]
    if len(selected) < 2:
        raise RuntimeError(f"Fewer than two eligible cases remain: {selected}")

    verification = verify_bundle(interface)
    if not verification["all_match"]:
        raise RuntimeError("Checkpoint bundle hashes do not match the saved manifest")
    _write_json(args.output_dir / "training_input_verification.json", verification)
    predictions = reproduce_predictions(
        interface,
        selected,
        evaluation["pairs"],
        args.score_absolute_tolerance,
    )
    _write_json(args.output_dir / "prediction_reproduction.json", predictions)
    if not all(
        value["score_within_tolerance"] and value["rank_matches"]
        and value["query_forward_edge_count"] == 0
        and value["query_reverse_edge_count"] == 0
        for value in predictions.values()
    ):
        raise RuntimeError("Prediction or query-edge verification failed")

    for compound_identifier in selected:
        case_dir = args.output_dir / compound_identifier.rsplit("::", 1)[-1]
        raw_path = case_dir / "saliency_nodes.json"
        if args.skip_saliency:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            before = predictions[compound_identifier]["reproduced_score"]
            after = before
        else:
            raw, before, after = saliency_attribution(interface, compound_identifier, args.top_k)
            _write_json(raw_path, raw)
        evidence = build_evidence(
            compound_identifier,
            identities,
            raw,
            args.data_path,
            vocabulary_dir,
            args.evidence_nodes_per_type,
        )
        evidence["score_before_attribution"] = before
        evidence["score_during_attribution"] = after
        evidence["query_edge_absent_in_encoder_graph"] = True
        evidence["query_reverse_edge_absent_in_encoder_graph"] = True
        _write_json(case_dir / "explanatory_subgraph.json", evidence)
        plot_explanation_evidence(evidence, case_dir / "explanatory_subgraph.png", max_edges=16, seed=0)
        (case_dir / "llm_explanation_prompt.txt").write_text(
            build_explanation_prompt(evidence) + "\n",
            encoding="utf-8",
        )
        _write_json(
            case_dir / "llm_input_manifest.json",
            {
                "prompt_path": str(case_dir / "llm_explanation_prompt.txt"),
                "prompt_sha256": sha256_file(case_dir / "llm_explanation_prompt.txt"),
                "llm_called": False,
                "llm_output_generated": False,
            },
        )

    artifact_manifest = {}
    for path in sorted(args.output_dir.rglob("*")):
        if path.is_file():
            artifact_manifest[str(path.relative_to(args.output_dir)).replace("\\", "/")] = sha256_file(path)
    _write_json(args.output_dir / "ARTIFACT_SHA256.json", artifact_manifest)
    print(json.dumps({"selected": selected, "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
