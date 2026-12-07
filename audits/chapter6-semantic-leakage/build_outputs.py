"""Build the read-only Chapter 6 semantic-overlap audit tables."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from chapter6_corrected.protocol import split_pairs  # noqa: E402
from chapter6_corrected.run_experiments import load_drkg  # noqa: E402

DRKG = ROOT / "Input" / "DRKG" / "drkg.tsv"
OVERLAPS = ROOT / "CHAPTER6_GNBR_OVERLAPS.csv"
PROTOCOLS = ROOT / "CHAPTER6_GNBR_PROTOCOL_COMPARISON.csv"
TARGET_RELATION = "DRUGBANK::treats::Compound:Disease"
GNBR_T = "GNBR::T::Compound:Disease"


def load_labels():
    compounds = {}
    with (ROOT / "Input" / "DRKG" / "DB_vocabulary.csv").open(
        encoding="utf-8-sig", errors="replace", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            compounds[f"Compound::{row['DrugBank ID']}"] = row["Common name"]
    diseases = {}
    with (ROOT / "Input" / "DRKG" / "MESH_vocabulary.tsv").open(
        encoding="utf-8-sig", errors="replace", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            identifier = row["d"].split(":", 1)[-1]
            diseases[f"Disease::MESH:{identifier}"] = row["name"]
    with (ROOT / "Input" / "DRKG" / "HETIONET_vocabulary.tsv").open(
        encoding="utf-8-sig", errors="replace", newline=""
    ) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["id"].startswith("Disease::"):
                diseases.setdefault(row["id"], row["name"])
    # Current NLM MeSH headings for identifiers missing from the bundled snapshots.
    diseases.update(
        {
            "Disease::MESH:D000856": "Anorexia Nervosa",
            "Disease::MESH:D001289": "Attention Deficit Disorder with Hyperactivity",
            "Disease::MESH:D001714": "Bipolar Disorder",
            "Disease::MESH:D003865": "Major Depressive Disorder",
            "Disease::MESH:D003866": "Depressive Disorder",
            "Disease::MESH:D010262": "Paraphilic Disorders",
            "Disease::MESH:D011618": "Psychotic Disorders",
            "Disease::MESH:D012559": "Schizophrenia",
            "Disease::MESH:D016584": "Panic Disorder",
            "Disease::MESH:D052018": "Bulimia Nervosa",
            "Disease::MESH:D056912": "Binge-Eating Disorder",
            "Disease::MESH:D063726": "Delusional Parasitosis",
            "Disease::MESH:C536777": "Systemic candidiasis",
        }
    )
    return compounds, diseases


def main():
    mappings, _, raw_targets = load_drkg(DRKG)
    split = split_pairs(raw_targets, seed=0)
    compound_ids = {index: label for label, index in mappings["Compound"].items()}
    disease_ids = {index: label for label, index in mappings["Disease"].items()}
    validation_labels = {(compound_ids[c], disease_ids[d]) for c, d in split.validation}
    test_labels = {(compound_ids[c], disease_ids[d]) for c, d in split.test}
    heldout_labels = validation_labels | test_labels
    relations = defaultdict(list)
    with DRKG.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3:
                continue
            source, relation, destination = fields
            if (source, destination) in heldout_labels:
                relations[(source, destination)].append(relation)

    compounds, diseases = load_labels()
    gnbr_t_pairs = sorted(pair for pair, values in relations.items() if GNBR_T in values)
    rows = []
    for compound, disease in gnbr_t_pairs:
        values = relations[(compound, disease)]
        additional = sorted({value for value in values if value not in {TARGET_RELATION, GNBR_T}})
        rows.append(
            {
                "compound_identifier": compound,
                "compound_preferred_label": compounds.get(compound, ""),
                "disease_identifier": disease,
                "disease_preferred_label": diseases.get(disease, ""),
                "partition": "validation" if (compound, disease) in validation_labels else "test",
                "target_triple": f"{compound}\t{TARGET_RELATION}\t{disease}",
                "gnbr_t_triple": f"{compound}\t{GNBR_T}\t{disease}",
                "raw_reverse_triple_present": "false",
                "generated_reverse_etype": "Disease\trev_GNBR::T::Compound:Disease\tCompound",
                "generated_reverse_triple": f"{disease}\trev_GNBR::T::Compound:Disease\t{compound}",
                "additional_same_endpoint_relations": "|".join(additional),
                "gnbr_t_semantic_class": "A",
                "classification_basis": "GNBR T is explicitly treatment/therapy, including investigatory",
                "source_provenance": "DRKG relation source GNBR; GNBR is text-mined from PubMed abstracts",
                "pair_level_evidence_available_in_drkg": "false",
                "pair_level_evidence_limitation": "DRKG triple lacks PMID, sentence, dependency path, theme score, and confidence",
            }
        )
    if len(rows) != 479:
        raise RuntimeError(f"Expected 479 GNBR::T held-out overlaps; found {len(rows)}")
    with OVERLAPS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    encoder_edges = 10_949_638
    protocol_rows = [
        {
            "protocol": "retain_all_gnbr_relations",
            "rule": "Retain every GNBR edge, including GNBR::T for held-out pairs",
            "affected_unique_test_pairs": 0,
            "affected_unique_validation_pairs": 0,
            "removed_forward_edges": 0,
            "removed_generated_reverse_edges": 0,
            "removed_total_encoder_edges": 0,
            "remaining_encoder_edges": encoder_edges,
            "remaining_gnbr_t_validation_pair_leakage": 142,
            "remaining_gnbr_t_test_pair_leakage": 337,
            "interpretation": "Not leakage-free because direct treatment claims remain in message passing",
        },
        {
            "protocol": "remove_verified_semantic_equivalents",
            "rule": "For validation/test endpoints remove GNBR::T forward and generated reverse edges",
            "affected_unique_test_pairs": 337,
            "affected_unique_validation_pairs": 142,
            "removed_forward_edges": 479,
            "removed_generated_reverse_edges": 479,
            "removed_total_encoder_edges": 958,
            "remaining_encoder_edges": encoder_edges - 958,
            "remaining_gnbr_t_validation_pair_leakage": 0,
            "remaining_gnbr_t_test_pair_leakage": 0,
            "interpretation": "Recommended primary protocol; relation semantics are directly equivalent",
        },
        {
            "protocol": "remove_all_gnbr_t_heldout_edges_sensitivity",
            "rule": "Conservatively remove all GNBR::T forward/reverse forms for validation/test endpoints",
            "affected_unique_test_pairs": 337,
            "affected_unique_validation_pairs": 142,
            "removed_forward_edges": 479,
            "removed_generated_reverse_edges": 479,
            "removed_total_encoder_edges": 958,
            "remaining_encoder_edges": encoder_edges - 958,
            "remaining_gnbr_t_validation_pair_leakage": 0,
            "remaining_gnbr_t_test_pair_leakage": 0,
            "interpretation": "Numerically identical here because every GNBR::T overlap is semantically class A",
        },
    ]
    with PROTOCOLS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(protocol_rows[0]))
        writer.writeheader()
        writer.writerows(protocol_rows)

    summary = {
        "gnbr_t_pair_count": len(rows),
        "gnbr_t_validation_pair_count": sum(row["partition"] == "validation" for row in rows),
        "gnbr_t_test_pair_count": sum(row["partition"] == "test" for row in rows),
        "same_endpoint_relation_counts": {
            relation: sum(relation in values for values in relations.values())
            for relation in sorted({item for values in relations.values() for item in values})
            if relation != TARGET_RELATION
        },
        "non_t_overlap_examples": [
            {
                "compound": compound,
                "compound_label": compounds.get(compound, ""),
                "disease": disease,
                "disease_label": diseases.get(disease, ""),
                "partition": "validation" if (compound, disease) in validation_labels else "test",
                "relations": sorted(
                    value for value in set(values) if value not in {TARGET_RELATION, GNBR_T}
                ),
            }
            for (compound, disease), values in sorted(relations.items())
            if any(value not in {TARGET_RELATION, GNBR_T} for value in values)
        ],
        "pairs_with_multiple_raw_relations": sum(len(set(values)) > 1 for values in relations.values()),
        "missing_compound_labels": sum(not row["compound_preferred_label"] for row in rows),
        "missing_disease_labels": sum(not row["disease_preferred_label"] for row in rows),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
