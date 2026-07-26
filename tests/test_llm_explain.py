import json
import unittest

from src.llm_explain import (
    _openrouter_compatible_schema,
    _validate_judgement,
    attach_induced_subgraph_edges,
    DryRunClient,
    evidence_from_imp_node_dict,
    JUDGE_SCHEMA,
    JUDGE_SCORE_RUBRIC,
    build_explanation_prompt,
    build_judge_prompt,
    rejudge_result,
    select_notebook_metapath_edges,
)


EXPECTED_SCORE_FIELDS = {
    "overall_score",
    "faithfulness_score",
    "clarity_score",
    "caution_score",
    "evidence_coverage_score",
    "relevance_score",
}


class JudgeRubricTests(unittest.TestCase):
    def test_all_score_fields_are_required_and_bounded(self):
        schema = JUDGE_SCHEMA["schema"]
        properties = schema["properties"]

        self.assertTrue(EXPECTED_SCORE_FIELDS.issubset(schema["required"]))
        for field in EXPECTED_SCORE_FIELDS:
            self.assertEqual(properties[field]["type"], "integer")
            self.assertEqual(properties[field]["minimum"], 1)
            self.assertEqual(properties[field]["maximum"], 5)

    def test_every_criterion_has_complete_anchors_in_schema(self):
        properties = JUDGE_SCHEMA["schema"]["properties"]

        self.assertEqual(EXPECTED_SCORE_FIELDS, set(JUDGE_SCORE_RUBRIC))
        for field, criterion in JUDGE_SCORE_RUBRIC.items():
            self.assertEqual(set(criterion["anchors"]), {1, 2, 3, 4, 5})
            for score, anchor in criterion["anchors"].items():
                self.assertIn(f"{score}: {anchor}", properties[field]["description"])

    def test_judge_prompt_contains_rubric_and_penalties(self):
        prompt = build_judge_prompt(
            {
                "target_prediction": {
                    "source": "Compound::1",
                    "destination": "Disease::1",
                }
            },
            "Example explanation.",
        )

        for criterion in JUDGE_SCORE_RUBRIC.values():
            self.assertIn(criterion["label"], prompt)
            for score, anchor in criterion["anchors"].items():
                self.assertIn(f"{score}: {anchor}", prompt)
        self.assertIn("omitted high-importance evidence", prompt)
        self.assertIn("irrelevant content", prompt)

    def test_legacy_additional_kg_edges_are_excluded_from_prompts(self):
        evidence = {
            "explanatory_edges": [{"relation": "selected"}],
            "additional_kg_edges": [{"relation": "supplementary"}],
        }

        explanation_prompt = build_explanation_prompt(evidence)
        judge_prompt = build_judge_prompt(evidence, "Example explanation.")

        self.assertIn("selected", explanation_prompt)
        self.assertIn("selected", judge_prompt)
        self.assertNotIn("additional_kg_edges", explanation_prompt)
        self.assertNotIn("additional_kg_edges", judge_prompt)
        self.assertNotIn("supplementary", explanation_prompt)
        self.assertNotIn("supplementary", judge_prompt)

    def test_explanation_prompt_requires_narrative_prose(self):
        prompt = build_explanation_prompt({"target_prediction": {}})

        self.assertIn("one or two prose paragraphs", prompt)
        self.assertIn("120–180 words", prompt)
        self.assertIn("Do not use headings, bullet points, numbered lists", prompt)
        self.assertIn("symbolic arrow notation", prompt)
        self.assertIn("contextual metapaths involving other compounds", prompt)

    def test_dry_run_judgement_matches_strict_schema_fields(self):
        client = DryRunClient()
        judgement = json.loads(client.complete("", "", response_schema=JUDGE_SCHEMA))

        self.assertEqual(
            EXPECTED_SCORE_FIELDS, EXPECTED_SCORE_FIELDS.intersection(judgement)
        )
        self.assertEqual(set(JUDGE_SCHEMA["schema"]["required"]), set(judgement))

    def test_rejudge_preserves_saved_explanation_and_evidence(self):
        existing = {
            "explanation": "Original Luna explanation.",
            "judgement": {"overall_score": 1},
            "evidence": {"target_prediction": {"source_name": "Drug"}},
            "explainer_model": "gpt-5.6-luna",
            "judge_model": "gpt-5.6-terra",
        }
        judge = DryRunClient("anthropic/claude-sonnet-5")

        updated = rejudge_result(existing, judge)

        self.assertEqual(updated.explanation, existing["explanation"])
        self.assertEqual(updated.evidence, existing["evidence"])
        self.assertEqual(updated.explainer_model, "gpt-5.6-luna")
        self.assertEqual(updated.judge_model, "anthropic/claude-sonnet-5")
        self.assertNotEqual(updated.judgement, existing["judgement"])

    def test_openrouter_schema_removes_unsupported_numeric_bounds(self):
        schema = _openrouter_compatible_schema(JUDGE_SCHEMA["schema"])

        for field in EXPECTED_SCORE_FIELDS:
            self.assertNotIn("minimum", schema["properties"][field])
            self.assertNotIn("maximum", schema["properties"][field])
            self.assertEqual(schema["properties"][field]["type"], "integer")

    def test_local_judgement_validation_rejects_out_of_range_score(self):
        judgement = json.loads(DryRunClient().complete("", "", JUDGE_SCHEMA))
        judgement["faithfulness_score"] = 6

        with self.assertRaisesRegex(ValueError, "faithfulness_score"):
            _validate_judgement(judgement)


class VocabularyEnrichedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.node_mapping = {
            "Compound": {"Compound::DB00656": 7},
            "Disease": {"Disease::MESH:D000544": 3},
            "Gene": {"Gene::3356": 9},
        }
        self.entity_names = {
            "Compound::DB00656": "Trazodone",
            "Disease::MESH:D000544": "Alzheimer Disease",
            "Gene::3356": "HTR2A",
        }
        self.target = {
            "source": "Compound::DB00656",
            "relation": "DRUGBANK::treats::Compound:Disease",
            "destination": "Disease::MESH:D000544",
        }

    def test_internal_ids_are_resolved_before_prompting(self):
        evidence = evidence_from_imp_node_dict(
            {
                "Compound": [7],
                "Compound_score": [1.0],
                "Disease": [3],
                "Disease_score": [1.0],
                "Gene": [9],
                "Gene_score": [0.8],
            },
            target_prediction=self.target,
            node_mapping=self.node_mapping,
            entity_names=self.entity_names,
        )

        self.assertEqual(evidence["target_prediction"]["source_name"], "Trazodone")
        self.assertEqual(
            evidence["target_prediction"]["destination_name"], "Alzheimer Disease"
        )
        gene = next(
            node for node in evidence["important_nodes"] if node["type"] == "Gene"
        )
        self.assertEqual(gene["identifier"], "Gene::3356")
        self.assertEqual(gene["name"], "HTR2A")

    def test_induced_edges_exclude_target_and_prioritize_connecting_path(self):
        evidence = evidence_from_imp_node_dict(
            {
                "Compound": [7],
                "Compound_score": [1.0],
                "Disease": [3],
                "Disease_score": [1.0],
                "Gene": [9],
                "Gene_score": [0.8],
            },
            target_prediction=self.target,
            node_mapping=self.node_mapping,
            entity_names=self.entity_names,
        )
        rows = [
            (
                "Compound::DB00656",
                "DRUGBANK::treats::Compound:Disease",
                "Disease::MESH:D000544",
            ),
            (
                "Compound::DB00656",
                "DRUGBANK::target::Compound:Gene",
                "Gene::3356",
            ),
            (
                "Disease::MESH:D000544",
                "Hetionet::DaG::Disease:Gene",
                "Gene::3356",
            ),
        ]
        relations = {
            "DRUGBANK::target::Compound:Gene": {
                "name": "target",
                "description": "The compound interacts with the gene.",
                "source": "DRUGBANK",
            },
            "Hetionet::DaG::Disease:Gene": {
                "name": "association",
                "description": "The disease is associated with the gene.",
                "source": "Hetionet",
            },
        }

        enriched = attach_induced_subgraph_edges(
            evidence,
            rows,
            entity_names=self.entity_names,
            relation_metadata=relations,
        )

        self.assertEqual(len(enriched["important_edges"]), 2)
        self.assertTrue(
            all(edge["connects_target_path"] for edge in enriched["important_edges"])
        )
        self.assertNotIn(
            "DRUGBANK::treats::Compound:Disease",
            {edge["relation"] for edge in enriched["important_edges"]},
        )
        self.assertEqual(
            enriched["important_edges"][0]["source_name"],
            "Trazodone",
        )
        self.assertIn(
            "DRUGBANK::target::Compound:Gene",
            enriched["relation_glossary"],
        )

    def test_additional_kg_edges_are_excluded_from_evidence(self):
        evidence = {
            "target_prediction": self.target,
            "important_nodes": [
                {
                    "identifier": "Gene::1",
                    "name": "GENE1",
                    "importance_score": 0.9,
                },
                {
                    "identifier": "Gene::2",
                    "name": "GENE2",
                    "importance_score": 0.8,
                },
            ],
            "important_edges": [],
        }
        rows = [
            ("Compound::DB00656", "targets", "Gene::1"),
            ("Disease::MESH:D000544", "associates", "Gene::1"),
            ("Compound::DB00656", "targets", "Gene::2"),
            ("Disease::MESH:D000544", "associates", "Gene::2"),
            ("Gene::1", "interacts", "Gene::2"),
        ]

        enriched = attach_induced_subgraph_edges(evidence, rows)

        self.assertEqual(len(enriched["explanatory_edges"]), 4)
        self.assertNotIn("additional_kg_edges", enriched)
        self.assertNotIn(
            "interacts",
            {edge["relation"] for edge in enriched["important_edges"]},
        )

    def test_notebook_metapath_requires_binding_association_and_pathway(self):
        identifiers = (
            "Compound::DB00656",
            "Disease::MESH:D000544",
            "Gene::1",
            "Gene::2",
            "Pathway::1",
        )
        evidence = {
            "important_nodes": [
                {
                    "identifier": identifier,
                    "name": identifier,
                    "importance_score": 1.0 - index * 0.1,
                }
                for index, identifier in enumerate(identifiers)
            ]
        }
        rows = [
            (
                "Compound::DB00656",
                "Hetionet::CbG::Compound:Gene",
                "Gene::1",
            ),
            (
                "Disease::MESH:D000544",
                "Hetionet::DaG::Disease:Gene",
                "Gene::1",
            ),
            ("Gene::1", "Hetionet::GpPW::Gene:Pathway", "Pathway::1"),
            (
                "Compound::DB00656",
                "Hetionet::CbG::Compound:Gene",
                "Gene::2",
            ),
            (
                "Disease::MESH:D000544",
                "Hetionet::DaG::Disease:Gene",
                "Gene::2",
            ),
        ]
        relations = {
            "Hetionet::CbG::Compound:Gene": {"name": "binding"},
            "Hetionet::DaG::Disease:Gene": {"name": "association"},
            "Hetionet::GpPW::Gene:Pathway": {"name": "participation"},
        }

        selected = select_notebook_metapath_edges(
            evidence,
            rows,
            relation_metadata=relations,
        )

        self.assertEqual(
            [edge["relation_name"] for edge in selected],
            ["binding", "association", "participation"],
        )
        self.assertEqual(
            {edge["metapath_gene"] for edge in selected},
            {"Gene::1"},
        )
        self.assertTrue(
            any(edge["destination_identifier"] == "Pathway::1" for edge in selected)
        )


if __name__ == "__main__":
    unittest.main()
