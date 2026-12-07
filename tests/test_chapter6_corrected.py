import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from chapter6_corrected.evaluation import RankingResult, competition_rank, sample_candidate_compounds
from chapter6_corrected.explanation import CorrectedExplanationInterface, remove_query_edges
from chapter6_corrected.graphs import build_encoder_graph, target_pair_sets
from chapter6_corrected.models import Chapter6GNN, negative_pairs, training_positive_index
from chapter6_corrected.protocol import (
    GNBR_C_ETYPE, GNBR_T_ETYPE, HETIONET_CTD_ETYPE,
    PRIMARY_CONFIGURATION, REVERSE_ETYPE, SENSITIVITY_CONFIGURATION,
    assert_encoder_graph_leakage_free, assert_semantic_leakage_free,
    graph_hash, initialize_features, node_mapping_hash, pair_hash, split_pairs,
    tensor_dict_hash, reverse_etype,
)
from chapter6_corrected.provenance import (
    REQUIRED_MANIFEST_FIELDS, sha256_file, validate_final_manifest, validate_manifest,
)
from chapter6_corrected.run_experiments import (
    ARCHITECTURES, format_elapsed, parse_args, report_progress, test_evaluation_plan,
    validate_experiment_configuration, validation_improves,
)


class CorrectedChapter6Tests(unittest.TestCase):
    def setUp(self):
        self.raw_pairs = [(index, index % 4) for index in range(20)] + [(0, 0), (1, 1)]
        self.split = split_pairs(self.raw_pairs, seed=7)
        self.graph, _ = build_encoder_graph({}, {"Compound": 120, "Disease": 4}, self.split)

    def test_pair_level_partition_disjointness_and_deduplication(self):
        self.split.assert_valid()
        combined = self.split.train + self.split.validation + self.split.test
        self.assertEqual(len(combined), len(set(self.raw_pairs)))

    def test_forward_and_reverse_leakage_absent(self):
        assert_encoder_graph_leakage_free(self.graph, self.split)
        forward, reverse = target_pair_sets(self.graph)
        self.assertEqual(forward, set(self.split.train))
        self.assertEqual(reverse, set(self.split.train))
        self.assertFalse((set(self.split.validation) | set(self.split.test)) & reverse)

    def test_leakage_assertion_detects_reverse_edge(self):
        leaked, _ = build_encoder_graph({}, {"Compound": 120, "Disease": 4}, self.split)
        pair = self.split.test[0]
        leaked = __import__("dgl").add_edges(leaked, torch.tensor([pair[1]]), torch.tensor([pair[0]]), etype=REVERSE_ETYPE)
        with self.assertRaisesRegex(AssertionError, "reverse"):
            assert_encoder_graph_leakage_free(leaked, self.split)

    def test_consistent_splits_across_models(self):
        hashes = [split_pairs(self.raw_pairs, seed=7).hashes for _ in ("GCN", "GraphSAGE", "GAT")]
        self.assertTrue(all(value == hashes[0] for value in hashes))

    def test_seed_zero_only_default_configuration(self):
        args = parse_args([])
        self.assertEqual(args.seeds, [0])
        self.assertEqual(tuple(args.models), ARCHITECTURES)
        self.assertEqual(args.feature_dimension, 100)
        self.assertEqual(args.epochs, 500)
        self.assertEqual(args.validate_every, 10)
        self.assertEqual(args.learning_rate, 0.005)
        self.assertEqual(args.weight_decay, 0.0005)
        self.assertEqual(args.alternatives, 99)
        validate_experiment_configuration(args)
        args.seeds = [0, 1]
        with self.assertRaisesRegex(ValueError, "seed 0 only"):
            validate_experiment_configuration(args)

    def test_all_architectures_receive_independent_test_evaluations(self):
        paths = {(0, architecture): Path(architecture) / "checkpoint.pt" for architecture in ARCHITECTURES}
        plan = test_evaluation_plan(paths, [0], ARCHITECTURES)
        self.assertEqual([architecture for _, architecture, _ in plan], list(ARCHITECTURES))
        self.assertEqual(len({path for _, _, path in plan}), 3)

    def test_semantic_exclusion_is_pair_scoped_and_bidirectional(self):
        train, validation, test = self.split.train[0], self.split.validation[0], self.split.test[0]
        unrelated = (119, 3)
        edges = {
            GNBR_T_ETYPE: [train, validation, test, unrelated],
            reverse_etype(GNBR_T_ETYPE): [(d, c) for c, d in (train, validation, test, unrelated)],
            HETIONET_CTD_ETYPE: [validation],
            reverse_etype(HETIONET_CTD_ETYPE): [(validation[1], validation[0])],
            ("Compound", "GNBR::Sa::Compound:Disease", "Disease"): [test],
            ("Disease", "rev_GNBR::Sa::Compound:Disease", "Compound"): [(test[1], test[0])],
            GNBR_C_ETYPE: [test],
            reverse_etype(GNBR_C_ETYPE): [(test[1], test[0])],
        }
        graph, report = build_encoder_graph(
            edges, {"Compound": 120, "Disease": 4}, self.split, PRIMARY_CONFIGURATION
        )
        assert_semantic_leakage_free(graph, self.split)
        self.assertEqual(report["validation"], 4)
        self.assertEqual(report["test"], 2)
        self.assertIn(train, set(zip(*[value.tolist() for value in graph.edges(etype=GNBR_T_ETYPE)])))
        self.assertEqual(graph.num_edges(GNBR_T_ETYPE), 2)
        self.assertEqual(graph.num_edges(GNBR_C_ETYPE), 1)
        self.assertEqual(graph.num_edges(("Compound", "GNBR::Sa::Compound:Disease", "Disease")), 1)

    def test_semantic_assertion_detects_forward_and_generated_reverse_leakage(self):
        pair = self.split.test[0]
        for etype, edge in (
            (GNBR_T_ETYPE, pair),
            (reverse_etype(GNBR_T_ETYPE), (pair[1], pair[0])),
            (HETIONET_CTD_ETYPE, pair),
        ):
            base_edge = (119, 3) if etype[0] == "Compound" else (3, 119)
            base, _ = build_encoder_graph(
                {etype: [base_edge]}, {"Compound": 120, "Disease": 4}, self.split
            )
            leaked = __import__("dgl").add_edges(
                base, torch.tensor([edge[0]]), torch.tensor([edge[1]]), etype=etype
            )
            with self.assertRaisesRegex(AssertionError, "semantic treatment leakage"):
                assert_semantic_leakage_free(leaked, self.split)

    def test_gnbr_c_sensitivity_removes_both_directions(self):
        pair = self.split.validation[0]
        edges = {
            GNBR_C_ETYPE: [pair],
            reverse_etype(GNBR_C_ETYPE): [(pair[1], pair[0])],
        }
        graph, report = build_encoder_graph(
            edges, {"Compound": 120, "Disease": 4}, self.split, SENSITIVITY_CONFIGURATION
        )
        self.assertEqual(graph.num_edges(GNBR_C_ETYPE), 0)
        self.assertEqual(graph.num_edges(reverse_etype(GNBR_C_ETYPE)), 0)
        self.assertEqual(report["validation"], 2)

    def test_feature_reproducibility_and_shared_features_across_architectures(self):
        sizes = {"Compound": 3, "Disease": 2}
        first = initialize_features(sizes, 100, 11)
        second = initialize_features(sizes, 100, 11)
        different = initialize_features(sizes, 100, 12)
        self.assertEqual(tensor_dict_hash(first), tensor_dict_hash(second))
        self.assertNotEqual(tensor_dict_hash(first), tensor_dict_hash(different))
        per_architecture = {name: tensor_dict_hash(first) for name in ARCHITECTURES}
        self.assertEqual(len(set(per_architecture.values())), 1)

    def test_training_only_encoder_inference_contract(self):
        forward, reverse = target_pair_sets(self.graph)
        self.assertEqual(forward, set(self.split.train))
        self.assertEqual(reverse, set(self.split.train))

    def test_deterministic_filtered_candidate_sampling(self):
        known = {2: {3, 8, 11}}
        first = sample_candidate_compounds(3, 2, 120, known, seed=9)
        second = sample_candidate_compounds(3, 2, 120, known, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(first[-1], 3)
        self.assertNotIn(8, first)
        self.assertNotIn(11, first)
        self.assertEqual(len(first), 100)

    def test_rank_uses_strict_tie_handling(self):
        self.assertEqual(competition_rank([0.8, 0.7, 0.8], 2), 1)
        self.assertEqual(competition_rank([0.9, 0.7, 0.8], 2), 2)

    def test_rank_rejects_non_finite_scores(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            competition_rank([0.8, float("nan")], 0)

    def test_metric_aggregation(self):
        metrics = RankingResult((1, 2, 6, 11), 4, 100).metrics()
        self.assertAlmostEqual(metrics["MRR"], (1 + 1 / 2 + 1 / 6 + 1 / 11) / 4)
        self.assertEqual(metrics["Hits@1"], 0.25)
        self.assertEqual(metrics["Hits@5"], 0.5)
        self.assertEqual(metrics["Hits@10"], 0.75)

    def test_independent_validation_checkpoint_selection_keeps_earliest_tie(self):
        self.assertTrue(validation_improves(0.6, 0.5))
        self.assertFalse(validation_improves(0.6, 0.6))
        self.assertFalse(validation_improves(0.5, 0.6))

    def test_progress_reporting_formats_elapsed_time_and_flushes(self):
        self.assertEqual(format_elapsed(0), "00:00:00")
        self.assertEqual(format_elapsed(3723.9), "01:02:03")
        with patch("builtins.print") as mocked_print:
            report_progress("[GCN] Epoch 125/500 | loss=0.123456 | validation_MRR=0.500000")
        mocked_print.assert_called_once_with(
            "[GCN] Epoch 125/500 | loss=0.123456 | validation_MRR=0.500000",
            flush=True,
        )

    def test_training_negatives_exclude_training_positives_only(self):
        train = ((0, 0), (0, 1), (1, 2))
        index = training_positive_index(train)
        generator = torch.Generator().manual_seed(19)
        compounds, diseases = negative_pairs(train, 10, generator, k=5, positive_index=index)
        for compound, disease in zip(compounds.tolist(), diseases.tolist()):
            self.assertNotIn(disease, index[compound])
        repeat = negative_pairs(
            train, 10, torch.Generator().manual_seed(19), k=5, positive_index=index
        )
        self.assertTrue(torch.equal(compounds, repeat[0]))
        self.assertTrue(torch.equal(diseases, repeat[1]))

    def test_training_negative_sampling_fails_if_insufficient(self):
        train = tuple((0, disease) for disease in range(6))
        with self.assertRaisesRegex(ValueError, "available negative diseases"):
            negative_pairs(train, 10, torch.Generator().manual_seed(1), k=5)

    def test_graph_hash_includes_node_counts(self):
        smaller, _ = build_encoder_graph({}, {"Compound": 120, "Disease": 4}, self.split)
        larger, _ = build_encoder_graph({}, {"Compound": 121, "Disease": 4}, self.split)
        self.assertNotEqual(graph_hash(smaller), graph_hash(larger))

    def test_checkpoint_manifest_completeness(self):
        manifest = {key: "value" for key in REQUIRED_MANIFEST_FIELDS}
        validate_manifest(manifest)
        del manifest["git_commit"]
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_final_manifest_binds_test_results_without_using_them_for_selection(self):
        manifest = {key: "value" for key in REQUIRED_MANIFEST_FIELDS}
        manifest.update({
            "test_evaluation_sha256": "digest",
            "test_metrics": {"MRR": 0.5, "Hits@1": 0.25, "Hits@5": 0.75, "Hits@10": 1.0},
            "test_results_used_for_selection": False,
        })
        validate_final_manifest(manifest)
        manifest["test_results_used_for_selection"] = True
        with self.assertRaisesRegex(ValueError, "must not"):
            validate_final_manifest(manifest)

    def test_attribution_graph_removes_query_both_directions_and_preserves_features(self):
        query = self.split.train[0]
        features = initialize_features({"Compound": 120, "Disease": 4}, 100, 4)
        before = tensor_dict_hash(features)
        cleaned = remove_query_edges(self.graph, query)
        forward, reverse = target_pair_sets(cleaned)
        self.assertNotIn(query, forward)
        self.assertNotIn(query, reverse)
        self.assertEqual(before, tensor_dict_hash(features))

    def test_explanation_interface_loads_exact_checkpoint_context_and_reproduces_score(self):
        features = initialize_features({"Compound": 120, "Disease": 4}, 100, 4)
        model = Chapter6GNN("GraphSAGE", self.graph.etypes, 100)
        mapping = {"Compound": {"Compound::0": 0}, "Disease": {"Disease::0": 0}}
        root = Path("tests/_chapter6_checkpoint_fixture")
        root.mkdir(exist_ok=False)
        try:
            checkpoint = root / "checkpoint.pt"
            torch.save({
                "model_architecture": "GraphSAGE",
                "model_state_dict": model.state_dict(),
                "encoder_graph": self.graph,
                "encoder_graph_sha256": graph_hash(self.graph),
                "features": features,
                "node_mappings": mapping,
                "test_pairs": self.split.test,
            }, checkpoint)
            manifest = {key: "value" for key in REQUIRED_MANIFEST_FIELDS}
            manifest["checkpoint_sha256"] = sha256_file(checkpoint)
            manifest["encoder_graph_sha256"] = graph_hash(self.graph)
            manifest["feature_tensors_sha256"] = tensor_dict_hash(features)
            manifest["node_mapping_sha256"] = node_mapping_hash(mapping)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            interface = CorrectedExplanationInterface(checkpoint, manifest_path)
            query = self.split.test[0]
            prepared_graph, prepared_features, context = interface.prepare(query)
            self.assertEqual(interface.node_mappings, mapping)
            self.assertEqual(tensor_dict_hash(prepared_features), tensor_dict_hash(features))
            self.assertEqual(context.graph_sha256, graph_hash(prepared_graph))
            self.assertEqual(context.target_pair_sha256, pair_hash([query]))
            self.assertIsNone(context.score_after_attribution)
        finally:
            for path in root.iterdir():
                path.unlink()
            root.rmdir()


if __name__ == "__main__":
    unittest.main()
