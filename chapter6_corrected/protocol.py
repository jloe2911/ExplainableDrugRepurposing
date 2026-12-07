from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch

FORWARD_ETYPE = (
    "Compound",
    "DRUGBANK::treats::Compound:Disease",
    "Disease",
)
REVERSE_ETYPE = (
    "Disease",
    "rev_DRUGBANK::treats::Compound:Disease",
    "Compound",
)
PROTOCOL_ID = "chapter6_corrected_v2_semantic_exclusion"
PRIMARY_CONFIGURATION = "primary_gnbr_t_and_equivalent_treatment_exclusion"
SENSITIVITY_CONFIGURATION = "sensitivity_plus_gnbr_c_exclusion"
GNBR_T_ETYPE = ("Compound", "GNBR::T::Compound:Disease", "Disease")
GNBR_C_ETYPE = ("Compound", "GNBR::C::Compound:Disease", "Disease")
HETIONET_CTD_ETYPE = ("Compound", "Hetionet::CtD::Compound:Disease", "Disease")


def reverse_etype(etype: tuple[str, str, str]) -> tuple[str, str, str]:
    return (etype[2], f"rev_{etype[1]}", etype[0])


EQUIVALENT_TREATMENT_ETYPES = (GNBR_T_ETYPE, HETIONET_CTD_ETYPE)
SEMANTIC_EXCLUSION_POLICY = {
    "scope": "validation_and_test_canonical_endpoint_pairs_only",
    "primary_equivalent_predicates": [list(value) for value in EQUIVALENT_TREATMENT_ETYPES],
    "remove_forward_and_generated_reverse": True,
    "retain_training_and_unrelated_edges": True,
    "retained_predicates": ["GNBR::Sa", "GNBR::J", "GNBR::C"],
    "sensitivity_additional_predicates": [list(GNBR_C_ETYPE)],
}
Pair = tuple[int, int]


def canonical_pairs(pairs: Iterable[Sequence[int]]) -> tuple[Pair, ...]:
    """Return sorted, unique Compound->Disease endpoint pairs."""
    return tuple(sorted({(int(pair[0]), int(pair[1])) for pair in pairs}))


def pair_hash(pairs: Iterable[Sequence[int]]) -> str:
    digest = hashlib.sha256()
    for compound, disease in canonical_pairs(pairs):
        digest.update(compound.to_bytes(8, "little", signed=True))
        digest.update(disease.to_bytes(8, "little", signed=True))
    return digest.hexdigest()


@dataclass(frozen=True)
class PairSplit:
    train: tuple[Pair, ...]
    validation: tuple[Pair, ...]
    test: tuple[Pair, ...]
    seed: int
    train_pool_fraction: float
    validation_fraction_of_pool: float

    def assert_valid(self) -> None:
        partitions = {"train": self.train, "validation": self.validation, "test": self.test}
        sets = {name: set(values) for name, values in partitions.items()}
        for name, values in partitions.items():
            if len(values) != len(sets[name]):
                raise AssertionError(f"duplicate canonical pair in {name}")
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = sets[left] & sets[right]
            if overlap:
                raise AssertionError(f"pair overlap between {left} and {right}: {sorted(overlap)[:5]}")

    @property
    def hashes(self) -> dict[str, str]:
        return {name: pair_hash(getattr(self, name)) for name in ("train", "validation", "test")}


def split_pairs(
    pairs: Iterable[Sequence[int]],
    seed: int,
    train_pool_fraction: float = 0.8,
    validation_fraction_of_pool: float = 0.1,
) -> PairSplit:
    """Deduplicate before a deterministic 80/20 pool/test and pool train/validation split."""
    if not 0.0 < train_pool_fraction < 1.0:
        raise ValueError("train_pool_fraction must be between zero and one")
    if not 0.0 < validation_fraction_of_pool < 1.0:
        raise ValueError("validation_fraction_of_pool must be between zero and one")
    unique = list(canonical_pairs(pairs))
    rng = random.Random(seed)
    rng.shuffle(unique)
    pool_count = int(len(unique) * train_pool_fraction)
    pool, test = unique[:pool_count], unique[pool_count:]
    validation_count = max(1, int(len(pool) * validation_fraction_of_pool)) if pool else 0
    validation, train = pool[:validation_count], pool[validation_count:]
    result = PairSplit(
        train=tuple(sorted(train)), validation=tuple(sorted(validation)), test=tuple(sorted(test)),
        seed=seed, train_pool_fraction=train_pool_fraction,
        validation_fraction_of_pool=validation_fraction_of_pool,
    )
    result.assert_valid()
    return result


def assert_encoder_graph_leakage_free(graph, split: PairSplit) -> None:
    """Fail on forward or reverse validation/test target endpoints in an encoder graph."""
    forward_src, forward_dst = graph.edges(etype=FORWARD_ETYPE, form="uv")
    reverse_src, reverse_dst = graph.edges(etype=REVERSE_ETYPE, form="uv")
    forward = set(zip(forward_src.tolist(), forward_dst.tolist()))
    reverse = set(zip(reverse_dst.tolist(), reverse_src.tolist()))
    expected = set(split.train)
    if forward != expected:
        raise AssertionError("training encoder forward target pairs do not exactly match training split")
    if reverse != expected:
        raise AssertionError("training encoder reverse target pairs do not exactly match training split")
    heldout = set(split.validation) | set(split.test)
    if forward & heldout:
        raise AssertionError("held-out forward target leakage")
    if reverse & heldout:
        raise AssertionError("held-out reverse target leakage")


def canonical_relation_pairs(graph, etype: tuple[str, str, str], reverse: bool = False) -> set[Pair]:
    """Return Compound->Disease pairs for a canonical forward or reverse edge type."""
    if etype not in graph.canonical_etypes:
        return set()
    src, dst = graph.edges(etype=etype, form="uv")
    return set(zip(dst.tolist(), src.tolist())) if reverse else set(zip(src.tolist(), dst.tolist()))


def semantic_leakage_counts(graph, split: PairSplit) -> dict[str, dict[str, int]]:
    counts = {}
    partitions = {"validation": set(split.validation), "test": set(split.test)}
    for etype in EQUIVALENT_TREATMENT_ETYPES:
        forward = canonical_relation_pairs(graph, etype)
        reverse = canonical_relation_pairs(graph, reverse_etype(etype), reverse=True)
        counts[etype[1]] = {
            f"{partition}_{direction}": len(values & pairs)
            for partition, pairs in partitions.items()
            for direction, values in (("forward", forward), ("reverse", reverse))
        }
    return counts


def assert_semantic_leakage_free(graph, split: PairSplit) -> None:
    """Fail if any explicitly equivalent treatment predicate exposes held-out endpoints."""
    counts = semantic_leakage_counts(graph, split)
    leaked = {relation: values for relation, values in counts.items() if any(values.values())}
    if leaked:
        raise AssertionError(f"held-out semantic treatment leakage: {leaked}")


def initialize_features(num_nodes: Mapping[str, int], dimension: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {ntype: torch.randn((num_nodes[ntype], dimension), generator=generator) for ntype in sorted(num_nodes)}


def tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def tensor_dict_hash(values: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(values):
        digest.update(key.encode())
        digest.update(tensor_hash(values[key]).encode())
    return digest.hexdigest()


def graph_hash(graph) -> str:
    digest = hashlib.sha256()
    for ntype in sorted(graph.ntypes):
        digest.update(ntype.encode())
        digest.update(int(graph.num_nodes(ntype)).to_bytes(8, "little", signed=False))
    for etype in sorted(graph.canonical_etypes):
        digest.update(repr(tuple(etype)).encode())
        src, dst = graph.edges(etype=etype, form="uv")
        for left, right in zip(src.tolist(), dst.tolist()):
            digest.update(int(left).to_bytes(8, "little", signed=True))
            digest.update(int(right).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def node_mapping_hash(mappings: Mapping[str, Mapping[str, int]]) -> str:
    payload = {
        ntype: {label: int(index) for label, index in sorted(values.items())}
        for ntype, values in sorted(mappings.items())
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
