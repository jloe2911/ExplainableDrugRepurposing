from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch

from .protocol import Pair


@dataclass(frozen=True)
class RankingResult:
    ranks: tuple[int, ...]
    evaluated_pairs: int
    candidates_per_pair: int
    records: tuple[dict, ...] = ()

    def metrics(self) -> dict[str, float | int]:
        ranks = torch.tensor(self.ranks, dtype=torch.float64)
        return {
            "MRR": float((1.0 / ranks).mean()) if len(ranks) else 0.0,
            "Hits@1": float((ranks <= 1).double().mean()) if len(ranks) else 0.0,
            "Hits@5": float((ranks <= 5).double().mean()) if len(ranks) else 0.0,
            "Hits@10": float((ranks <= 10).double().mean()) if len(ranks) else 0.0,
            "evaluated_positive_pairs": self.evaluated_pairs,
            "candidate_compounds_per_pair": self.candidates_per_pair,
        }


def pair_seed(base_seed: int, pair: Pair) -> int:
    raw = f"{base_seed}:{pair[0]}:{pair[1]}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def sample_candidate_compounds(
    true_compound: int,
    disease: int,
    num_compounds: int,
    known_positives: Mapping[int, set[int]],
    seed: int,
    alternatives: int = 99,
) -> tuple[int, ...]:
    """Sample without replacement, filtering other known positives for the disease."""
    blocked = set(known_positives.get(disease, set())) - {true_compound}
    available = [value for value in range(num_compounds) if value != true_compound and value not in blocked]
    if len(available) < alternatives:
        raise ValueError(f"need {alternatives} filtered alternatives, found {len(available)}")
    rng = random.Random(pair_seed(seed, (true_compound, disease)))
    sampled = rng.sample(available, alternatives)
    return tuple(sampled + [true_compound])


def competition_rank(scores: Sequence[float], true_index: int) -> int:
    """One-based optimistic/strict rank: ties with the true score share its rank."""
    values = torch.tensor(scores, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("ranking scores contain NaN or infinity")
    true_score = float(values[true_index])
    return 1 + sum(float(score) > true_score for score in scores)


def evaluate_sampled_ranking(
    embeddings: Mapping[str, torch.Tensor],
    positive_pairs: Iterable[Pair],
    known_positives: Mapping[int, set[int]],
    seed: int,
    alternatives: int = 99,
    inverse_mappings: Mapping[str, Mapping[int, str]] | None = None,
    architecture: str | None = None,
    checkpoint_identifier: str | None = None,
    experiment_seed: int | None = None,
) -> RankingResult:
    heads = embeddings["Compound"].reshape(embeddings["Compound"].shape[0], -1)
    tails = embeddings["Disease"].reshape(embeddings["Disease"].shape[0], -1)
    ranks, records = [], []
    pairs = tuple(positive_pairs)
    for compound, disease in pairs:
        candidates = sample_candidate_compounds(
            compound, disease, heads.shape[0], known_positives, seed, alternatives
        )
        score_tensor = torch.mv(heads[list(candidates)], tails[disease]).detach().cpu()
        if not torch.isfinite(score_tensor).all():
            raise ValueError(f"non-finite evaluation score for pair {(compound, disease)}")
        scores = score_tensor.tolist()
        rank = competition_rank(scores, len(candidates) - 1)
        ranks.append(rank)
        records.append({
            "compound_identifier": inverse_mappings["Compound"][compound] if inverse_mappings else None,
            "disease_identifier": inverse_mappings["Disease"][disease] if inverse_mappings else None,
            "compound_internal_id": compound,
            "disease_internal_id": disease,
            "true_pair_score": float(scores[-1]),
            "sampled_rank": rank,
            "candidate_count": len(candidates),
            "candidate_compound_internal_ids": list(candidates),
            "candidate_sampling_seed": pair_seed(seed, (compound, disease)),
            "model_architecture": architecture,
            "seed": experiment_seed if experiment_seed is not None else seed,
            "checkpoint_identifier": checkpoint_identifier,
        })
    return RankingResult(tuple(ranks), len(pairs), alternatives + 1, tuple(records))
