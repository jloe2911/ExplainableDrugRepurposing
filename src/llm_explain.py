import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


NOTEBOOK_METAPATH_RELATIONS = {
    "DGIDB::BINDER::Gene:Compound",
    "Hetionet::CbG::Compound:Gene",
    "Hetionet::DaG::Disease:Gene",
    "Hetionet::GpPW::Gene:Pathway",
}
NOTEBOOK_METAPATH_TYPES = ("binding", "association", "participation")


DEFAULT_EXPLAINER_SYSTEM_PROMPT = (
    "You explain drug repurposing predictions from graph neural network evidence. "
    "Use clear, cautious biomedical language. Do not claim clinical efficacy. "
    "Separate what the graph suggests from what would need external validation."
)

DEFAULT_JUDGE_SYSTEM_PROMPT = (
    "You are a rigorous evaluator of biomedical graph explanations. "
    "Judge whether the explanation is faithful to the supplied graph evidence, "
    "clear to a biomedical reader, appropriately cautious, comprehensive, relevant, "
    "and useful. Apply the supplied scoring rubric literally and score each criterion "
    "independently."
)


JUDGE_SCORE_RUBRIC = {
    "overall_score": {
        "label": "Overall quality",
        "anchors": {
            1: "Unusable: fundamentally misleading, unclear, or disconnected from the evidence.",
            2: "Weak: major problems substantially limit trust or usefulness.",
            3: "Adequate: broadly useful but has noticeable omissions, ambiguity, or overstatement.",
            4: "Strong: accurate and useful with only minor shortcomings.",
            5: "Excellent: fully grounded, clear, cautious, comprehensive, and focused.",
        },
    },
    "faithfulness_score": {
        "label": "Faithfulness to graph evidence",
        "anchors": {
            1: "Contradicts the graph evidence or invents central claims.",
            2: "Contains several unsupported claims or materially misrepresents the evidence.",
            3: "Mostly grounded but includes some overreach or imprecise evidence attribution.",
            4: "Grounded in the supplied evidence with only a minor imprecision or inference.",
            5: "Every material claim is traceable to the supplied evidence, with no unsupported inference.",
        },
    },
    "clarity_score": {
        "label": "Clarity",
        "anchors": {
            1: "Incomprehensible or seriously misleading in structure or wording.",
            2: "Difficult to follow because of poor structure, ambiguity, or unexplained jargon.",
            3: "Understandable overall but uneven, wordy, or occasionally ambiguous.",
            4: "Clear and well organized with only minor wording or structure issues.",
            5: "Concise, logically organized, and readily understandable to a biomedical reader.",
        },
    },
    "caution_score": {
        "label": "Biomedical caution",
        "anchors": {
            1: "Claims causality or clinical efficacy and gives no meaningful uncertainty statement.",
            2: "Uses overconfident language and gives inadequate limitations or validation needs.",
            3: "Includes a generic caveat but does not clearly delimit the model-based claim.",
            4: "States uncertainty and external validation needs, with only a minor omission.",
            5: "Clearly separates graph-model evidence from biomedical and clinical evidence and states specific limitations and validation needs.",
        },
    },
    "evidence_coverage_score": {
        "label": "Evidence coverage",
        "anchors": {
            1: "Omits the target prediction and nearly all supplied supporting evidence.",
            2: "Identifies the target but mentions little specific evidence or misses the strongest evidence.",
            3: "Covers some key nodes, edges, or paths but leaves important supplied evidence unexplained.",
            4: "Covers the target and most of the strongest relevant nodes, edges, or paths.",
            5: "Accurately covers the target and prioritizes all strongest relevant supplied evidence without implying that every graph item must be listed.",
        },
    },
    "relevance_score": {
        "label": "Relevance and focus",
        "anchors": {
            1: "Mostly off-topic or unrelated to the target prediction.",
            2: "Contains substantial irrelevant or generic material that obscures the explanation.",
            3: "Mostly relevant but includes generic discussion or weak links to the target.",
            4: "Focused on the target and evidence with only minor irrelevant material.",
            5: "Every material statement helps connect the supplied evidence to the target prediction.",
        },
    },
}


def _score_description(score_name: str) -> str:
    criterion = JUDGE_SCORE_RUBRIC[score_name]
    anchors = " ".join(
        f"{score}: {description}" for score, description in criterion["anchors"].items()
    )
    return f"{criterion['label']}. {anchors}"


def format_judge_rubric() -> str:
    sections = []
    for criterion in JUDGE_SCORE_RUBRIC.values():
        anchors = "\n".join(
            f"  {score}: {description}"
            for score, description in criterion["anchors"].items()
        )
        sections.append(f"{criterion['label']}:\n{anchors}")
    return "\n\n".join(sections)


JUDGE_SCHEMA = {
    "type": "json_schema",
    "name": "llm_explanation_judgement",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "overall_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("overall_score"),
            },
            "faithfulness_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("faithfulness_score"),
            },
            "clarity_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("clarity_score"),
            },
            "caution_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("caution_score"),
            },
            "evidence_coverage_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("evidence_coverage_score"),
            },
            "relevance_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": _score_description("relevance_score"),
            },
            "verdict": {"type": "string"},
            "strengths": {
                "type": "array",
                "items": {"type": "string"},
            },
            "weaknesses": {
                "type": "array",
                "items": {"type": "string"},
            },
            "revision_suggestions": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "overall_score",
            "faithfulness_score",
            "clarity_score",
            "caution_score",
            "evidence_coverage_score",
            "relevance_score",
            "verdict",
            "strengths",
            "weaknesses",
            "revision_suggestions",
        ],
    },
}


@dataclass
class LLMExplanationResult:
    explanation: str
    judgement: Dict[str, Any]
    evidence: Dict[str, Any]
    explainer_model: str
    judge_model: str


class OpenAIResponsesClient:
    """Small wrapper around the OpenAI Responses API."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        try:
            from openai import AuthenticationError, OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI Python package is required. Install project dependencies "
                "with `python -m pip install -r requirements.txt`."
            ) from exc

        self.model = model
        self.authentication_error = AuthenticationError
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if response_schema is not None:
            kwargs["text"] = {"format": dict(response_schema)}

        try:
            response = self.client.responses.create(**kwargs)
        except self.authentication_error as exc:
            raise RuntimeError(
                "OpenAI rejected OPENAI_API_KEY. Replace it in .env with an active "
                "API key, then rerun the LLM stage. Use --dry-run to validate the "
                "workflow without an API call."
            ) from exc
        return response.output_text


class OpenRouterChatClient:
    """OpenRouter client using its OpenAI-compatible Chat Completions API."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        try:
            from openai import APIStatusError, AuthenticationError, OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI Python package is required. Install project dependencies "
                "with `python -m pip install -r requirements.txt`."
            ) from exc

        self.model = model
        self.api_status_error = APIStatusError
        self.authentication_error = AuthenticationError
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "extra_body": {
                "provider": {
                    "zdr": True,
                    "data_collection": "deny",
                    "require_parameters": response_schema is not None,
                }
            },
        }
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema["name"],
                    "strict": response_schema.get("strict", True),
                    "schema": _openrouter_compatible_schema(response_schema["schema"]),
                },
            }

        try:
            response = self.client.chat.completions.create(**kwargs)
        except self.authentication_error as exc:
            raise RuntimeError(
                "OpenRouter rejected OPENROUTER_API_KEY. Replace it in .env with an "
                "active key, then rerun the judge-only stage."
            ) from exc
        except self.api_status_error as exc:
            raise RuntimeError(
                f"OpenRouter judge request failed with HTTP {exc.status_code}: "
                f"{exc.message}"
            ) from exc
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenRouter returned an empty judge response.")
        return content


def _openrouter_compatible_schema(value: Any) -> Any:
    """Remove numeric bounds unsupported by Anthropic structured outputs."""
    if isinstance(value, Mapping):
        return {
            key: _openrouter_compatible_schema(item)
            for key, item in value.items()
            if key not in {"minimum", "maximum"}
        }
    if isinstance(value, list):
        return [_openrouter_compatible_schema(item) for item in value]
    return value


class DryRunClient:
    """Deterministic client for testing prompt construction without API calls."""

    def __init__(self, model: str = "dry-run"):
        self.model = model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> str:
        if response_schema is not None:
            return json.dumps(
                {
                    "overall_score": 3,
                    "faithfulness_score": 3,
                    "clarity_score": 3,
                    "caution_score": 3,
                    "evidence_coverage_score": 3,
                    "relevance_score": 3,
                    "verdict": "Dry run only: no LLM judge was called.",
                    "strengths": ["Prompt and evidence were assembled successfully."],
                    "weaknesses": ["No real model evaluation was performed."],
                    "revision_suggestions": [
                        "Run without --dry-run to call the judge model."
                    ],
                },
                indent=2,
            )

        evidence = _extract_json_after_label(user_prompt, "Graph evidence:")
        target = (
            evidence.get("target_prediction", {}) if isinstance(evidence, dict) else {}
        )
        source = target.get("source", "the candidate compound")
        destination = target.get("destination", "the disease")
        relation = target.get("relation", "associated_with")
        return (
            f"The graph explanation suggests support for the relation `{relation}` "
            f"between {source} and {destination}. "
            "The supplied important nodes and edges are the evidence used by the GNN, "
            "so this should be read as a model-based hypothesis rather than clinical proof."
        )


def load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def save_result(result: LLMExplanationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "explanation": result.explanation,
                "judgement": result.judgement,
                "evidence": result.evidence,
                "explainer_model": result.explainer_model,
                "judge_model": result.judge_model,
            },
            file,
            indent=2,
        )


def rejudge_result(
    existing_result: Mapping[str, Any],
    judge_client: Any,
    judge_system_prompt: str = DEFAULT_JUDGE_SYSTEM_PROMPT,
) -> LLMExplanationResult:
    """Re-evaluate a saved explanation without regenerating its text or evidence."""
    explanation = str(existing_result["explanation"])
    evidence = dict(existing_result["evidence"])
    judgement = json.loads(
        judge_client.complete(
            judge_system_prompt,
            build_judge_prompt(evidence, explanation),
            response_schema=JUDGE_SCHEMA,
        )
    )
    _validate_judgement(judgement)
    return LLMExplanationResult(
        explanation=explanation,
        judgement=judgement,
        evidence=evidence,
        explainer_model=str(existing_result["explainer_model"]),
        judge_model=judge_client.model,
    )


def _validate_judgement(judgement: Mapping[str, Any]) -> None:
    for field in JUDGE_SCORE_RUBRIC:
        score = judgement.get(field)
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise ValueError(
                f"Judge returned invalid {field}: expected an integer from 1 to 5."
            )


def evidence_from_imp_node_dict(
    imp_node_dict: Mapping[str, Any],
    target_prediction: Optional[Mapping[str, Any]] = None,
    max_nodes_per_type: int = 20,
    node_mapping: Optional[Mapping[str, Mapping[str, int]]] = None,
    entity_names: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    from src.vocabulary import enrich_target_prediction

    inverse_node_dict = _invert_node_dict(node_mapping or {})
    names = entity_names or {}
    nodes: List[Dict[str, Any]] = []
    for key, value in imp_node_dict.items():
        if key.endswith("_score") or key.endswith("_scores"):
            continue
        if not isinstance(value, list):
            continue
        scores = imp_node_dict.get(
            f"{key}_score", imp_node_dict.get(f"{key}_scores", [])
        )
        for idx, node_id in enumerate(value[:max_nodes_per_type]):
            score = scores[idx] if idx < len(scores) else None
            identifier = _node_label(key, node_id, inverse_node_dict)
            node = {
                "type": key,
                "internal_id": node_id,
                "identifier": identifier,
                "importance_score": score,
            }
            if identifier in names:
                node["name"] = names[identifier]
            nodes.append(node)

    return {
        "target_prediction": enrich_target_prediction(target_prediction or {}, names),
        "important_nodes": nodes,
        "important_edges": [],
        "notes": [
            "Node importance scores are model attributions. Human-readable names come "
            "from the local DRKG vocabularies; unresolved entities retain their canonical "
            "DRKG identifiers."
        ],
    }


def select_notebook_metapath_edges(
    evidence: Mapping[str, Any],
    graph_rows: Iterable[Any],
    entity_names: Optional[Mapping[str, str]] = None,
    relation_metadata: Optional[Mapping[str, Mapping[str, str]]] = None,
    max_genes: int = 3,
) -> List[Dict[str, Any]]:
    """Reproduce the metapath selection used by ``PlotSubgraph.ipynb``.

    Eligible genes have an attributed compound-binding edge, disease-association
    edge, and pathway-participation edge. Genes are ranked by node attribution;
    for each of the top genes, the highest endpoint-score edge of every relation
    class is retained.
    """
    names = entity_names or {}
    relations = relation_metadata or {}
    node_scores = {
        str(node.get("identifier")): float(node.get("importance_score") or 0.0)
        for node in evidence.get("important_nodes", [])
        if node.get("identifier") is not None
    }
    selected = set(node_scores)

    candidates = []
    seen = set()
    for row in graph_rows:
        if isinstance(row, Mapping):
            source = row.get(0, row.get("source"))
            relation = row.get(1, row.get("relation"))
            destination = row.get(2, row.get("destination"))
        else:
            source, relation, destination = row[:3]
        if source is None or relation is None or destination is None:
            continue
        source, relation, destination = str(source), str(relation), str(destination)
        edge_key = (source, relation, destination)
        if (
            relation not in NOTEBOOK_METAPATH_RELATIONS
            or source not in selected
            or destination not in selected
            or edge_key in seen
        ):
            continue
        seen.add(edge_key)
        relation_info = relations.get(relation, {})
        interaction_type = relation_info.get("name") or relation
        candidates.append(
            {
                "source_identifier": source,
                "source_name": names.get(source, source),
                "relation": relation,
                "relation_name": interaction_type,
                "destination_identifier": destination,
                "destination_name": names.get(destination, destination),
                "endpoint_importance_score": (
                    node_scores.get(source, 0.0) + node_scores.get(destination, 0.0)
                )
                / 2.0,
                "connects_target_path": interaction_type in NOTEBOOK_METAPATH_TYPES,
                "target_incident": False,
            }
        )

    binding_genes = {
        edge["destination_identifier"]
        for edge in candidates
        if edge["relation_name"] == "binding"
    }
    association_genes = {
        edge["destination_identifier"]
        for edge in candidates
        if edge["relation_name"] == "association"
    }
    participation_genes = {
        edge["source_identifier"]
        for edge in candidates
        if edge["relation_name"] == "participation"
    }
    eligible_genes = binding_genes & association_genes & participation_genes
    ranked_genes = sorted(
        eligible_genes,
        key=lambda gene: (-node_scores.get(gene, 0.0), gene),
    )[:max_genes]

    selected_edges = []
    for rank, gene in enumerate(ranked_genes, start=1):
        for interaction_type in NOTEBOOK_METAPATH_TYPES:
            matching = [
                edge
                for edge in candidates
                if edge["relation_name"] == interaction_type
                and gene
                in {
                    edge["source_identifier"],
                    edge["destination_identifier"],
                }
            ]
            if not matching:
                continue
            matching.sort(
                key=lambda edge: (
                    -edge["endpoint_importance_score"],
                    edge["source_identifier"],
                    edge["relation"],
                    edge["destination_identifier"],
                )
            )
            chosen = dict(matching[0])
            chosen["metapath_gene"] = gene
            chosen["metapath_gene_rank"] = rank
            selected_edges.append(chosen)
    return selected_edges


def attach_induced_subgraph_edges(
    evidence: Mapping[str, Any],
    graph_rows: Iterable[Any],
    entity_names: Optional[Mapping[str, str]] = None,
    relation_metadata: Optional[Mapping[str, Mapping[str, str]]] = None,
    max_edges: int = 100,
    selected_explanatory_edges: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Attach selected explanatory DRKG edges among the influential nodes.

    The edges reproduce the configured explanatory-subgraph selection and are not
    themselves edge attributions. Other KG edges induced by the displayed nodes are
    deliberately excluded, as is the target prediction edge.
    """
    names = entity_names or {}
    relations = relation_metadata or {}
    enriched = dict(evidence)
    enriched["target_prediction"] = dict(evidence.get("target_prediction", {}))
    enriched["important_nodes"] = [
        dict(node) for node in evidence.get("important_nodes", [])
    ]

    node_scores = {
        str(node.get("identifier")): float(node.get("importance_score") or 0.0)
        for node in enriched["important_nodes"]
        if node.get("identifier") is not None
    }
    target = enriched["target_prediction"]
    target_source = target.get("source")
    target_relation = target.get("relation")
    target_destination = target.get("destination")
    selected = set(node_scores)
    selected.update(
        identifier for identifier in (target_source, target_destination) if identifier
    )

    candidates = []
    seen = set()
    for row in graph_rows:
        if isinstance(row, Mapping):
            source = row.get(0, row.get("source"))
            relation = row.get(1, row.get("relation"))
            destination = row.get(2, row.get("destination"))
        else:
            source, relation, destination = row[:3]
        if source is None or relation is None or destination is None:
            continue
        source, relation, destination = str(source), str(relation), str(destination)
        edge_key = (source, relation, destination)
        if source not in selected or destination not in selected or edge_key in seen:
            continue
        if edge_key == (target_source, target_relation, target_destination):
            continue
        seen.add(edge_key)

        endpoint_score = (
            node_scores.get(source, 0.0) + node_scores.get(destination, 0.0)
        ) / 2.0
        relation_info = relations.get(relation, {})
        edge = {
            "source_identifier": source,
            "source_name": names.get(source, source),
            "relation": relation,
            "relation_name": relation_info.get("name") or relation,
            "destination_identifier": destination,
            "destination_name": names.get(destination, destination),
            "endpoint_importance_score": endpoint_score,
        }
        candidates.append(edge)

    source_neighbors = set()
    destination_neighbors = set()
    for edge in candidates:
        source = edge["source_identifier"]
        destination = edge["destination_identifier"]
        if source == target_source:
            source_neighbors.add(destination)
        if destination == target_source:
            source_neighbors.add(source)
        if source == target_destination:
            destination_neighbors.add(destination)
        if destination == target_destination:
            destination_neighbors.add(source)
    bridge_nodes = source_neighbors & destination_neighbors
    for edge in candidates:
        endpoints = {edge["source_identifier"], edge["destination_identifier"]}
        edge["connects_target_path"] = bool(
            endpoints & bridge_nodes
            and (target_source in endpoints or target_destination in endpoints)
        )
        edge["target_incident"] = bool(
            target_source in endpoints or target_destination in endpoints
        )

    candidates.sort(
        key=lambda edge: (
            not edge["connects_target_path"],
            not edge["target_incident"],
            -edge["endpoint_importance_score"],
            edge["source_identifier"],
            edge["relation"],
            edge["destination_identifier"],
        )
    )
    if selected_explanatory_edges is None:
        resolved_explanatory_edges = [
            edge for edge in candidates if edge["connects_target_path"]
        ]
    else:
        candidate_by_key = {
            (
                edge["source_identifier"],
                edge["relation"],
                edge["destination_identifier"],
            ): edge
            for edge in candidates
        }
        resolved_explanatory_edges = []
        for selected_edge in selected_explanatory_edges:
            edge_key = (
                str(selected_edge["source_identifier"]),
                str(selected_edge["relation"]),
                str(selected_edge["destination_identifier"]),
            )
            candidate = candidate_by_key.get(edge_key)
            if candidate is None:
                continue
            resolved = dict(candidate)
            for field in ("metapath_gene", "metapath_gene_rank"):
                if field in selected_edge:
                    resolved[field] = selected_edge[field]
            resolved_explanatory_edges.append(resolved)

    selected_edges = resolved_explanatory_edges[:max_edges]
    enriched["important_edges"] = selected_edges
    enriched["explanatory_edges"] = selected_edges
    enriched.pop("additional_kg_edges", None)
    selected_relations = {edge["relation"] for edge in selected_edges}
    enriched["relation_glossary"] = {
        relation: dict(relations[relation])
        for relation in sorted(selected_relations)
        if relation in relations
    }
    notes = list(evidence.get("notes", []))
    notes.append(
        "Explanatory edges reproduce the original PlotSubgraph notebook logic: the "
        "top attributed eligible genes contribute their highest-ranked compound "
        "binding, disease association, and pathway participation edges. They are "
        "ranked using attributed endpoints but are not edge-attribution scores. "
        "Other KG relations and the target prediction edge are excluded."
    )
    enriched["notes"] = notes
    return enriched


def evidence_from_subgraph_json(subgraph: Mapping[str, Any]) -> Dict[str, Any]:
    evidence = dict(subgraph)
    evidence.setdefault("target_prediction", {})
    evidence.setdefault("important_nodes", [])
    evidence.setdefault("important_edges", [])
    return evidence


def evidence_from_dgl_subgraph(
    g: Any,
    target_etype: Optional[Any] = None,
    target_source: Optional[Any] = None,
    target_destination: Optional[Any] = None,
    node_dict: Optional[Mapping[str, Mapping[str, int]]] = None,
    node_scores: Optional[Mapping[str, List[float]]] = None,
    edge_scores: Optional[Mapping[str, List[float]]] = None,
    max_edges: int = 200,
) -> Dict[str, Any]:
    """Serialize a DGL heterograph into the evidence format used by the LLM prompts."""

    inverse_node_dict = _invert_node_dict(node_dict or {})
    important_nodes: List[Dict[str, Any]] = []
    for ntype in g.ntypes:
        node_ids = _tensor_to_list(g.nodes(ntype))
        scores = (node_scores or {}).get(ntype, [])
        for idx, node_id in enumerate(node_ids):
            important_nodes.append(
                {
                    "type": ntype,
                    "id": node_id,
                    "label": _node_label(ntype, node_id, inverse_node_dict),
                    "importance_score": scores[idx] if idx < len(scores) else None,
                }
            )

    important_edges: List[Dict[str, Any]] = []
    for canonical_etype in g.canonical_etypes:
        src_type, relation, dst_type = canonical_etype
        src_ids, dst_ids = g.edges(etype=canonical_etype, form="uv")
        src_ids = _tensor_to_list(src_ids)
        dst_ids = _tensor_to_list(dst_ids)
        scores = (edge_scores or {}).get(relation, [])
        for idx, (src_id, dst_id) in enumerate(zip(src_ids, dst_ids)):
            if len(important_edges) >= max_edges:
                break
            important_edges.append(
                {
                    "source_type": src_type,
                    "source_id": src_id,
                    "source_label": _node_label(src_type, src_id, inverse_node_dict),
                    "relation": relation,
                    "destination_type": dst_type,
                    "destination_id": dst_id,
                    "destination_label": _node_label(
                        dst_type, dst_id, inverse_node_dict
                    ),
                    "importance_score": scores[idx] if idx < len(scores) else None,
                }
            )

    return {
        "target_prediction": _target_prediction_dict(
            target_etype,
            target_source,
            target_destination,
            inverse_node_dict,
        ),
        "important_nodes": important_nodes,
        "important_edges": important_edges,
    }


def build_explanation_prompt(evidence: Mapping[str, Any]) -> str:
    prompt_evidence = {
        key: value for key, value in evidence.items() if key != "additional_kg_edges"
    }
    return (
        "Write a cohesive, manuscript-ready explanation of this drug repurposing "
        "prediction in one or two prose paragraphs of approximately 120–180 words. "
        "Do not use headings, bullet points, numbered lists, standalone path "
        "statements, or symbolic arrow notation. Express every graph path in complete "
        "sentences. Use the supplied human-readable entity and relation names, "
        "mention the candidate drug and disease, and describe only explicit edges or "
        "paths present in the evidence. Clearly distinguish evidence connected to the "
        "candidate drug and target disease from contextual metapaths involving other "
        "compounds or diseases. Prioritize the strongest attributed nodes and their "
        "relational context. Never infer the meaning of an unresolved identifier or "
        "treat endpoint-ranked edges as edge attributions. End with a clear "
        "uncertainty and external-validation statement.\n\n"
        "Graph evidence:\n"
        f"{json.dumps(prompt_evidence, indent=2, sort_keys=True)}"
    )


def build_judge_prompt(evidence: Mapping[str, Any], explanation: str) -> str:
    prompt_evidence = {
        key: value for key, value in evidence.items() if key != "additional_kg_edges"
    }
    return (
        "Evaluate the explanation against the graph evidence. Penalize unsupported "
        "biomedical claims, missing uncertainty, vague references to evidence, omitted "
        "high-importance evidence, and irrelevant content. Score each criterion "
        "independently using the complete rubric below. Do not raise one score merely "
        "because another criterion scored well.\n\n"
        "Scoring rubric:\n"
        f"{format_judge_rubric()}\n\n"
        "Graph evidence:\n"
        f"{json.dumps(prompt_evidence, indent=2, sort_keys=True)}\n\n"
        "Explanation to judge:\n"
        f"{explanation}"
    )


def explain_and_judge(
    evidence: Mapping[str, Any],
    explainer_client: Any,
    judge_client: Any,
    explainer_system_prompt: str = DEFAULT_EXPLAINER_SYSTEM_PROMPT,
    judge_system_prompt: str = DEFAULT_JUDGE_SYSTEM_PROMPT,
) -> LLMExplanationResult:
    explanation = explainer_client.complete(
        explainer_system_prompt,
        build_explanation_prompt(evidence),
    )
    judgement_text = judge_client.complete(
        judge_system_prompt,
        build_judge_prompt(evidence, explanation),
        response_schema=JUDGE_SCHEMA,
    )
    judgement = json.loads(judgement_text)
    return LLMExplanationResult(
        explanation=explanation,
        judgement=judgement,
        evidence=dict(evidence),
        explainer_model=explainer_client.model,
        judge_model=judge_client.model,
    )


def _extract_json_after_label(text: str, label: str) -> Dict[str, Any]:
    marker = text.find(label)
    if marker == -1:
        return {}
    payload = text[marker + len(label) :].strip()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return {}


def _invert_node_dict(
    node_dict: Mapping[str, Mapping[str, int]],
) -> Dict[str, Dict[int, str]]:
    return {
        ntype: {node_id: node_label for node_label, node_id in mapping.items()}
        for ntype, mapping in node_dict.items()
    }


def _node_label(
    ntype: str,
    node_id: Any,
    inverse_node_dict: Mapping[str, Mapping[int, str]],
) -> str:
    try:
        node_id = int(node_id)
    except (TypeError, ValueError):
        pass
    return inverse_node_dict.get(ntype, {}).get(node_id, str(node_id))


def _target_prediction_dict(
    target_etype: Optional[Any],
    target_source: Optional[Any],
    target_destination: Optional[Any],
    inverse_node_dict: Mapping[str, Mapping[int, str]],
) -> Dict[str, Any]:
    if target_etype is None:
        return {}
    source_type, relation, destination_type = target_etype
    return {
        "source_type": source_type,
        "source_id": target_source,
        "source": _node_label(source_type, target_source, inverse_node_dict),
        "relation": relation,
        "destination_type": destination_type,
        "destination_id": target_destination,
        "destination": _node_label(
            destination_type, target_destination, inverse_node_dict
        ),
    }


def _tensor_to_list(value: Any) -> List[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def format_target_prediction(target: Optional[str]) -> Dict[str, str]:
    if not target:
        return {}
    parts = [part.strip() for part in target.split("|")]
    if len(parts) != 3:
        raise ValueError(
            'Target must be formatted as "source|relation|destination", for example '
            '"DrugBank::DB00001|treats|Disease::MESH:D000544".'
        )
    return {"source": parts[0], "relation": parts[1], "destination": parts[2]}


def keep_top_items(
    items: Iterable[Mapping[str, Any]], limit: int
) -> List[Dict[str, Any]]:
    return [dict(item) for item in list(items)[:limit]]
