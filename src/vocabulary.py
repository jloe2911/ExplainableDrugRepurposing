"""Load human-readable DRKG entity and relation labels."""

import csv
import re
from pathlib import Path
from typing import Any, Dict, Mapping


def _read_rows(path: Path, delimiter: str):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="replace", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def _gene_label_quality(label: str) -> tuple:
    """Prefer labels containing a gene symbol, then more descriptive labels."""
    return (
        "symbol:" in label.lower(),
        "taxon:" in label.lower(),
        len(label),
    )


def load_drkg_entity_names(vocabulary_dir: Path) -> Dict[str, str]:
    """Map canonical DRKG identifiers to human-readable entity names."""
    vocabulary_dir = Path(vocabulary_dir)
    names: Dict[str, str] = {}

    for row in _read_rows(vocabulary_dir / "HETIONET_vocabulary.tsv", "\t"):
        identifier = (row.get("id") or "").strip()
        name = (row.get("name") or "").strip()
        if identifier and name:
            names[identifier] = name

    for row in _read_rows(vocabulary_dir / "DB_vocabulary.csv", ","):
        drugbank_id = (row.get("DrugBank ID") or "").strip()
        name = (row.get("Common name") or "").strip()
        if drugbank_id and name:
            names[f"Compound::{drugbank_id}"] = name

    for row in _read_rows(vocabulary_dir / "MESH_vocabulary.tsv", "\t"):
        mesh_id = (row.get("d") or "").strip()
        name = (row.get("name") or "").strip()
        if mesh_id and name:
            mesh_suffix = mesh_id.split(":", 1)[-1].upper()
            names[f"Disease::MESH:{mesh_suffix}"] = name

    for row in _read_rows(vocabulary_dir / "NCBIGENE_vocabulary.tsv", "\t"):
        source = (row.get("ncbi") or "").strip()
        label = (row.get("label") or "").strip()
        match = re.search(r"ncbigene:(\d+)$", source, flags=re.IGNORECASE)
        if not match or not label:
            continue
        identifier = f"Gene::{match.group(1)}"
        existing = names.get(identifier)
        if existing is None or _gene_label_quality(label) > _gene_label_quality(
            existing
        ):
            names[identifier] = label

    return names


def load_drkg_relation_metadata(vocabulary_dir: Path) -> Dict[str, Dict[str, str]]:
    """Load readable relation labels and descriptions from the DRKG glossary."""
    metadata: Dict[str, Dict[str, str]] = {}
    for row in _read_rows(Path(vocabulary_dir) / "relation_glossary.tsv", "\t"):
        relation = (row.get("Relation-name") or "").strip()
        if not relation:
            continue
        metadata[relation] = {
            "name": (row.get("Interaction-type") or "").strip(),
            "description": (row.get("Description") or "").strip(),
            "source": (row.get("Data-source") or "").strip(),
        }
    return metadata


def entity_name(identifier: Any, names: Mapping[str, str]) -> str:
    """Return a readable name when available, otherwise the canonical identifier."""
    identifier = str(identifier)
    return names.get(identifier, identifier)


def short_entity_name(
    identifier: Any, names: Mapping[str, str], limit: int = 36
) -> str:
    """Return a compact entity label suitable for graph plots."""
    identifier = str(identifier)
    name = entity_name(identifier, names)
    symbol = re.search(r"\bsymbol:([^,\)]+)", name, flags=re.IGNORECASE)
    if symbol:
        name = symbol.group(1).strip()
    if len(name) > limit:
        name = f"{name[: limit - 1].rstrip()}…"
    return name


def enrich_target_prediction(
    target_prediction: Mapping[str, Any],
    names: Mapping[str, str],
) -> Dict[str, Any]:
    """Add explicit human-readable source and destination names."""
    target = dict(target_prediction)
    for role in ("source", "destination"):
        identifier = target.get(role)
        if identifier:
            target[f"{role}_name"] = entity_name(identifier, names)
    return target
