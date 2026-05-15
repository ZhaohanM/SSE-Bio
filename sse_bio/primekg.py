from __future__ import annotations

"""
Utilities for converting PrimeKG edges into SSE-Bio triplets.

PrimeKG distributes a unified KG edge table where the left/right nodes are usually
stored as x_* and y_* columns. SSE-Bio uses a lighter `KnowledgeTriplet` format at
runtime, but keeps the original PrimeKG node/relation metadata in `metadata`.
"""

import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from .models import KnowledgeTriplet

PRIMEKG_ROW_KEYS = {
    "x_name",
    "x_type",
    "y_name",
    "y_type",
}


def _normalize_relation(value: str) -> str:
    value = (value or "").strip()
    value = re.sub(r"\s+", "_", value)
    value = value.replace("/", "_")
    return value.lower()


def is_primekg_row(raw: Dict[str, str]) -> bool:
    return PRIMEKG_ROW_KEYS.issubset(set(raw.keys()))


def primekg_row_to_triplet(raw: Dict[str, str]) -> KnowledgeTriplet:
    """
    Convert one PrimeKG row into a runtime triplet.

    We prefer `display_relation` because it is closer to the semantic label that
    human prompts and BioHopR relation names expect. The original raw relation is
    still kept in metadata.
    """

    head = raw.get("x_name") or raw.get("x_id")
    tail = raw.get("y_name") or raw.get("y_id")
    relation = raw.get("display_relation") or raw.get("relation")
    if not head or not tail or not relation:
        raise ValueError(f"PrimeKG row is missing x/y/relation fields: {raw}")

    metadata = {
        "head_id": raw.get("x_id"),
        "head_index": raw.get("x_index"),
        "head_type": raw.get("x_type"),
        "head_source": raw.get("x_source"),
        "head_aliases": raw.get("x_aliases") or raw.get("x_synonyms") or raw.get("x_alias"),
        "tail_id": raw.get("y_id"),
        "tail_index": raw.get("y_index"),
        "tail_type": raw.get("y_type"),
        "tail_source": raw.get("y_source"),
        "tail_aliases": raw.get("y_aliases") or raw.get("y_synonyms") or raw.get("y_alias"),
        "relation_raw": raw.get("relation"),
        "display_relation": raw.get("display_relation") or raw.get("relation"),
    }
    return KnowledgeTriplet(
        head=str(head).strip(),
        relation=_normalize_relation(str(relation)),
        tail=str(tail).strip(),
        source="PrimeKG",
        source_id=raw.get("id") or raw.get("edge_id") or raw.get("x_index"),
        metadata={key: value for key, value in metadata.items() if value not in (None, "")},
    )


def iter_primekg_triplets(
    csv_path: Path,
    *,
    allowed_types: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> Iterator[KnowledgeTriplet]:
    """
    Stream triplets from a raw PrimeKG `kg.csv` file.

    `allowed_types` filters rows by node type. When provided, both endpoints must
    belong to the allowed type set. This is useful for BioHopR-style subsets where
    we mainly care about disease/drug/protein/phenotype relations.
    """

    allowed = {item.strip().lower() for item in allowed_types or [] if item.strip()}
    emitted = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            if allowed:
                x_type = str(raw.get("x_type", "")).strip().lower()
                y_type = str(raw.get("y_type", "")).strip().lower()
                if x_type not in allowed or y_type not in allowed:
                    continue
            yield primekg_row_to_triplet(raw)
            emitted += 1
            if limit is not None and emitted >= limit:
                break


def export_primekg_triplets(
    csv_path: Path,
    output_path: Path,
    *,
    allowed_types: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> int:
    """Convert a raw PrimeKG CSV file into SSE-Bio JSONL triplets."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w", encoding="utf-8") as handle:
        for triplet in iter_primekg_triplets(csv_path, allowed_types=allowed_types, limit=limit):
            handle.write(json.dumps(triplet.model_dump(), ensure_ascii=False) + "\n")
            count += 1
    return count


def default_primekg_allowed_types() -> List[str]:
    """Default biomedical node types most relevant to BioHopR experiments."""

    return [
        "disease",
        "drug",
        "phenotype",
        "effect/phenotype",
        "gene/protein",
        "protein",
        "gene",
    ]
