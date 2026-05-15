from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable, List, Optional

from .dense_retriever import DenseTextIndex
from .logger import logger

from .models import KnowledgeTriplet
from .primekg import is_primekg_row, primekg_row_to_triplet


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


class TripletStore:
    """
    In-memory triplet index used by SSE-Bio retrieval.

    The store can read:
    - a pre-exported SSE-Bio triplet file (`head`, `relation`, `tail`)
    - a raw PrimeKG CSV row (`x_name`, `display_relation`, `y_name`, ...)
    """

    def __init__(self, triplets_path: Path, retrieval_config=None):
        self.triplets_path = triplets_path
        self.retrieval_config = retrieval_config
        self.triplets = self._load_triplets(triplets_path)
        dense_texts = None
        if (
            retrieval_config is not None
            and getattr(retrieval_config, "encoder_name_or_path", None)
            and not getattr(retrieval_config, "triplet_embedding_path", None)
            and len(self.triplets) <= 50000
        ):
            dense_texts = [triplet.search_text() for triplet in self.triplets]
        self._dense_index = DenseTextIndex(
            dense_texts,
            text_count=len(self.triplets),
            backend=getattr(retrieval_config, "backend", "bica_dense"),
            encoder_name_or_path=getattr(retrieval_config, "encoder_name_or_path", None),
            tokenizer_name_or_path=getattr(retrieval_config, "tokenizer_name_or_path", None),
            device=getattr(retrieval_config, "device", "auto"),
            trust_remote_code=getattr(retrieval_config, "trust_remote_code", False),
            max_length=getattr(retrieval_config, "max_length", 256),
            batch_size=getattr(retrieval_config, "batch_size", 64),
            embedding_path=getattr(retrieval_config, "triplet_embedding_path", None),
        )
        logger.info(f"Loaded {len(self.triplets)} KG triplets from {triplets_path}")

    def _load_triplets(self, triplets_path: Path) -> List[KnowledgeTriplet]:
        if not triplets_path.exists():
            raise FileNotFoundError(f"Triplet file not found: {triplets_path}")

        suffix = triplets_path.suffix.lower()
        if suffix == ".jsonl":
            items = []
            with open(triplets_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            return [self._parse_triplet(item) for item in items]

        if suffix == ".json":
            with open(triplets_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict):
                payload = payload.get("triplets", [])
            if not isinstance(payload, list):
                raise ValueError("Triplet JSON must be a list or a dict with a 'triplets' key.")
            return [self._parse_triplet(item) for item in payload]

        if suffix == ".csv":
            with open(triplets_path, "r", encoding="utf-8", newline="") as handle:
                return [self._parse_triplet(row) for row in csv.DictReader(handle)]

        raise ValueError(f"Unsupported triplet format: {triplets_path.suffix}")

    def _parse_triplet(self, raw: dict) -> KnowledgeTriplet:
        if is_primekg_row(raw):
            return primekg_row_to_triplet(raw)

        head = raw.get("head") or raw.get("subject")
        relation = raw.get("relation") or raw.get("predicate")
        tail = raw.get("tail") or raw.get("object")
        if not head or not relation or not tail:
            raise ValueError(f"Invalid triplet row: {raw}")
        metadata = {
            key: value
            for key, value in raw.items()
            if key not in {"head", "subject", "relation", "predicate", "tail", "object", "source", "source_id", "score"}
        }
        nested_metadata = metadata.pop("metadata", None)
        if isinstance(nested_metadata, dict):
            metadata = {**nested_metadata, **metadata}
        return KnowledgeTriplet(
            head=str(head),
            relation=str(relation),
            tail=str(tail),
            source=raw.get("source"),
            source_id=raw.get("source_id"),
            score=float(raw.get("score", 0.0) or 0.0),
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        required_relations: Optional[Iterable[str]] = None,
        required_entity_types: Optional[Iterable[str]] = None,
    ) -> List[KnowledgeTriplet]:
        """
        Retrieve question-specific KG triplets T_t.

        The paper setting uses dense cosine retrieval over linearized triplets
        with schema filtering and duplicate entity-pair removal. This
        implementation prefers a dense BiCA-style retriever when configured and
        falls back to lexical scoring only when the dense retriever or
        precomputed embeddings are unavailable.
        """

        query_tokens = _tokenize(query)
        relation_tokens = {item.lower() for item in (required_relations or []) if item}
        entity_type_tokens = {item.lower() for item in (required_entity_types or []) if item}
        dense_scores = self._dense_index.score(query)
        scored: List[KnowledgeTriplet] = []

        for index, triplet in enumerate(self.triplets):
            if not self._schema_compatible(triplet, relation_tokens, entity_type_tokens):
                continue
            text = triplet.search_text()
            tokens = _tokenize(text)
            lexical_score = len(query_tokens.intersection(tokens))
            if dense_scores is None:
                if lexical_score == 0 and query_tokens:
                    continue
                score = float(lexical_score)
            else:
                score = float(dense_scores[index]) + 1e-3 * float(lexical_score)
            scored.append(triplet.model_copy(update={"score": score}))

        if not scored:
            return []

        scored.sort(key=lambda item: (item.score, len(item.tail)), reverse=True)
        deduplicated: List[KnowledgeTriplet] = []
        seen_pairs: set[tuple[str, str]] = set()
        for triplet in scored:
            pair_key = (triplet.head.strip().lower(), triplet.tail.strip().lower())
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            deduplicated.append(triplet)
            if len(deduplicated) >= top_k:
                break
        return deduplicated

    def _schema_compatible(
        self,
        triplet: KnowledgeTriplet,
        relation_tokens: set[str],
        entity_type_tokens: set[str],
    ) -> bool:
        relation_text = " ".join(
            [
                triplet.relation.lower(),
                str(triplet.metadata.get("display_relation", "")).lower(),
                str(triplet.metadata.get("relation_raw", "")).lower(),
            ]
        )
        head_type = str(triplet.metadata.get("head_type", "")).lower()
        tail_type = str(triplet.metadata.get("tail_type", "")).lower()
        relation_ok = not relation_tokens or any(token in relation_text for token in relation_tokens)
        entity_ok = not entity_type_tokens or bool({head_type, tail_type} & entity_type_tokens)
        if relation_tokens and entity_type_tokens:
            return relation_ok or entity_ok
        return relation_ok and entity_ok
