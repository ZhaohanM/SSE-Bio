from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List, Optional

import aiofiles
from .dense_retriever import dense_cosine_scores
from .logger import logger

from .models import PriorExperience


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _normalize_cardinality(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    lowered = str(value).strip().lower()
    if not lowered:
        return None
    if lowered in {"single", "single_answer", "one"}:
        return "single"
    if lowered in {"multi", "multiple", "multi_answer", "set"}:
        return "multi"
    return lowered


def _infer_cardinality_from_query(query: str) -> Optional[str]:
    lowered = (query or "").lower()
    if any(token in lowered for token in ["name all", "list all", "all ", "which diseases", "which drugs", "which proteins"]):
        return "multi"
    if any(token in lowered for token in ["name the", "which drug", "which disease", "which protein"]):
        return "single"
    return None


class ExperienceManager:
    def __init__(self, experience_path: Path, retrieval_config=None):
        self.experience_path = experience_path
        self.retrieval_config = retrieval_config
        self.experience_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.experience_path.exists():
            self.experience_path.touch()
        logger.info(f"Experience store initialized at {self.experience_path}")

    async def load_experiences(self) -> List[PriorExperience]:
        """Load the current experience store E' from disk."""

        experiences: List[PriorExperience] = []
        async with aiofiles.open(self.experience_path, mode="r", encoding="utf-8") as handle:
            async for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    experiences.append(PriorExperience(**json.loads(line)))
                except Exception as exc:
                    logger.warning(f"Skipping malformed experience row: {exc}")
        return experiences

    async def ensure_seed_experiences(self, seeds: Iterable[PriorExperience]) -> List[PriorExperience]:
        """
        Ensure that reusable prior-experience templates are present in the store.

        This supports optional seed-template experiments. The latest paper
        setting keeps the persistent template memory empty before BioHopR
        training and does not call this path by default.
        """

        existing = await self.load_experiences()
        merged, pending = self.merge_seed_experiences(existing, seeds)
        if pending:
            await self.save_experiences(pending)
        return merged

    def merge_seed_experiences(
        self,
        existing: List[PriorExperience],
        seeds: Iterable[PriorExperience],
    ) -> tuple[List[PriorExperience], List[PriorExperience]]:
        """Merge seed templates into an in-memory store without writing to disk."""

        merged = list(existing)
        seen = {item.identity_key() for item in merged}
        pending: List[PriorExperience] = []
        for seed in seeds:
            if seed.identity_key() not in seen:
                merged.append(seed)
                pending.append(seed)
                seen.add(seed.identity_key())
        return merged, pending

    async def prepare_experience_store(
        self,
        seeds: Iterable[PriorExperience],
        *,
        persist: bool,
    ) -> List[PriorExperience]:
        """
        Load the working experience store for a run.

        Training-time runs persist missing seed templates, while evaluation-time
        runs keep the merged store in memory only.
        """

        existing = await self.load_experiences()
        if persist:
            return await self.ensure_seed_experiences(seeds)
        merged, _ = self.merge_seed_experiences(existing, seeds)
        return merged

    def _schema_match(self, experience: PriorExperience, task_type: Optional[str], relation_hints: Optional[Iterable[str]]) -> float:
        if task_type and experience.task_pattern.strip().lower() == str(task_type).strip().lower():
            return 1.0

        target_tokens = _tokenize(task_type or "")
        experience_tokens = _tokenize(experience.task_pattern)
        overlap = len(target_tokens & experience_tokens)
        denom = max(1, len(target_tokens | experience_tokens))
        token_score = overlap / denom

        relation_hints = [str(item).lower() for item in (relation_hints or []) if item]
        relation_score = 0.0
        if relation_hints and experience.applicable_relations:
            relation_overlap = sum(
                1
                for hint in relation_hints
                for relation in experience.applicable_relations
                if hint in relation.lower() or relation.lower() in hint
            )
            relation_score = min(1.0, relation_overlap / max(1, len(relation_hints)))

        return max(token_score, relation_score)

    def _cardinality_match(self, experience: PriorExperience, answer_cardinality: Optional[str], query: str) -> float:
        expected = _normalize_cardinality(answer_cardinality) or _infer_cardinality_from_query(query)
        observed = _normalize_cardinality(experience.answer_cardinality)
        if expected is None or observed is None:
            return 0.5
        return 1.0 if expected == observed else 0.0

    def _descriptor_similarity(
        self,
        experiences: List[PriorExperience],
        *,
        task_type: Optional[str],
        query: str,
    ) -> list[float]:
        descriptor = str(task_type or query or "").strip()
        if not descriptor:
            return [0.0] * len(experiences)

        if self.retrieval_config is not None:
            dense_scores = dense_cosine_scores(
                descriptor,
                [experience.task_pattern for experience in experiences],
                backend=self.retrieval_config.backend,
                encoder_name_or_path=self.retrieval_config.encoder_name_or_path,
                tokenizer_name_or_path=self.retrieval_config.tokenizer_name_or_path,
                device=self.retrieval_config.device,
                trust_remote_code=self.retrieval_config.trust_remote_code,
                max_length=self.retrieval_config.max_length,
                batch_size=self.retrieval_config.batch_size,
            )
            if dense_scores is not None:
                return [max(0.0, min(1.0, (score + 1.0) / 2.0)) for score in dense_scores]
            if not self.retrieval_config.fallback_to_lexical:
                return [0.0] * len(experiences)

        descriptor_tokens = _tokenize(descriptor)
        scores: list[float] = []
        for experience in experiences:
            template_tokens = _tokenize(experience.task_pattern)
            overlap = len(descriptor_tokens & template_tokens)
            denom = max(1, len(descriptor_tokens | template_tokens))
            scores.append(overlap / denom)
        return scores

    def _score_experience(
        self,
        experience: PriorExperience,
        *,
        task_type: Optional[str],
        relation_hints: Optional[Iterable[str]],
        answer_cardinality: Optional[str],
        descriptor_similarity: float,
        query: str,
    ) -> float:
        schema_score = self._schema_match(experience, task_type, relation_hints)
        cardinality_score = self._cardinality_match(experience, answer_cardinality, query)
        return 0.60 * descriptor_similarity + 0.25 * schema_score + 0.15 * cardinality_score

    def rank_experiences(
        self,
        experiences: List[PriorExperience],
        query: str,
        k: int = 3,
        *,
        task_type: Optional[str] = None,
        relation_hints: Optional[Iterable[str]] = None,
        answer_cardinality: Optional[str] = None,
    ) -> List[PriorExperience]:
        if not experiences:
            return []

        descriptor_scores = self._descriptor_similarity(
            experiences,
            task_type=task_type,
            query=query,
        )
        scored = []
        for index, experience in enumerate(experiences):
            score = self._score_experience(
                experience,
                query=query,
                task_type=task_type,
                relation_hints=relation_hints,
                answer_cardinality=answer_cardinality,
                descriptor_similarity=descriptor_scores[index],
            )
            if score > 0:
                scored.append((score, experience.model_copy(update={"match_score": score})))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [experience for _, experience in scored[:k]]

    def best_match(
        self,
        experiences: List[PriorExperience],
        *,
        query: str,
        task_type: Optional[str] = None,
        relation_hints: Optional[Iterable[str]] = None,
        answer_cardinality: Optional[str] = None,
    ) -> tuple[Optional[PriorExperience], float]:
        ranked = self.rank_experiences(
            experiences,
            query,
            k=1,
            task_type=task_type,
            relation_hints=relation_hints,
            answer_cardinality=answer_cardinality,
        )
        if not ranked:
            return None, 0.0
        return ranked[0], ranked[0].match_score

    async def retrieve_experiences(self, query: str, k: int = 3) -> List[PriorExperience]:
        experiences = await self.load_experiences()
        return self.rank_experiences(experiences, query, k)

    async def save_experiences(self, experiences: List[PriorExperience]) -> None:
        if not experiences:
            return

        existing = await self.load_experiences()
        seen = {item.identity_key() for item in existing}
        async with aiofiles.open(self.experience_path, mode="a", encoding="utf-8") as handle:
            for experience in experiences:
                key = experience.identity_key()
                if key in seen:
                    continue
                await handle.write(experience.model_dump_json() + "\n")
                seen.add(key)
