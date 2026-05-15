from __future__ import annotations

"""
Persistent store for structured self-evolution memory.

Each record stores an optimized state-graph snapshot plus the bounded atomic operations
that produced it. Successful records are reused as priors; failure records are
reused as structural constraints.
"""

import json
import re
from pathlib import Path
from typing import List

import aiofiles
from .logger import logger

from .models import StructureMemoryRecord


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


class StructureStore:
    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.store_path.exists():
            self.store_path.touch()
        logger.info("structure store initialized at {}", self.store_path)

    async def load_records(self) -> List[StructureMemoryRecord]:
        records: List[StructureMemoryRecord] = []
        async with aiofiles.open(self.store_path, mode="r", encoding="utf-8") as handle:
            async for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(StructureMemoryRecord(**json.loads(line)))
                except Exception as exc:
                    logger.warning("Skipping malformed structure memory row: {}", exc)
        return records

    async def save_records(self, records: List[StructureMemoryRecord]) -> None:
        if not records:
            return
        existing = await self.load_records()
        seen = {record.record_id for record in existing}
        async with aiofiles.open(self.store_path, mode="a", encoding="utf-8") as handle:
            for record in records:
                if record.record_id in seen:
                    continue
                await handle.write(record.model_dump_json() + "\n")
                seen.add(record.record_id)

    async def retrieve_records(self, *, question: str, task_pattern: str, k: int = 3) -> List[StructureMemoryRecord]:
        records = await self.load_records()
        if not records:
            return []
        query_tokens = _tokenize(f"{question} {task_pattern}")
        scored = []
        for record in records:
            haystack = " ".join(
                [
                    record.task_pattern,
                    record.question_signature,
                    record.summary,
                    record.success_tip,
                    record.failure_constraint,
                    " ".join(record.optimized_structure.global_priors),
                    " ".join(record.optimized_structure.global_constraints),
                ]
            )
            score = len(query_tokens.intersection(_tokenize(haystack)))
            if record.task_pattern == task_pattern:
                score += 5
            if score > 0:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:k]]
