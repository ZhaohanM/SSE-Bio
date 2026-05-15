from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from ..hle import load_hle_rows, render_hle_question
from ..system import SSEBioSystem


def _normalize_text(value) -> str:
    if isinstance(value, list):
        value = ", ".join(str(item) for item in value)
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\"'`.,;:!?()\[\]{}]", "", text)
    return text


def _choice_aliases(row: dict) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for choice in row.get("choices", []) or []:
        if not isinstance(choice, dict):
            continue
        label = str(choice.get("label") or choice.get("key") or choice.get("id") or "").strip()
        text = str(choice.get("text") or choice.get("value") or choice.get("content") or "").strip()
        if label and text:
            aliases[_normalize_text(label)] = _normalize_text(text)
            aliases[_normalize_text(text)] = _normalize_text(label)
    return aliases


def _hle_is_correct(predicted_answer, row: dict) -> bool:
    predicted = _normalize_text(predicted_answer)
    gold = _normalize_text(row.get("correct_answer"))
    if not predicted or not gold:
        return False
    if predicted == gold:
        return True

    aliases = _choice_aliases(row)
    return aliases.get(predicted) == gold or aliases.get(gold) == predicted


async def evaluate_hle_dataset(
    system: SSEBioSystem,
    dataset_path: Path,
    output_path: Path,
    *,
    split: str = "test",
    limit: Optional[int] = None,
    start_index: int = 0,
    end_index: int | None = None,
    persist_memory_updates: bool = False,
) -> list[dict]:
    rows = load_hle_rows(dataset_path, split=split, biomedicine_only=True)
    dataset_total = len(rows)
    shard_start = max(0, start_index)
    shard_end = dataset_total if end_index is None else min(dataset_total, end_index)
    rows = rows[shard_start:shard_end]
    if limit is not None:
        rows = rows[:limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[dict] = []
    for local_index, row in enumerate(rows):
        global_index = shard_start + local_index
        question = render_hle_question(row)
        result = await system.run_task(
            question=question,
            dataset_context={
                "dataset_name": "cais/hle",
                "split": split,
                "subject": row.get("subject"),
                "subfield": row.get("subfield"),
                "answer_type": row.get("answer_type"),
                "task_pattern": "HLE:Biomedicine",
            },
            persist_memory_updates=persist_memory_updates,
        )
        predicted_answer = result.get("answer")
        correct = _hle_is_correct(predicted_answer, row)
        outputs.append(
            {
                "index": global_index,
                "local_index": local_index,
                "split": split,
                "dataset_total": dataset_total,
                "shard_start": shard_start,
                "shard_end": shard_end,
                "subject": row.get("subject"),
                "subfield": row.get("subfield"),
                "answer_type": row.get("answer_type"),
                "question": question,
                "predicted_answer": predicted_answer,
                "gold_answer": row.get("correct_answer"),
                "correct": correct,
                "workspace_path": result.get("workspace_path"),
            }
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return outputs
