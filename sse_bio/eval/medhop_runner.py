from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..medhop import load_medhop_rows, render_medhop_question
from ..system import SSEBioSystem
from .metrics import answer_precision


async def evaluate_medhop_dataset(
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
    rows = load_medhop_rows(dataset_path, split=split)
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
        question = render_medhop_question(row)
        result = await system.run_task(
            question=question,
            dataset_context={
                "dataset_name": "MedHop",
                "split": split,
                "task_pattern": "MedHop",
                "gold_answers": row.get("gold_answers", []),
            },
            persist_memory_updates=persist_memory_updates,
        )
        predicted_answer = result.get("answer")
        precision = answer_precision(predicted_answer, row.get("gold_answers", []))
        outputs.append(
            {
                "index": global_index,
                "local_index": local_index,
                "split": split,
                "dataset_total": dataset_total,
                "shard_start": shard_start,
                "shard_end": shard_end,
                "question": question,
                "predicted_answer": predicted_answer,
                "gold_answers": row.get("gold_answers", []),
                "precision": precision,
                "correct": precision == 1.0,
                "workspace_path": result.get("workspace_path"),
            }
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return outputs
