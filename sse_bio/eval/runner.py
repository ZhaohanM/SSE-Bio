from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from ..biohopr import load_biohopr_examples
from ..oracles import build_oracle_experiences, build_oracle_triplets
from .metrics import answer_precision
from ..system import SSEBioSystem


def _biohopr_context(example, *, num_hops: int) -> dict:
    answer_cardinality = "multi" if len(example.answer) > 1 else "single"
    if num_hops == 1:
        return {
            "dataset_name": "BioHopR",
            "task_pattern": f"{example.hop1_type}:{example.target_type}",
            "task_type_descriptor": f"{answer_cardinality}:{example.hop1_type}:{example.target_type}",
            "answer_cardinality": answer_cardinality,
            "num_hops": 1,
            "query_entity": example.hop1,
            "query_entity_type": example.hop1_type,
            "target_type": example.target_type,
            "relation_hop1": example.relation_hop1,
            "answer": example.answer,
            "hop1": example.hop1,
            "hop1_type": example.hop1_type,
            "target_answers": example.answer,
        }
    return {
        **example.to_context(),
        "dataset_name": "BioHopR",
        "task_pattern": example.task_pattern(),
        "task_type_descriptor": f"{answer_cardinality}:{example.task_pattern()}",
        "answer_cardinality": answer_cardinality,
        "num_hops": 2,
        "query_entity": example.hop2,
        "query_entity_type": example.hop2_type,
        "bridge_entity": example.hop1,
        "bridge_entity_type": example.hop1_type,
        "target_answers": example.answer,
    }


async def evaluate_biohopr_dataset(
    system: SSEBioSystem,
    dataset_path: Path,
    output_path: Path,
    split: str = "test",
    limit: Optional[int] = None,
    start_index: int = 0,
    end_index: int | None = None,
    multi_answer: bool = True,
    use_proxy: bool = True,
    use_triplets: bool = True,
    use_experience: bool = True,
    use_critic: bool = True,
    oracle_triplets: bool = False,
    oracle_experience: bool = False,
    persist_memory_updates: bool = False,
) -> list[dict]:
    """Run SSE-Bio over a BioHopR subset and persist row-level outputs."""

    all_examples = load_biohopr_examples(dataset_path, split=split)
    filtered_examples = [example for example in all_examples if (len(example.answer) > 1) == multi_answer]
    dataset_total = len(filtered_examples)
    shard_start = max(0, start_index)
    shard_end = dataset_total if end_index is None else min(dataset_total, end_index)
    examples = filtered_examples[shard_start:shard_end]
    if limit is not None:
        examples = examples[:limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for local_index, example in enumerate(examples):
        global_index = shard_start + local_index
        hop1_question = example.hop1_question_multi if multi_answer and example.hop1_question_multi else example.hop1_question
        hop2_question = example.build_question(multi_answer=multi_answer)
        common_kwargs = {
            "max_replanning_steps": None,
            "top_k": None,
            "use_proxy": use_proxy,
            "use_triplets": use_triplets,
            "use_experience": use_experience,
            "use_critic": use_critic,
            "persist_memory_updates": persist_memory_updates,
        }
        if oracle_triplets or oracle_experience:
            hop1_oracle_triplets = build_oracle_triplets(example) if oracle_triplets else None
            hop1_oracle_experiences = build_oracle_experiences(example) if oracle_experience else None
            hop1_result = await system.run_task(
                question=hop1_question,
                dataset_context=_biohopr_context(example, num_hops=1),
                oracle_triplets=hop1_oracle_triplets,
                oracle_experiences=hop1_oracle_experiences,
                **common_kwargs,
            )
            hop2_result = await system.run_biohopr_boundary_test(
                example,
                oracle_triplets_enabled=oracle_triplets,
                oracle_experience_enabled=oracle_experience,
                multi_answer=multi_answer,
                persist_memory_updates=persist_memory_updates,
            )
        else:
            hop1_result = await system.run_task(
                question=hop1_question,
                dataset_context=_biohopr_context(example, num_hops=1),
                **common_kwargs,
            )
            hop2_result = await system.run_biohopr_example(
                example,
                multi_answer=multi_answer,
                use_proxy=use_proxy,
                use_triplets=use_triplets,
                use_experience=use_experience,
                use_critic=use_critic,
                persist_memory_updates=persist_memory_updates,
            )
        threshold = system.config.evaluation.answer_match_threshold
        hop1_precision = answer_precision(hop1_result.get("answer"), example.answer, threshold=threshold)
        hop2_precision = answer_precision(hop2_result.get("answer"), example.answer, threshold=threshold)
        rows.append(
            {
                "index": global_index,
                "local_index": local_index,
                "split": split,
                "dataset_total": dataset_total,
                "shard_start": shard_start,
                "shard_end": shard_end,
                "hop1_question": hop1_question,
                "hop2_question": hop2_question,
                "task_pattern": f"{'multi' if multi_answer else 'single'}:{example.task_pattern()}",
                "answer_cardinality": "multi" if multi_answer else "single",
                "hop1_predicted_answer": hop1_result.get("answer"),
                "hop2_predicted_answer": hop2_result.get("answer"),
                "gold_answer": example.answer,
                "hop1_precision": hop1_precision,
                "hop2_precision": hop2_precision,
                "hop1_correct": hop1_precision == 1.0,
                "hop2_correct": hop2_precision == 1.0,
                "success": bool(hop1_result.get("success")) and bool(hop2_result.get("success")),
                "estimated_total_tokens": _estimate_tokens(hop1_result) + _estimate_tokens(hop2_result),
                "hop1_workspace_path": hop1_result.get("workspace_path"),
                "hop2_workspace_path": hop2_result.get("workspace_path"),
            }
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _estimate_tokens(result: dict) -> float:
    estimate = 0.0
    estimate += len(json.dumps(result.get("answer", ""), ensure_ascii=False)) / 4.0
    estimate += len(str(result.get("final_summary", ""))) / 4.0
    return estimate
