from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, List

from ..biohopr import load_biohopr_examples
from ..models import BioHopRExample
from ..prompts import get_prompt
from ..structure import build_default_structure, summarize_structure
from ..models import ExperienceKind, PriorExperience


PROXY_SYSTEM_PROMPT = get_prompt("proxy_system").strip()


@dataclass(frozen=True)
class RetrievalAction:
    action_id: str
    retrieve_kg: bool
    retrieve_experience: bool

    def signature(self) -> str:
        return f"kg={int(self.retrieve_kg)}|tpl={int(self.retrieve_experience)}"


@dataclass(frozen=True)
class DecisionState:
    state_name: str
    question: str
    history_state: dict
    dataset_context: dict
    current_state_instruction: str
    structure_context: str
    experiences: list[dict]
    expected_kg_query: str
    expected_experience_query: str
    missing_information: str
    answer_cardinality: str
    required_support: list[str]


ACTIONS: tuple[RetrievalAction, ...] = (
    RetrievalAction("none", False, False),
    RetrievalAction("kg_only", True, False),
    RetrievalAction("tpl_only", False, True),
    RetrievalAction("kg_tpl", True, True),
)


def _task_pattern(example: BioHopRExample) -> str:
    return example.task_pattern()


def _task_descriptor(example: BioHopRExample, *, answer_cardinality: str) -> str:
    return f"{answer_cardinality}:{example.task_pattern()}"


def _state_context(example: BioHopRExample, state_id: str) -> tuple[str, str]:
    profile = build_default_structure(
        task_pattern=example.task_pattern(),
        relation_hints=[example.relation_hop1, example.relation_hop2],
        entity_type_hints=[example.hop2_type, example.hop1_type, example.target_type],
    )
    state = profile.state_map()[state_id]
    return state.instruction, summarize_structure(profile, state_id)


def _bridge_query(example: BioHopRExample, *, multi_answer: bool) -> str:
    quantity = "all " if multi_answer else ""
    return f"Find {quantity}{example.hop1_type} entities associated with {example.hop2_type} {example.hop2}".strip()


def _target_query(example: BioHopRExample, *, multi_answer: bool) -> str:
    quantity = "all " if multi_answer else ""
    return f"Find {quantity}{example.target_type} entities related to {example.hop1_type} {example.hop1}".strip()


def _template_candidates(example: BioHopRExample, *, answer_cardinality: str) -> list[dict]:
    synthetic_template = PriorExperience(
        task_pattern=example.task_pattern(),
        reasoning_flow=(
            f"Resolve the {example.hop1_type} bridge implied by the query {example.hop2_type}, "
            f"then expand grounded {example.target_type} answers before finalization."
        ),
        verification_criteria=[
            f"Verify the {example.hop2_type} -> {example.hop1_type} bridge using relation {example.relation_hop2}.",
            f"Verify the {example.hop1_type} -> {example.target_type} answer link using relation {example.relation_hop1}.",
        ],
        failure_warning="Do not finalize until the bridge chain is grounded and answer coverage is verified.",
        source_task_id="synthetic_training_template",
        answer_cardinality=answer_cardinality,
        experience_kind=ExperienceKind.TEMPLATE,
        applicable_relations=[example.relation_hop2, example.relation_hop1],
    )
    return [synthetic_template.template_summary()]


def _build_prompt(
    *,
    question: str,
    history_state: dict,
    experiences: list[dict],
    dataset_context: dict,
    current_state_instruction: str,
    structure_context: str,
) -> str:
    return (
        f"SYSTEM:\n{PROXY_SYSTEM_PROMPT}\n\n"
        f"USER:\nQuestion:\n{question}\n\n"
        f"Structured State Summary:\n{json.dumps(history_state, indent=2, ensure_ascii=False)}\n\n"
        f"Current State Instruction:\n{current_state_instruction}\n\n"
        f"Structured Context:\n{structure_context}\n\n"
        f"Experience Memory Snapshot:\n{json.dumps(experiences, indent=2, ensure_ascii=False)}\n\n"
        f"Optional Task Hints:\n{json.dumps(dataset_context, indent=2, ensure_ascii=False)}\n\n"
        "Return JSON with keys thought, retrieve_kg, retrieve_experience, kg_query, experience_query, missing_information.\n"
        "ASSISTANT:\n"
    )


def _initial_state(example: BioHopRExample) -> DecisionState:
    multi_answer = bool(example.hop2_question_multi) and len(example.answer) > 1
    answer_cardinality = "multi" if multi_answer else "single"
    current_state_instruction, structure_context = _state_context(example, "understand_request")
    history_state = {
        "task_type": _task_descriptor(example, answer_cardinality=answer_cardinality),
        "information_gap": f"Need grounded {example.hop1_type} bridge entities linked to {example.hop2_type} {example.hop2}.",
        "feedback_history": [],
        "retrieval_state": [],
    }
    dataset_context = {
        **example.to_context(),
        "task_pattern": example.task_pattern(),
        "answer_cardinality": answer_cardinality,
        "training_state": "initial",
        "num_hops": 2,
    }
    return DecisionState(
        state_name="initial",
        question=example.build_question(multi_answer=multi_answer),
        history_state=history_state,
        dataset_context=dataset_context,
        current_state_instruction=current_state_instruction,
        structure_context=structure_context,
        experiences=_template_candidates(example, answer_cardinality=answer_cardinality),
        expected_kg_query=_bridge_query(example, multi_answer=multi_answer),
        expected_experience_query=_task_descriptor(example, answer_cardinality=answer_cardinality),
        missing_information=history_state["information_gap"],
        answer_cardinality=answer_cardinality,
        required_support=["bridge_resolution"],
    )


def _bridge_resolved_state(example: BioHopRExample) -> DecisionState:
    multi_answer = bool(example.hop1_question_multi) and len(example.answer) > 1
    answer_cardinality = "multi" if multi_answer else "single"
    current_state_instruction, structure_context = _state_context(example, "expand_reasoning")
    history_state = {
        "task_type": _task_descriptor(example, answer_cardinality=answer_cardinality),
        "information_gap": f"Need grounded {example.target_type} answers linked to bridge {example.hop1}.",
        "feedback_history": [],
        "retrieval_state": [f"bridge:{example.hop1}"],
    }
    dataset_context = {
        **example.to_context(),
        "task_pattern": example.task_pattern(),
        "answer_cardinality": answer_cardinality,
        "training_state": "bridge_resolved",
        "num_hops": 1,
    }
    return DecisionState(
        state_name="bridge_resolved",
        question=example.hop1_question_multi or example.hop1_question,
        history_state=history_state,
        dataset_context=dataset_context,
        current_state_instruction=current_state_instruction,
        structure_context=structure_context,
        experiences=_template_candidates(example, answer_cardinality=answer_cardinality),
        expected_kg_query=_target_query(example, multi_answer=multi_answer),
        expected_experience_query=_task_descriptor(example, answer_cardinality=answer_cardinality),
        missing_information=history_state["information_gap"],
        answer_cardinality=answer_cardinality,
        required_support=["answer_verification"],
    )


def _coverage_state(example: BioHopRExample) -> DecisionState | None:
    if len(example.answer) <= 1 or len(example.answer) >= 10:
        return None
    answer_cardinality = "multi"
    current_state_instruction, structure_context = _state_context(example, "check_completeness")
    history_state = {
        "task_type": _task_descriptor(example, answer_cardinality=answer_cardinality),
        "information_gap": f"Need to verify whether all supported {example.target_type} answers have been covered.",
        "feedback_history": ["Candidate answers exist but coverage may still be incomplete."],
        "retrieval_state": [f"bridge:{example.hop1}", "targets:partial"],
    }
    dataset_context = {
        **example.to_context(),
        "task_pattern": example.task_pattern(),
        "answer_cardinality": answer_cardinality,
        "training_state": "coverage_check",
        "num_hops": 2,
    }
    return DecisionState(
        state_name="coverage_check",
        question=example.build_question(multi_answer=True),
        history_state=history_state,
        dataset_context=dataset_context,
        current_state_instruction=current_state_instruction,
        structure_context=structure_context,
        experiences=_template_candidates(example, answer_cardinality=answer_cardinality),
        expected_kg_query=_target_query(example, multi_answer=True),
        expected_experience_query=_task_descriptor(example, answer_cardinality=answer_cardinality),
        missing_information=history_state["information_gap"],
        answer_cardinality=answer_cardinality,
        required_support=["multi_answer_coverage"],
    )


def _decision_states(example: BioHopRExample) -> list[DecisionState]:
    states = [_initial_state(example), _bridge_resolved_state(example)]
    coverage_state = _coverage_state(example)
    if coverage_state is not None:
        states.append(coverage_state)
    return states


def _action_by_id(action_id: str) -> RetrievalAction:
    for action in ACTIONS:
        if action.action_id == action_id:
            return action
    raise KeyError(f"Unknown retrieval action id: {action_id}")


def _preferred_action(example: BioHopRExample, state: DecisionState) -> RetrievalAction:
    answer_count = len(example.answer)
    if state.state_name == "initial":
        if state.answer_cardinality == "single":
            return _action_by_id("kg_only")
        return _action_by_id("kg_tpl")

    if state.state_name == "bridge_resolved":
        if state.answer_cardinality == "single":
            return _action_by_id("kg_only")
        if answer_count <= 3:
            return _action_by_id("none")
        if answer_count <= 9:
            return _action_by_id("kg_tpl")
        return _action_by_id("kg_only")

    if answer_count >= 8:
        return _action_by_id("none")
    return _action_by_id("tpl_only")


def _reward_components(example: BioHopRExample, state: DecisionState, action: RetrievalAction) -> tuple[float, float]:
    preferred = _preferred_action(example, state)
    reward_grid = {
        "kg_tpl": {
            "kg_tpl": (0.95, 0.88),
            "kg_only": (0.78, 0.64),
            "tpl_only": (0.48, 0.71),
            "none": (0.12, 0.10),
        },
        "kg_only": {
            "kg_only": (0.95, 0.86),
            "kg_tpl": (0.80, 0.67),
            "tpl_only": (0.30, 0.44),
            "none": (0.10, 0.08),
        },
        "tpl_only": {
            "tpl_only": (0.95, 0.90),
            "none": (0.72, 0.82),
            "kg_tpl": (0.68, 0.63),
            "kg_only": (0.40, 0.33),
        },
        "none": {
            "none": (0.95, 0.89),
            "tpl_only": (0.76, 0.84),
            "kg_tpl": (0.58, 0.56),
            "kg_only": (0.46, 0.36),
        },
    }
    return reward_grid[preferred.action_id][action.action_id]


def _action_reward_table(example: BioHopRExample, state: DecisionState) -> dict[str, dict]:
    table: dict[str, dict] = {}
    for action in ACTIONS:
        reward_outcome, reward_behavior = _reward_components(example, state, action)
        table[action.signature()] = {
            "action_id": action.action_id,
            "retrieve_kg": action.retrieve_kg,
            "retrieve_experience": action.retrieve_experience,
            "reward_outcome": reward_outcome,
            "reward_behavior": reward_behavior,
            "reward_total": 0.80 * reward_outcome + 0.20 * reward_behavior,
        }
    return table


def _pick_best_action(reward_table: dict[str, dict]) -> RetrievalAction:
    def action_penalty(action: RetrievalAction) -> int:
        return int(action.retrieve_kg) + int(action.retrieve_experience)

    def sort_key(action: RetrievalAction) -> tuple[float, float, int]:
        reward = reward_table[action.signature()]
        return (
            reward["reward_total"],
            reward["reward_behavior"],
            -action_penalty(action),
        )

    return max(ACTIONS, key=sort_key)


def _label_from_action(state: DecisionState, action: RetrievalAction) -> dict:
    kg_query = state.expected_kg_query if action.retrieve_kg else None
    experience_query = state.expected_experience_query if action.retrieve_experience else None
    if action.action_id == "none":
        thought = "The current structured state already contains enough grounded evidence to continue without more retrieval."
    elif action.action_id == "kg_only":
        thought = "The next missing biomedical evidence is factual, so retrieve KG triplets without adding an extra template."
    elif action.action_id == "tpl_only":
        thought = "The next step mainly needs a reusable structural prior or warning rather than more factual evidence."
    else:
        thought = "The next step needs both grounded biomedical evidence and a reusable template for stable reasoning."
    return {
        "thought": thought,
        "retrieve_kg": action.retrieve_kg,
        "retrieve_experience": action.retrieve_experience,
        "kg_query": kg_query,
        "experience_query": experience_query,
        "missing_information": state.missing_information,
    }


def _serialize_prompt(state: DecisionState) -> str:
    return _build_prompt(
        question=state.question,
        history_state=state.history_state,
        experiences=state.experiences,
        dataset_context=state.dataset_context,
        current_state_instruction=state.current_state_instruction,
        structure_context=state.structure_context,
    )


def _sft_rows_for_example(example: BioHopRExample) -> list[dict]:
    rows: list[dict] = []
    for state in _decision_states(example):
        reward_table = _action_reward_table(example, state)
        best_action = _pick_best_action(reward_table)
        best_reward = reward_table[best_action.signature()]
        if best_reward["reward_outcome"] <= 0.0:
            continue
        label = _label_from_action(state, best_action)
        prompt = _serialize_prompt(state)
        rows.append(
            {
                "prompt": prompt,
                "label": json.dumps(label, ensure_ascii=False),
                "text": prompt + json.dumps(label, ensure_ascii=False),
                "state_name": state.state_name,
                "task_pattern": state.dataset_context["task_pattern"],
                "answer_cardinality": state.answer_cardinality,
                "best_action": best_action.action_id,
                "best_action_signature": best_action.signature(),
                "action_reward_table": reward_table,
                "required_support": state.required_support,
            }
        )
    return rows


def _grpo_rows_for_example(example: BioHopRExample) -> list[dict]:
    initial_state = _initial_state(example)
    second_state = _bridge_resolved_state(example)
    prompt = _serialize_prompt(initial_state)
    reward_table = _action_reward_table(example, initial_state)
    branch_records: list[dict] = []

    for first_action in ACTIONS:
        for second_action in ACTIONS:
            if not first_action.retrieve_kg and not second_action.retrieve_kg:
                continue
            if first_action.action_id == "tpl_only" and second_action.action_id == "tpl_only":
                continue

            outcome0, behavior0 = _reward_components(example, initial_state, first_action)
            outcome1, behavior1 = _reward_components(example, second_state, second_action)

            branch_outcome = 0.55 * outcome0 + 0.45 * outcome1
            if first_action.retrieve_kg and second_action.retrieve_kg:
                branch_outcome += 0.20
            if initial_state.answer_cardinality == "multi" and not (
                first_action.retrieve_experience or second_action.retrieve_experience
            ):
                branch_outcome -= 0.08

            branch_behavior = (behavior0 + behavior1) / 2.0
            if initial_state.answer_cardinality == "multi" and (
                first_action.retrieve_experience or second_action.retrieve_experience
            ):
                branch_behavior += 0.08

            branch_outcome = max(0.0, min(1.0, branch_outcome))
            branch_behavior = max(0.0, min(1.0, branch_behavior))
            branch_total = 0.80 * branch_outcome + 0.20 * branch_behavior
            branch_records.append(
                {
                    "first_action": first_action,
                    "second_action": second_action,
                    "branch_outcome": branch_outcome,
                    "branch_behavior": branch_behavior,
                    "branch_total": branch_total,
                    "branch_signature": f"{first_action.signature()}>>{second_action.signature()}",
                }
            )

    retained_cap = 8 if initial_state.answer_cardinality == "multi" else 3
    retained: list[dict] = []
    seen_first_actions: set[str] = set()
    for action in ACTIONS:
        candidates = [
            record
            for record in branch_records
            if record["first_action"].action_id == action.action_id
        ]
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda item: (item["branch_total"], item["branch_behavior"]),
        )
        retained.append(best)
        seen_first_actions.add(action.action_id)

    remaining = sorted(
        [
            record
            for record in branch_records
            if record["branch_signature"] not in {item["branch_signature"] for item in retained}
        ],
        key=lambda item: (item["branch_total"], item["branch_behavior"]),
        reverse=True,
    )
    for record in remaining:
        if len(retained) >= retained_cap:
            break
        retained.append(record)
    retained = sorted(
        retained,
        key=lambda item: (item["branch_total"], item["branch_behavior"]),
        reverse=True,
    )[:retained_cap]

    rows: list[dict] = []
    for group_index, record in enumerate(
        retained,
        start=1,
    ):
        rows.append(
            {
                "prompt": prompt,
                "state_name": initial_state.state_name,
                "task_pattern": initial_state.dataset_context["task_pattern"],
                "answer_cardinality": initial_state.answer_cardinality,
                "action_reward_table": reward_table,
                "expected_kg_query": initial_state.expected_kg_query,
                "expected_experience_query": initial_state.expected_experience_query,
                "missing_information": initial_state.missing_information,
                "required_support": ["bridge_resolution", "answer_verification"],
                "bridge_entity": example.hop1,
                "query_entity": example.hop2,
                "target_answers": example.answer,
                "reference_action_id": record["first_action"].action_id,
                "reference_action_signature": record["first_action"].signature(),
                "retained_branch_signature": record["branch_signature"],
                "retained_branch_outcome": record["branch_outcome"],
                "retained_branch_behavior": record["branch_behavior"],
                "retained_branch_total": record["branch_total"],
                "retained_group_rank": group_index,
                "retained_group_size": len(retained),
            }
        )
    return rows


def build_proxy_training_rows(examples: Iterable[BioHopRExample], *, mode: str) -> List[dict]:
    rows: List[dict] = []
    for example in examples:
        if mode == "sft":
            rows.extend(_sft_rows_for_example(example))
        elif mode == "grpo":
            rows.extend(_grpo_rows_for_example(example))
        else:
            raise ValueError(f"Unsupported proxy training export mode: {mode}")
    return rows


def export_proxy_training_rows(
    dataset_path: Path,
    output_path: Path,
    *,
    split: str = "train",
    mode: str = "sft",
) -> int:
    examples = load_biohopr_examples(dataset_path, split=split)
    rows = build_proxy_training_rows(examples, mode=mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(
            _build_export_metadata(
                examples=examples,
                rows=rows,
                split=split,
                mode=mode,
            ),
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return len(rows)


def _build_export_metadata(
    *,
    examples: List[BioHopRExample],
    rows: List[dict],
    split: str,
    mode: str,
) -> dict:
    state_distribution = Counter(str(row.get("state_name", "unknown")) for row in rows)
    cardinality_distribution = Counter(str(row.get("answer_cardinality", "unknown")) for row in rows)
    output = {
        "mode": mode,
        "split": split,
        "biohopr_pairs": len(examples),
        "exported_rows": len(rows),
        "state_distribution": dict(sorted(state_distribution.items())),
        "answer_cardinality_distribution": dict(sorted(cardinality_distribution.items())),
    }
    if mode == "sft":
        label_distribution = Counter(str(row.get("best_action", "unknown")) for row in rows)
        output["label_distribution"] = dict(sorted(label_distribution.items()))
        output["mean_states_per_pair"] = round(len(rows) / max(1, len(examples)), 4)
    else:
        group_sizes = [int(row.get("retained_group_size", 0) or 0) for row in rows]
        output["retained_group_size_mean"] = round(sum(group_sizes) / max(1, len(group_sizes)), 4)
        output["retained_group_size_median"] = float(median(group_sizes)) if group_sizes else 0.0
        output["retained_group_size_max"] = max(group_sizes) if group_sizes else 0
    return output
