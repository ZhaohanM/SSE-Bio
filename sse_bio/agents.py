from __future__ import annotations

"""
Agent wrappers used by SSE-Bio.

Each wrapper converts strongly typed SSE-Bio state into prompts, calls the
assigned backbone, and maps the JSON response back into the corresponding
algorithm object.
"""

import json
import ast
from copy import deepcopy
from typing import Any, Iterable, List, Optional

from .logger import logger

from .llm_provider import LLMMessage, TextGenerationBackend
from .models import (
    AtomicOperationType,
    CriticFeedback,
    ExecutionSkill,
    ExecutionResult,
    ExperienceKind,
    StructuredOperation,
    KnowledgeTriplet,
    ManagerPlan,
    PriorExperience,
    ProxyDecision,
    ReasoningStage,
    ReasoningState,
    TransitionAction,
    Verdict,
)
from .prompts import get_prompt


def _extract_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if len(lines) >= 3:
            content = "\n".join(lines[1:-1]).strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()

    def _parse_candidate(candidate: str) -> dict:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return parsed
            raise

    def _repair_truncated_json(candidate: str) -> str:
        stack: list[str] = []
        in_string = False
        escape = False
        for char in candidate:
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char in "{[":
                stack.append(char)
            elif char == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif char == "]" and stack and stack[-1] == "[":
                stack.pop()

        repaired = candidate.rstrip()
        if in_string:
            repaired += '"'
        repaired = repaired.rstrip()
        while repaired.endswith(","):
            repaired = repaired[:-1].rstrip()
        closing = []
        for opener in reversed(stack):
            closing.append("}" if opener == "{" else "]")
        return repaired + "".join(closing)

    def _try_variants(candidate: str) -> dict:
        last_error: Exception | None = None
        for variant in (candidate, _repair_truncated_json(candidate)):
            try:
                return _parse_candidate(variant)
            except Exception as exc:
                last_error = exc

        for marker in (",", "{", "["):
            cut = candidate.rfind(marker)
            if cut <= 0:
                continue
            shortened = candidate[:cut].rstrip()
            if marker == ",":
                shortened = shortened.rstrip(",").rstrip()
            try:
                return _parse_candidate(_repair_truncated_json(shortened))
            except Exception as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise ValueError("Failed to parse model response as JSON.")

    try:
        return _parse_candidate(content)
    except Exception:
        start = content.find("{")
        if start != -1:
            end = content.rfind("}")
            candidate = content[start:] if end == -1 or end < start else content[start : end + 1]
            return _try_variants(candidate)
        raise


def _coerce_string_list(value: Any) -> List[str]:
    """Normalize model outputs that may contain nulls or scalars instead of string lists."""

    if value is None:
        return []
    if isinstance(value, str):
        candidate = value.strip()
        return [candidate] if candidate else []
    if isinstance(value, Iterable) and not isinstance(value, (dict, bytes, bytearray)):
        normalized: List[str] = []
        for item in value:
            if item is None:
                continue
            candidate = str(item).strip()
            if candidate:
                normalized.append(candidate)
        return normalized
    candidate = str(value).strip()
    return [candidate] if candidate else []


def _default_state_stage(state_id: str, history_state: ReasoningState) -> ReasoningStage:
    lowered = state_id.lower()
    if any(token in lowered for token in ("understand", "parse", "decompose")):
        return ReasoningStage.UNDERSTAND
    if any(token in lowered for token in ("gather", "retrieve", "evidence", "search")):
        return ReasoningStage.GATHER_EVIDENCE
    if any(token in lowered for token in ("expand", "bridge", "reason")):
        return ReasoningStage.EXPAND_REASONING
    if any(token in lowered for token in ("verify", "coverage", "ground", "check", "complete")):
        return ReasoningStage.CHECK_COMPLETENESS
    if any(token in lowered for token in ("final", "answer", "summarize")):
        return ReasoningStage.FINALIZE
    return history_state.current_stage


def _normalize_structured_state_payload(
    payload: dict,
    *,
    history_state: ReasoningState,
) -> dict:
    state_id = str(payload.get("state_id") or payload.get("id") or "coverage_verifier").strip()
    if not state_id:
        state_id = "coverage_verifier"
    label = str(payload.get("label") or state_id.replace("_", " ").title()).strip()
    stage_value = payload.get("stage")
    if isinstance(stage_value, ReasoningStage):
        stage = stage_value.value
    elif isinstance(stage_value, str) and stage_value.strip():
        stage = stage_value.strip()
    else:
        stage = _default_state_stage(state_id, history_state).value
    purpose = str(
        payload.get("purpose")
        or f"Use {label} to verify grounding, coverage, or biomedical answer constraints before finalization."
    ).strip()
    instruction = str(
        payload.get("instruction")
        or f"Check whether the current candidate answer is fully grounded for {label.lower()} before moving on."
    ).strip()
    return {
        "state_id": state_id,
        "label": label,
        "stage": stage,
        "purpose": purpose,
        "instruction": instruction,
        "entry_criteria": _coerce_string_list(payload.get("entry_criteria")),
        "exit_criteria": _coerce_string_list(payload.get("exit_criteria")),
        "allowed_actions": _coerce_string_list(payload.get("allowed_actions")),
        "allowed_next_states": _coerce_string_list(payload.get("allowed_next_states")),
        "tool_hints": _coerce_string_list(payload.get("tool_hints")),
        "protected": bool(payload.get("protected", False)),
        "source": str(payload.get("source") or "critic"),
    }


def _normalize_operation_payload(
    payload: dict,
    *,
    history_state: ReasoningState,
) -> dict:
    operation_type = payload.get("operation_type") or payload.get("type") or AtomicOperationType.NO_OP.value
    if isinstance(operation_type, AtomicOperationType):
        operation_type = operation_type.value
    operation_type = str(operation_type).strip() or AtomicOperationType.NO_OP.value

    normalized = {
        "operation_type": operation_type,
        "rationale": str(payload.get("rationale") or "Apply a bounded local controller update.").strip(),
        "target_state_id": payload.get("target_state_id"),
        "source_state_id": payload.get("source_state_id"),
        "condition": payload.get("condition"),
        "next_state_id": payload.get("next_state_id"),
        "reference_state_id": payload.get("reference_state_id"),
        "placement": payload.get("placement"),
        "revised_instruction": payload.get("revised_instruction"),
        "new_state": None,
    }

    if operation_type == AtomicOperationType.ADD_STATE.value:
        new_state_payload = payload.get("new_state")
        if not isinstance(new_state_payload, dict):
            reference = (
                payload.get("target_state_id")
                or payload.get("reference_state_id")
                or payload.get("next_state_id")
                or "coverage_verifier"
            )
            reference = str(reference).strip() or "coverage_verifier"
            if "verifier" not in reference:
                reference = f"{reference}_verifier"
            new_state_payload = {
                "state_id": reference,
                "label": reference.replace("_", " ").title(),
            }
        normalized["new_state"] = _normalize_structured_state_payload(
            new_state_payload,
            history_state=history_state,
        )
    elif operation_type == AtomicOperationType.REVISE_INSTRUCTION.value and not normalized["revised_instruction"]:
        normalized["revised_instruction"] = (
            "Do not finalize until every bridge-to-target path is explicitly grounded by retrieved evidence."
        )

    return normalized


def _normalize_execution_payload(
    payload: dict,
    *,
    question: str,
    triplets_t: List[KnowledgeTriplet],
    experiences_t: List[PriorExperience],
    skills_t: List[ExecutionSkill],
    dataset_context: Optional[dict],
) -> dict:
    normalized = dict(payload)
    normalized["trajectory"] = str(
        normalized.get("trajectory")
        or "Use the retrieved biomedical evidence to produce the current-step grounded answer candidate."
    ).strip()
    normalized["supporting_triplets"] = _coerce_string_list(normalized.get("supporting_triplets"))
    normalized["used_experiences"] = _coerce_string_list(normalized.get("used_experiences"))

    answer = normalized.get("answer")
    if isinstance(answer, list):
        answer = _coerce_string_list(answer)
    elif answer is None:
        answer = None
    else:
        answer = str(answer).strip() or None

    fallback_answer = None
    fallback_supporting_triplets: List[str] = []
    fallback_uncertainty = None
    if answer is None or (isinstance(answer, list) and not answer):
        fallback_answer, fallback_supporting_triplets, fallback_uncertainty = _infer_fallback_answer(
            question=question,
            triplets_t=triplets_t,
            dataset_context=dataset_context,
        )
        answer = fallback_answer if fallback_answer is not None else []

    normalized["answer"] = answer
    if not normalized["supporting_triplets"] and fallback_supporting_triplets:
        normalized["supporting_triplets"] = fallback_supporting_triplets
    if not normalized["used_experiences"]:
        normalized["used_experiences"] = [
            f"{experience.task_pattern}: {experience.failure_warning}" for experience in experiences_t[:2]
        ] + [f"skill:{skill.name}" for skill in skills_t[:2]]
    uncertainty = normalized.get("uncertainty")
    if uncertainty is not None:
        uncertainty = str(uncertainty).strip() or None
    if uncertainty is None and fallback_uncertainty is not None:
        uncertainty = fallback_uncertainty
    normalized["uncertainty"] = uncertainty
    return normalized


def _normalize_critic_payload(
    payload: dict,
    *,
    execution_result: ExecutionResult,
    history_state: ReasoningState,
) -> dict:
    answer_present = (
        bool(execution_result.answer)
        if not isinstance(execution_result.answer, list)
        else bool(execution_result.answer)
    )
    grounded = answer_present and bool(execution_result.supporting_triplets) and not execution_result.uncertainty

    normalized = dict(payload)
    verdict = normalized.get("verdict")
    if isinstance(verdict, Verdict):
        verdict = verdict.value
    if verdict not in {Verdict.PASS.value, Verdict.FAIL.value}:
        verdict = Verdict.PASS.value if grounded else Verdict.FAIL.value
    normalized["verdict"] = verdict
    normalized["score"] = float(normalized.get("score", 8.5 if grounded else 4.0))
    normalized["reasoning_signal"] = str(
        normalized.get("reasoning_signal")
        or ("Current answer candidate is backed by explicit triplets." if grounded else "Current answer candidate is incomplete or insufficiently grounded.")
    ).strip()
    normalized["feedback"] = str(
        normalized.get("feedback")
        or (
            "Keep the current reasoning pattern."
            if grounded
            else "Continue retrieval or verification for missing bridge and target evidence."
        )
    ).strip()
    normalized["suggested_warning"] = str(
        normalized.get("suggested_warning")
        or "Avoid summarizing before the full query-to-bridge-to-target chain is covered."
    ).strip()
    normalized["missing_evidence"] = _coerce_string_list(normalized.get("missing_evidence"))
    normalized["recommended_focus"] = _coerce_string_list(normalized.get("recommended_focus"))
    normalized["failure_category"] = normalized.get("failure_category")
    normalized["flow_gap"] = normalized.get("flow_gap")
    normalized["skill_gap"] = normalized.get("skill_gap")
    normalized["experience_action"] = str(normalized.get("experience_action") or "append").strip()

    transition_action = normalized.get("transition_action")
    if isinstance(transition_action, TransitionAction):
        transition_action = transition_action.value
    if transition_action not in {action.value for action in TransitionAction}:
        transition_action = (
            TransitionAction.FINISH.value
            if grounded
            else (
                TransitionAction.ADVANCE.value
                if history_state.current_stage in {ReasoningStage.EXPAND_REASONING, ReasoningStage.CHECK_COMPLETENESS}
                else TransitionAction.BACKTRACK.value
            )
        )
    normalized["transition_action"] = transition_action

    recommended_stage = normalized.get("recommended_stage")
    if isinstance(recommended_stage, ReasoningStage):
        recommended_stage = recommended_stage.value
    if not recommended_stage and not grounded:
        recommended_stage = (
            ReasoningStage.CHECK_COMPLETENESS.value
            if transition_action == TransitionAction.ADVANCE.value
            else ReasoningStage.GATHER_EVIDENCE.value
        )
    normalized["recommended_stage"] = recommended_stage
    normalized["recommended_state_id"] = normalized.get("recommended_state_id")

    operations = normalized.get("atomic_operations")
    if isinstance(operations, dict):
        operations = [operations]
    if not isinstance(operations, list):
        operations = []
    normalized["atomic_operations"] = [
        _normalize_operation_payload(item, history_state=history_state)
        for item in operations
        if isinstance(item, dict)
    ]
    normalized["should_continue"] = bool(normalized.get("should_continue", verdict == Verdict.FAIL.value))
    return normalized


def _format_triplets(triplets: Iterable[KnowledgeTriplet]) -> str:
    triplets = list(triplets)
    if not triplets:
        return "None"
    return "\n".join(
        f"{idx}. {triplet.to_text()} | source={triplet.source or 'N/A'} | score={triplet.score:.1f}"
        for idx, triplet in enumerate(triplets, start=1)
    )


def _format_experiences(experiences: Iterable[PriorExperience]) -> str:
    experiences = list(experiences)
    if not experiences:
        return "None"
    return "\n".join(
        (
            f"- Task Type: {experience.task_pattern}\n"
            f"  Flow: {experience.reasoning_flow}\n"
            f"  Verification: {experience.verification_criteria or ['N/A']}\n"
            f"  Warning: {experience.failure_warning}"
        )
        for experience in experiences
    )


def _format_skills(skills: Iterable[ExecutionSkill]) -> str:
    skills = list(skills)
    if not skills:
        return "None"
    return "\n".join(
        (
            f"- Skill: {skill.name}\n"
            f"  Summary: {skill.summary}\n"
            f"  Path: {skill.path}"
        )
        for skill in skills
    )


def _serialize(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(item)
    return ordered


def _triplet_type(triplet: KnowledgeTriplet, endpoint: str) -> str:
    if endpoint == "head":
        return str(triplet.metadata.get("head_type", "")).lower()
    return str(triplet.metadata.get("tail_type", "")).lower()


def _default_bridge_query(dataset_context: Optional[dict], *, multi_answer: bool = True) -> str:
    if not dataset_context:
        return ""
    hop2 = str(dataset_context.get("hop2", "")).strip()
    hop2_type = str(dataset_context.get("hop2_type", "")).strip() or "query entity"
    hop1_type = str(dataset_context.get("hop1_type", "")).strip() or "bridge entity"
    quantity = "all " if multi_answer else ""
    if hop2 and hop1_type:
        return f"Find {quantity}{hop1_type} entities associated with {hop2_type} {hop2}".strip()
    return ""


def _default_target_query(dataset_context: Optional[dict], *, multi_answer: bool = True) -> str:
    if not dataset_context:
        return ""
    hop1 = str(dataset_context.get("hop1", "")).strip()
    hop1_type = str(dataset_context.get("hop1_type", "")).strip() or "bridge entity"
    target_type = str(dataset_context.get("target_type", "")).strip() or "target entity"
    quantity = "all " if multi_answer else ""
    if hop1 and target_type:
        return f"Find {quantity}{target_type} entities related to {hop1_type} {hop1}".strip()
    return ""


def _default_proxy_gap(history_state: ReasoningState, dataset_context: Optional[dict]) -> str:
    if history_state.current_stage == ReasoningStage.UNDERSTAND:
        return "Need to identify the first grounded bridge relation."
    if history_state.current_stage == ReasoningStage.GATHER_EVIDENCE:
        if dataset_context and dataset_context.get("hop1"):
            return f"Need the remaining grounded {dataset_context.get('target_type', 'target')} entities linked to {dataset_context['hop1']}."
        return "Need the missing grounded bridge or target evidence."
    if history_state.current_stage == ReasoningStage.EXPAND_REASONING:
        return "Need to complete the unresolved grounded branches before summarizing."
    if history_state.current_stage == ReasoningStage.CHECK_COMPLETENESS:
        return "Need to verify branch coverage and any unresolved constraints."
    return "No additional retrieval is needed unless grounding is incomplete."


def _looks_like_kg_query(text: Optional[str]) -> bool:
    lowered = str(text or "").strip().lower()
    if not lowered:
        return False
    if lowered.startswith(("find ", "retrieve ", "list ", "name ")):
        return True
    return " entities " in lowered and any(
        token in lowered for token in ("associated with", "related to", "linked to")
    )


def _default_proxy_kg_query(history_state: ReasoningState, dataset_context: Optional[dict]) -> str:
    if _looks_like_kg_query(history_state.information_gap):
        return history_state.information_gap
    if history_state.current_stage in {ReasoningStage.UNDERSTAND, ReasoningStage.GATHER_EVIDENCE}:
        query = _default_bridge_query(dataset_context, multi_answer=True)
        if query:
            return query
    if history_state.current_stage in {ReasoningStage.EXPAND_REASONING, ReasoningStage.CHECK_COMPLETENESS}:
        query = _default_target_query(dataset_context, multi_answer=True)
        if query:
            return query
    return history_state.compose_retrieval_query()


def _infer_fallback_answer(
    *,
    question: str,
    triplets_t: List[KnowledgeTriplet],
    dataset_context: Optional[dict],
) -> tuple[str | List[str], List[str], Optional[str]]:
    """
    Deterministic fallback for no-key / no-backbone environments.

    When the model backend is unavailable, try to recover a grounded multi-hop
    answer from the retrieved triplets rather than returning the first tail
    indiscriminately.
    """

    multi_answer = " all " in f" {question.lower()} "
    query_entity = str(dataset_context.get("hop2", "")).strip().lower() if dataset_context else ""
    bridge_entity = str(dataset_context.get("hop1", "")).strip().lower() if dataset_context else ""
    bridge_type = str(dataset_context.get("hop1_type", "")).strip().lower() if dataset_context else ""
    target_type = str(dataset_context.get("target_type", "")).strip().lower() if dataset_context else ""

    bridge_nodes = {bridge_entity} if bridge_entity else set()
    supporting: list[str] = []
    for triplet in triplets_t:
        endpoints = {
            triplet.head.lower(): _triplet_type(triplet, "head"),
            triplet.tail.lower(): _triplet_type(triplet, "tail"),
        }
        if query_entity and query_entity in endpoints:
            other_node = triplet.tail if triplet.head.lower() == query_entity else triplet.head
            other_type = endpoints.get(other_node.lower(), "")
            if not bridge_type or other_type == bridge_type:
                bridge_nodes.add(other_node.lower())
                supporting.append(triplet.to_text())

    targets: list[str] = []
    for triplet in triplets_t:
        endpoints = [
            (triplet.head, _triplet_type(triplet, "head")),
            (triplet.tail, _triplet_type(triplet, "tail")),
        ]
        endpoint_names = {name.lower() for name, _ in endpoints}
        if bridge_nodes and bridge_nodes.intersection(endpoint_names):
            for name, entity_type in endpoints:
                lowered = name.lower()
                if lowered in bridge_nodes or lowered == query_entity:
                    continue
                if target_type and entity_type and entity_type != target_type:
                    continue
                targets.append(name)
                supporting.append(triplet.to_text())

    targets = _dedupe_preserve_order(targets)
    if not targets:
        targets = _dedupe_preserve_order([triplet.tail for triplet in triplets_t[:5]])

    if multi_answer:
        answer: str | List[str] = targets
    else:
        answer = targets[0] if targets else "No grounded answer."
    uncertainty = None if targets else "No relevant triplets were retrieved at this step."
    return answer, _dedupe_preserve_order(supporting), uncertainty


class ManagerAgent:
    """
    Manager role in SSE-Bio.

    The manager operates over the current structured state summary and the
    retrieved template memory. Its responsibilities are to compose the current
    query-specific plan, fold critic feedback into the next working state, and
    decide how successful trajectories should update reusable template memory.
    """

    def __init__(self, backend: TextGenerationBackend):
        self.backend = backend

    async def plan(
        self,
        question: str,
        history_state: ReasoningState,
        current_state: dict,
        structure_context: str,
        triplets_t: List[KnowledgeTriplet],
        experiences_t: List[PriorExperience],
        dataset_context: Optional[dict] = None,
        strict: bool = False,
    ) -> ManagerPlan:
        """Compose the current manager plan for the active reasoning stage."""

        messages = [
            LLMMessage(role="system", content=get_prompt("manager_system")),
            LLMMessage(
                role="user",
                content=get_prompt("manager_user").format(
                    question=question,
                    history_state=_serialize(history_state.structured_summary()),
                    current_state=_serialize(current_state),
                    structure_context=structure_context,
                    triplets_t=_format_triplets(triplets_t),
                    experiences_t=_format_experiences(experiences_t),
                    dataset_context=_serialize(dataset_context or {}),
                ),
            ),
        ]
        try:
            response = await self.backend.generate(messages, temperature=0.0, json_mode=True)
            return ManagerPlan(**_extract_json(response.content))
        except Exception as exc:
            if strict:
                raise
            logger.warning(f"Manager fallback triggered: {exc}")
            relation_hints = [
                value
                for value in [
                    dataset_context.get("relation_hop1") if dataset_context else None,
                    dataset_context.get("relation_hop2") if dataset_context else None,
                ]
                if value
            ]
            sub_questions = [
                value
                for value in [
                    dataset_context.get("hop2_question") if dataset_context else None,
                    dataset_context.get("hop1_question") if dataset_context else None,
                ]
                if value
            ]
            task_type = dataset_context.get("task_pattern") if dataset_context else None
            if dataset_context and dataset_context.get("task_type_descriptor"):
                task_type = dataset_context["task_type_descriptor"]
            if not task_type:
                task_type = (
                    ":".join(
                        value
                        for value in [
                            dataset_context.get("hop2_type") if dataset_context else None,
                            dataset_context.get("hop1_type") if dataset_context else None,
                            dataset_context.get("target_type") if dataset_context else None,
                        ]
                        if value
                    )
                    or "knowledge_grounded_reasoning"
                )
            return ManagerPlan(
                task_type=task_type,
                reasoning_objective=f"Resolve the next missing link in a grounded reasoning chain for: {question}",
                sub_questions=sub_questions
                or [
                    _default_bridge_query(dataset_context, multi_answer=True) or "Identify the bridge entity implied by the question.",
                    _default_target_query(dataset_context, multi_answer=True) or "Connect the grounded bridge entity to the requested target type.",
                    "Verify that every grounded branch has been checked before finalizing the answer.",
                ],
                required_relations=relation_hints or ["associated_with", "related_to", "treats", "causes"],
                answer_constraints=[
                    "Use only current-step triplets and retrieved prior warnings/templates.",
                    "Do not finalize the answer before the hop chain is covered.",
                ],
                completion_checklist=[
                    "Bridge entity is explicitly grounded.",
                    "Final answer is supported by current-step triplets.",
                    "All relevant multi-answer branches have been processed.",
                ],
                bridge_entity_type=dataset_context.get("hop1_type") if dataset_context else None,
                target_entity_type=dataset_context.get("target_type") if dataset_context else None,
                stop_condition="Stop only when the answer is grounded and the bridge-to-target chain is complete.",
            )

    def has_answer(self, execution_result: ExecutionResult) -> bool:
        if execution_result.uncertainty:
            return False
        if not execution_result.supporting_triplets:
            return False
        if isinstance(execution_result.answer, list):
            return bool(execution_result.answer)
        return bool(str(execution_result.answer).strip())

    def replan(
        self,
        history_state: ReasoningState,
        critic_feedback: CriticFeedback,
        *,
        next_state_id: Optional[str] = None,
        next_stage: Optional[ReasoningStage] = None,
        next_instruction: Optional[str] = None,
        applied_operations: Optional[List[StructuredOperation]] = None,
    ) -> ReasoningState:
        """Produce h_(t+1) by folding critic feedback into the working state."""

        updated = deepcopy(history_state)
        updated.current_step += 1
        updated.feedback_history.append(critic_feedback.feedback)
        updated.critic_history.append(critic_feedback.model_dump())
        updated.focus = critic_feedback.recommended_focus or critic_feedback.missing_evidence or [critic_feedback.feedback]
        updated.information_gap = (
            critic_feedback.missing_evidence[0]
            if critic_feedback.missing_evidence
            else critic_feedback.feedback
        )
        if next_state_id is not None:
            updated.current_state_id = next_state_id
            if next_state_id not in updated.visited_states:
                updated.visited_states.append(next_state_id)
        if next_stage is not None:
            updated.current_stage = next_stage
        elif critic_feedback.transition_action == TransitionAction.FINISH:
            updated.current_stage = ReasoningStage.FINALIZE
        elif critic_feedback.recommended_stage is not None:
            updated.current_stage = critic_feedback.recommended_stage
        if next_instruction is not None:
            updated.current_state_instruction = next_instruction
        if applied_operations:
            updated.structure_operation_history.extend(item.model_dump() for item in applied_operations)
        updated.blocked_paths.extend(item for item in critic_feedback.missing_evidence if item not in updated.blocked_paths)
        if critic_feedback.flow_gap:
            updated.routing_notes.append(critic_feedback.flow_gap)
        if critic_feedback.skill_gap:
            updated.routing_notes.append(critic_feedback.skill_gap)
        retrieval_state_bits = []
        if critic_feedback.missing_evidence:
            retrieval_state_bits.append("needs_more_grounding")
        if critic_feedback.verdict == Verdict.PASS:
            retrieval_state_bits.append("coverage_verified")
        if retrieval_state_bits:
            updated.retrieval_state = retrieval_state_bits
        return updated

    def govern(
        self,
        experience_store: List[PriorExperience],
        critic_feedback: CriticFeedback,
        task_id: str,
    ) -> tuple[List[PriorExperience], Optional[PriorExperience]]:
        """
        Decide whether the working experience store should be changed after a failed round.

        In the paper setting, reusable template memory is built only from
        successful training trajectories. Failure feedback is folded into the
        short-term structured state, not persisted as a new long-term template.
        """
        return experience_store, None

    def update_experience(
        self,
        task_id: str,
        plan: ManagerPlan,
        triplets_t: List[KnowledgeTriplet],
        experiences_t: List[PriorExperience],
        execution_result: ExecutionResult,
        critic_feedback: CriticFeedback,
        *,
        template_edit_threshold: float = 0.75,
    ) -> List[PriorExperience]:
        """
        Save a successful run as a reusable prior-experience item.

        The abstraction level is task-pattern-oriented rather than question-specific.
        """

        reasoning_flow = " -> ".join(plan.sub_questions) if plan.sub_questions else execution_result.trajectory[:200]
        warning = critic_feedback.suggested_warning or "Do not answer before the full hop chain is grounded."
        retrieved_relations = list(dict.fromkeys(triplet.relation for triplet in triplets_t if triplet.relation))
        answer_cardinality = "multi" if isinstance(execution_result.answer, list) and len(execution_result.answer) > 1 else "single"

        verification_criteria = _dedupe_preserve_order(
            [
                *plan.completion_checklist,
                *critic_feedback.missing_evidence,
                "Finalize only when every proposed answer is explicitly grounded by a bridge-to-target chain.",
            ]
        )
        aligned_template = experiences_t[0] if experiences_t else None
        aligned_score = aligned_template.match_score if aligned_template else 0.0
        if aligned_template and aligned_template.task_pattern == plan.task_type and aligned_score >= template_edit_threshold:
            merged_flow = reasoning_flow
            merged_verification = _dedupe_preserve_order(
                [*aligned_template.verification_criteria, *verification_criteria]
            )
            merged_warning = warning if warning.strip() else aligned_template.failure_warning
            new_experiences = [
                PriorExperience(
                    task_pattern=aligned_template.task_pattern,
                    reasoning_flow=merged_flow,
                    verification_criteria=merged_verification,
                    failure_warning=merged_warning,
                    source_task_id=task_id,
                    answer_cardinality=aligned_template.answer_cardinality or answer_cardinality,
                    experience_kind=ExperienceKind.TEMPLATE,
                    applicable_relations=_dedupe_preserve_order(
                        [*aligned_template.applicable_relations, *retrieved_relations]
                    ),
                    applicable_stages=[
                        ReasoningStage.GATHER_EVIDENCE,
                        ReasoningStage.EXPAND_REASONING,
                        ReasoningStage.CHECK_COMPLETENESS,
                    ],
                )
            ]
        else:
            new_experiences = [
                PriorExperience(
                    task_pattern=plan.task_type,
                    reasoning_flow=reasoning_flow,
                    verification_criteria=verification_criteria,
                    failure_warning=warning,
                    source_task_id=task_id,
                    answer_cardinality=answer_cardinality,
                    experience_kind=ExperienceKind.TEMPLATE,
                    applicable_relations=retrieved_relations,
                    applicable_stages=[
                        ReasoningStage.GATHER_EVIDENCE,
                        ReasoningStage.EXPAND_REASONING,
                        ReasoningStage.CHECK_COMPLETENESS,
                    ],
                )
            ]
        return new_experiences

    def select_best(self, candidates: List[dict]) -> dict:
        if not candidates:
            return {"answer": "No grounded answer candidate was produced.", "score": 0.0, "summary": "No candidates."}
        return max(candidates, key=lambda item: (item.get("score", 0.0), bool(item.get("answer"))))


class ProxyAgent:
    """
    Trainable retrieval-policy role in SSE-Bio.

    The proxy explicitly decides whether the current step should retrieve
    knowledge triplets, prior templates, both, or neither, conditioned on the
    current structured state.
    """

    def __init__(self, backend: TextGenerationBackend):
        self.backend = backend

    async def decide_retrieval(
        self,
        question: str,
        history_state: ReasoningState,
        current_state_instruction: str,
        structure_context: str,
        experience_store: List[PriorExperience],
        dataset_context: Optional[dict] = None,
        strict: bool = False,
    ) -> ProxyDecision:
        """Implement PROXY(q, h_t, E')."""

        messages = [
            LLMMessage(role="system", content=get_prompt("proxy_system")),
            LLMMessage(
                role="user",
                content=get_prompt("proxy_user").format(
                    question=question,
                    history_state=_serialize(history_state.structured_summary()),
                    current_state_instruction=current_state_instruction,
                    structure_context=structure_context,
                    experience_store=_format_experiences(experience_store[:8]),
                    dataset_context=_serialize(dataset_context or {}),
                ),
            ),
        ]
        try:
            response = await self.backend.generate(messages, temperature=0.0, json_mode=True)
            return ProxyDecision(**_extract_json(response.content))
        except Exception as exc:
            if strict:
                raise
            logger.warning(f"Proxy fallback triggered: {exc}")
            kg_query = history_state.information_gap or _default_proxy_kg_query(history_state, dataset_context)
            experience_query = history_state.task_type
            return ProxyDecision(
                thought="Fallback proxy decision based on the current structured stage and the next missing grounded biomedical link.",
                retrieve_kg=history_state.current_stage != ReasoningStage.FINALIZE,
                retrieve_experience=bool(experience_store) and history_state.current_stage != ReasoningStage.UNDERSTAND,
                kg_query=kg_query or question,
                experience_query=experience_query,
                missing_information=_default_proxy_gap(history_state, dataset_context),
            )


class ExecutionAgent:
    """
    Dev/execution role in SSE-Bio.

    The execution agent carries out the current manager plan with the retrieved
    knowledge triplets, prior templates, and optional local skills, and returns
    the current reasoning trajectory together with an answer candidate.
    """

    def __init__(self, backend: TextGenerationBackend):
        self.backend = backend

    async def execute(
        self,
        question: str,
        history_state: ReasoningState,
        current_state: dict,
        structure_context: str,
        plan: ManagerPlan,
        triplets_t: List[KnowledgeTriplet],
        experiences_t: List[PriorExperience],
        skills_t: List[ExecutionSkill],
        dataset_context: Optional[dict] = None,
        strict: bool = False,
    ) -> ExecutionResult:
        """Execute the current step and return τ_t and a_t."""

        messages = [
            LLMMessage(role="system", content=get_prompt("execution_system")),
            LLMMessage(
                role="user",
                content=get_prompt("execution_user").format(
                    question=question,
                    history_state=_serialize(history_state.structured_summary()),
                    current_state=_serialize(current_state),
                    structure_context=structure_context,
                    plan=_serialize(plan.model_dump()),
                    triplets_t=_format_triplets(triplets_t),
                    experiences_t=_format_experiences(experiences_t),
                    skills_t=_format_skills(skills_t),
                    dataset_context=_serialize(dataset_context or {}),
                ),
            ),
        ]
        response = None
        try:
            response = await self.backend.generate(messages, temperature=0.0, json_mode=True)
            data = _normalize_execution_payload(
                _extract_json(response.content),
                question=question,
                triplets_t=triplets_t,
                experiences_t=experiences_t,
                skills_t=skills_t,
                dataset_context=dataset_context,
            )
            result = ExecutionResult(**data)
            answer_present = (
                bool(result.answer)
                if not isinstance(result.answer, list)
                else bool(result.answer)
            )
            if answer_present and not result.supporting_triplets and triplets_t:
                _, fallback_supporting_triplets, fallback_uncertainty = _infer_fallback_answer(
                    question=question,
                    triplets_t=triplets_t,
                    dataset_context=dataset_context,
                )
                if fallback_supporting_triplets:
                    result.supporting_triplets = fallback_supporting_triplets
                if result.uncertainty is None and fallback_uncertainty is not None:
                    result.uncertainty = fallback_uncertainty
            return result
        except Exception as exc:
            if strict:
                raw_response = response.content if response is not None else "<no model response>"
                raise RuntimeError(
                    f"Execution structured-output parsing failed. Raw response:\n{raw_response}"
                ) from exc
            logger.warning(f"Execution fallback triggered: {exc}")
            answer, supporting_triplets, uncertainty = _infer_fallback_answer(
                question=question,
                triplets_t=triplets_t,
                dataset_context=dataset_context,
            )
            return ExecutionResult(
                trajectory="Fallback execution inferred the next grounded answer candidate from the current-step triplets.",
                answer=answer,
                supporting_triplets=supporting_triplets,
                used_experiences=[
                    f"{experience.task_pattern}: {experience.failure_warning}" for experience in experiences_t[:2]
                ]
                + [f"skill:{skill.name}" for skill in skills_t[:2]],
                uncertainty=uncertainty,
            )


class CriticAgent:
    """
    Critic role in SSE-Bio.

    The critic evaluates whether the current trajectory and answer candidate
    are coherent and sufficiently supported, then returns structured feedback
    for refinement.
    """

    def __init__(self, backend: TextGenerationBackend):
        self.backend = backend

    async def review(
        self,
        question: str,
        execution_result: ExecutionResult,
        history_state: ReasoningState,
        current_state: dict,
        structure_context: str,
        triplets_t: List[KnowledgeTriplet],
        dataset_context: Optional[dict] = None,
        strict: bool = False,
    ) -> CriticFeedback:
        """Judge whether the current answer candidate is sufficiently grounded."""

        messages = [
            LLMMessage(role="system", content=get_prompt("critic_system")),
            LLMMessage(
                role="user",
                content=get_prompt("critic_user").format(
                    question=question,
                    history_state=_serialize(history_state.structured_summary()),
                    current_state=_serialize(current_state),
                    structure_context=structure_context,
                    trajectory=execution_result.trajectory,
                    answer_candidate=_serialize(execution_result.answer),
                    triplets_t=_format_triplets(triplets_t),
                    dataset_context=_serialize(dataset_context or {}),
                ),
            ),
        ]
        try:
            response = await self.backend.generate(messages, temperature=0.0, json_mode=True)
            data = _normalize_critic_payload(
                _extract_json(response.content),
                execution_result=execution_result,
                history_state=history_state,
            )
            return CriticFeedback(**data)
        except Exception as exc:
            if strict:
                raise
            logger.warning(f"Critic fallback triggered: {exc}")
            answer_present = (
                bool(execution_result.answer)
                if not isinstance(execution_result.answer, list)
                else bool(execution_result.answer)
            )
            grounded = answer_present and bool(execution_result.supporting_triplets) and not execution_result.uncertainty
            verdict = Verdict.PASS if grounded else Verdict.FAIL
            failure_category = None
            flow_gap = None
            skill_gap = None
            recommended_focus: List[str] = []
            missing_evidence: List[str] = []
            if not grounded:
                if history_state.current_stage in {ReasoningStage.EXPAND_REASONING, ReasoningStage.CHECK_COMPLETENESS}:
                    failure_category = "branch_coverage"
                    flow_gap = "The current workflow needs an explicit verifier before finalization."
                    skill_gap = "The active state is summarizing before every grounded biomedical branch is checked."
                    missing_evidence = ["Unverified bridge or target branch coverage."]
                    recommended_focus = ["Verify every grounded branch before summarizing.", "Return unresolved branches to retrieval."]
                else:
                    failure_category = "bridge_missing"
                    flow_gap = "The current routing should return to targeted evidence collection."
                    skill_gap = "The active state needs a stricter grounding constraint for bridge and target links."
                    missing_evidence = ["Missing bridge relation or target grounding."]
                    recommended_focus = ["Retrieve missing bridge relation.", "Check target grounding."]
            return CriticFeedback(
                verdict=verdict,
                score=8.5 if grounded else 4.0,
                reasoning_signal=(
                    "Current answer candidate is backed by explicit triplets."
                    if grounded
                    else "Current answer candidate is incomplete or insufficiently grounded."
                ),
                feedback=(
                    "Continue retrieval for the missing bridge relation before answering."
                    if not grounded
                    else "Keep the current reasoning pattern."
                ),
                suggested_warning="Avoid summarizing before the query-bridge-target chain is covered.",
                missing_evidence=missing_evidence,
                recommended_focus=recommended_focus,
                failure_category=failure_category,
                flow_gap=flow_gap,
                skill_gap=skill_gap,
                experience_action="append",
                transition_action=(
                    TransitionAction.FINISH
                    if grounded
                    else (
                        TransitionAction.ADVANCE
                        if failure_category == "branch_coverage"
                        else TransitionAction.BACKTRACK
                    )
                ),
                recommended_stage=(
                    ReasoningStage.FINALIZE
                    if grounded
                    else (
                        ReasoningStage.CHECK_COMPLETENESS
                        if failure_category == "branch_coverage"
                        else ReasoningStage.GATHER_EVIDENCE
                    )
                ),
                recommended_state_id="finalize_answer" if grounded else None,
                atomic_operations=[]
                if grounded
                else [
                    StructuredOperation(
                        operation_type=AtomicOperationType.NO_OP,
                        rationale="Let the structured evolution layer synthesize the best local operations from the critic gaps.",
                    )
                ],
                should_continue=not grounded,
            )
