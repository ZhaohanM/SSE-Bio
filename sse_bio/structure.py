from __future__ import annotations

"""
Structured state-graph controller for SSE-Bio.

This module brings structured self-evolution into the codebase explicitly:

1. A task is executed under a concrete structured profile rather than an implicit loop.
2. Critic feedback can only evolve the workflow through bounded atomic ops.
3. Retrieved prior memory can warm-start the profile with reusable flow/skill
   refinements and negative constraints.
"""

from copy import deepcopy
import re
from typing import Iterable, List, Optional

from .models import (
    AtomicOperationType,
    CriticFeedback,
    StructuredOperation,
    StructureMemoryRecord,
    StructuredProfile,
    StructureRecordOutcome,
    StructuredState,
    StateTransition,
    PriorExperience,
    ReasoningStage,
    ReasoningState,
    TransitionAction,
)


def _sanitize_state_id(value: str) -> str:
    value = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower())
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "custom_state"


def _append_unique(items: List[str], value: str) -> None:
    value = value.strip()
    if value and value not in items:
        items.append(value)


def _core_stage_order() -> List[ReasoningStage]:
    return [
        ReasoningStage.UNDERSTAND,
        ReasoningStage.GATHER_EVIDENCE,
        ReasoningStage.EXPAND_REASONING,
        ReasoningStage.CHECK_COMPLETENESS,
        ReasoningStage.FINALIZE,
    ]


def build_default_structure(
    *,
    task_pattern: str,
    relation_hints: Optional[Iterable[str]] = None,
    entity_type_hints: Optional[Iterable[str]] = None,
    max_states: int = 10,
) -> StructuredProfile:
    """
    Create the initial SSE-Bio workflow as an explicit structured controller.

    The base states remain stable across datasets. Query-specific relation and
    entity hints are injected into the state instructions to preserve grounding.
    """

    relation_text = ", ".join(item for item in relation_hints or [] if item) or "the grounded biomedical relations"
    entity_text = ", ".join(item for item in entity_type_hints or [] if item) or "the requested biomedical entity types"
    states = [
        StructuredState(
            state_id="understand_request",
            label="Understand Request",
            stage=ReasoningStage.UNDERSTAND,
            purpose="Identify the query anchor entity, the requested target type, and the first missing relation.",
            instruction=(
                "Clarify the query anchor entities, requested target type, and required bridge. "
                f"Use the task hints only to identify what evidence is needed next. Keep attention on {entity_text}."
            ),
            entry_criteria=["A new question has been received."],
            exit_criteria=["The anchor entity and next evidence need are explicit."],
            allowed_actions=["clarify_entities", "extract_relation_hints", "form_initial_retrieval_need"],
            allowed_next_states=["gather_evidence"],
            tool_hints=["entity normalization", "question decomposition"],
            protected=True,
        ),
        StructuredState(
            state_id="gather_evidence",
            label="Gather Evidence",
            stage=ReasoningStage.GATHER_EVIDENCE,
            purpose="Retrieve question-specific PrimeKG triplets and relevant prior templates.",
            instruction=(
                "Retrieve only the biomedical evidence needed for the next missing link. "
                f"Prioritize triplets that can ground {relation_text} without drifting to unrelated entities."
            ),
            entry_criteria=["The next missing relation or entity type is known."],
            exit_criteria=["The missing bridge or target evidence has at least one grounded candidate."],
            allowed_actions=["retrieve_triplets", "retrieve_template", "refine_query"],
            allowed_next_states=["gather_evidence", "expand_reasoning", "understand_request"],
            tool_hints=["PrimeKG search", "template recall"],
            protected=True,
        ),
        StructuredState(
            state_id="expand_reasoning",
            label="Expand Reasoning",
            stage=ReasoningStage.EXPAND_REASONING,
            purpose="Extend the grounded chain branch by branch using retrieved triplets.",
            instruction=(
                "Extend the reasoning chain only with retrieved triplets. Track bridge-to-target coverage branch by branch. "
                "Do not collapse multiple candidate branches into a summary before each grounded branch is processed."
            ),
            entry_criteria=["Relevant bridge evidence has been retrieved."],
            exit_criteria=["Every active grounded branch is expanded or explicitly marked unresolved."],
            allowed_actions=["connect_triplets", "enumerate_branches", "track_branch_coverage"],
            allowed_next_states=["expand_reasoning", "check_completeness", "gather_evidence"],
            tool_hints=["chain expansion", "branch tracking"],
            protected=True,
        ),
        StructuredState(
            state_id="check_completeness",
            label="Check Completeness",
            stage=ReasoningStage.CHECK_COMPLETENESS,
            purpose="Verify that the grounded chain covers all required branches and constraints.",
            instruction=(
                "Check whether each answer candidate is fully grounded and whether any bridge entity, target branch, "
                "or type constraint remains unresolved. If anything is missing, route back for more evidence."
            ),
            entry_criteria=["At least one grounded answer chain exists."],
            exit_criteria=["Coverage is complete or the remaining gap is explicitly diagnosed."],
            allowed_actions=["verify_coverage", "identify_missing_branch", "decide_if_finalization_is_safe"],
            allowed_next_states=["finalize_answer", "gather_evidence", "expand_reasoning"],
            tool_hints=["coverage checklist", "answer validation"],
            protected=True,
        ),
        StructuredState(
            state_id="finalize_answer",
            label="Finalize Answer",
            stage=ReasoningStage.FINALIZE,
            purpose="Produce the final grounded answer.",
            instruction=(
                "Return only the answer that is supported by the grounded chain. "
                "Keep the answer concise, but do not hide uncertainty if a branch remains unresolved."
            ),
            entry_criteria=["Coverage checks passed."],
            exit_criteria=["The final answer is produced or the run is sent back for repair."],
            allowed_actions=["compose_grounded_answer", "state_remaining_uncertainty"],
            allowed_next_states=["finalize_answer", "check_completeness"],
            tool_hints=["answer synthesis"],
            protected=True,
        ),
    ]
    transitions = [
        StateTransition(
            source_state_id="understand_request",
            condition="advance",
            next_state_id="gather_evidence",
            rationale="Move from query understanding to evidence collection.",
        ),
        StateTransition(
            source_state_id="understand_request",
            condition="stay",
            next_state_id="understand_request",
            rationale="Keep clarifying the request if anchors are still ambiguous.",
        ),
        StateTransition(
            source_state_id="gather_evidence",
            condition="advance",
            next_state_id="expand_reasoning",
            rationale="Use retrieved evidence to extend the chain.",
        ),
        StateTransition(
            source_state_id="gather_evidence",
            condition="stay",
            next_state_id="gather_evidence",
            rationale="Keep retrieving if evidence is still insufficient.",
        ),
        StateTransition(
            source_state_id="gather_evidence",
            condition="backtrack",
            next_state_id="understand_request",
            rationale="Return to request understanding if the anchor was wrong.",
        ),
        StateTransition(
            source_state_id="expand_reasoning",
            condition="advance",
            next_state_id="check_completeness",
            rationale="Once the chain is extended, verify coverage.",
        ),
        StateTransition(
            source_state_id="expand_reasoning",
            condition="stay",
            next_state_id="expand_reasoning",
            rationale="Continue expanding unresolved branches.",
        ),
        StateTransition(
            source_state_id="expand_reasoning",
            condition="backtrack",
            next_state_id="gather_evidence",
            rationale="Go back for more evidence when the chain breaks.",
        ),
        StateTransition(
            source_state_id="check_completeness",
            condition="advance",
            next_state_id="finalize_answer",
            rationale="Finalize only after branch coverage is checked.",
        ),
        StateTransition(
            source_state_id="check_completeness",
            condition="stay",
            next_state_id="check_completeness",
            rationale="Keep validating coverage if uncertainty remains.",
        ),
        StateTransition(
            source_state_id="check_completeness",
            condition="backtrack",
            next_state_id="gather_evidence",
            rationale="Gather more evidence when coverage fails.",
        ),
        StateTransition(
            source_state_id="finalize_answer",
            condition="finish",
            next_state_id="finalize_answer",
            rationale="Final terminal state.",
        ),
        StateTransition(
            source_state_id="finalize_answer",
            condition="backtrack",
            next_state_id="check_completeness",
            rationale="Repair the answer if critic finds a grounding gap.",
        ),
    ]
    return StructuredProfile(
        profile_id=f"default::{task_pattern or 'generic'}",
        task_pattern=task_pattern or "generic",
        entry_state_id="understand_request",
        states=states,
        transitions=transitions,
        max_states=max_states,
    )


def summarize_structure(profile: StructuredProfile, current_state_id: str) -> str:
    """Serialize the active structured controller into a compact, prompt-friendly summary."""

    state_map = profile.state_map()
    transition_map = profile.transition_map()
    lines = [f"Current state: {current_state_id}"]
    current_state = state_map.get(current_state_id)
    if current_state is not None:
        lines.extend(
            [
                f"Current stage: {current_state.stage.value}",
                f"Current instruction: {current_state.instruction}",
                f"Allowed next states: {', '.join(current_state.allowed_next_states) or 'None'}",
            ]
        )
    if profile.global_priors:
        lines.append("Structured priors:")
        lines.extend(f"- {item}" for item in profile.global_priors[:4])
    if profile.global_constraints:
        lines.append("Structured constraints:")
        lines.extend(f"- {item}" for item in profile.global_constraints[:4])
    lines.append("Transitions from current state:")
    for transition in transition_map.get(current_state_id, []):
        lines.append(f"- if {transition.condition} -> {transition.next_state_id}")
    return "\n".join(lines)


def initialize_structure_from_memory(
    base_profile: StructuredProfile,
    memory_records: List[StructureMemoryRecord],
    prior_experiences: List[PriorExperience],
) -> StructuredProfile:
    """
    Warm-start the working structured profile from retrieved memory.

    Successful records contribute reusable refinements. Failure records inject
    reusable constraints. Experience templates further refine state-level
    instructions without altering topology.
    """

    profile = deepcopy(base_profile)
    for record in memory_records:
        _append_unique(profile.retrieved_record_ids, record.record_id)
        if record.summary:
            target_bucket = profile.global_priors if record.outcome == StructureRecordOutcome.SUCCESS else profile.global_constraints
            _append_unique(target_bucket, record.summary)
        if record.success_tip:
            _append_unique(profile.global_priors, record.success_tip)
        if record.failure_constraint:
            _append_unique(profile.global_constraints, record.failure_constraint)
        if record.outcome == StructureRecordOutcome.SUCCESS:
            for operation in record.applied_operations:
                apply_atomic_operation(profile, operation, source="memory")
    for experience in prior_experiences:
        target_states = [
            state
            for state in profile.states
            if not experience.applicable_stages or state.stage in experience.applicable_stages
        ]
        guidance = f"Memory guidance: {experience.reasoning_flow}"
        warning = f"Memory warning: {experience.failure_warning}"
        if experience.experience_kind.value == "constraint":
            _append_unique(profile.global_constraints, warning)
        else:
            _append_unique(profile.global_priors, guidance)
        for state in target_states:
            if experience.experience_kind.value == "constraint":
                _merge_instruction(state, warning)
            else:
                _merge_instruction(state, guidance)
    return profile


def _merge_instruction(state: StructuredState, addition: str) -> None:
    addition = addition.strip()
    if addition and addition not in state.instruction:
        state.instruction = f"{state.instruction}\nLocal constraint: {addition}"


def _ordered_insert_index(profile: StructuredProfile, reference_state_id: Optional[str], placement: Optional[str]) -> int:
    if not reference_state_id:
        return len(profile.states)
    state_ids = [state.state_id for state in profile.states]
    if reference_state_id not in state_ids:
        return len(profile.states)
    index = state_ids.index(reference_state_id)
    if placement == "before":
        return index
    return index + 1


def _default_successor(profile: StructuredProfile, state_id: str) -> Optional[str]:
    for transition in profile.transition_map().get(state_id, []):
        if transition.condition in {"advance", "finish", "default"}:
            return transition.next_state_id
    return None


def _make_verifier_state(
    *,
    state_id: str,
    label: str,
    purpose: str,
    instruction: str,
    tool_hints: Optional[List[str]] = None,
) -> StructuredState:
    return StructuredState(
        state_id=_sanitize_state_id(state_id),
        label=label,
        stage=ReasoningStage.CHECK_COMPLETENESS,
        purpose=purpose,
        instruction=instruction,
        entry_criteria=[
            "A grounded candidate chain exists but the critic reports a residual coverage or grounding gap."
        ],
        exit_criteria=[
            "The missing grounding or coverage issue is either resolved or explicitly sent back for repair."
        ],
        allowed_actions=[
            "verify_evidence_specificity",
            "check_branch_coverage",
            "diagnose_missing_grounding",
        ],
        allowed_next_states=["gather_evidence", "check_completeness", "finalize_answer"],
        tool_hints=tool_hints or ["verification checklist"],
        protected=False,
        source="critic",
    )


def _contains_flow_op(operations: List[StructuredOperation]) -> bool:
    return any(
        operation.operation_type
        in {
            AtomicOperationType.ADD_STATE,
            AtomicOperationType.DELETE_STATE,
            AtomicOperationType.MODIFY_TRANSITION,
        }
        for operation in operations
    )


def _contains_skill_op(operations: List[StructuredOperation]) -> bool:
    return any(operation.operation_type == AtomicOperationType.REVISE_INSTRUCTION for operation in operations)


def _suggest_skill_constraint(history_state: ReasoningState, critic_feedback: CriticFeedback) -> str:
    if critic_feedback.failure_category in {"branch_coverage", "coverage_failure"}:
        return (
            "Do not stop after the first grounded branch. Enumerate every bridge branch and mark each one as "
            "resolved or unresolved before summarizing."
        )
    if critic_feedback.failure_category in {"bridge_missing", "target_grounding"}:
        return (
            "Do not state an answer unless the bridge entity and target entity are both explicitly connected by "
            "retrieved biomedical triplets."
        )
    if critic_feedback.failure_category == "target_type_mismatch":
        return "Filter candidate answers by the requested biomedical entity type before finalizing."
    if critic_feedback.skill_gap:
        return critic_feedback.skill_gap
    return (
        "Keep the step local and evidence-grounded. Do not summarize or finalize until the remaining biomedical gap "
        "named by the critic is closed."
    )


def _suggest_flow_operation(
    profile: StructuredProfile,
    history_state: ReasoningState,
    critic_feedback: CriticFeedback,
) -> Optional[StructuredOperation]:
    current_state_id = history_state.current_state_id
    current_state = profile.state_map().get(current_state_id)
    if current_state is None:
        return None

    if critic_feedback.failure_category in {"branch_coverage", "coverage_failure", "target_grounding", "bridge_missing"}:
        verifier_name = "coverage_verifier"
        verifier_label = "Coverage Verifier"
        verifier_purpose = "Check whether every grounded biomedical branch has been processed before finalization."
        verifier_instruction = (
            "Review the current grounded chain and verify whether any bridge entity, phenotype branch, disease branch, "
            "or target grounding requirement is still unresolved. If a gap remains, state the exact missing branch and "
            "route back for targeted retrieval instead of summarizing."
        )
        if critic_feedback.failure_category in {"bridge_missing", "target_grounding"}:
            verifier_name = "grounding_verifier"
            verifier_label = "Grounding Verifier"
            verifier_purpose = "Verify that the bridge-to-target chain is explicitly grounded."
            verifier_instruction = (
                "Check whether the answer is backed by an explicit biomedical chain from the query anchor to the bridge "
                "entity and then to the requested target. Reject any answer missing one of those links."
            )
        if critic_feedback.failure_category == "target_type_mismatch":
            verifier_name = "type_verifier"
            verifier_label = "Type Verifier"
            verifier_purpose = "Verify that candidate answers satisfy the requested biomedical entity type."
            verifier_instruction = (
                "Inspect each candidate answer and verify that its entity type matches the requested target type. "
                "Reject answers that are grounded but belong to the wrong biomedical type."
            )
        successor = _default_successor(profile, current_state_id) or "finalize_answer"
        return StructuredOperation(
            operation_type=AtomicOperationType.ADD_STATE,
            rationale=critic_feedback.flow_gap
            or "Insert a verifier state to break a low-quality loop and enforce explicit grounding checks.",
            source_state_id=current_state_id,
            condition="advance",
            next_state_id=successor,
            reference_state_id=current_state_id,
            placement="after",
            new_state=_make_verifier_state(
                state_id=verifier_name,
                label=verifier_label,
                purpose=verifier_purpose,
                instruction=verifier_instruction,
                tool_hints=["coverage verification", "grounding verification", "type check"],
            ),
        )

    if critic_feedback.flow_gap:
        return StructuredOperation(
            operation_type=AtomicOperationType.MODIFY_TRANSITION,
            rationale=critic_feedback.flow_gap,
            source_state_id=current_state_id,
            condition="backtrack",
            next_state_id="gather_evidence",
        )

    return None


def materialize_atomic_operations(
    profile: StructuredProfile,
    history_state: ReasoningState,
    critic_feedback: CriticFeedback,
) -> List[StructuredOperation]:
    """
    Build a bounded, stable operation set from critic feedback.

    The critic may propose operations directly. When it omits a needed flow or
    skill intervention, this helper synthesizes a local biomedical default so
    the runtime still behaves like structured self-evolution rather than a
    loose stage loop.
    """

    operations = [deepcopy(operation) for operation in critic_feedback.atomic_operations[:2]]
    if critic_feedback.flow_gap and not _contains_flow_op(operations):
        flow_operation = _suggest_flow_operation(profile, history_state, critic_feedback)
        if flow_operation is not None:
            operations.append(flow_operation)
    if critic_feedback.skill_gap and not _contains_skill_op(operations):
        operations.append(
            StructuredOperation(
                operation_type=AtomicOperationType.REVISE_INSTRUCTION,
                rationale=critic_feedback.skill_gap,
                target_state_id=history_state.current_state_id,
                revised_instruction=_suggest_skill_constraint(history_state, critic_feedback),
            )
        )

    normalized: List[StructuredOperation] = []
    state_map = profile.state_map()
    for operation in operations:
        if operation.operation_type == AtomicOperationType.REVISE_INSTRUCTION:
            target_state_id = operation.target_state_id or history_state.current_state_id
            if target_state_id not in state_map:
                continue
            operation.target_state_id = target_state_id
            if not operation.revised_instruction:
                operation.revised_instruction = _suggest_skill_constraint(history_state, critic_feedback)
        elif operation.operation_type == AtomicOperationType.ADD_STATE:
            if operation.new_state is None:
                fallback = _suggest_flow_operation(profile, history_state, critic_feedback)
                if fallback is None or fallback.new_state is None:
                    continue
                operation = fallback
            if len(profile.states) >= profile.max_states:
                continue
            if operation.reference_state_id is None and operation.source_state_id is None:
                operation.reference_state_id = history_state.current_state_id
            if operation.next_state_id is None:
                operation.next_state_id = _default_successor(profile, history_state.current_state_id) or "finalize_answer"
            if operation.condition is None:
                operation.condition = "advance"
            if operation.placement is None:
                operation.placement = "after"
        elif operation.operation_type == AtomicOperationType.MODIFY_TRANSITION:
            if not operation.source_state_id:
                operation.source_state_id = history_state.current_state_id
            if not operation.next_state_id:
                operation.next_state_id = "gather_evidence"
            if operation.condition is None:
                operation.condition = "backtrack"
        normalized.append(operation)

    if not normalized and critic_feedback.should_continue:
        normalized.append(
            StructuredOperation(
                operation_type=AtomicOperationType.REVISE_INSTRUCTION,
                rationale="Fallback skill refinement after an unresolved reasoning step.",
                target_state_id=history_state.current_state_id,
                revised_instruction=_suggest_skill_constraint(history_state, critic_feedback),
            )
        )
    return normalized[:2]


def apply_atomic_operation(
    profile: StructuredProfile,
    operation: StructuredOperation,
    *,
    source: str = "runtime",
) -> bool:
    """
    Apply one constrained atomic operation to the structured profile.

    Returns `True` only when the profile is actually modified.
    """

    if operation.operation_type == AtomicOperationType.NO_OP:
        return False

    state_map = profile.state_map()

    if operation.operation_type == AtomicOperationType.REVISE_INSTRUCTION:
        target_id = operation.target_state_id or operation.source_state_id
        if not target_id or target_id not in state_map or not operation.revised_instruction:
            return False
        state = state_map[target_id]
        before = state.instruction
        _merge_instruction(state, operation.revised_instruction)
        changed = state.instruction != before
        if changed:
            state.source = source
        if changed:
            profile.applied_operations.append(operation)
            profile.version += 1
        return changed

    if operation.operation_type == AtomicOperationType.ADD_STATE:
        if operation.new_state is None or len(profile.states) >= profile.max_states:
            return False
        new_state = deepcopy(operation.new_state)
        new_state.state_id = _sanitize_state_id(new_state.state_id)
        if new_state.state_id in state_map:
            return False
        new_state.source = source
        insert_at = _ordered_insert_index(profile, operation.reference_state_id or operation.source_state_id, operation.placement)
        profile.states.insert(insert_at, new_state)
        predecessor = operation.reference_state_id or operation.source_state_id
        successor = operation.next_state_id or (_default_successor(profile, predecessor) if predecessor else None)
        if predecessor:
            predecessor_state = profile.state_map().get(predecessor)
            if predecessor_state is not None:
                _append_unique(predecessor_state.allowed_next_states, new_state.state_id)
            condition = operation.condition or "advance"
            updated = False
            for index, transition in enumerate(profile.transitions):
                if transition.source_state_id == predecessor and transition.condition == condition:
                    profile.transitions[index] = transition.model_copy(
                        update={
                            "next_state_id": new_state.state_id,
                            "rationale": f"{transition.rationale} Route through inserted state {new_state.state_id}.",
                            "source": source,
                        }
                    )
                    updated = True
                    break
            if not updated:
                profile.transitions.append(
                    StateTransition(
                        source_state_id=predecessor,
                        condition=condition,
                        next_state_id=new_state.state_id,
                        rationale=f"Route {predecessor} to newly inserted state {new_state.state_id}.",
                        source=source,
                    )
                )
        if successor:
            profile.transitions.append(
                StateTransition(
                    source_state_id=new_state.state_id,
                    condition="advance",
                    next_state_id=successor,
                    rationale="Advance from the inserted state after the local gap is resolved.",
                    source=source,
                )
            )
            _append_unique(new_state.allowed_next_states, successor)
        profile.transitions.append(
            StateTransition(
                source_state_id=new_state.state_id,
                condition="stay",
                next_state_id=new_state.state_id,
                rationale="Allow the inserted state to repeat until the local objective is satisfied.",
                source=source,
            )
        )
        if predecessor:
            profile.transitions.append(
                StateTransition(
                    source_state_id=new_state.state_id,
                    condition="backtrack",
                    next_state_id=predecessor,
                    rationale="Allow safe return to the predecessor state.",
                    source=source,
                )
            )
            _append_unique(new_state.allowed_next_states, predecessor)
        profile.applied_operations.append(operation)
        profile.version += 1
        return True

    if operation.operation_type == AtomicOperationType.DELETE_STATE:
        target_id = operation.target_state_id
        if not target_id or target_id not in state_map:
            return False
        state = state_map[target_id]
        if state.protected or target_id == profile.entry_state_id:
            return False
        successor = operation.next_state_id or _default_successor(profile, target_id)
        profile.states = [item for item in profile.states if item.state_id != target_id]
        updated_transitions: List[StateTransition] = []
        changed = False
        for transition in profile.transitions:
            if transition.source_state_id == target_id:
                changed = True
                continue
            if transition.next_state_id == target_id and successor:
                updated_transitions.append(
                    transition.model_copy(
                        update={
                            "next_state_id": successor,
                            "rationale": f"{transition.rationale} Redirected after deleting {target_id}.",
                            "source": source,
                        }
                    )
                )
                changed = True
                continue
            updated_transitions.append(transition)
        profile.transitions = updated_transitions
        for existing_state in profile.states:
            existing_state.allowed_next_states = [item for item in existing_state.allowed_next_states if item != target_id]
            if successor:
                for transition in profile.transitions:
                    if transition.source_state_id == existing_state.state_id and transition.next_state_id == successor:
                        _append_unique(existing_state.allowed_next_states, successor)
        if changed:
            profile.applied_operations.append(operation)
            profile.version += 1
        return changed

    if operation.operation_type == AtomicOperationType.MODIFY_TRANSITION:
        if not operation.source_state_id or not operation.next_state_id:
            return False
        state = state_map.get(operation.source_state_id)
        if state is None:
            return False
        condition = operation.condition or "advance"
        replaced = False
        for index, transition in enumerate(profile.transitions):
            if transition.source_state_id == operation.source_state_id and transition.condition == condition:
                profile.transitions[index] = transition.model_copy(
                    update={
                        "next_state_id": operation.next_state_id,
                        "rationale": operation.rationale,
                        "source": source,
                    }
                )
                replaced = True
                break
        if not replaced:
            profile.transitions.append(
                StateTransition(
                    source_state_id=operation.source_state_id,
                    condition=condition,
                    next_state_id=operation.next_state_id,
                    rationale=operation.rationale,
                    source=source,
                )
            )
        _append_unique(state.allowed_next_states, operation.next_state_id)
        profile.applied_operations.append(operation)
        profile.version += 1
        return True

    return False


def apply_feedback_operations(profile: StructuredProfile, critic_feedback: CriticFeedback) -> List[StructuredOperation]:
    """Apply only the critic-proposed bounded operations that are valid."""

    applied: List[StructuredOperation] = []
    for operation in critic_feedback.atomic_operations[:2]:
        if apply_atomic_operation(profile, operation):
            applied.append(operation)
    return applied


def route_next_state(
    profile: StructuredProfile,
    history_state: ReasoningState,
    critic_feedback: CriticFeedback,
) -> str:
    """
    Route the next state using the explicit transition graph.

    The router first respects critic-selected explicit state IDs, then uses
    transition conditions, and finally falls back to coarse stage order.
    """

    state_map = profile.state_map()
    if critic_feedback.recommended_state_id and critic_feedback.recommended_state_id in state_map:
        return critic_feedback.recommended_state_id

    current_state_id = history_state.current_state_id
    transitions = profile.transition_map().get(current_state_id, [])
    candidate_conditions: List[str] = []
    if critic_feedback.transition_action == TransitionAction.FINISH:
        candidate_conditions.append("finish")
    elif critic_feedback.transition_action == TransitionAction.ADVANCE:
        candidate_conditions.extend(["advance", "default"])
    elif critic_feedback.transition_action == TransitionAction.STAY:
        candidate_conditions.append("stay")
    elif critic_feedback.transition_action == TransitionAction.BACKTRACK:
        candidate_conditions.append("backtrack")
    if critic_feedback.failure_category:
        candidate_conditions.append(_sanitize_state_id(critic_feedback.failure_category))
    for condition in candidate_conditions:
        for transition in transitions:
            if transition.condition == condition and transition.next_state_id in state_map:
                return transition.next_state_id

    if critic_feedback.recommended_stage is not None:
        for state in profile.states:
            if state.stage == critic_feedback.recommended_stage:
                return state.state_id

    ordered = _core_stage_order()
    current_stage = history_state.current_stage
    try:
        index = ordered.index(current_stage)
    except ValueError:
        index = 1
    if critic_feedback.transition_action == TransitionAction.BACKTRACK:
        target_stage = ordered[max(index - 1, 0)]
    elif critic_feedback.transition_action == TransitionAction.FINISH:
        target_stage = ReasoningStage.FINALIZE
    elif critic_feedback.transition_action == TransitionAction.ADVANCE:
        target_stage = ordered[min(index + 1, len(ordered) - 1)]
    else:
        target_stage = current_stage
    for state in profile.states:
        if state.stage == target_stage:
            return state.state_id
    return current_state_id


def build_structure_memory_record(
    *,
    source_task_id: str,
    task_pattern: str,
    question_signature: str,
    outcome: StructureRecordOutcome,
    optimized_structure: StructuredProfile,
    applied_operations: List[StructuredOperation],
    summary: str,
    success_tip: str = "",
    failure_constraint: str = "",
) -> StructureMemoryRecord:
    return StructureMemoryRecord(
        record_id=f"{source_task_id}:{outcome.value}:{optimized_structure.version}",
        source_task_id=source_task_id,
        task_pattern=task_pattern,
        question_signature=question_signature,
        outcome=outcome,
        optimized_structure=deepcopy(optimized_structure),
        applied_operations=deepcopy(applied_operations),
        summary=summary,
        success_tip=success_tip,
        failure_constraint=failure_constraint,
    )
