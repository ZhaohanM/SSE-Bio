from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class ReasoningStage(str, Enum):
    UNDERSTAND = "understand_request"
    GATHER_EVIDENCE = "gather_evidence"
    EXPAND_REASONING = "expand_reasoning"
    CHECK_COMPLETENESS = "check_completeness"
    FINALIZE = "finalize_answer"


class TransitionAction(str, Enum):
    ADVANCE = "advance"
    STAY = "stay"
    BACKTRACK = "backtrack"
    FINISH = "finish"


class ExperienceKind(str, Enum):
    TEMPLATE = "template"
    CONSTRAINT = "constraint"
    REFLECTION = "reflection"


class AtomicOperationType(str, Enum):
    ADD_STATE = "ADD_STATE"
    DELETE_STATE = "DELETE_STATE"
    MODIFY_TRANSITION = "MODIFY_TRANSITION"
    REVISE_INSTRUCTION = "REVISE_INSTRUCTION"
    NO_OP = "NO_OP"


class StructureRecordOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"


class StructuredState(BaseModel):
    """
    One explicit node in the structured state graph.

    `stage` captures the coarse reasoning phase, while `state_id` and
    `instruction` capture the fine-grained node identity and skill.
    """

    state_id: str
    label: str
    stage: ReasoningStage
    purpose: str
    instruction: str
    entry_criteria: List[str] = Field(default_factory=list)
    exit_criteria: List[str] = Field(default_factory=list)
    allowed_actions: List[str] = Field(default_factory=list)
    allowed_next_states: List[str] = Field(default_factory=list)
    tool_hints: List[str] = Field(default_factory=list)
    protected: bool = False
    source: str = "base"


class StateTransition(BaseModel):
    """Directed edge in the reasoning graph."""

    source_state_id: str
    condition: str
    next_state_id: str
    rationale: str
    priority: int = 0
    source: str = "base"


class StructuredOperation(BaseModel):
    """
    Local, reversible optimization primitive used to evolve the structured controller.

    This keeps evolution constrained to well-scoped structural changes instead
    of unconstrained prompt or workflow rewriting.
    """

    operation_type: AtomicOperationType
    rationale: str
    target_state_id: Optional[str] = None
    source_state_id: Optional[str] = None
    condition: Optional[str] = None
    next_state_id: Optional[str] = None
    reference_state_id: Optional[str] = None
    placement: Optional[str] = None
    revised_instruction: Optional[str] = None
    new_state: Optional[StructuredState] = None


class StructuredProfile(BaseModel):
    """
    Explicit state-graph controller used to constrain SSE-Bio self-evolution.

    The profile can be warm-started from prior memory and then updated with a
    bounded sequence of atomic operations during runtime.
    """

    profile_id: str
    task_pattern: str
    entry_state_id: str
    states: List[StructuredState] = Field(default_factory=list)
    transitions: List[StateTransition] = Field(default_factory=list)
    global_priors: List[str] = Field(default_factory=list)
    global_constraints: List[str] = Field(default_factory=list)
    applied_operations: List[StructuredOperation] = Field(default_factory=list)
    retrieved_record_ids: List[str] = Field(default_factory=list)
    max_states: int = 10
    version: int = 1

    def state_map(self) -> Dict[str, StructuredState]:
        return {state.state_id: state for state in self.states}

    def transition_map(self) -> Dict[str, List[StateTransition]]:
        mapping: Dict[str, List[StateTransition]] = {}
        for transition in self.transitions:
            mapping.setdefault(transition.source_state_id, []).append(transition)
        for rules in mapping.values():
            rules.sort(key=lambda item: item.priority, reverse=True)
        return mapping


class StructureMemoryRecord(BaseModel):
    """
    Persistent memory item storing an optimized structured profile and its rationale.

    Successful records act as warm-start priors. Failure records act as
    structural constraints and warnings for future tasks.
    """

    record_id: str
    source_task_id: str
    task_pattern: str
    question_signature: str
    outcome: StructureRecordOutcome
    optimized_structure: StructuredProfile
    applied_operations: List[StructuredOperation] = Field(default_factory=list)
    summary: str
    success_tip: str = ""
    failure_constraint: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)


class KnowledgeTriplet(BaseModel):
    """Atomic KG evidence unit retrieved from PrimeKG or an oracle source."""

    head: str
    relation: str
    tail: str
    source: Optional[str] = None
    source_id: Optional[str] = None
    score: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_text(self) -> str:
        return f"<{self.head}; {self.relation}; {self.tail}>"

    def key(self) -> str:
        return f"{self.head.lower()}|{self.relation.lower()}|{self.tail.lower()}"

    def search_text(self) -> str:
        pieces = [
            self.head,
            self.relation,
            self.tail,
            self.source or "",
            str(self.metadata.get("head_type", "")),
            str(self.metadata.get("tail_type", "")),
            str(self.metadata.get("display_relation", "")),
            str(self.metadata.get("head_aliases", "")),
            str(self.metadata.get("tail_aliases", "")),
        ]
        return " ".join(piece for piece in pieces if piece)


class ExecutionSkill(BaseModel):
    """Local OpenClaw-compatible skill available to the execution agent."""

    name: str
    path: str
    summary: str
    content: str
    source: str = "local"
    score: float = 0.0


class PriorExperience(BaseModel):
    """Structured memory template used to stabilize future reasoning steps."""

    task_pattern: str
    reasoning_flow: str
    verification_criteria: List[str] = Field(default_factory=list)
    failure_warning: str
    source_task_id: str
    answer_cardinality: Optional[str] = None
    experience_kind: ExperienceKind = ExperienceKind.TEMPLATE
    applicable_relations: List[str] = Field(default_factory=list)
    applicable_stages: List[ReasoningStage] = Field(default_factory=list)
    match_score: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def identity_key(self) -> tuple[str, str, str]:
        return (
            self.task_pattern.strip().lower(),
            self.reasoning_flow.strip().lower(),
            self.failure_warning.strip().lower(),
        )

    def template_summary(self) -> Dict[str, Any]:
        """
        Paper-aligned long-term memory view.

        SSE-Bio templates expose only the structural fields described in the
        paper: task type, high-level reasoning flow, verification criteria, and
        failure warning. Additional metadata may still be stored internally for
        bookkeeping, but it should not be surfaced as part of the reusable
        template content shown to the agents.
        """

        return {
            "task_type": self.task_pattern,
            "reasoning_flow": self.reasoning_flow,
            "verification_criteria": list(self.verification_criteria),
            "failure_warning": self.failure_warning,
        }

    def search_text(self) -> str:
        fields = [
            self.task_pattern,
            self.reasoning_flow,
            " ".join(self.verification_criteria),
            self.failure_warning,
            " ".join(self.applicable_relations),
            self.answer_cardinality or "",
        ]
        return " ".join(value for value in fields if value)

    def brief(self) -> str:
        return (
            f"{self.task_pattern} | flow={self.reasoning_flow} | "
            f"verify={self.verification_criteria or ['N/A']} | "
            f"warning={self.failure_warning}"
        )


class ManagerPlan(BaseModel):
    """Manager output for the current reasoning step."""

    task_type: str
    reasoning_objective: str
    sub_questions: List[str] = Field(default_factory=list)
    required_relations: List[str] = Field(default_factory=list)
    answer_constraints: List[str] = Field(default_factory=list)
    completion_checklist: List[str] = Field(default_factory=list)
    bridge_entity_type: Optional[str] = None
    target_entity_type: Optional[str] = None
    stop_condition: str


class ProxyDecision(BaseModel):
    """Trainable proxy output deciding whether KG / experience retrieval is needed."""

    thought: str
    retrieve_kg: bool
    retrieve_experience: bool
    kg_query: Optional[str] = None
    experience_query: Optional[str] = None
    missing_information: Optional[str] = None


class ExecutionResult(BaseModel):
    """Executor output (τ_t, a_t)."""

    trajectory: str
    answer: str | List[str]
    supporting_triplets: List[str] = Field(default_factory=list)
    used_experiences: List[str] = Field(default_factory=list)
    uncertainty: Optional[str] = None


class CriticFeedback(BaseModel):
    """Critic output (v_t, f_t) plus governance hints for memory updates."""

    verdict: Verdict
    score: float
    reasoning_signal: str
    feedback: str
    suggested_warning: str
    missing_evidence: List[str] = Field(default_factory=list)
    recommended_focus: List[str] = Field(default_factory=list)
    failure_category: Optional[str] = None
    flow_gap: Optional[str] = None
    skill_gap: Optional[str] = None
    experience_action: str = "append"
    transition_action: TransitionAction = TransitionAction.STAY
    recommended_stage: Optional[ReasoningStage] = None
    recommended_state_id: Optional[str] = None
    atomic_operations: List[StructuredOperation] = Field(default_factory=list)
    should_continue: bool = False


class ReasoningState(BaseModel):
    """Explicit history object h_t used across proxy, manager, and replanning."""

    current_step: int = 0
    question: str
    task_type: str = "generic_biomedical_reasoning"
    current_stage: ReasoningStage = ReasoningStage.UNDERSTAND
    current_state_id: str = "understand_request"
    current_state_instruction: Optional[str] = None
    information_gap: Optional[str] = None
    current_hypotheses: List[str] = Field(default_factory=list)
    retrieval_state: List[str] = Field(default_factory=list)
    focus: List[str] = Field(default_factory=list)
    feedback_history: List[str] = Field(default_factory=list)
    critic_history: List[Dict[str, Any]] = Field(default_factory=list)
    relation_hints: List[str] = Field(default_factory=list)
    entity_type_hints: List[str] = Field(default_factory=list)
    reasoning_chain: List[str] = Field(default_factory=list)
    blocked_paths: List[str] = Field(default_factory=list)
    visited_states: List[str] = Field(default_factory=list)
    routing_notes: List[str] = Field(default_factory=list)
    structure_operation_history: List[Dict[str, Any]] = Field(default_factory=list)
    last_plan: Optional[Dict[str, Any]] = None
    last_trajectory: Optional[str] = None
    last_answer: Optional[str | List[str]] = None
    last_proxy_thought: Optional[str] = None

    def structured_summary(self) -> Dict[str, Any]:
        """
        Paper-aligned short-term memory view u_t.

        The paper defines the structured state summary using compact fields such
        as task type, information gap, feedback, and retrieval state. Runtime
        bookkeeping fields stay in the full object, but prompt-facing logic and
        retrieval decisions should read from this compact summary.
        """

        return {
            "task_type": self.task_type,
            "information_gap": self.information_gap,
            "feedback_history": list(self.feedback_history),
            "retrieval_state": list(self.retrieval_state),
        }

    def compose_retrieval_query(self) -> str:
        return (self.information_gap or self.question).strip()


class ReasoningStepTrace(BaseModel):
    """Serializable trace for one iteration of Algorithm 1."""

    step: int
    history_state_before: ReasoningState
    structure_before: StructuredProfile
    proxy_decision: ProxyDecision
    triplets_t: List[KnowledgeTriplet] = Field(default_factory=list)
    experiences_t: List[PriorExperience] = Field(default_factory=list)
    skills_t: List[ExecutionSkill] = Field(default_factory=list)
    plan: ManagerPlan
    execution_result: ExecutionResult
    has_answer: bool
    critic_feedback: CriticFeedback
    applied_operations: List[StructuredOperation] = Field(default_factory=list)
    structure_after: Optional[StructuredProfile] = None
    hop1_hit: bool = False
    hop2_hit: bool = False


class BioHopRExample(BaseModel):
    relation_hop1: str
    relation_hop2: str
    hop1: str
    hop1_type: str
    hop2: str
    hop2_type: str
    target_type: str
    answer: List[str]
    system: str
    prompt: str
    hop1_question: str
    hop2_question: str
    hop1_question_multi: Optional[str] = None
    hop2_question_multi: Optional[str] = None

    @classmethod
    def from_raw(cls, raw: Dict[str, Any]) -> "BioHopRExample":
        payload = dict(raw)
        answer = payload.get("answer", [])
        if isinstance(answer, str):
            answer = [answer]
        payload["answer"] = answer
        return cls(**payload)

    def build_question(self, multi_answer: bool = True) -> str:
        if multi_answer and self.hop2_question_multi:
            return self.hop2_question_multi
        return self.hop2_question

    def task_pattern(self) -> str:
        return f"{self.hop2_type}:{self.hop1_type}:{self.target_type}"

    def to_context(self) -> Dict[str, Any]:
        return self.model_dump()
