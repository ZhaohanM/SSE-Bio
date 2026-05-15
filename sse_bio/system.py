from __future__ import annotations

"""
End-to-end SSE-Bio inference loop.

This module mirrors Algorithm 1 from the paper:

1. Initialize the current step t, history/state h_0, and working experience store E'.
2. Let the proxy decide whether KG triplets and/or prior experience should be retrieved.
3. Compose a manager plan for the current state.
4. Execute the plan to obtain trajectory τ_t and answer candidate a_t.
5. Let the critic judge whether the current candidate is sufficiently grounded.
6. On success, update experience and return.
7. On failure, replan and govern the experience store, then continue.
8. If all replanning steps are exhausted, return the best-so-far candidate.
"""

import json
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agents import CriticAgent, ExecutionAgent, ManagerAgent, ProxyAgent
from .biohopr import load_biohopr_examples
from .config import SSEBioConfig
from .experience_manager import ExperienceManager
from .structure import (
    apply_feedback_operations,
    build_default_structure,
    build_structure_memory_record,
    initialize_structure_from_memory,
    materialize_atomic_operations,
    route_next_state,
    summarize_structure,
)
from .structure_store import StructureStore
from .model_factory import create_role_backends
from .models import (
    AtomicOperationType,
    BioHopRExample,
    CriticFeedback,
    StructuredOperation,
    StructureMemoryRecord,
    StructuredProfile,
    StructureRecordOutcome,
    PriorExperience,
    ProxyDecision,
    ReasoningStage,
    ReasoningState,
    ReasoningStepTrace,
    TransitionAction,
    Verdict,
)
from .oracles import build_oracle_experiences, build_oracle_triplets
from .skill_manager import SkillManager
from .templates import default_prior_experience_templates
from .triplet_store import TripletStore


class SSEBioSystem:
    def __init__(self, config: SSEBioConfig, triplets_path: Path, experience_path: Path):
        self.config = config
        backends = create_role_backends(config)
        self.triplet_store = TripletStore(triplets_path, retrieval_config=config.retrieval)
        self.experience_manager = ExperienceManager(experience_path, retrieval_config=config.retrieval)
        self.structure_store = StructureStore(Path(config.runtime.structure_store_path))
        self.skill_manager = SkillManager(config.runtime.skill_dirs)
        self.manager = ManagerAgent(backends["manager"])
        self.proxy = ProxyAgent(backends["proxy"])
        self.executor = ExecutionAgent(backends["execution"])
        self.critic = CriticAgent(backends["critic"])
        self.workspace_dir = Path(config.runtime.workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    async def run_task(
        self,
        question: str,
        max_replanning_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        dataset_context: Optional[dict] = None,
        use_proxy: bool = True,
        use_triplets: bool = True,
        use_experience: bool = True,
        use_critic: bool = True,
        oracle_triplets: Optional[list] = None,
        oracle_experiences: Optional[List[PriorExperience]] = None,
        persist_memory_updates: bool = True,
    ) -> Dict[str, Any]:
        """
        Run SSE-Bio on one question.

        This method is the concrete implementation of the paper algorithm, with
        explicit runtime artifacts for each step.
        """

        start_time = time.time()
        task_id = str(uuid.uuid4())
        task_workspace = self.workspace_dir / f"sse_bio_{task_id}"
        task_workspace.mkdir(parents=True, exist_ok=True)

        # Algorithm 1, lines 1-3: initialize t, h_0, and the working experience store E'.
        # Structured self-evolution addition: initialize an explicit state-graph profile from prior structural memory.
        seed_templates = default_prior_experience_templates() if self.config.runtime.bootstrap_default_templates else []
        experience_store = await self.experience_manager.prepare_experience_store(
            seed_templates,
            persist=persist_memory_updates,
        )
        working_experience_store = list(experience_store)
        task_pattern = self._resolve_task_pattern(question, dataset_context)
        base_structure = build_default_structure(
            task_pattern=task_pattern,
            relation_hints=[
                dataset_context.get("relation_hop1"),
                dataset_context.get("relation_hop2"),
            ]
            if dataset_context
            else [],
            entity_type_hints=[
                dataset_context.get("hop2_type"),
                dataset_context.get("hop1_type"),
                dataset_context.get("target_type"),
            ]
            if dataset_context
            else [],
        )
        structure_memory_records = await self.structure_store.retrieve_records(question=question, task_pattern=task_pattern, k=3)
        structure_seed_experiences = self.experience_manager.rank_experiences(
            experience_store,
            query=task_pattern,
            k=max(1, self.config.runtime.template_top_k),
            task_type=task_pattern,
        )
        working_structure = initialize_structure_from_memory(base_structure, structure_memory_records, structure_seed_experiences)
        history_state = self._initialize_history_state(question, dataset_context, working_structure)
        candidates: List[Dict[str, Any]] = []
        pending_experiences: List[PriorExperience] = []
        pending_structure_records: List[StructureMemoryRecord] = []
        cumulative_triplets: list = []
        top_k = top_k or self.config.runtime.default_top_k

        full_history: Dict[str, Any] = {
            "task_id": task_id,
            "question": question,
            "task_pattern": task_pattern,
            "dataset_context": dataset_context or {},
            "settings": {
                "use_proxy": use_proxy,
                "use_triplets": use_triplets,
                "use_experience": use_experience,
                "use_critic": use_critic,
                "top_k": top_k,
                "persist_memory_updates": persist_memory_updates,
                "roles": self.config.roles.model_dump(),
            },
            "seed_experiences": [item.model_dump() for item in seed_templates],
            "retrieved_structure_records": [item.record_id for item in structure_memory_records],
            "initialized_structure": working_structure.model_dump(),
            "attempts": [],
        }

        total_steps = max_replanning_steps or self.config.runtime.max_replanning_steps
        for step in range(total_steps):
            history_state_before = history_state.model_copy(deep=True)
            current_state = self._resolve_current_state(working_structure, history_state)
            structure_before = working_structure.model_copy(deep=True)

            # Algorithm 1, line 5: proxy decides whether KG triplets and/or prior experience should be retrieved.
            proxy_decision = await self._decide_retrieval(
                question=question,
                history_state=history_state,
                current_state_instruction=current_state.instruction,
                structure_context=summarize_structure(working_structure, history_state.current_state_id),
                experience_store=working_experience_store,
                dataset_context=dataset_context,
                use_proxy=use_proxy,
                use_triplets=use_triplets,
                use_experience=use_experience,
            )

            # Algorithm 1, lines 6-10: retrieve question-specific KG triplets T_t and experience X_t.
            triplets_t = self._retrieve_triplets(
                question=question,
                history_state=history_state,
                proxy_decision=proxy_decision,
                top_k=top_k,
                use_triplets=use_triplets,
                dataset_context=dataset_context,
                oracle_triplets=oracle_triplets,
            )
            experiences_t = self._retrieve_experiences(
                question=question,
                history_state=history_state,
                proxy_decision=proxy_decision,
                experience_store=working_experience_store,
                use_experience=use_experience,
                oracle_experiences=oracle_experiences,
            )
            history_state.retrieval_state = [
                f"kg:{len(triplets_t)}",
                f"template:{len(experiences_t)}",
            ]
            history_state.information_gap = (
                proxy_decision.kg_query
                or proxy_decision.missing_information
                or history_state.information_gap
            )

            # Algorithm 1, lines 11-12: compose the current manager plan and execute it.
            plan = await self.manager.plan(
                question=question,
                history_state=history_state,
                current_state=current_state.model_dump(),
                structure_context=summarize_structure(working_structure, history_state.current_state_id),
                triplets_t=triplets_t,
                experiences_t=experiences_t,
                dataset_context=dataset_context,
            )
            skills_t = self.skill_manager.rank_skills(
                question=question,
                history_state=history_state,
                plan=plan,
                top_k=3,
            )
            execution_result = await self.executor.execute(
                question=question,
                history_state=history_state,
                current_state=current_state.model_dump(),
                structure_context=summarize_structure(working_structure, history_state.current_state_id),
                plan=plan,
                triplets_t=triplets_t,
                experiences_t=experiences_t,
                skills_t=skills_t,
                dataset_context=dataset_context,
            )
            has_answer = self.manager.has_answer(execution_result)

            # Algorithm 1, lines 13-14 / 19: critic review for success or failure diagnosis.
            critic_feedback = await self._review_step(
                question=question,
                execution_result=execution_result,
                history_state=history_state,
                current_state=current_state.model_dump(),
                structure_context=summarize_structure(working_structure, history_state.current_state_id),
                triplets_t=triplets_t,
                dataset_context=dataset_context,
                use_critic=use_critic,
                has_answer=has_answer,
            )

            cumulative_triplets = self._merge_triplets(cumulative_triplets, triplets_t)
            hop1_hit = self._compute_hop1_hit(dataset_context, cumulative_triplets)
            hop2_hit = self._compute_hop2_hit(dataset_context, execution_result.answer, cumulative_triplets)

            candidates.append(
                {
                    "answer": execution_result.answer,
                    "score": critic_feedback.score,
                    "summary": critic_feedback.reasoning_signal,
                    "trajectory": execution_result.trajectory,
                    "hop1_hit": hop1_hit,
                    "hop2_hit": hop2_hit,
                }
            )

            # Algorithm 1, lines 13-17: success path with experience update.
            if has_answer and critic_feedback.verdict == Verdict.PASS and critic_feedback.score >= self.config.evaluation.success_threshold:
                if persist_memory_updates:
                    success_experiences = self.manager.update_experience(
                        task_id=task_id,
                        plan=plan,
                        triplets_t=triplets_t,
                        experiences_t=experiences_t,
                        execution_result=execution_result,
                        critic_feedback=critic_feedback,
                        template_edit_threshold=self.config.runtime.template_edit_threshold,
                    )
                    pending_experiences.extend(success_experiences)
                    pending_structure_records.append(
                        build_structure_memory_record(
                            source_task_id=task_id,
                            task_pattern=task_pattern,
                            question_signature=question,
                            outcome=StructureRecordOutcome.SUCCESS,
                            optimized_structure=working_structure,
                            applied_operations=working_structure.applied_operations,
                            summary=critic_feedback.reasoning_signal,
                            success_tip=critic_feedback.feedback or plan.stop_condition,
                        )
                    )
                step_trace = ReasoningStepTrace(
                    step=step,
                    history_state_before=history_state_before,
                    structure_before=structure_before,
                    proxy_decision=proxy_decision,
                    triplets_t=triplets_t,
                    experiences_t=experiences_t,
                    skills_t=skills_t,
                    plan=plan,
                    execution_result=execution_result,
                    has_answer=has_answer,
                    critic_feedback=critic_feedback,
                    applied_operations=[],
                    structure_after=working_structure.model_copy(deep=True),
                    hop1_hit=hop1_hit,
                    hop2_hit=hop2_hit,
                )
                full_history["attempts"].append(step_trace.model_dump())
                self._write_step_artifacts(task_workspace, step, step_trace.model_dump())
                if persist_memory_updates:
                    await self.experience_manager.save_experiences(pending_experiences)
                    await self.structure_store.save_records(pending_structure_records)
                full_history["new_experiences"] = [item.model_dump() for item in pending_experiences]
                full_history["new_structure_records"] = [item.model_dump() for item in pending_structure_records]
                self._write_full_history(task_workspace, full_history)
                return {
                    "success": True,
                    "answer": execution_result.answer,
                    "final_summary": critic_feedback.reasoning_signal,
                    "workspace_path": str(task_workspace),
                    "execution_time": time.time() - start_time,
                    "hop1_hit": hop1_hit,
                    "hop2_hit": hop2_hit,
                }

            # Algorithm 1, lines 20-22: replan h_(t+1) and govern E' with critic feedback.
            critic_feedback.atomic_operations = materialize_atomic_operations(working_structure, history_state, critic_feedback)
            applied_operations = apply_feedback_operations(working_structure, critic_feedback)
            next_state_id = route_next_state(working_structure, history_state, critic_feedback)
            next_state = self._resolve_profile_state(working_structure, next_state_id)
            history_state = self.manager.replan(
                history_state,
                critic_feedback,
                next_state_id=next_state.state_id,
                next_stage=next_state.stage,
                next_instruction=next_state.instruction,
                applied_operations=applied_operations,
            )
            history_state.reasoning_chain.extend(
                item for item in execution_result.supporting_triplets if item not in history_state.reasoning_chain
            )
            if execution_result.answer:
                if isinstance(execution_result.answer, list):
                    answer_hypotheses = [str(item) for item in execution_result.answer if str(item).strip()]
                else:
                    answer_hypotheses = [str(execution_result.answer).strip()]
                for item in answer_hypotheses:
                    if item and item not in history_state.current_hypotheses:
                        history_state.current_hypotheses.append(item)
            history_state.last_plan = plan.model_dump()
            history_state.last_trajectory = execution_result.trajectory
            history_state.last_answer = execution_result.answer
            history_state.last_proxy_thought = proxy_decision.thought
            if persist_memory_updates:
                working_experience_store, _ = self.manager.govern(
                    working_experience_store,
                    critic_feedback,
                    task_id,
                )
            step_trace = ReasoningStepTrace(
                step=step,
                history_state_before=history_state_before,
                structure_before=structure_before,
                proxy_decision=proxy_decision,
                triplets_t=triplets_t,
                experiences_t=experiences_t,
                skills_t=skills_t,
                plan=plan,
                execution_result=execution_result,
                has_answer=has_answer,
                critic_feedback=critic_feedback,
                applied_operations=applied_operations,
                structure_after=working_structure.model_copy(deep=True),
                hop1_hit=hop1_hit,
                hop2_hit=hop2_hit,
            )
            full_history["attempts"].append(step_trace.model_dump())
            self._write_step_artifacts(task_workspace, step, step_trace.model_dump())

        # Algorithm 1, lines 23-24: return the best-so-far candidate.
        if persist_memory_updates:
            await self.experience_manager.save_experiences(pending_experiences)
            pending_structure_records.append(
                build_structure_memory_record(
                    source_task_id=task_id,
                    task_pattern=task_pattern,
                    question_signature=question,
                    outcome=StructureRecordOutcome.FAILURE,
                    optimized_structure=working_structure,
                    applied_operations=working_structure.applied_operations,
                    summary="SSE-Bio exhausted the replanning budget and returned the best available candidate.",
                    failure_constraint="Avoid repeating the same unresolved branch without adding grounded evidence.",
                )
            )
            await self.structure_store.save_records(pending_structure_records)
        best = self.manager.select_best(candidates)
        full_history["new_experiences"] = [item.model_dump() for item in pending_experiences]
        full_history["new_structure_records"] = [item.model_dump() for item in pending_structure_records]
        full_history["best_candidate"] = best
        self._write_full_history(task_workspace, full_history)
        return {
            "success": False,
            "answer": best.get("answer", "No grounded answer candidate was produced."),
            "final_summary": best.get("summary", "SSE-Bio returned the best available candidate after replanning."),
            "workspace_path": str(task_workspace),
            "execution_time": time.time() - start_time,
            "hop1_hit": best.get("hop1_hit", False),
            "hop2_hit": best.get("hop2_hit", False),
        }

    async def run_biohopr_example(
        self,
        example: BioHopRExample,
        multi_answer: bool = True,
        max_replanning_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        persist_memory_updates: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convenience wrapper for a typed BioHopR sample."""

        dataset_context = example.to_context()
        dataset_context["task_pattern"] = example.task_pattern()
        dataset_context["answer_cardinality"] = "multi" if multi_answer else "single"
        dataset_context["task_type_descriptor"] = f"{dataset_context['answer_cardinality']}:{example.task_pattern()}"
        result = await self.run_task(
            question=example.build_question(multi_answer=multi_answer),
            max_replanning_steps=max_replanning_steps,
            top_k=top_k,
            dataset_context=dataset_context,
            persist_memory_updates=persist_memory_updates,
            **kwargs,
        )
        result["gold_answer"] = example.answer
        return result

    async def run_biohopr_boundary_test(
        self,
        example: BioHopRExample,
        *,
        oracle_triplets_enabled: bool = False,
        oracle_experience_enabled: bool = False,
        max_replanning_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        multi_answer: bool = True,
        persist_memory_updates: bool = False,
    ) -> Dict[str, Any]:
        oracle_triplets = build_oracle_triplets(example) if oracle_triplets_enabled else None
        oracle_experiences = build_oracle_experiences(example) if oracle_experience_enabled else None
        return await self.run_biohopr_example(
            example=example,
            multi_answer=multi_answer,
            max_replanning_steps=max_replanning_steps,
            top_k=top_k,
            oracle_triplets=oracle_triplets,
            oracle_experiences=oracle_experiences,
            persist_memory_updates=persist_memory_updates,
        )

    async def run_biohopr_file(
        self,
        dataset_path: Path,
        row_index: int,
        multi_answer: bool = True,
        max_replanning_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        persist_memory_updates: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        examples = load_biohopr_examples(dataset_path)
        if row_index < 0 or row_index >= len(examples):
            raise IndexError(f"row_index {row_index} is out of range for {len(examples)} BioHopR examples.")
        return await self.run_biohopr_example(
            example=examples[row_index],
            multi_answer=multi_answer,
            max_replanning_steps=max_replanning_steps,
            top_k=top_k,
            persist_memory_updates=persist_memory_updates,
            **kwargs,
        )

    def _resolve_task_pattern(self, question: str, dataset_context: Optional[dict]) -> str:
        if dataset_context and dataset_context.get("task_type_descriptor"):
            return str(dataset_context["task_type_descriptor"])
        if dataset_context and dataset_context.get("task_pattern"):
            answer_cardinality = str(dataset_context.get("answer_cardinality", "")).strip().lower()
            task_pattern = str(dataset_context["task_pattern"])
            if answer_cardinality:
                return f"{answer_cardinality}:{task_pattern}"
            return task_pattern
        if dataset_context:
            parts = [
                dataset_context.get("hop2_type"),
                dataset_context.get("hop1_type"),
                dataset_context.get("target_type"),
            ]
            task_pattern = ":".join(str(part) for part in parts if part)
            if task_pattern:
                return task_pattern
        return "generic_biomedical_reasoning"

    def _resolve_profile_state(self, profile: StructuredProfile, state_id: str):
        state = profile.state_map().get(state_id)
        if state is not None:
            return state
        fallback = profile.state_map().get(profile.entry_state_id)
        if fallback is not None:
            return fallback
        raise ValueError("Structured profile has no resolvable entry state.")

    def _resolve_current_state(self, profile: StructuredProfile, history_state: ReasoningState):
        state = self._resolve_profile_state(profile, history_state.current_state_id or profile.entry_state_id)
        history_state.current_state_id = state.state_id
        history_state.current_stage = state.stage
        history_state.current_state_instruction = state.instruction
        if not history_state.visited_states:
            history_state.visited_states.append(state.state_id)
        return state

    def _initialize_history_state(self, question: str, dataset_context: Optional[dict], working_structure: StructuredProfile) -> ReasoningState:
        relation_hints = [
            value
            for value in [
                dataset_context.get("relation_hop1") if dataset_context else None,
                dataset_context.get("relation_hop2") if dataset_context else None,
            ]
            if value
        ]
        entity_type_hints = [
            value
            for value in [
                dataset_context.get("hop2_type") if dataset_context else None,
                dataset_context.get("hop1_type") if dataset_context else None,
                dataset_context.get("target_type") if dataset_context else None,
            ]
            if value
        ]
        entry_state = self._resolve_profile_state(working_structure, working_structure.entry_state_id)
        return ReasoningState(
            current_step=0,
            question=question,
            task_type=self._resolve_task_pattern(question, dataset_context),
            current_stage=entry_state.stage,
            current_state_id=entry_state.state_id,
            current_state_instruction=entry_state.instruction,
            information_gap=self._default_proxy_kg_query(
                ReasoningState(question=question),
                dataset_context,
            )
            or question,
            current_hypotheses=[],
            retrieval_state=[],
            focus=[],
            feedback_history=[],
            critic_history=[],
            relation_hints=relation_hints,
            entity_type_hints=entity_type_hints,
            reasoning_chain=[],
            blocked_paths=[],
            visited_states=[entry_state.state_id],
        )

    async def _decide_retrieval(
        self,
        *,
        question: str,
        history_state: ReasoningState,
        current_state_instruction: str,
        structure_context: str,
        experience_store: List[PriorExperience],
        dataset_context: Optional[dict],
        use_proxy: bool,
        use_triplets: bool,
        use_experience: bool,
    ) -> ProxyDecision:
        if use_proxy:
            return await self.proxy.decide_retrieval(
                question=question,
                history_state=history_state,
                current_state_instruction=current_state_instruction,
                structure_context=structure_context,
                experience_store=experience_store,
                dataset_context=dataset_context,
            )
        deterministic_query = history_state.information_gap or self._default_proxy_kg_query(history_state, dataset_context) or question
        unresolved_gap = bool((history_state.information_gap or "").strip())
        return ProxyDecision(
            thought="Proxy disabled; using the paper-style heuristic that retrieves both sources whenever the information gap is non-empty.",
            retrieve_kg=use_triplets and history_state.current_stage != ReasoningStage.FINALIZE and unresolved_gap,
            retrieve_experience=use_experience and history_state.current_stage != ReasoningStage.FINALIZE and unresolved_gap,
            kg_query=deterministic_query,
            experience_query=history_state.task_type,
            missing_information=history_state.information_gap,
        )

    def _default_proxy_kg_query(self, history_state: ReasoningState, dataset_context: Optional[dict]) -> str:
        if self._looks_like_kg_query(history_state.information_gap):
            return history_state.information_gap
        if not dataset_context:
            return ""
        if int(dataset_context.get("num_hops", 2) or 2) == 1:
            query_entity = str(dataset_context.get("query_entity", "")).strip()
            query_entity_type = str(dataset_context.get("query_entity_type", "")).strip() or "query entity"
            target_type = str(dataset_context.get("target_type", "")).strip() or "target entity"
            if query_entity:
                return f"Find all {target_type} entities related to {query_entity_type} {query_entity}"
            return ""
        hop2 = str(dataset_context.get("hop2", "")).strip()
        hop2_type = str(dataset_context.get("hop2_type", "")).strip() or "query entity"
        hop1 = str(dataset_context.get("hop1", "")).strip()
        hop1_type = str(dataset_context.get("hop1_type", "")).strip() or "bridge entity"
        target_type = str(dataset_context.get("target_type", "")).strip() or "target entity"
        if history_state.current_stage in {ReasoningStage.UNDERSTAND, ReasoningStage.GATHER_EVIDENCE} and hop2:
            return f"Find all {hop1_type} entities associated with {hop2_type} {hop2}"
        if history_state.current_stage in {ReasoningStage.EXPAND_REASONING, ReasoningStage.CHECK_COMPLETENESS} and hop1:
            return f"Find all {target_type} entities related to {hop1_type} {hop1}"
        return ""

    def _retrieve_triplets(
        self,
        *,
        question: str,
        history_state: ReasoningState,
        proxy_decision: ProxyDecision,
        top_k: int,
        use_triplets: bool,
        dataset_context: Optional[dict],
        oracle_triplets: Optional[list],
    ) -> list:
        triplets_t = []
        if use_triplets and proxy_decision.retrieve_kg:
            triplets_t = self.triplet_store.search(
                query=proxy_decision.kg_query or history_state.information_gap or question,
                top_k=top_k,
                required_relations=history_state.relation_hints,
                required_entity_types=history_state.entity_type_hints,
            )
        if oracle_triplets:
            triplets_t = self._merge_triplets(triplets_t, oracle_triplets)
        return triplets_t

    def _retrieve_experiences(
        self,
        *,
        question: str,
        history_state: ReasoningState,
        proxy_decision: ProxyDecision,
        experience_store: List[PriorExperience],
        use_experience: bool,
        oracle_experiences: Optional[List[PriorExperience]],
    ) -> List[PriorExperience]:
        experiences_t: List[PriorExperience] = []
        staged_experience_store = [
            item
            for item in experience_store
            if not item.applicable_stages or history_state.current_stage in item.applicable_stages
        ]
        answer_cardinality = self._answer_cardinality_from_task_type(history_state.task_type)
        if answer_cardinality is None:
            answer_cardinality = "multi" if " all " in f" {question.lower()} " else "single"
        if use_experience and proxy_decision.retrieve_experience:
            experience_query = history_state.task_type
            experiences_t = self.experience_manager.rank_experiences(
                staged_experience_store,
                experience_query,
                k=max(1, self.config.runtime.template_top_k),
                task_type=history_state.task_type,
                relation_hints=history_state.relation_hints,
                answer_cardinality=answer_cardinality,
            )
        if oracle_experiences:
            experiences_t = self._merge_experiences(experiences_t, oracle_experiences)
        return experiences_t

    async def _review_step(
        self,
        *,
        question: str,
        execution_result,
        history_state: ReasoningState,
        current_state: dict,
        structure_context: str,
        triplets_t: list,
        dataset_context: Optional[dict],
        use_critic: bool,
        has_answer: bool,
    ) -> CriticFeedback:
        if use_critic:
            return await self.critic.review(
                question=question,
                execution_result=execution_result,
                history_state=history_state,
                current_state=current_state,
                structure_context=structure_context,
                triplets_t=triplets_t,
                dataset_context=dataset_context,
            )
        return CriticFeedback(
            verdict=Verdict.PASS if has_answer else Verdict.FAIL,
            score=8.0 if has_answer else 4.0,
            reasoning_signal="Critic disabled; verdict derived from manager.has_answer.",
            feedback="Use deterministic fallback when critic is disabled.",
            suggested_warning="Critic disabled during this run.",
            missing_evidence=[] if has_answer else ["No grounded answer candidate."],
            recommended_focus=[] if has_answer else ["Retrieve missing evidence."],
            failure_category=None if has_answer else "bridge_missing",
            flow_gap=None if has_answer else "Fallback critic requires a local routing repair toward more evidence.",
            skill_gap=None if has_answer else "Fallback critic requires a stronger local grounding instruction.",
            experience_action="ignore",
            transition_action=TransitionAction.FINISH if has_answer else TransitionAction.ADVANCE,
            recommended_stage=ReasoningStage.FINALIZE if has_answer else ReasoningStage.GATHER_EVIDENCE,
            recommended_state_id="finalize_answer" if has_answer else None,
            atomic_operations=[]
            if has_answer
            else [
                StructuredOperation(
                    operation_type=AtomicOperationType.NO_OP,
                    rationale="Let the structured evolution layer synthesize the bounded operation set.",
                )
            ],
            should_continue=not has_answer,
        )

    def _merge_triplets(self, retrieved: list, oracle: list) -> list:
        triplets_by_key = {triplet.key(): triplet for triplet in retrieved}
        for triplet in oracle:
            triplets_by_key[triplet.key()] = triplet
        return list(triplets_by_key.values())

    def _merge_experiences(self, retrieved: List[PriorExperience], oracle: List[PriorExperience]) -> List[PriorExperience]:
        experience_map = {item.identity_key(): item for item in retrieved}
        for item in oracle:
            experience_map[item.identity_key()] = item
        return list(experience_map.values())

    @staticmethod
    def _answer_cardinality_from_task_type(task_type: Optional[str]) -> Optional[str]:
        normalized = str(task_type or "").strip().lower()
        if normalized.startswith("single:"):
            return "single"
        if normalized.startswith("multi:"):
            return "multi"
        return None

    @staticmethod
    def _looks_like_kg_query(text: Optional[str]) -> bool:
        lowered = str(text or "").strip().lower()
        if not lowered:
            return False
        if lowered.startswith(("find ", "retrieve ", "list ", "name ")):
            return True
        return " entities " in lowered and any(
            token in lowered for token in ("associated with", "related to", "linked to")
        )

    def _compute_hop1_hit(self, dataset_context: Optional[dict], triplets_t: list) -> bool:
        if not dataset_context or not dataset_context.get("hop1"):
            return False
        bridge = str(dataset_context["hop1"]).lower()
        query_entity = str(dataset_context.get("hop2", "")).lower()
        for triplet in triplets_t:
            if bridge in {triplet.head.lower(), triplet.tail.lower()} and query_entity in {triplet.head.lower(), triplet.tail.lower()}:
                return True
        return False

    def _compute_hop2_hit(self, dataset_context: Optional[dict], answer: Any, triplets_t: list) -> bool:
        if not dataset_context:
            return False
        gold_answers = {str(item).lower() for item in dataset_context.get("answer", [])}
        if isinstance(answer, list):
            predicted = {str(item).lower() for item in answer}
        else:
            predicted = {str(answer).lower()} if answer else set()
        if predicted.intersection(gold_answers):
            return True
        bridge = str(dataset_context.get("hop1", "")).lower()
        for triplet in triplets_t:
            if bridge in {triplet.head.lower(), triplet.tail.lower()} and triplet.tail.lower() in gold_answers:
                return True
            if bridge in {triplet.head.lower(), triplet.tail.lower()} and triplet.head.lower() in gold_answers:
                return True
        return False

    def _write_step_artifacts(self, task_workspace: Path, step: int, payload: dict) -> None:
        with open(task_workspace / f"step_{step}.json", "w", encoding="utf-8") as handle:
            json.dump(self._json_ready(payload), handle, indent=2, ensure_ascii=False)

    def _write_full_history(self, task_workspace: Path, payload: dict) -> None:
        with open(task_workspace / "full_history.json", "w", encoding="utf-8") as handle:
            json.dump(self._json_ready(payload), handle, indent=2, ensure_ascii=False)

    def _json_ready(self, value: Any) -> Any:
        """
        Convert runtime artifacts into plain JSON-safe values.

        SSE-Bio step traces mix plain dicts, nested Pydantic models, and
        datetimes. Artifact writing should remain stable across all execution
        branches.
        """

        if hasattr(value, "model_dump"):
            return self._json_ready(value.model_dump(mode="json"))
        if isinstance(value, dict):
            return {str(key): self._json_ready(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._json_ready(item) for item in value]
        if isinstance(value, tuple):
            return [self._json_ready(item) for item in value]
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        return value
