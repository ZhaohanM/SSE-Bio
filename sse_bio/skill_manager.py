from __future__ import annotations

"""
OpenClaw-compatible skill loader for SSE-Bio.

This module reads local `SKILL.md` files from one or more skill directories and
selects the most relevant skills for the current execution step.
"""

import re
from pathlib import Path
from typing import Iterable, List

from .logger import logger

from .models import ExecutionSkill, ManagerPlan, ReasoningState


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _extract_summary(content: str) -> str:
    lines = [line.strip() for line in content.splitlines()]
    cleaned = [line for line in lines if line and not line.startswith("#")]
    if not cleaned:
        return ""
    return cleaned[0][:240]


class SkillManager:
    def __init__(self, skill_dirs: Iterable[str]):
        self.skill_dirs = [Path(path).expanduser() for path in skill_dirs]
        self.skills = self._load_skills()
        logger.info("Loaded {} execution skills from {}", len(self.skills), ", ".join(str(path) for path in self.skill_dirs))

    def _load_skills(self) -> List[ExecutionSkill]:
        skills: List[ExecutionSkill] = []
        seen_paths: set[str] = set()
        for root in self.skill_dirs:
            if not root.exists():
                continue
            for skill_path in root.rglob("SKILL.md"):
                resolved = str(skill_path.resolve())
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                content = skill_path.read_text(encoding="utf-8")
                skills.append(
                    ExecutionSkill(
                        name=skill_path.parent.name,
                        path=resolved,
                        summary=_extract_summary(content),
                        content=content,
                    )
                )
        return skills

    def rank_skills(
        self,
        *,
        question: str,
        history_state: ReasoningState,
        plan: ManagerPlan,
        top_k: int = 3,
    ) -> List[ExecutionSkill]:
        if not self.skills:
            return []

        query = " ".join(
            [
                question,
                history_state.current_stage.value,
                history_state.current_state_id,
                history_state.current_state_instruction or "",
                " ".join(history_state.focus),
                plan.task_type,
                plan.reasoning_objective,
                " ".join(plan.sub_questions),
                " ".join(plan.required_relations),
                " ".join(plan.answer_constraints),
            ]
        )
        query_tokens = _tokenize(query)
        ranked: List[ExecutionSkill] = []
        for skill in self.skills:
            text = " ".join([skill.name, skill.summary, skill.content[:4000]])
            score = len(query_tokens.intersection(_tokenize(text)))
            # OpenClaw Medical Skills often encode biomedical utility directly in the skill name/body.
            if any(token in text.lower() for token in ["medical", "clinical", "biomedical", "drug", "genomic", "pubmed"]):
                score += 1
            if score <= 0:
                continue
            ranked.append(skill.model_copy(update={"score": float(score)}))
        ranked.sort(key=lambda item: (item.score, len(item.summary)), reverse=True)
        return ranked[:top_k]
