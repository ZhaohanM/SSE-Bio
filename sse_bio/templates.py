from __future__ import annotations

"""
Seed prior-experience templates for SSE-Bio.

These are intentionally structural rather than task-instance-specific. They act as
stable memory items that the proxy and manager can retrieve when they detect a
matching biomedical reasoning pattern. They are optional helpers for smoke runs
and controlled ablations; the main paper setting starts from an empty persistent
template memory and builds templates from BioHopR training trajectories.
"""

from typing import List

from .models import ExperienceKind, PriorExperience, ReasoningStage


def default_prior_experience_templates() -> List[PriorExperience]:
    """Return a small, high-value seed set of reusable reasoning templates."""

    return [
        PriorExperience(
            task_pattern="Drug:Phenotype:Disease",
            reasoning_flow="Retrieve bridge phenotypes from the query drug, then expand each grounded phenotype to disease targets before summarizing.",
            verification_criteria=[
                "Return a disease only when both the drug-to-phenotype link and phenotype-to-disease link are grounded.",
                "Do not finalize until every grounded phenotype branch has been expanded.",
            ],
            failure_warning="Avoid search-only answers. Enumerate phenotype coverage first, then summarize diseases only after all bridge phenotypes have been checked.",
            source_task_id="seed_template_drug_phenotype_disease",
            answer_cardinality="multi",
            experience_kind=ExperienceKind.TEMPLATE,
            applicable_relations=["drug->phenotype", "phenotype->disease"],
            applicable_stages=[
                ReasoningStage.GATHER_EVIDENCE,
                ReasoningStage.EXPAND_REASONING,
                ReasoningStage.CHECK_COMPLETENESS,
            ],
        ),
        PriorExperience(
            task_pattern="Disease:Drug:Phenotype",
            reasoning_flow="Retrieve drugs associated with the query disease, then collect phenotype/effect targets for each grounded drug before producing the final answer.",
            verification_criteria=[
                "Ground the disease-to-drug bridge before expanding to phenotype targets.",
                "Verify phenotype coverage drug by drug before finalizing.",
            ],
            failure_warning="Do not collapse directly from disease to phenotype. The drug bridge must be grounded first, and phenotype coverage must be checked drug by drug.",
            source_task_id="seed_template_disease_drug_phenotype",
            answer_cardinality="multi",
            experience_kind=ExperienceKind.TEMPLATE,
            applicable_relations=["disease->drug", "drug->phenotype"],
            applicable_stages=[
                ReasoningStage.GATHER_EVIDENCE,
                ReasoningStage.EXPAND_REASONING,
                ReasoningStage.CHECK_COMPLETENESS,
            ],
        ),
    ]
