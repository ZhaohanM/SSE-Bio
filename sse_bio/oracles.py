from __future__ import annotations

from typing import List

from .models import BioHopRExample, ExperienceKind, KnowledgeTriplet, PriorExperience, ReasoningStage


def build_oracle_triplets(example: BioHopRExample) -> List[KnowledgeTriplet]:
    """Construct oracle triplets that exactly expose the gold bridge and gold targets."""

    bridge_triplet = KnowledgeTriplet(
        head=example.hop2,
        relation=example.relation_hop2.replace(" ", "_").replace("/", "_").lower(),
        tail=example.hop1,
        source="oracle",
        source_id="oracle_bridge",
        score=100.0,
        metadata={
            "oracle": True,
            "role": "bridge",
            "head_type": example.hop2_type,
            "tail_type": example.hop1_type,
        },
    )
    target_triplets = [
        KnowledgeTriplet(
            head=example.hop1,
            relation=example.relation_hop1.replace(" ", "_").replace("/", "_").lower(),
            tail=answer,
            source="oracle",
            source_id=f"oracle_target_{index}",
            score=100.0,
            metadata={
                "oracle": True,
                "role": "target",
                "head_type": example.hop1_type,
                "tail_type": example.target_type,
            },
        )
        for index, answer in enumerate(example.answer)
    ]
    return [bridge_triplet, *target_triplets]


def build_oracle_experiences(example: BioHopRExample) -> List[PriorExperience]:
    task_pattern = example.task_pattern()
    return [
        PriorExperience(
            task_pattern=task_pattern,
            reasoning_flow=(
                f"Retrieve the bridge {example.hop1_type} linked to the query {example.hop2_type}, "
                f"then retrieve all {example.target_type} entities linked to that bridge."
            ),
            verification_criteria=[
                f"Accept a target only if {example.relation_hop2} grounds the query-to-bridge hop.",
                f"Accept a target only if {example.relation_hop1} grounds the bridge-to-target hop.",
            ],
            failure_warning=(
                f"Do not answer before the bridge entity {example.hop1} and all target entities are covered."
            ),
            source_task_id="oracle_experience",
            answer_cardinality="multi" if len(example.answer) > 1 else "single",
            experience_kind=ExperienceKind.TEMPLATE,
            applicable_relations=[example.relation_hop2, example.relation_hop1],
            applicable_stages=[
                ReasoningStage.GATHER_EVIDENCE,
                ReasoningStage.EXPAND_REASONING,
                ReasoningStage.CHECK_COMPLETENESS,
            ],
        )
    ]
