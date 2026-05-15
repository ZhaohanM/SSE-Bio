from __future__ import annotations

import json
from typing import Any, Iterable, List


def _parse_completion(completion: Any) -> dict:
    if isinstance(completion, list) and completion:
        completion = completion[0]
    if isinstance(completion, dict):
        text = completion.get("content", completion.get("text", ""))
    else:
        text = str(completion)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return {}


def _action_signature(data: dict) -> str:
    return f"kg={int(bool(data.get('retrieve_kg')))}|tpl={int(bool(data.get('retrieve_experience')))}"


def _coerce_reward_table(value: Any) -> dict[str, dict]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def _contains_any(text: str, values: Iterable[str]) -> bool:
    normalized = text.lower()
    for value in values:
        if str(value).strip().lower() in normalized:
            return True
    return False


def format_reward(completions: List[Any], **_: Any) -> List[float]:
    rewards = []
    for completion in completions:
        data = _parse_completion(completion)
        reward = 0.0
        if data:
            reward += 0.5
        if {"thought", "retrieve_kg", "retrieve_experience"} <= set(data):
            reward += 0.5
        rewards.append(reward)
    return rewards


def decision_reward(
    completions: List[Any],
    action_reward_table: List[Any],
    **_: Any,
) -> List[float]:
    rewards = []
    for completion, reward_table in zip(completions, action_reward_table):
        data = _parse_completion(completion)
        table = _coerce_reward_table(reward_table)
        signature = _action_signature(data)
        reward = table.get(signature, {}).get("reward_total", 0.0)
        rewards.append(float(reward))
    return rewards


def query_reward(
    completions: List[Any],
    expected_kg_query: List[str],
    expected_experience_query: List[str],
    missing_information: List[str],
    bridge_entity: List[str],
    query_entity: List[str],
    target_answers: List[list],
    **_: Any,
) -> List[float]:
    rewards = []
    for completion, kg_query, exp_query, missing, bridge, query, answers in zip(
        completions,
        expected_kg_query,
        expected_experience_query,
        missing_information,
        bridge_entity,
        query_entity,
        target_answers,
    ):
        data = _parse_completion(completion)
        predicted_kg_query = str(data.get("kg_query", "") or "")
        predicted_exp_query = str(data.get("experience_query", "") or "")
        predicted_gap = str(data.get("missing_information", "") or "")

        score = 0.0
        if bool(data.get("retrieve_kg")):
            if predicted_kg_query and kg_query and _contains_any(predicted_kg_query, [bridge, query, kg_query]):
                score += 0.25
            if predicted_gap and _contains_any(predicted_gap, [missing, bridge, query]):
                score += 0.15
        if bool(data.get("retrieve_experience")):
            if predicted_exp_query and exp_query and _contains_any(predicted_exp_query, [exp_query]):
                score += 0.10
        if isinstance(answers, list) and answers and _contains_any(predicted_gap, answers[:2]):
            score += 0.05
        rewards.append(score)
    return rewards
