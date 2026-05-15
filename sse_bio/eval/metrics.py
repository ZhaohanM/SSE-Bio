from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import isnan
import re
from statistics import mean
from typing import Dict, Iterable, List


def _normalize_answer_text(value) -> str:
    if isinstance(value, list):
        value = ", ".join(str(item) for item in value)
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\"'`.,;:!?()\[\]{}]", "", text)
    return text


def _as_answer_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _embedding_match_score(prediction: str, gold_answers: list[str], threshold: float = 0.85) -> bool:
    bundle = _get_biobert_bundle()
    if bundle is None:
        return False
    torch, tokenizer, model = bundle

    def embed(texts: list[str]):
        encoded = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**encoded)
        mask = encoded["attention_mask"].unsqueeze(-1)
        hidden = outputs.last_hidden_state * mask
        pooled = hidden.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return torch.nn.functional.normalize(pooled, dim=1)

    pred_emb = embed([prediction])
    gold_emb = embed(gold_answers)
    similarities = torch.matmul(pred_emb, gold_emb.T).squeeze(0)
    return bool(float(similarities.max()) >= threshold)


@lru_cache(maxsize=1)
def _get_biobert_bundle():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception:
        return None

    model_name = "dmis-lab/biobert-base-cased-v1.1"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
    except Exception:
        return None
    model.eval()
    return torch, tokenizer, model


def answer_precision(predicted_answer, gold_answers, threshold: float = 0.85) -> float:
    predicted = _as_answer_list(predicted_answer)
    gold = [_normalize_answer_text(item) for item in _as_answer_list(gold_answers)]
    gold = [item for item in gold if item]
    if not predicted or not gold:
        return 0.0

    matched = 0
    for candidate in predicted:
        normalized_candidate = _normalize_answer_text(candidate)
        if not normalized_candidate:
            continue
        if normalized_candidate in gold:
            matched += 1
            continue
        if _embedding_match_score(normalized_candidate, gold, threshold=threshold):
            matched += 1
    return matched / max(len(predicted), 1)


def compute_proxy_metrics(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {"prec_hop1": 0.0, "prec_hop2": 0.0, "both_cor": 0.0, "both_wr": 0.0, "count": 0}

    hop1_precision = [float(row.get("hop1_precision", float(bool(row.get("hop1_hit"))))) for row in rows]
    hop2_precision = [float(row.get("hop2_precision", float(bool(row.get("hop2_hit"))))) for row in rows]
    hop1_correct = [bool(row.get("hop1_correct", row.get("hop1_precision", row.get("hop1_hit")) == 1.0)) for row in rows]
    hop2_correct = [bool(row.get("hop2_correct", row.get("hop2_precision", row.get("hop2_hit")) == 1.0)) for row in rows]
    both_cor = [h1 and h2 for h1, h2 in zip(hop1_correct, hop2_correct)]
    both_wr = [(not h1) and (not h2) for h1, h2 in zip(hop1_correct, hop2_correct)]
    return {
        "prec_hop1": 100.0 * sum(hop1_precision) / len(rows),
        "prec_hop2": 100.0 * sum(hop2_precision) / len(rows),
        "both_cor": 100.0 * sum(both_cor) / len(rows),
        "both_wr": 100.0 * sum(both_wr) / len(rows),
        "count": len(rows),
    }


def _metric_indicator(row: dict, metric_name: str) -> float:
    hop1 = float(row.get("hop1_precision", float(bool(row.get("hop1_hit")))))
    hop2 = float(row.get("hop2_precision", float(bool(row.get("hop2_hit")))))
    hop1_correct = float(bool(row.get("hop1_correct", hop1 == 1.0)))
    hop2_correct = float(bool(row.get("hop2_correct", hop2 == 1.0)))
    if metric_name == "prec_hop1":
        return hop1
    if metric_name == "prec_hop2":
        return hop2
    if metric_name == "both_cor":
        return float(bool(hop1_correct and hop2_correct))
    if metric_name == "both_wr":
        return float(bool((not hop1_correct) and (not hop2_correct)))
    raise ValueError(f"Unsupported metric '{metric_name}'.")


def _paired_metric_vectors(baseline_rows: Iterable[dict], variant_rows: Iterable[dict], metric_name: str) -> tuple[List[float], List[float]]:
    baseline_map = {int(row["index"]): row for row in baseline_rows if "index" in row}
    variant_map = {int(row["index"]): row for row in variant_rows if "index" in row}
    shared_indices = sorted(set(baseline_map) & set(variant_map))
    baseline_values = [_metric_indicator(baseline_map[index], metric_name) for index in shared_indices]
    variant_values = [_metric_indicator(variant_map[index], metric_name) for index in shared_indices]
    return baseline_values, variant_values


def paired_t_test(baseline_rows: Iterable[dict], variant_rows: Iterable[dict], metric_name: str, alpha: float = 0.05) -> dict:
    from scipy.stats import ttest_rel

    baseline_values, variant_values = _paired_metric_vectors(baseline_rows, variant_rows, metric_name)
    if not baseline_values:
        return {
            "metric": metric_name,
            "count": 0,
            "baseline_mean": 0.0,
            "variant_mean": 0.0,
            "mean_diff": 0.0,
            "t_statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "alpha": alpha,
        }

    test_result = ttest_rel(variant_values, baseline_values)
    t_statistic = float(test_result.statistic) if test_result.statistic is not None else 0.0
    p_value = float(test_result.pvalue) if test_result.pvalue is not None else 1.0
    if isnan(t_statistic):
        t_statistic = 0.0
    if isnan(p_value):
        p_value = 1.0

    baseline_mean = 100.0 * mean(baseline_values)
    variant_mean = 100.0 * mean(variant_values)
    mean_diff = variant_mean - baseline_mean
    return {
        "metric": metric_name,
        "count": len(baseline_values),
        "baseline_mean": baseline_mean,
        "variant_mean": variant_mean,
        "mean_diff": mean_diff,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "significant": p_value < alpha,
        "alpha": alpha,
    }


def compute_significance_report(
    baseline_rows: Iterable[dict],
    comparison_rows: Dict[str, List[dict]],
    *,
    baseline_name: str = "sse_bio",
    alpha: float = 0.05,
) -> dict:
    baseline_rows = list(baseline_rows)
    metrics = ["prec_hop1", "prec_hop2", "both_cor", "both_wr"]
    comparisons = {}
    for name, rows in comparison_rows.items():
        rows = list(rows)
        if name == baseline_name:
            continue
        comparisons[name] = {
            metric_name: paired_t_test(baseline_rows, rows, metric_name, alpha=alpha)
            for metric_name in metrics
        }
    return {
        "baseline": baseline_name,
        "alpha": alpha,
        "comparisons": comparisons,
    }


def _relation_bucket(task_pattern: str) -> str:
    if ":" in task_pattern:
        prefix, remainder = task_pattern.split(":", 1)
        if prefix in {"single", "multi"}:
            task_pattern = remainder
    same_query_bridge = {
        "Disease:Drug:Phenotype",
        "Disease:Drug:Protein",
        "Drug:Disease:Phenotype",
        "Drug:Disease:Protein",
    }
    same_query_target = {
        "Disease:Phenotype:Drug",
        "Disease:Protein:Drug",
        "Drug:Phenotype:Disease",
        "Drug:Protein:Disease",
    }
    if task_pattern in same_query_bridge:
        return "Same Query and Bridge"
    if task_pattern in same_query_target:
        return "Same Query and Target"
    return "Others"


def compute_relation_breakdown(rows: Iterable[dict]) -> dict:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        task_pattern = row.get("task_pattern", "Unknown")
        grouped[task_pattern].append(row)

    output = {}
    for task_pattern, items in grouped.items():
        output[task_pattern] = {
            "bucket": _relation_bucket(task_pattern),
            **compute_proxy_metrics(items),
        }
    return output


def compute_cost_summary(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {"avg_estimated_tokens": 0.0, "both_cor": 0.0}
    estimated_tokens = [float(row.get("estimated_total_tokens", 0.0)) for row in rows]
    metrics = compute_proxy_metrics(rows)
    return {
        "avg_estimated_tokens": mean(estimated_tokens) if estimated_tokens else 0.0,
        "both_cor": metrics["both_cor"],
    }
