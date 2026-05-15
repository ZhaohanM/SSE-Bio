from __future__ import annotations

import json
from pathlib import Path


DEFAULT_MEDHOP_SPLIT = "test"
DEFAULT_MEDHOP_FILENAME = "MedHop.json"
DEFAULT_MEDHOP_JSONL_FILENAME = "MedHop.jsonl"
PathLike = str | Path


def _load_json_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict):
        for key in ["rows", "examples", "data"]:
            if isinstance(payload.get(key), list):
                return [dict(item) for item in payload[key]]
    raise ValueError(f"Unsupported MedHop JSON payload in {path}.")


def _load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(dict(json.loads(line)))
    return rows


def _candidate_paths(dataset_path: Path, split: str) -> list[Path]:
    return [
        dataset_path,
        dataset_path / DEFAULT_MEDHOP_FILENAME,
        dataset_path / DEFAULT_MEDHOP_JSONL_FILENAME,
        dataset_path / f"{split}.json",
        dataset_path / f"{split}.jsonl",
        dataset_path / "splits" / f"{split}.json",
        dataset_path / "splits" / f"{split}.jsonl",
    ]


def resolve_medhop_path(dataset_path: PathLike, split: str = DEFAULT_MEDHOP_SPLIT) -> Path:
    dataset_path = Path(dataset_path).expanduser()
    for candidate in _candidate_paths(dataset_path, split):
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "MedHop dataset not found. Expected a normalized JSON/JSONL file or a bundle directory containing "
        f"{DEFAULT_MEDHOP_FILENAME}, {DEFAULT_MEDHOP_JSONL_FILENAME}, or splits/{split}.json."
    )


def _first_value(raw: dict, *keys: str, default=None):
    for key in keys:
        value = raw.get(key)
        if value not in (None, "", []):
            return value
    return default


def normalize_medhop_row(raw: dict, index: int | None = None) -> dict:
    candidates = _first_value(raw, "candidates", "choices", "options", default=[])
    if isinstance(candidates, dict):
        candidates = [{"label": key, "text": value} for key, value in candidates.items()]
    answer = _first_value(raw, "answer", "correct_answer", default="")
    if isinstance(answer, list):
        gold_answers = [str(item) for item in answer]
    else:
        gold_answers = [str(answer)] if answer else []
    return {
        "id": _first_value(raw, "id", "question_id", "uid", default=index),
        "question": _first_value(raw, "question", "query", "prompt", default=""),
        "context": _first_value(raw, "context", "documents", "passages", default=[]),
        "candidates": candidates if isinstance(candidates, list) else [],
        "gold_answers": gold_answers,
        "raw": dict(raw),
    }


def render_medhop_question(row: dict) -> str:
    question = str(row.get("question", "")).strip()
    context = row.get("context", []) or []
    if isinstance(context, list):
        context_text = "\n".join(str(item) for item in context if str(item).strip())
    else:
        context_text = str(context).strip()
    candidates = row.get("candidates", []) or []
    if candidates:
        rendered_choices = []
        for item in candidates:
            if isinstance(item, dict):
                label = item.get("label") or item.get("key") or ""
                text = item.get("text") or item.get("value") or item.get("content") or ""
                rendered_choices.append(f"{label}. {text}" if label else str(text))
            else:
                rendered_choices.append(str(item))
        question = question + "\n\nOptions:\n" + "\n".join(rendered_choices)
    if context_text:
        return f"{question}\n\nContext:\n{context_text}"
    return question


def load_medhop_rows(dataset_path: PathLike, split: str = DEFAULT_MEDHOP_SPLIT) -> list[dict]:
    resolved = resolve_medhop_path(dataset_path, split=split)
    rows = _load_jsonl_rows(resolved) if resolved.suffix == ".jsonl" else _load_json_rows(resolved)
    return [normalize_medhop_row(row, index=index) for index, row in enumerate(rows)]


def build_medhop_metadata(
    rows: list[dict],
    *,
    dataset_id: str = "MedHop",
    split: str = DEFAULT_MEDHOP_SPLIT,
) -> dict:
    return {
        "dataset_id": dataset_id,
        "split": split,
        "total_examples": len(rows),
    }


def write_medhop_json(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def write_medhop_jsonl(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_medhop_bundle(rows: list[dict], bundle_dir: Path, *, split: str = DEFAULT_MEDHOP_SPLIT) -> dict:
    metadata = build_medhop_metadata(rows, split=split)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_medhop_json(rows, bundle_dir / DEFAULT_MEDHOP_FILENAME)
    write_medhop_jsonl(rows, bundle_dir / DEFAULT_MEDHOP_JSONL_FILENAME)
    write_medhop_json(rows, bundle_dir / "splits" / f"{split}.json")
    write_medhop_jsonl(rows, bundle_dir / "splits" / f"{split}.jsonl")
    with open(bundle_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return metadata
