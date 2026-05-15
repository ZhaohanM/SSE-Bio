from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


DEFAULT_HLE_SPLIT = "test"
DEFAULT_HLE_FILENAME = "HLE.biomedicine.json"
DEFAULT_HLE_JSONL_FILENAME = "HLE.biomedicine.jsonl"
DEFAULT_HLE_SUBJECT_PATTERNS = (
    "biomed",
    "biology",
    "medicine",
    "medical",
    "genetics",
    "biochemistry",
    "pharmacology",
    "physiology",
    "pathology",
    "immunology",
    "microbiology",
    "neuroscience",
)
PathLike = str | Path


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return {"_type": "bytes", "num_bytes": len(value)}
    return value


def _load_json_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict):
        for key in ["rows", "examples", "data"]:
            if isinstance(payload.get(key), list):
                return [dict(item) for item in payload[key]]
    raise ValueError(f"Unsupported HLE JSON payload in {path}.")


def _load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(dict(json.loads(line)))
    return rows


def _candidate_paths(dataset_path: Path, split: str) -> list[Path]:
    return [
        dataset_path,
        dataset_path / DEFAULT_HLE_FILENAME,
        dataset_path / DEFAULT_HLE_JSONL_FILENAME,
        dataset_path / f"{split}.json",
        dataset_path / f"{split}.jsonl",
        dataset_path / "splits" / f"{split}.json",
        dataset_path / "splits" / f"{split}.jsonl",
    ]


def resolve_hle_path(dataset_path: PathLike, split: str = DEFAULT_HLE_SPLIT) -> Path:
    dataset_path = Path(dataset_path).expanduser()
    for candidate in _candidate_paths(dataset_path, split):
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "HLE dataset not found. Expected a normalized JSON/JSONL file or a bundle directory containing "
        f"{DEFAULT_HLE_FILENAME}, {DEFAULT_HLE_JSONL_FILENAME}, or splits/{split}.json."
    )


def _first_value(raw: dict, *keys: str, default=None):
    for key in keys:
        value = raw.get(key)
        if value not in (None, "", []):
            return value
    return default


def normalize_hle_row(raw: dict, index: int | None = None) -> dict:
    subject = _first_value(raw, "subject", "category", "field", "discipline", "subfield", default="")
    subfield = _first_value(raw, "subfield", "subcategory", default="")
    choices = _first_value(raw, "choices", "options", "multiple_choice_targets", default=[])
    if isinstance(choices, dict):
        choices = [{"label": key, "text": value} for key, value in choices.items()]

    answer = _first_value(raw, "answer", "correct_answer", "solution", "final_answer", default="")
    answer_type = _first_value(raw, "answer_type", default=None)
    if answer_type is None:
        answer_type = "multiple_choice" if choices else "short_answer"

    return {
        "id": _first_value(raw, "id", "question_id", "uid", default=index),
        "question": _first_value(raw, "question", "prompt", "problem", default=""),
        "correct_answer": answer,
        "subject": subject,
        "subfield": subfield,
        "answer_type": answer_type,
        "choices": choices if isinstance(choices, list) else [],
        "raw": _json_safe(dict(raw)),
    }


def _subject_text(row: dict) -> str:
    raw = row.get("raw", {})
    parts = [
        row.get("subject", ""),
        row.get("subfield", ""),
        raw.get("category", ""),
        raw.get("field", ""),
        raw.get("discipline", ""),
    ]
    return " ".join(str(item) for item in parts if item).lower()


def is_biomedicine_row(row: dict, subject_patterns: tuple[str, ...] = DEFAULT_HLE_SUBJECT_PATTERNS) -> bool:
    subject_text = _subject_text(row)
    return any(pattern.lower() in subject_text for pattern in subject_patterns)


def render_hle_question(row: dict) -> str:
    question = str(row.get("question", "")).strip()
    choices = row.get("choices", []) or []
    if not choices:
        return question

    rendered_choices: list[str] = []
    for choice in choices:
        if isinstance(choice, dict):
            label = choice.get("label") or choice.get("key") or choice.get("id") or ""
            text = choice.get("text") or choice.get("value") or choice.get("content") or ""
            if label:
                rendered_choices.append(f"{label}. {text}")
            else:
                rendered_choices.append(str(text))
        else:
            rendered_choices.append(str(choice))

    return question + "\n\nOptions:\n" + "\n".join(rendered_choices)


def load_hle_rows(
    dataset_path: PathLike,
    *,
    split: str = DEFAULT_HLE_SPLIT,
    biomedicine_only: bool = True,
    subject_patterns: tuple[str, ...] = DEFAULT_HLE_SUBJECT_PATTERNS,
) -> list[dict]:
    resolved = resolve_hle_path(dataset_path, split=split)
    rows = _load_jsonl_rows(resolved) if resolved.suffix == ".jsonl" else _load_json_rows(resolved)
    normalized = [normalize_hle_row(row, index=index) for index, row in enumerate(rows)]
    if biomedicine_only:
        normalized = [row for row in normalized if is_biomedicine_row(row, subject_patterns=subject_patterns)]
    return normalized


def build_hle_metadata(
    rows: Iterable[dict],
    *,
    dataset_id: str = "cais/hle",
    split: str = DEFAULT_HLE_SPLIT,
    biomedicine_only: bool = True,
) -> dict:
    rows = list(rows)
    subjects: dict[str, int] = {}
    answer_types: dict[str, int] = {}
    for row in rows:
        subject = str(row.get("subject", "unknown") or "unknown")
        answer_type = str(row.get("answer_type", "unknown") or "unknown")
        subjects[subject] = subjects.get(subject, 0) + 1
        answer_types[answer_type] = answer_types.get(answer_type, 0) + 1

    return {
        "dataset_id": dataset_id,
        "split": split,
        "biomedicine_only": biomedicine_only,
        "total_examples": len(rows),
        "subjects": dict(sorted(subjects.items())),
        "answer_types": dict(sorted(answer_types.items())),
    }


def write_hle_json(rows: Iterable[dict], output_path: Path) -> None:
    rows = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def write_hle_jsonl(rows: Iterable[dict], output_path: Path) -> None:
    rows = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_hle_metadata(metadata: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def save_hle_bundle(
    rows: Iterable[dict],
    bundle_dir: Path,
    *,
    dataset_id: str = "cais/hle",
    split: str = DEFAULT_HLE_SPLIT,
    biomedicine_only: bool = True,
) -> dict:
    rows = list(rows)
    metadata = build_hle_metadata(rows, dataset_id=dataset_id, split=split, biomedicine_only=biomedicine_only)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_hle_json(rows, bundle_dir / DEFAULT_HLE_FILENAME)
    write_hle_jsonl(rows, bundle_dir / DEFAULT_HLE_JSONL_FILENAME)
    write_hle_json(rows, bundle_dir / "splits" / f"{split}.json")
    write_hle_jsonl(rows, bundle_dir / "splits" / f"{split}.jsonl")
    write_hle_metadata(metadata, bundle_dir / "metadata.json")
    return metadata
