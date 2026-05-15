from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, List

from .models import BioHopRExample


DEFAULT_BIOHOPR_FILENAME = "BioHopR.json"
DEFAULT_BIOHOPR_JSONL_FILENAME = "BioHopR.jsonl"
DEFAULT_BIOHOPR_SPLIT = "train"
BIOHOPR_TRAIN_RATIO = 0.7
BIOHOPR_SPLIT_SEED = 42
BIOHOPR_VALIDATION_RATIO_WITHIN_TRAIN = 0.1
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
    raise ValueError(f"Unsupported BioHopR JSON payload in {path}. Expected a JSON list or a dict with rows/examples/data.")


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
    split = split or DEFAULT_BIOHOPR_SPLIT
    return [
        dataset_path,
        dataset_path / f"{split}.json",
        dataset_path / f"{split}.jsonl",
        dataset_path / "splits" / f"{split}.json",
        dataset_path / "splits" / f"{split}.jsonl",
        dataset_path / f"BioHopR.{split}.json",
        dataset_path / f"BioHopR.{split}.jsonl",
        dataset_path / DEFAULT_BIOHOPR_FILENAME,
        dataset_path / DEFAULT_BIOHOPR_JSONL_FILENAME,
    ]


def split_biohopr_rows(
    rows: list[dict],
    *,
    train_ratio: float = BIOHOPR_TRAIN_RATIO,
    seed: int = BIOHOPR_SPLIT_SEED,
    validation_ratio_within_train: float = BIOHOPR_VALIDATION_RATIO_WITHIN_TRAIN,
) -> dict[str, list[dict]]:
    """
    Materialize the paper's 7:3 train/test split from the single public release.

    The published Hugging Face card exposes only one release split. The paper,
    however, reports training on a 7:3 split of the 7.63K paired instances.
    This helper deterministically derives that split so code and paper stay aligned.
    """

    indexed_rows = list(enumerate(rows))
    rng = random.Random(seed)
    rng.shuffle(indexed_rows)
    num_train = int(round(len(indexed_rows) * train_ratio))
    train_rows = [row for _, row in indexed_rows[:num_train]]
    test_rows = [row for _, row in indexed_rows[num_train:]]
    train_indexed_rows = indexed_rows[:num_train]
    val_rng = random.Random(seed + 1)
    val_rng.shuffle(train_indexed_rows)
    num_validation = int(round(len(train_indexed_rows) * validation_ratio_within_train))
    validation_rows = [row for _, row in train_indexed_rows[:num_validation]]
    train_core_rows = [row for _, row in train_indexed_rows[num_validation:]]
    return {
        "train": train_rows,
        "test": test_rows,
        "validation": validation_rows,
        "train_core": train_core_rows,
        "all": list(rows),
    }


def resolve_biohopr_path(dataset_path: PathLike, split: str = DEFAULT_BIOHOPR_SPLIT) -> Path:
    """
    Resolve a BioHopR source path.

    Supported layouts:
    - a single JSON list file
    - a JSONL file
    - a bundle directory containing BioHopR.json / BioHopR.jsonl
    - a bundle directory containing splits/train.json or splits/train.jsonl
    """

    dataset_path = Path(dataset_path).expanduser()
    for candidate in _candidate_paths(dataset_path, split):
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "BioHopR dataset not found. Expected a JSON/JSONL file or a bundle directory containing "
        f"{DEFAULT_BIOHOPR_FILENAME}, {DEFAULT_BIOHOPR_JSONL_FILENAME}, or splits/{split}.json."
    )


def load_biohopr_rows(dataset_path: PathLike, split: str = DEFAULT_BIOHOPR_SPLIT) -> list[dict]:
    resolved = resolve_biohopr_path(dataset_path, split=split)
    if resolved.suffix == ".jsonl":
        rows = _load_jsonl_rows(resolved)
    else:
        rows = _load_json_rows(resolved)

    resolved_name = resolved.name.lower()
    derived_splits = {"train", "test", "validation", "train_core"}
    if split in derived_splits and resolved_name not in {f"{split}.json", f"{split}.jsonl", f"biohopr.{split}.json", f"biohopr.{split}.jsonl"}:
        return split_biohopr_rows(rows)[split]
    if split == "all":
        return rows
    return rows


def load_biohopr_examples(dataset_path: PathLike, split: str = DEFAULT_BIOHOPR_SPLIT) -> List[BioHopRExample]:
    rows = load_biohopr_rows(dataset_path, split=split)
    return [BioHopRExample.from_raw(item) for item in rows]


def build_biohopr_metadata(
    rows: Iterable[dict],
    *,
    dataset_id: str = "knowlab-research/BioHopR",
    subset: str = "default",
    split: str = DEFAULT_BIOHOPR_SPLIT,
) -> dict:
    rows = list(rows)
    split_rows = split_biohopr_rows(rows)
    relation_hop1: dict[str, int] = {}
    relation_hop2: dict[str, int] = {}
    for row in rows:
        relation_hop1[row["relation_hop1"]] = relation_hop1.get(row["relation_hop1"], 0) + 1
        relation_hop2[row["relation_hop2"]] = relation_hop2.get(row["relation_hop2"], 0) + 1
    return {
        "dataset_id": dataset_id,
        "subset": subset,
        "split": split,
        "official_split_counts": {"official_release": len(rows)},
        "paper_split_counts": {
            "train": len(split_rows["train"]),
            "test": len(split_rows["test"]),
            "validation": len(split_rows["validation"]),
            "train_core": len(split_rows["train_core"]),
        },
        "paper_split_seed": BIOHOPR_SPLIT_SEED,
        "paper_validation_ratio_within_train": BIOHOPR_VALIDATION_RATIO_WITHIN_TRAIN,
        "total_examples": len(rows),
        "proxy_training_pairs": len(split_rows["train"]),
        "relation_hop1": dict(sorted(relation_hop1.items())),
        "relation_hop2": dict(sorted(relation_hop2.items())),
    }


def write_biohopr_json(rows: Iterable[dict], output_path: Path) -> None:
    rows = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def write_biohopr_jsonl(rows: Iterable[dict], output_path: Path) -> None:
    rows = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_biohopr_metadata(metadata: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def save_biohopr_bundle(
    rows: Iterable[dict],
    bundle_dir: Path,
    *,
    dataset_id: str = "knowlab-research/BioHopR",
    subset: str = "default",
    split: str = DEFAULT_BIOHOPR_SPLIT,
) -> dict:
    """
    Save BioHopR in a directory bundle so local and remote environments can use
    either the canonical single-file path or split-specific files.
    """

    rows = list(rows)
    metadata = build_biohopr_metadata(rows, dataset_id=dataset_id, subset=subset, split=split)
    paper_splits = split_biohopr_rows(rows)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_biohopr_json(rows, bundle_dir / DEFAULT_BIOHOPR_FILENAME)
    write_biohopr_jsonl(rows, bundle_dir / DEFAULT_BIOHOPR_JSONL_FILENAME)
    write_biohopr_json(rows, bundle_dir / "splits" / "official_release.json")
    write_biohopr_jsonl(rows, bundle_dir / "splits" / "official_release.jsonl")
    write_biohopr_json(paper_splits["train"], bundle_dir / "splits" / "train.json")
    write_biohopr_jsonl(paper_splits["train"], bundle_dir / "splits" / "train.jsonl")
    write_biohopr_json(paper_splits["validation"], bundle_dir / "splits" / "validation.json")
    write_biohopr_jsonl(paper_splits["validation"], bundle_dir / "splits" / "validation.jsonl")
    write_biohopr_json(paper_splits["train_core"], bundle_dir / "splits" / "train_core.json")
    write_biohopr_jsonl(paper_splits["train_core"], bundle_dir / "splits" / "train_core.jsonl")
    write_biohopr_json(paper_splits["test"], bundle_dir / "splits" / "test.json")
    write_biohopr_jsonl(paper_splits["test"], bundle_dir / "splits" / "test.jsonl")
    write_biohopr_metadata(metadata, bundle_dir / "metadata.json")
    return metadata
