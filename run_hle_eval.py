import asyncio
import json
from pathlib import Path

import typer

from sse_bio.config import get_config, setup_logging
from sse_bio.eval.hle_runner import evaluate_hle_dataset
from sse_bio.system import SSEBioSystem

app = typer.Typer(add_completion=False, help="SSE-Bio evaluation on Humanity's Last Exam: Biomedicine.")


def _system(
    config_path: Path,
    triplets_path: Path,
    experience_path: Path,
    *,
    workspace_dir: Path | None = None,
    structure_store_path: Path | None = None,
) -> SSEBioSystem:
    config = get_config(config_path)
    if workspace_dir is not None:
        config.runtime.workspace_dir = str(workspace_dir)
    if structure_store_path is not None:
        config.runtime.structure_store_path = str(structure_store_path)
    setup_logging(config)
    return SSEBioSystem(config=config, triplets_path=triplets_path, experience_path=experience_path)


def _load_rows(results_path: Path) -> list[dict]:
    return [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(output_path: Path, payload: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _write_summary(output_dir: Path, name: str, summary: dict) -> None:
    _write_json(output_dir / f"{name}.summary.json", summary)


def _compute_hle_metrics(rows: list[dict]) -> dict:
    count = len(rows)
    correct = sum(1 for row in rows if row.get("correct"))
    return {
        "accuracy": 100.0 * correct / count if count else 0.0,
        "count": count,
    }


@app.command("evaluate")
def evaluate(
    dataset_path: Path = typer.Argument(..., help="Path to a normalized HLE JSON/JSONL file or bundle directory."),
    triplets_path: Path = typer.Option(..., "--triplets-path"),
    config_path: Path = typer.Option("config.toml", "--config", "-c"),
    experience_path: Path = typer.Option("workspace/sse_bio_experience.jsonl", "--experience-path"),
    output_path: Path = typer.Option(..., "--output-path"),
    split: str = typer.Option("test", "--split"),
    start_index: int = typer.Option(0, "--start-index"),
    end_index: int = typer.Option(None, "--end-index"),
    limit: int = typer.Option(None, "--limit"),
):
    workspace_dir = output_path.parent / f"{output_path.stem}.workspace"
    structure_store_path = output_path.parent / f"{output_path.stem}.structure_memory.jsonl"
    system = _system(
        config_path,
        triplets_path,
        experience_path,
        workspace_dir=workspace_dir,
        structure_store_path=structure_store_path,
    )
    rows = asyncio.run(
        evaluate_hle_dataset(
            system,
            dataset_path,
            output_path,
            split=split,
            limit=limit,
            start_index=start_index,
            end_index=end_index,
        )
    )
    summary = _compute_hle_metrics(rows)
    _write_summary(output_path.parent, output_path.stem, summary)
    typer.echo(summary)


@app.command("merge-results")
def merge_results(
    results_paths: list[Path] = typer.Argument(..., help="Shard jsonl files to merge."),
    output_path: Path = typer.Option(..., "--output-path"),
):
    merged: dict[int, dict] = {}
    for path in results_paths:
        for row in _load_rows(path):
            row_index = int(row.get("index", len(merged)))
            merged[row_index] = row
    rows = [merged[index] for index in sorted(merged)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_summary(output_path.parent, output_path.stem, _compute_hle_metrics(rows))
    typer.echo(f"Merged {len(rows)} rows into {output_path}")


if __name__ == "__main__":
    app()
