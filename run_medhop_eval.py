import asyncio
import json
from pathlib import Path

import typer

from sse_bio.config import get_config, setup_logging
from sse_bio.eval.medhop_runner import evaluate_medhop_dataset
from sse_bio.system import SSEBioSystem

app = typer.Typer(add_completion=False, help="SSE-Bio evaluation on MedHop.")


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


def _write_json(output_path: Path, payload: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


@app.command("evaluate")
def evaluate(
    dataset_path: Path = typer.Argument(..., help="Path to a normalized MedHop JSON/JSONL file or bundle directory."),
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
        evaluate_medhop_dataset(
            system,
            dataset_path,
            output_path,
            split=split,
            limit=limit,
            start_index=start_index,
            end_index=end_index,
        )
    )
    correct = sum(1 for row in rows if row.get("correct"))
    summary = {"accuracy": 100.0 * correct / len(rows) if rows else 0.0, "count": len(rows)}
    _write_json(output_path.parent / f"{output_path.stem}.summary.json", summary)
    typer.echo(summary)


if __name__ == "__main__":
    app()
