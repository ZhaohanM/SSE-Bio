import asyncio
import json
from pathlib import Path

import typer

from sse_bio.config import get_config, setup_logging
from sse_bio.eval.metrics import (
    compute_cost_summary,
    compute_proxy_metrics,
    compute_relation_breakdown,
    compute_significance_report,
    paired_t_test,
)
from sse_bio.eval.runner import evaluate_biohopr_dataset
from sse_bio.system import SSEBioSystem

app = typer.Typer(add_completion=False, help="SSE-Bio BioHopR evaluation, ablation, boundary, and analysis.")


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


def _write_summary(output_dir: Path, name: str, summary: dict) -> None:
    _write_json(output_dir / f"{name}.summary.json", summary)


def _load_rows(results_path: Path) -> list[dict]:
    return [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _merge_rows(results_paths: list[Path]) -> list[dict]:
    merged: dict[int, dict] = {}
    for path in results_paths:
        for row in _load_rows(path):
            row_index = int(row.get("index", len(merged)))
            merged[row_index] = row
    return [merged[index] for index in sorted(merged)]


@app.command("evaluate")
def evaluate(
    dataset_path: Path = typer.Argument(..., help="Path to a BioHopR JSON/JSONL file or bundle directory."),
    triplets_path: Path = typer.Option(..., "--triplets-path"),
    config_path: Path = typer.Option("config.toml", "--config", "-c"),
    experience_path: Path = typer.Option("workspace/sse_bio_experience.jsonl", "--experience-path"),
    output_path: Path = typer.Option(..., "--output-path"),
    split: str = typer.Option("test", "--split"),
    multi_answer: bool = typer.Option(True, "--multi-answer/--single-answer"),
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
        evaluate_biohopr_dataset(
            system,
            dataset_path,
            output_path,
            split=split,
            multi_answer=multi_answer,
            limit=limit,
            start_index=start_index,
            end_index=end_index,
        )
    )
    summary = compute_proxy_metrics(rows)
    _write_summary(output_path.parent, output_path.stem, summary)
    typer.echo(summary)


@app.command("ablation")
def ablation(
    dataset_path: Path = typer.Argument(..., help="Path to a BioHopR JSON/JSONL file or bundle directory."),
    triplets_path: Path = typer.Option(..., "--triplets-path"),
    config_path: Path = typer.Option("config.toml", "--config", "-c"),
    experience_path: Path = typer.Option("workspace/sse_bio_experience.jsonl", "--experience-path"),
    output_dir: Path = typer.Option(..., "--output-dir"),
    split: str = typer.Option("test", "--split"),
    multi_answer: bool = typer.Option(True, "--multi-answer/--single-answer"),
    start_index: int = typer.Option(0, "--start-index"),
    end_index: int = typer.Option(None, "--end-index"),
    limit: int = typer.Option(None, "--limit"),
    alpha: float = typer.Option(0.05, "--alpha"),
):
    settings = {
        "sse_bio": {"use_proxy": True, "use_triplets": True, "use_experience": True, "use_critic": True},
        "wo_proxy": {"use_proxy": False, "use_triplets": True, "use_experience": True, "use_critic": True},
        "wo_triplets": {"use_proxy": True, "use_triplets": False, "use_experience": True, "use_critic": True},
        "wo_prior_template": {"use_proxy": True, "use_triplets": True, "use_experience": False, "use_critic": True},
        "wo_critic_agent": {"use_proxy": True, "use_triplets": True, "use_experience": True, "use_critic": False},
    }
    all_rows: dict[str, list[dict]] = {}
    for name, kwargs in settings.items():
        output_path = output_dir / f"{name}.jsonl"
        system = _system(
            config_path,
            triplets_path,
            experience_path,
            workspace_dir=output_dir / f"{name}.workspace",
            structure_store_path=output_dir / f"{name}.structure_memory.jsonl",
        )
        rows = asyncio.run(
            evaluate_biohopr_dataset(
                system,
                dataset_path,
                output_path,
                split=split,
                multi_answer=multi_answer,
                limit=limit,
                start_index=start_index,
                end_index=end_index,
                **kwargs,
            )
        )
        all_rows[name] = rows
        _write_summary(output_dir, name, compute_proxy_metrics(rows))

    significance = compute_significance_report(all_rows["sse_bio"], all_rows, baseline_name="sse_bio", alpha=alpha)
    _write_json(output_dir / "ablation.significance.json", significance)


@app.command("boundary")
def boundary(
    dataset_path: Path = typer.Argument(..., help="Path to a BioHopR JSON/JSONL file or bundle directory."),
    triplets_path: Path = typer.Option(..., "--triplets-path"),
    config_path: Path = typer.Option("config.toml", "--config", "-c"),
    experience_path: Path = typer.Option("workspace/sse_bio_experience.jsonl", "--experience-path"),
    output_dir: Path = typer.Option(..., "--output-dir"),
    split: str = typer.Option("test", "--split"),
    multi_answer: bool = typer.Option(True, "--multi-answer/--single-answer"),
    start_index: int = typer.Option(0, "--start-index"),
    end_index: int = typer.Option(None, "--end-index"),
    limit: int = typer.Option(None, "--limit"),
    alpha: float = typer.Option(0.05, "--alpha"),
):
    settings = {
        "sse_bio": {"oracle_triplets": False, "oracle_experience": False},
        "oracle_triplets": {"oracle_triplets": True, "oracle_experience": False},
        "oracle_template": {"oracle_triplets": False, "oracle_experience": True},
        "oracle_both": {"oracle_triplets": True, "oracle_experience": True},
    }
    all_rows: dict[str, list[dict]] = {}
    for name, kwargs in settings.items():
        output_path = output_dir / f"{name}.jsonl"
        system = _system(
            config_path,
            triplets_path,
            experience_path,
            workspace_dir=output_dir / f"{name}.workspace",
            structure_store_path=output_dir / f"{name}.structure_memory.jsonl",
        )
        rows = asyncio.run(
            evaluate_biohopr_dataset(
                system,
                dataset_path,
                output_path,
                split=split,
                multi_answer=multi_answer,
                limit=limit,
                start_index=start_index,
                end_index=end_index,
                **kwargs,
            )
        )
        all_rows[name] = rows
        _write_summary(output_dir, name, compute_proxy_metrics(rows))

    significance = compute_significance_report(all_rows["sse_bio"], all_rows, baseline_name="sse_bio", alpha=alpha)
    _write_json(output_dir / "boundary.significance.json", significance)


@app.command("paired-significance")
def paired_significance(
    baseline_results: Path = typer.Argument(..., help="Baseline jsonl results."),
    comparison_results: Path = typer.Argument(..., help="Comparison jsonl results."),
    output_path: Path = typer.Option(..., "--output-path"),
    alpha: float = typer.Option(0.05, "--alpha"),
):
    baseline_rows = _load_rows(baseline_results)
    comparison_rows = _load_rows(comparison_results)
    summary = {
        metric_name: paired_t_test(baseline_rows, comparison_rows, metric_name, alpha=alpha)
        for metric_name in ["prec_hop1", "prec_hop2", "both_cor", "both_wr"]
    }
    _write_json(output_path, summary)
    typer.echo(f"Saved paired significance report to {output_path}")


@app.command("merge-results")
def merge_results(
    results_paths: list[Path] = typer.Argument(..., help="Shard jsonl files to merge."),
    output_path: Path = typer.Option(..., "--output-path"),
):
    rows = _merge_rows(results_paths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = compute_proxy_metrics(rows)
    _write_summary(output_path.parent, output_path.stem, summary)
    typer.echo(f"Merged {len(rows)} rows into {output_path}")


@app.command("relation-breakdown")
def relation_breakdown(
    results_path: Path = typer.Argument(..., help="Path to evaluation jsonl."),
    output_path: Path = typer.Option(..., "--output-path"),
):
    rows = _load_rows(results_path)
    summary = compute_relation_breakdown(rows)
    _write_json(output_path, summary)
    typer.echo(f"Saved relation breakdown to {output_path}")


@app.command("cost-analysis")
def cost_analysis(
    results_path: Path = typer.Argument(..., help="Path to evaluation jsonl."),
    output_path: Path = typer.Option(..., "--output-path"),
):
    rows = _load_rows(results_path)
    summary = compute_cost_summary(rows)
    _write_json(output_path, summary)
    typer.echo(f"Saved cost summary to {output_path}")


if __name__ == "__main__":
    app()
