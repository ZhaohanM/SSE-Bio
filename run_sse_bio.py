import asyncio
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner

sys.path.insert(0, str(Path(__file__).parent))

from sse_bio.config import get_config, setup_logging
from sse_bio.experience_manager import ExperienceManager
from sse_bio.system import SSEBioSystem
from sse_bio.templates import default_prior_experience_templates

app = typer.Typer(
    name="sse-bio",
    help="SSE-Bio: structured self-evolving biomedical reasoning with knowledge triplets and prior templates.",
    add_completion=False,
)
console = Console()


def _display_task_result(result: dict) -> None:
    success = result.get("success", False)
    title = "[bold green]SSE-Bio Succeeded[/bold green]" if success else "[bold red]SSE-Bio Failed[/bold red]"
    border_style = "green" if success else "red"
    gold_answer_block = ""
    if result.get("gold_answer") is not None:
        gold_answer_block = f"---\n[bold]Gold Answer:[/bold] {result.get('gold_answer')}\n\n"
    body = (
        f"[bold cyan]ANSWER:[/bold cyan]\n{result.get('answer', 'No answer available.')}\n\n"
        f"---\n[bold]Summary:[/bold] {result.get('final_summary', 'N/A')}\n\n"
        f"{gold_answer_block}"
        f"---\n[bold]Workspace:[/bold] {result.get('workspace_path', 'N/A')}\n"
        f"[bold]Execution Time:[/bold] {result.get('execution_time', 0):.2f}s"
    )
    console.print(Panel(body, title=title, border_style=border_style))


async def _run_single_task_flow(system: SSEBioSystem, question: str, max_replanning_steps: int, top_k: int) -> None:
    console.print(
        Panel(
            f"[bold cyan]Starting SSE-Bio Task[/bold cyan]\n\n[dim]Question:[/dim] {question}",
            border_style="cyan",
        )
    )
    spinner = Spinner("dots", text="SSE-Bio is reasoning over biomedical triplets...")
    with Live(spinner, console=console, transient=True, refresh_per_second=20):
        result = await system.run_task(
            question=question,
            max_replanning_steps=max_replanning_steps,
            top_k=top_k,
        )
    _display_task_result(result)
    if not result.get("success", False):
        raise typer.Exit(code=1)


async def _run_biohopr_flow(
    system: SSEBioSystem,
    dataset_path: Path,
    row_index: int,
    multi_answer: bool,
    max_replanning_steps: int,
    top_k: int,
    persist_memory_updates: bool,
) -> None:
    console.print(
        Panel(
            (
                "[bold cyan]Starting SSE-Bio BioHopR Task[/bold cyan]\n\n"
                f"[dim]Dataset:[/dim] {dataset_path}\n"
                f"[dim]Row:[/dim] {row_index}\n"
                f"[dim]Multi-answer:[/dim] {multi_answer}"
            ),
            border_style="cyan",
        )
    )
    spinner = Spinner("dots", text="SSE-Bio is reasoning on BioHopR...")
    with Live(spinner, console=console, transient=True, refresh_per_second=20):
        result = await system.run_biohopr_file(
            dataset_path=dataset_path,
            row_index=row_index,
            multi_answer=multi_answer,
            max_replanning_steps=max_replanning_steps,
            top_k=top_k,
            persist_memory_updates=persist_memory_updates,
        )
    _display_task_result(result)
    if not result.get("success", False):
        raise typer.Exit(code=1)


def _initialize_system(
    config_path: Path,
    triplets_path: Path,
    experience_path: Path,
) -> SSEBioSystem:
    config = get_config(config_path)
    setup_logging(config)
    return SSEBioSystem(
        config=config,
        triplets_path=triplets_path,
        experience_path=experience_path,
    )


@app.command()
def run(
    question: str = typer.Argument(..., help="Biomedical reasoning question."),
    triplets_path: Path = typer.Option(..., "--triplets-path", help="Path to biomedical KG triplets (jsonl/json/csv)."),
    config_path: Path = typer.Option("config.toml", "--config", "-c", help="Path to the configuration file."),
    experience_path: Path = typer.Option(
        "workspace/sse_bio_experience.jsonl",
        "--experience-path",
        help="Path to SSE-Bio prior template memory.",
    ),
    max_replanning_steps: int = typer.Option(5, "--max-replanning-steps", help="Maximum reasoning rounds T."),
    top_k: int = typer.Option(5, "--top-k", help="Number of candidate triplets to retrieve each hop."),
):
    system = _initialize_system(config_path, triplets_path, experience_path)
    asyncio.run(_run_single_task_flow(system, question, max_replanning_steps, top_k))


@app.command("run-biohopr")
def run_biohopr(
    dataset_path: Path = typer.Argument(..., help="Path to a BioHopR JSON/JSONL file or bundle directory."),
    row_index: int = typer.Option(0, "--row-index", help="Row index in the BioHopR dataset."),
    triplets_path: Path = typer.Option(..., "--triplets-path", help="Path to biomedical KG triplets (jsonl/json/csv)."),
    config_path: Path = typer.Option("config.toml", "--config", "-c", help="Path to the configuration file."),
    experience_path: Path = typer.Option(
        "workspace/sse_bio_experience.jsonl",
        "--experience-path",
        help="Path to SSE-Bio prior template memory.",
    ),
    multi_answer: bool = typer.Option(True, "--multi-answer/--single-answer", help="Use BioHopR multi-answer question form."),
    max_replanning_steps: int = typer.Option(5, "--max-replanning-steps", help="Maximum reasoning rounds T."),
    top_k: int = typer.Option(5, "--top-k", help="Number of candidate triplets to retrieve each step."),
    persist_memory_updates: bool = typer.Option(
        False,
        "--persist-memory-updates/--no-persist-memory-updates",
        help="Persist newly generated prior templates and structure memory during BioHopR runs. Defaults to disabled for evaluation-style testing.",
    ),
):
    system = _initialize_system(config_path, triplets_path, experience_path)
    asyncio.run(
        _run_biohopr_flow(
            system,
            dataset_path,
            row_index,
            multi_answer,
            max_replanning_steps,
            top_k,
            persist_memory_updates,
        )
    )


@app.command("init-memory")
def init_memory(
    experience_path: Path = typer.Option(
        "workspace/sse_bio_experience.jsonl",
        "--experience-path",
        help="Path to the SSE-Bio prior template store.",
    ),
):
    """
    Seed the template store with structural prior templates.

    This is optional and is not part of the main paper setting, which starts
    with an empty persistent template memory before BioHopR training.
    """

    manager = ExperienceManager(experience_path)
    asyncio.run(manager.save_experiences(default_prior_experience_templates()))
    console.print(Panel(f"Seeded structural prior templates into {experience_path}", border_style="green"))


if __name__ == "__main__":
    app()
