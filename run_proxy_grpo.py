import typer
from pathlib import Path

from sse_bio.training.proxy_data import export_proxy_training_rows
from sse_bio.training.grpo import train_proxy_grpo

app = typer.Typer(add_completion=False, help="Build SSE-Bio proxy GRPO data and train a proxy backbone with GRPO.")


@app.command("build-data")
def build_data(
    dataset_path: Path = typer.Argument(..., help="Path to a BioHopR JSON/JSONL file or bundle directory."),
    output_path: Path = typer.Option(..., "--output-path", help="Path to save proxy GRPO jsonl."),
    split: str = typer.Option("train", "--split", help="BioHopR split used for proxy training data."),
):
    count = export_proxy_training_rows(dataset_path, output_path, split=split, mode="grpo")
    typer.echo(f"Exported {count} proxy GRPO rows to {output_path}")


@app.command("train")
def train(
    dataset_path: Path = typer.Argument(..., help="Path to proxy GRPO jsonl."),
    model_name_or_path: str = typer.Option(..., "--model", help="SFT proxy checkpoint or HF model path."),
    output_dir: Path = typer.Option(..., "--output-dir", help="Directory for GRPO checkpoint."),
    max_prompt_length: int = typer.Option(2048, "--max-prompt-length"),
    max_completion_length: int = typer.Option(256, "--max-completion-length"),
    learning_rate: float = typer.Option(5e-7, "--learning-rate"),
    num_train_epochs: int = typer.Option(1, "--epochs"),
    per_device_train_batch_size: int = typer.Option(1, "--batch-size"),
    gradient_accumulation_steps: int = typer.Option(0, "--grad-accum", help="Auto-computed when set to 0."),
    num_generations: int = typer.Option(8, "--num-generations"),
    temperature: float = typer.Option(1.0, "--temperature"),
    weight_decay: float = typer.Option(0.01, "--weight-decay"),
    warmup_ratio: float = typer.Option(0.03, "--warmup-ratio"),
    lr_scheduler_type: str = typer.Option("cosine", "--lr-scheduler"),
    target_effective_batch_size: int = typer.Option(32, "--target-effective-batch-size"),
    epsilon: float = typer.Option(0.20, "--epsilon"),
    beta: float = typer.Option(0.002, "--beta"),
    save_steps: int = typer.Option(100, "--save-steps"),
    logging_steps: int = typer.Option(10, "--logging-steps"),
    max_steps: int = typer.Option(-1, "--max-steps"),
    skip_final_save: bool = typer.Option(False, "--skip-final-save"),
):
    train_proxy_grpo(
        dataset_path=dataset_path,
        model_name_or_path=model_name_or_path,
        output_dir=output_dir,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        temperature=temperature,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        target_effective_batch_size=target_effective_batch_size,
        epsilon=epsilon,
        beta=beta,
        save_steps=save_steps,
        logging_steps=logging_steps,
        max_steps=max_steps,
        skip_final_save=skip_final_save,
    )


if __name__ == "__main__":
    app()
