from __future__ import annotations

import inspect
import os
from pathlib import Path


def _latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def _has_trainer_state(checkpoint_dir: Path | None) -> bool:
    return checkpoint_dir is not None and (checkpoint_dir / "trainer_state.json").exists()


def _precision_flags() -> tuple[bool, bool, object | None]:
    import torch

    if not torch.cuda.is_available():
        return False, False, None
    if torch.cuda.is_bf16_supported():
        return True, False, torch.bfloat16
    return False, True, torch.float16


def train_proxy_sft(
    dataset_path: Path,
    model_name_or_path: str,
    output_dir: Path,
    max_seq_length: int = 2048,
    learning_rate: float = 5e-6,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 0,
    dataset_num_proc: int | None = None,
    save_steps: int = 400,
    logging_steps: int = 10,
    resume_from_latest: bool = True,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    lr_scheduler_type: str = "cosine",
    target_effective_batch_size: int = 64,
) -> None:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    dataset = dataset.remove_columns([column for column in dataset.column_names if column != "text"])
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bf16, fp16, torch_dtype = _precision_flags()
    model_kwargs = {"trust_remote_code": True}
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if getattr(model.config, "use_cache", None) is not None:
        model.config.use_cache = False

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if gradient_accumulation_steps <= 0:
        gradient_accumulation_steps = max(
            1,
            target_effective_batch_size // max(1, per_device_train_batch_size * world_size),
        )

    sft_config_kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_length=max_seq_length,
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        bf16=bf16,
        fp16=fp16,
        tf32=True if (bf16 or fp16) else None,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False if world_size > 1 else None,
        dataset_text_field="text",
        dataset_num_proc=dataset_num_proc,
    )
    if "save_only_model" in inspect.signature(SFTConfig).parameters:
        # Cluster jobs only need model checkpoints; skipping optimizer state
        # keeps checkpoint directories compact enough for repeated runs.
        sft_config_kwargs["save_only_model"] = True

    args = SFTConfig(**sft_config_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    resume_checkpoint = _latest_checkpoint(output_dir) if resume_from_latest else None
    if not _has_trainer_state(resume_checkpoint):
        resume_checkpoint = None
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
