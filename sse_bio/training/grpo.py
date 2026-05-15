from __future__ import annotations

import inspect
import os
from pathlib import Path

from .rewards import decision_reward


def _latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        # GRPO should only resume from checkpoints that include trainer state.
        # Older runs saved model-only checkpoints, which cannot be resumed safely.
        if not (path / "trainer_state.json").is_file():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def _precision_flags() -> tuple[bool, bool]:
    import torch

    if not torch.cuda.is_available():
        return False, False
    if torch.cuda.is_bf16_supported():
        return True, False
    return False, True


def _model_init_kwargs(*, use_bf16: bool, use_fp16: bool) -> dict:
    kwargs: dict[str, object] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if use_bf16:
        kwargs["torch_dtype"] = "bfloat16"
    elif use_fp16:
        kwargs["torch_dtype"] = "float16"
    return kwargs


def _supported_kwargs(callable_obj, candidate_kwargs: dict) -> dict:
    """Keep only keyword arguments supported by the installed TRL version."""

    signature = inspect.signature(callable_obj)
    return {
        key: value
        for key, value in candidate_kwargs.items()
        if key in signature.parameters and value is not None
    }


def _infer_transformer_layer_cls(model_name_or_path: str) -> list[str] | None:
    lowered = model_name_or_path.lower()
    if "qwen" in lowered:
        return ["Qwen2DecoderLayer"]
    if "llama" in lowered:
        return ["LlamaDecoderLayer"]
    return None


def _fsdp_kwargs(*, model_name_or_path: str, world_size: int) -> dict:
    """
    Configure full-parameter FSDP sharding for multi-GPU GRPO runs.

    The previous DDP-style launch replicated the full Qwen 7B model and optimizer
    state on every GPU, which led to OOM during the optimizer step. FSDP keeps
    the training full-parameter while sharding parameters, gradients, and
    optimizer state across devices.
    """

    use_fsdp = world_size > 1 and os.environ.get("USE_FSDP", "1") != "0"
    if not use_fsdp:
        return {}

    fsdp_config: dict[str, object] = {
        "activation_checkpointing": True,
        "cpu_ram_efficient_loading": True,
        "limit_all_gathers": True,
        "sync_module_states": True,
        "backward_prefetch": "backward_pre",
    }
    layer_cls = _infer_transformer_layer_cls(model_name_or_path)
    if layer_cls:
        fsdp_config["transformer_layer_cls_to_wrap"] = layer_cls
    return {
        "fsdp": "full_shard auto_wrap",
        "fsdp_config": fsdp_config,
    }


def train_proxy_grpo(
    dataset_path: Path,
    model_name_or_path: str,
    output_dir: Path,
    max_prompt_length: int = 2048,
    max_completion_length: int = 256,
    learning_rate: float = 5e-7,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 0,
    num_generations: int = 8,
    temperature: float = 1.0,
    save_steps: int = 100,
    logging_steps: int = 10,
    max_steps: int = -1,
    skip_final_save: bool = False,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    lr_scheduler_type: str = "cosine",
    target_effective_batch_size: int = 32,
    epsilon: float = 0.20,
    beta: float = 0.002,
) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16, use_fp16 = _precision_flags()
    model_init_kwargs = _model_init_kwargs(use_bf16=use_bf16, use_fp16=use_fp16)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if gradient_accumulation_steps <= 0:
        gradient_accumulation_steps = max(
            1,
            target_effective_batch_size // max(1, per_device_train_batch_size * world_size),
        )
    global_batch_size = max(1, per_device_train_batch_size * world_size)
    generation_batch_size = max(
        global_batch_size,
        ((max(1, num_generations) + global_batch_size - 1) // global_batch_size) * global_batch_size,
    )
    fsdp_kwargs = _fsdp_kwargs(model_name_or_path=model_name_or_path, world_size=world_size)
    use_fsdp = bool(fsdp_kwargs)

    args = GRPOConfig(
        **_supported_kwargs(
            GRPOConfig.__init__,
            {
                "output_dir": str(output_dir),
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "warmup_ratio": warmup_ratio,
                "lr_scheduler_type": lr_scheduler_type,
                "num_train_epochs": num_train_epochs,
                "per_device_train_batch_size": per_device_train_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "max_prompt_length": max_prompt_length,
                "max_completion_length": max_completion_length,
                "num_generations": num_generations,
                "generation_batch_size": generation_batch_size,
                "temperature": temperature,
                "model_init_kwargs": model_init_kwargs,
                "logging_steps": logging_steps,
                "save_strategy": "steps",
                "save_steps": save_steps,
                "save_total_limit": 2,
                # With FSDP + Adafactor, optimizer-state checkpointing can fail
                # because rank-local RMS buffers are not identical when gathered.
                # Model-only checkpoints keep full training stable on the cluster.
                "save_only_model": True,
                "bf16": use_bf16,
                "fp16": use_fp16,
                "optim": "adamw_torch_fused",
                "report_to": "none",
                "gradient_checkpointing": False if use_fsdp else True,
                "gradient_checkpointing_kwargs": None if use_fsdp else {"use_reentrant": False},
                "ddp_find_unused_parameters": False if world_size > 1 else None,
                "use_vllm": False,
                "log_completions": False,
                "max_steps": max_steps,
                "beta": beta,
                "epsilon": epsilon,
                "scale_rewards": "group",
                "max_grad_norm": 1.0,
                **fsdp_kwargs,
            },
        )
    )

    trainer = GRPOTrainer(
        **_supported_kwargs(
            GRPOTrainer.__init__,
            {
                "model": model_name_or_path,
                "reward_funcs": [decision_reward],
                "args": args,
                "train_dataset": dataset,
                "processing_class": tokenizer,
            },
        )
    )

    # TRL's checkpoint hook can try to build a model card even when wandb logging is
    # disabled, which is brittle on cluster runs. Skip the side effect and resume from
    # the latest saved step if a previous run already produced checkpoints.
    trainer.create_model_card = lambda *args, **kwargs: None
    resume_checkpoint = _latest_checkpoint(output_dir)
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    if not skip_final_save:
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
