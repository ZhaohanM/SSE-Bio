from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Literal, Optional

import toml
from .logger import logger
from pydantic import BaseModel, ConfigDict, Field


class RemoteModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    type: Literal["openai_compatible"] = "openai_compatible"
    api_key: Optional[str] = Field(default=None, description="API key for the remote model endpoint.")
    api_key_env: Optional[str] = Field(default=None, description="Environment variable that stores the API key.")
    base_url: str = Field(..., description="Base URL for the remote model endpoint.")
    model_name: str = Field(..., description="Remote model name.")
    timeout: int = Field(180, description="Request timeout in seconds.")

    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            value = os.getenv(self.api_key_env)
            if value:
                return value
            raise ValueError(
                f"Environment variable '{self.api_key_env}' is required for remote model '{self.model_name}'."
            )
        raise ValueError(f"Remote model '{self.model_name}' is missing both api_key and api_key_env.")


class LocalHFModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    type: Literal["huggingface_causal_lm"] = "huggingface_causal_lm"
    model_name_or_path: str = Field(..., description="Local or HF Hub path for the model.")
    tokenizer_name_or_path: Optional[str] = Field(default=None, description="Optional tokenizer path.")
    device_map: str = Field("auto", description="Transformers device_map.")
    torch_dtype: str = Field("auto", description="Torch dtype name or 'auto'.")
    trust_remote_code: bool = Field(False, description="Whether to trust remote code.")
    max_new_tokens: int = Field(512, description="Default generation length for local models.")


class RoleConfig(BaseModel):
    manager: str = Field("gemini_pro", description="Model alias used by the manager agent.")
    execution: str = Field("claude_sonnet", description="Model alias used by the execution agent.")
    critic: str = Field("gemini_pro", description="Model alias used by the critic agent.")
    proxy: str = Field("qwen_proxy_72b", description="Model alias used by the proxy model.")


class RetrievalConfig(BaseModel):
    backend: str = Field(
        "bica_dense",
        description="Retriever backend name. The paper setting uses BiCA-style dense retrieval.",
    )
    encoder_name_or_path: Optional[str] = Field(
        None,
        description="Dense retriever encoder path or HF model id. Leave unset only when lexical fallback is acceptable.",
    )
    tokenizer_name_or_path: Optional[str] = Field(
        None,
        description="Optional tokenizer path for the dense retriever.",
    )
    triplet_embedding_path: Optional[str] = Field(
        None,
        description="Optional precomputed embedding tensor for the triplet corpus.",
    )
    device: str = Field("auto", description="Dense retriever device.")
    trust_remote_code: bool = Field(False, description="Whether to trust remote code when loading the dense retriever.")
    max_length: int = Field(256, description="Maximum tokenized length for dense retrieval encoding.")
    batch_size: int = Field(64, description="Batch size for dense retrieval encoding.")
    fallback_to_lexical: bool = Field(
        True,
        description="If dense retrieval is unavailable, fall back to lexical retrieval instead of failing the run.",
    )


class RuntimeConfig(BaseModel):
    max_replanning_steps: int = Field(5, description="Maximum replanning steps T in the SSE-Bio algorithm.")
    workspace_dir: str = Field("workspace", description="Directory used for runtime artifacts.")
    structure_store_path: str = Field(
        "workspace/sse_bio_structure_memory.jsonl",
        description="Persistent memory of optimized structured profiles and bounded evolution operations.",
    )
    default_top_k: int = Field(5, description="Default number of retrieved triplets per step.")
    template_top_k: int = Field(1, description="Maximum number of retrieved prior templates per step.")
    template_edit_threshold: float = Field(
        0.75,
        description="Minimum compatibility score required to align a successful trajectory to an existing template.",
    )
    bootstrap_default_templates: bool = Field(
        False,
        description="Whether to pre-seed in-memory runs with built-in templates. The paper setting keeps persistent memory empty before BioHopR training.",
    )
    skill_dirs: list[str] = Field(
        default_factory=lambda: ["skills", "~/.openclaw/skills"],
        description="OpenClaw-compatible skill directories scanned by the execution agent.",
    )


class EvaluationConfig(BaseModel):
    success_threshold: float = Field(8.0, description="Score threshold for returning PASS.")
    answer_match_threshold: float = Field(0.85, description="BioBERT cosine threshold for answer matching on BioHopR.")


class LoggingConfig(BaseModel):
    log_level: str = Field("INFO", description="Logging level.")
    log_file: str = Field("sse_bio.log", description="Path to the log file.")


class SSEBioConfig(BaseModel):
    models: Dict[str, RemoteModelConfig | LocalHFModelConfig]
    roles: RoleConfig
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    runtime: RuntimeConfig
    evaluation: EvaluationConfig
    logging: LoggingConfig


def _resolve_env_placeholders(value: object) -> object:
    if isinstance(value, dict):
        return {key: _resolve_env_placeholders(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_placeholders(item) for item in value]
    if isinstance(value, str):
        if value.startswith("${") and value.endswith("}"):
            return os.getenv(value[2:-1], value)
        if value.startswith("$") and len(value) > 1 and value[1:].replace("_", "").isalnum():
            return os.getenv(value[1:], value)
    return value


def _parse_models(config_data: dict) -> Dict[str, RemoteModelConfig | LocalHFModelConfig]:
    models: Dict[str, RemoteModelConfig | LocalHFModelConfig] = {}
    for alias, raw in config_data.get("models", {}).items():
        model_type = raw.get("type", "openai_compatible")
        if model_type == "openai_compatible":
            models[alias] = RemoteModelConfig(**raw)
        elif model_type == "huggingface_causal_lm":
            models[alias] = LocalHFModelConfig(**raw)
        else:
            raise ValueError(f"Unsupported model type '{model_type}' for alias '{alias}'.")

    if models:
        return models

    # Backward-compatible fallback for the temporary single-llm layout.
    llm_entries = config_data.get("llm", {})
    for alias, raw in llm_entries.items():
        models[alias] = RemoteModelConfig(**raw)
    return models


def get_config(config_path: Path) -> SSEBioConfig:
    if not config_path.exists():
        example_path = Path("config.toml.example")
        if example_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found at '{config_path}'. Copy '{example_path}' and fill in model endpoints."
            )
        raise FileNotFoundError(f"Configuration file not found at '{config_path}'.")

    config_data = _resolve_env_placeholders(toml.load(config_path))
    models = _parse_models(config_data)
    if not models:
        raise ValueError("No models found in configuration. Define at least one [models.<alias>] block.")

    roles = RoleConfig(**config_data.get("roles", {}))
    for alias in [roles.manager, roles.execution, roles.critic, roles.proxy]:
        if alias not in models:
            raise ValueError(f"Role model alias '{alias}' is not defined under [models].")

    config = SSEBioConfig(
        models=models,
        roles=roles,
        retrieval=RetrievalConfig(**config_data.get("retrieval", {})),
        runtime=RuntimeConfig(**config_data.get("runtime", {})),
        evaluation=EvaluationConfig(**config_data.get("evaluation", {})),
        logging=LoggingConfig(**config_data.get("logging", {})),
    )
    logger.info(
        "Loaded SSE-Bio config with roles: manager={} execution={} critic={} proxy={}",
        roles.manager,
        roles.execution,
        roles.critic,
        roles.proxy,
    )
    return config


def setup_logging(config: SSEBioConfig) -> None:
    logger.remove()
    logger.add(sys.stderr, level=config.logging.log_level.upper())
    logger.add(
        config.logging.log_file,
        level=config.logging.log_level.upper(),
        rotation="10 MB",
        retention="7 days",
        enqueue=True,
        backtrace=True,
        diagnose=True,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    )
    logger.info("SSE-Bio logging configured.")
