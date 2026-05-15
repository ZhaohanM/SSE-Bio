from __future__ import annotations

from .config import LocalHFModelConfig, RemoteModelConfig, SSEBioConfig
from .llm_provider import HuggingFaceCausalLMBackend, OpenAICompatibleBackend, TextGenerationBackend


def create_backend(model_config: RemoteModelConfig | LocalHFModelConfig) -> TextGenerationBackend:
    if isinstance(model_config, RemoteModelConfig):
        return OpenAICompatibleBackend(
            api_key=model_config.resolved_api_key(),
            base_url=model_config.base_url,
            model_name=model_config.model_name,
            timeout=model_config.timeout,
        )
    if isinstance(model_config, LocalHFModelConfig):
        return HuggingFaceCausalLMBackend(
            model_name_or_path=model_config.model_name_or_path,
            tokenizer_name_or_path=model_config.tokenizer_name_or_path,
            device_map=model_config.device_map,
            torch_dtype=model_config.torch_dtype,
            trust_remote_code=model_config.trust_remote_code,
            max_new_tokens=model_config.max_new_tokens,
        )
    raise TypeError(f"Unsupported model configuration type: {type(model_config)}")


def create_role_backends(config: SSEBioConfig) -> dict[str, TextGenerationBackend]:
    role_aliases = {
        "manager": config.roles.manager,
        "execution": config.roles.execution,
        "critic": config.roles.critic,
        "proxy": config.roles.proxy,
    }
    shared_backends: dict[str, TextGenerationBackend] = {}
    role_backends: dict[str, TextGenerationBackend] = {}
    for role_name, alias in role_aliases.items():
        if alias not in shared_backends:
            shared_backends[alias] = create_backend(config.models[alias])
        role_backends[role_name] = shared_backends[alias]
    return role_backends
