from __future__ import annotations

from typing import List, Optional, Protocol

import httpx
from .logger import logger
from pydantic import BaseModel, ConfigDict
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    content: str
    model_name: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class TextGenerationBackend(Protocol):
    model_name: str

    async def generate(
        self,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        ...


class OpenAICompatibleBackend:
    def __init__(self, *, api_key: str, base_url: str, model_name: str, timeout: int = 180):
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "Remote model backends require the 'openai' package. Install project dependencies before using remote APIs."
            ) from exc
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.AsyncClient(timeout=timeout),
        )
        self.model_name = model_name
        logger.info(f"Initialized remote backend '{self.model_name}' at {base_url}")

    @retry(wait=wait_exponential(multiplier=1, min=4, max=10), stop=stop_after_attempt(3))
    async def generate(
        self,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        try:
            request_kwargs = {
                "model": self.model_name,
                "messages": [message.model_dump() for message in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                request_kwargs["response_format"] = {"type": "json_object"}
            completion = await self.client.chat.completions.create(**request_kwargs)
            usage = completion.usage
            content = completion.choices[0].message.content or ""
            return LLMResponse(
                content=content,
                model_name=self.model_name,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        except RetryError as exc:
            logger.error(f"Remote backend call failed after retries: {exc}")
            raise
        except Exception as exc:
            logger.error(f"Unexpected remote backend error: {exc}")
            raise


class HuggingFaceCausalLMBackend:
    def __init__(
        self,
        *,
        model_name_or_path: str,
        tokenizer_name_or_path: Optional[str] = None,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = False,
        max_new_tokens: int = 512,
    ):
        self.model_name = model_name_or_path
        self.tokenizer_name_or_path = tokenizer_name_or_path or model_name_or_path
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.default_max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        logger.info(f"Initialized local backend placeholder for '{self.model_name}'")

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "Local open-source backbones require 'torch'. Install SSE-Bio runtime dependencies first."
            ) from exc
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise ImportError(
                "Failed to initialize the local 'transformers' generation stack for open-source backbones. "
                "Install a compatible transformers version and its runtime dependencies. "
                f"Original error: {exc}"
            ) from exc

        dtype = self.torch_dtype
        if dtype == "auto":
            torch_dtype = "auto"
        else:
            torch_dtype = getattr(torch, dtype)

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name_or_path,
                trust_remote_code=self.trust_remote_code,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.device_map,
                torch_dtype=torch_dtype,
                trust_remote_code=self.trust_remote_code,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local backbone '{self.model_name}'. "
                "Ensure the model path exists locally or that the runtime can download model weights. "
                f"Original error: {exc}"
            ) from exc
        self._model.eval()

    def _build_prompt(self, messages: List[LLMMessage]) -> str:
        self._ensure_loaded()
        assert self._tokenizer is not None

        payload = [message.model_dump() for message in messages]
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(
                    payload,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        return "\n".join(f"{message.role.upper()}: {message.content}" for message in messages) + "\nASSISTANT:"

    async def generate(
        self,
        messages: List[LLMMessage],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        self._ensure_loaded()
        prompt = self._build_prompt(messages)

        import torch

        assert self._tokenizer is not None
        assert self._model is not None

        requested_new_tokens = min(max_tokens, self.default_max_new_tokens)
        max_context_length = getattr(self._tokenizer, "model_max_length", None)
        tokenizer_kwargs = {"return_tensors": "pt"}

        if isinstance(max_context_length, int) and 0 < max_context_length < 1_000_000:
            available_prompt_tokens = max(1, max_context_length - requested_new_tokens)
            tokenizer_kwargs["max_length"] = available_prompt_tokens
            tokenizer_kwargs["truncation"] = True

            original_truncation_side = getattr(self._tokenizer, "truncation_side", "right")
            self._tokenizer.truncation_side = "left"
            try:
                inputs = self._tokenizer(prompt, **tokenizer_kwargs)
            finally:
                self._tokenizer.truncation_side = original_truncation_side
        else:
            inputs = self._tokenizer(prompt, **tokenizer_kwargs)

        inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
        generated = self._model.generate(
            **inputs,
            max_new_tokens=requested_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        prompt_len = inputs["input_ids"].shape[-1]
        output_ids = generated[0][prompt_len:]
        content = self._tokenizer.decode(output_ids, skip_special_tokens=True)
        completion_tokens = int(output_ids.shape[-1])
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        return LLMResponse(
            content=content,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
