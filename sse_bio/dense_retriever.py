from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from .logger import logger


@dataclass(frozen=True)
class _EncoderRuntime:
    torch: object
    tokenizer: object
    model: object
    device: str


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_device(torch_module, requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    return "cuda" if torch_module.cuda.is_available() else "cpu"


@lru_cache(maxsize=4)
def _load_encoder_runtime(
    backend: str,
    encoder_name_or_path: Optional[str],
    tokenizer_name_or_path: Optional[str],
    device: str,
    trust_remote_code: bool,
) -> Optional[_EncoderRuntime]:
    encoder_name_or_path = _clean_optional_text(encoder_name_or_path)
    tokenizer_name_or_path = _clean_optional_text(tokenizer_name_or_path) or encoder_name_or_path
    if backend != "bica_dense" or not encoder_name_or_path:
        return None

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        logger.warning(f"Dense retriever dependencies are unavailable: {exc}")
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        model = AutoModel.from_pretrained(
            encoder_name_or_path,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        logger.warning(f"Failed to load dense retrieval encoder '{encoder_name_or_path}': {exc}")
        return None

    resolved_device = _resolve_device(torch, device)
    try:
        model.to(resolved_device)
    except Exception as exc:
        logger.warning(f"Failed to move dense retriever '{encoder_name_or_path}' to {resolved_device}: {exc}")
        return None
    model.eval()
    return _EncoderRuntime(
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
    )


def _mean_pool(runtime: _EncoderRuntime, encoded: dict, outputs) -> object:
    torch = runtime.torch
    attention_mask = encoded["attention_mask"].unsqueeze(-1)
    hidden = outputs.last_hidden_state * attention_mask
    pooled = hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)
    return torch.nn.functional.normalize(pooled, dim=1)


def _encode_texts(
    runtime: _EncoderRuntime,
    texts: Sequence[str],
    *,
    max_length: int,
    batch_size: int,
) -> object:
    torch = runtime.torch
    batches = []
    safe_batch_size = max(1, batch_size)
    safe_max_length = max(16, max_length)
    with torch.no_grad():
        for offset in range(0, len(texts), safe_batch_size):
            batch = [str(item or "") for item in texts[offset : offset + safe_batch_size]]
            encoded = runtime.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=safe_max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(runtime.device)
                for key, value in encoded.items()
            }
            outputs = runtime.model(**encoded)
            batches.append(_mean_pool(runtime, encoded, outputs))
    if not batches:
        raise ValueError("Dense encoder received an empty text batch.")
    return torch.cat(batches, dim=0)


def _load_embedding_tensor(path: Path, runtime: _EncoderRuntime) -> Optional[object]:
    torch = runtime.torch
    try:
        if path.suffix.lower() == ".npy":
            import numpy as np

            array = np.load(path)
            tensor = torch.from_numpy(array)
        else:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "embeddings" in payload:
                payload = payload["embeddings"]
            tensor = payload if isinstance(payload, torch.Tensor) else torch.tensor(payload)
    except Exception as exc:
        logger.warning(f"Failed to load dense retrieval embeddings from {path}: {exc}")
        return None
    return torch.nn.functional.normalize(tensor.to(runtime.device), dim=1)


class DenseTextIndex:
    """
    Optional dense cosine retriever over a fixed text corpus.

    The paper setting uses BiCA embeddings. For very large corpora such as
    PrimeKG, this class expects a precomputed embedding tensor; otherwise it
    falls back to lexical retrieval instead of trying to encode millions of
    records online.
    """

    def __init__(
        self,
        texts: Optional[Sequence[str]] = None,
        *,
        text_count: Optional[int] = None,
        backend: str = "bica_dense",
        encoder_name_or_path: Optional[str] = None,
        tokenizer_name_or_path: Optional[str] = None,
        device: str = "auto",
        trust_remote_code: bool = False,
        max_length: int = 256,
        batch_size: int = 64,
        embedding_path: Optional[str] = None,
    ):
        self.texts = list(texts) if texts is not None else None
        self.text_count = int(text_count if text_count is not None else len(self.texts or []))
        self.backend = backend
        self.encoder_name_or_path = _clean_optional_text(encoder_name_or_path)
        self.tokenizer_name_or_path = _clean_optional_text(tokenizer_name_or_path)
        self.device = device
        self.trust_remote_code = trust_remote_code
        self.max_length = max_length
        self.batch_size = batch_size
        self.embedding_path = Path(embedding_path).expanduser() if _clean_optional_text(embedding_path) else None
        self._corpus_embeddings = None
        self._warned_large_corpus = False

    def score(self, query: str) -> Optional[list[float]]:
        query = str(query or "").strip()
        if not query:
            return None
        runtime = _load_encoder_runtime(
            self.backend,
            self.encoder_name_or_path,
            self.tokenizer_name_or_path,
            self.device,
            self.trust_remote_code,
        )
        if runtime is None:
            return None
        corpus_embeddings = self._get_corpus_embeddings(runtime)
        if corpus_embeddings is None:
            return None
        query_embedding = _encode_texts(
            runtime,
            [query],
            max_length=self.max_length,
            batch_size=1,
        )
        similarities = runtime.torch.matmul(query_embedding, corpus_embeddings.T).squeeze(0)
        return [float(item) for item in similarities.detach().cpu().tolist()]

    def _get_corpus_embeddings(self, runtime: _EncoderRuntime) -> Optional[object]:
        if self._corpus_embeddings is not None:
            return self._corpus_embeddings

        if self.embedding_path is not None:
            if not self.embedding_path.exists():
                logger.warning(f"Dense retrieval embedding file not found: {self.embedding_path}")
                return None
            embeddings = _load_embedding_tensor(self.embedding_path, runtime)
            if embeddings is None:
                return None
            if embeddings.shape[0] != self.text_count:
                logger.warning(
                    "Dense retrieval embedding count mismatch: {} embeddings for {} texts.",
                    embeddings.shape[0],
                    self.text_count,
                )
                return None
            self._corpus_embeddings = embeddings
            return self._corpus_embeddings

        if self.texts is None:
            return None

        if len(self.texts) > 50000:
            if not self._warned_large_corpus:
                logger.warning(
                    "Dense retrieval was requested for {} texts without a precomputed embedding file; "
                    "falling back to lexical retrieval.",
                    len(self.texts),
                )
                self._warned_large_corpus = True
            return None

        self._corpus_embeddings = _encode_texts(
            runtime,
            self.texts,
            max_length=self.max_length,
            batch_size=self.batch_size,
        )
        return self._corpus_embeddings


def dense_cosine_scores(
    query: str,
    texts: Sequence[str],
    *,
    backend: str = "bica_dense",
    encoder_name_or_path: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
    device: str = "auto",
    trust_remote_code: bool = False,
    max_length: int = 256,
    batch_size: int = 64,
) -> Optional[list[float]]:
    query = str(query or "").strip()
    if not query or not texts:
        return None
    runtime = _load_encoder_runtime(
        backend,
        encoder_name_or_path,
        tokenizer_name_or_path,
        device,
        trust_remote_code,
    )
    if runtime is None:
        return None
    query_embedding = _encode_texts(
        runtime,
        [query],
        max_length=max_length,
        batch_size=1,
    )
    text_embeddings = _encode_texts(
        runtime,
        texts,
        max_length=max_length,
        batch_size=batch_size,
    )
    similarities = runtime.torch.matmul(query_embedding, text_embeddings.T).squeeze(0)
    return [float(item) for item in similarities.detach().cpu().tolist()]


def export_dense_embeddings(
    texts: Sequence[str],
    output_path: Path,
    *,
    backend: str = "bica_dense",
    encoder_name_or_path: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
    device: str = "auto",
    trust_remote_code: bool = False,
    max_length: int = 256,
    batch_size: int = 64,
) -> int:
    runtime = _load_encoder_runtime(
        backend,
        encoder_name_or_path,
        tokenizer_name_or_path,
        device,
        trust_remote_code,
    )
    if runtime is None:
        raise RuntimeError("Dense retrieval encoder is unavailable; cannot export embeddings.")
    embeddings = _encode_texts(
        runtime,
        texts,
        max_length=max_length,
        batch_size=batch_size,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runtime.torch.save(
        {
            "embeddings": embeddings.detach().cpu(),
            "backend": backend,
            "encoder_name_or_path": encoder_name_or_path,
            "tokenizer_name_or_path": tokenizer_name_or_path,
            "max_length": max_length,
            "count": len(texts),
        },
        output_path,
    )
    return len(texts)
