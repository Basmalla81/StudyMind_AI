"""Embedding service: turns lecture chunks and student questions into vectors."""

import logging
from functools import lru_cache

from step2_clean import clean_text

from .config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """The embedding model could not be loaded or failed to encode text."""


def _uses_e5_prefixes(model_name: str) -> bool:
    return "e5" in model_name.lower()


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._prefixes = _uses_e5_prefixes(model_name)

        try:
            # Imported here so the rest of the app (and the tests that use a
            # fake embedder) does not pay the PyTorch import cost.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")
        except Exception as error:
            raise EmbeddingError(
                f"Could not load the embedding model '{model_name}'."
            ) from error

        # Renamed in newer sentence-transformers; support both names.
        get_dim = getattr(self._model, "get_embedding_dimension", None) \
            or self._model.get_sentence_embedding_dimension
        self.dimension = get_dim()
        self.max_tokens = self._model.max_seq_length

    # ---------------------------------------------------------- helpers

    @staticmethod
    def _check(texts: list[str]) -> None:
        if not texts:
            raise ValueError("Nothing to embed: the list of texts is empty.")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Cannot embed empty or non-text input.")

    def _warn_if_truncated(self, texts: list[str]) -> None:
        """The model silently cuts text after max_tokens; make that visible."""
        lengths = [len(ids) for ids in self._model.tokenizer(texts)["input_ids"]]
        too_long = sum(1 for n in lengths if n > self.max_tokens)
        if too_long:
            logger.warning(
                "%d of %d texts exceed %d tokens and were truncated for embedding.",
                too_long, len(texts), self.max_tokens,
            )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = self._model.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,   # unit length -> cosine == dot product
                show_progress_bar=False,
            )
        except Exception as error:
            raise EmbeddingError("The embedding model failed to encode text.") from error
        return vectors.tolist()

    # ---------------------------------------------------------- public API

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed lecture chunks (already cleaned by step2_clean)."""
        self._check(texts)
        if self._prefixes:
            texts = [f"passage: {t}" for t in texts]
        self._warn_if_truncated(texts)
        return self._encode(texts)

    def embed_query(self, question: str) -> list[float]:
        """Embed a student question."""
        self._check([question])
        cleaned = clean_text(question) or question.strip()
        if self._prefixes:
            cleaned = f"query: {cleaned}"
        return self._encode([cleaned])[0]


@lru_cache
def get_embedder() -> EmbeddingService:
    """One shared model per process (loading it takes several seconds)."""
    return EmbeddingService(get_settings().embedding_model)
