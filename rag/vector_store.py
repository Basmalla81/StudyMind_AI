"""ChromaDB vector store for lecture chunks."""

import hashlib
import logging
from dataclasses import dataclass, field
from functools import lru_cache

from .config import get_settings
from .embeddings import get_embedder

logger = logging.getLogger(__name__)

REQUIRED_CHUNK_FIELDS = ("chunk_id", "lecture_id", "page_number", "text")
# Copied into Chroma metadata when present (Chroma accepts only str/int/float/bool).
OPTIONAL_FIELDS = ("content_type", "extraction_method", "table_id", "row_start", "row_end",
                   "row_count", "image_id", "image_kind", "image_source", "asset_path")


class VectorStoreError(RuntimeError):
    """ChromaDB could not be opened, written or queried."""


class ModelMismatchError(VectorStoreError):
    """The collection was built with a different embedding model."""


@dataclass
class SearchHit:
    chunk_id: str
    lecture_id: str
    page_number: int
    language: str
    text: str
    distance: float
    content_type: str = "text"
    metadata: dict = field(default_factory=dict)     # table_id, image_id, row range ...


def fingerprint(chunks: list[dict], model_name: str) -> str:
    """Hash of everything that ends up in the index for one lecture."""
    digest = hashlib.sha256(model_name.encode())
    for c in chunks:
        digest.update(repr((c["chunk_id"], int(c["page_number"]), c["text"],
                            [(k, c.get(k)) for k in OPTIONAL_FIELDS])).encode())
    return digest.hexdigest()


class VectorStore:
    def __init__(self, persist_dir: str, embedder, collection_name: str = "lecture_chunks"):
        import chromadb

        self.embedder = embedder
        try:
            self._client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_model": embedder.model_name,
                },
            )
        except Exception as error:
            raise VectorStoreError("Could not open the vector database.") from error

        stored_model = (self._collection.metadata or {}).get("embedding_model")
        if stored_model and stored_model != embedder.model_name:
            raise ModelMismatchError(
                f"The vector database was built with '{stored_model}' but the "
                f"current model is '{embedder.model_name}'. Delete the CHROMA_DIR "
                f"folder (or use a new COLLECTION_NAME) and re-index the lectures."
            )

    # ---------------------------------------------------------- indexing

    @staticmethod
    def _valid_chunks(chunks: list[dict], lecture_id: str) -> list[dict]:
        valid = []
        for chunk in chunks:
            missing = [f for f in REQUIRED_CHUNK_FIELDS if f not in chunk]
            if missing:
                raise ValueError(f"Chunk is missing fields: {missing}")
            if chunk["lecture_id"] != lecture_id:
                raise ValueError("All chunks must belong to the same lecture.")
            if not str(chunk["text"]).strip():
                continue                      # nothing to embed
            valid.append(chunk)
        return valid

    def index_lecture(self, chunks: list[dict], lecture_title: str | None = None) -> int:
        """Embed and store the chunks of ONE lecture (output of build_chunks)."""
        if not chunks:
            raise ValueError("No chunks to index (the lecture has no text).")

        lecture_id = chunks[0]["lecture_id"]
        chunks = self._valid_chunks(chunks, lecture_id)
        if not chunks:
            raise ValueError("All chunks are empty; nothing to index.")

        stamp = fingerprint(chunks, self.embedder.model_name)
        if self._stored_fingerprint(lecture_id, len(chunks)) == stamp:
            logger.info("Lecture %s unchanged; skipped re-embedding %d chunks", lecture_id, len(chunks))
            return len(chunks)

        vectors = self.embedder.embed_passages([c["text"] for c in chunks])

        metadatas = self._metadatas(chunks, lecture_id, stamp, lecture_title)

        try:
            self.delete_lecture(lecture_id)
            self._collection.upsert(
                ids=[c["chunk_id"] for c in chunks],
                embeddings=vectors,
                documents=[c["text"] for c in chunks],
                metadatas=metadatas,
            )
        except VectorStoreError:
            raise
        except Exception as error:
            raise VectorStoreError("Could not write to the vector database.") from error

        logger.info("Indexed %d chunks for lecture %s", len(chunks), lecture_id)
        return len(chunks)

    @staticmethod
    def _metadatas(chunks: list[dict], lecture_id: str, stamp: str, lecture_title: str | None) -> list[dict]:
        metadatas = []
        for c in chunks:
            meta = {
                "chunk_id": c["chunk_id"],
                "lecture_id": lecture_id,
                "page_number": int(c["page_number"]),   # original PDF page, 1-based
                "language": c.get("language") or "Unknown",
                "word_count": int(c.get("word_count") or len(c["text"].split())),
                "fingerprint": stamp,
            }
            for key in OPTIONAL_FIELDS:
                if isinstance(c.get(key), (str, int, float, bool)):
                    meta[key] = c[key]
            if lecture_title:
                meta["lecture_title"] = lecture_title
            metadatas.append(meta)
        return metadatas

    def add_chunks(self, lecture_id: str, chunks: list[dict], content_type: str) -> int:
        """Add chunks of one content type to an indexed lecture, keeping its other chunks."""
        chunks = self._valid_chunks(chunks, lecture_id) if chunks else []
        if any(c.get("content_type") != content_type for c in chunks):
            raise ValueError(f"All chunks must have content_type '{content_type}'.")
        where = {"$and": [{"lecture_id": lecture_id}, {"content_type": content_type}]}
        try:
            self._collection.delete(where=where)
            if chunks:
                self._collection.upsert(
                    ids=[c["chunk_id"] for c in chunks],
                    embeddings=self.embedder.embed_passages([c["text"] for c in chunks]),
                    documents=[c["text"] for c in chunks],
                    metadatas=self._metadatas(chunks, lecture_id, "", None),
                )
        except Exception as error:
            raise VectorStoreError("Could not write to the vector database.") from error
        return len(chunks)

    def get_chunks(self, lecture_id: str, content_type: str) -> list[dict]:
        """Stored chunks of one content type (text + metadata), e.g. to merge in add_chunks."""
        try:
            result = self._collection.get(
                where={"$and": [{"lecture_id": lecture_id}, {"content_type": content_type}]},
                include=["documents", "metadatas"])
        except Exception as error:
            raise VectorStoreError("Could not read the vector database.") from error
        return [{**meta, "chunk_id": chunk_id, "text": text}
                for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"])]

    def _stored_fingerprint(self, lecture_id: str, expected_count: int) -> str | None:
        try:
            result = self._collection.get(where={"lecture_id": lecture_id}, include=["metadatas"])
        except Exception:
            return None
        if len(result["ids"]) != expected_count:
            return None
        stamps = {(m or {}).get("fingerprint") for m in result["metadatas"]}
        return stamps.pop() if len(stamps) == 1 else None

    # ---------------------------------------------------------- queries

    def count(self, lecture_id: str) -> int:
        try:
            result = self._collection.get(where={"lecture_id": lecture_id}, include=[])
        except Exception as error:
            raise VectorStoreError("Could not read the vector database.") from error
        return len(result["ids"])

    def has_lecture(self, lecture_id: str) -> bool:
        return self.count(lecture_id) > 0

    def search(self, lecture_id: str, query_vector: list[float], top_k: int) -> list[SearchHit]:
        """Nearest chunks of ONE lecture, closest first."""
        available = self.count(lecture_id)
        if available == 0:
            return []

        try:
            result = self._collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, available),
                where={"lecture_id": lecture_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as error:
            raise VectorStoreError("Vector search failed.") from error

        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            hits.append(SearchHit(
                chunk_id=chunk_id,
                lecture_id=meta["lecture_id"],
                page_number=int(meta["page_number"]),
                language=meta.get("language", "Unknown"),
                text=text,
                distance=float(distance),
                content_type=meta.get("content_type", "text"),
                metadata={k: meta[k] for k in OPTIONAL_FIELDS if k in meta},
            ))
        return hits

    def delete_lecture(self, lecture_id: str) -> int:
        """Remove every vector of one lecture. Returns how many were removed."""
        removed = self.count(lecture_id)
        if removed:
            try:
                self._collection.delete(where={"lecture_id": lecture_id})
            except Exception as error:
                raise VectorStoreError("Could not delete from the vector database.") from error
        return removed


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(settings.chroma_dir, get_embedder(), settings.collection_name)
