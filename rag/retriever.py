"""Semantic retriever: question -> embedding -> top-k chunks of ONE lecture."""

from dataclasses import dataclass, field

from .config import get_settings


@dataclass
class RetrievedChunk:
    chunk_id: str
    page_number: int
    text: str
    distance: float
    content_type: str = "text"          # text | table | image_description | ocr
    metadata: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        """Cosine similarity (1 - distance), easier to read than a distance."""
        return round(1.0 - self.distance, 4)


class Retriever:
    def __init__(self, store, embedder, top_k: int | None = None,
                 max_distance: float | None = None, margin: float | None = None):
        settings = get_settings()
        self.store = store
        self.embedder = embedder
        self.top_k = top_k or settings.top_k
        self.max_distance = settings.max_distance if max_distance is None else max_distance
        self.margin = settings.relative_margin if margin is None else margin

    def search_all(self, lecture_id: str, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Top-k hits WITHOUT the threshold (used by calibration and evaluation)."""
        vector = self.embedder.embed_query(question)
        hits = self.store.search(lecture_id, vector, top_k or self.top_k)
        return [
            RetrievedChunk(h.chunk_id, h.page_number, h.text, h.distance,
                           getattr(h, "content_type", "text"), getattr(h, "metadata", {}))
            for h in hits
        ]

    def retrieve(
        self,
        lecture_id: str,
        question: str,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[RetrievedChunk]:
        """Top-k hits that count as evidence (empty = off-topic question)."""
        gate = self.max_distance if max_distance is None else max_distance
        hits = self.search_all(lecture_id, question, top_k)
        if not hits or hits[0].distance > gate:          # hits are sorted, closest first
            return []
        limit = max(gate, hits[0].distance + self.margin)
        return [hit for hit in hits if hit.distance <= limit]
