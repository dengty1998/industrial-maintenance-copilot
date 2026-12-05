"""Manual loading, chunking, and vector retrieval."""

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

from httpx import Client
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.reranker import RerankError, SiliconFlowReranker


MANUALS = Path(__file__).resolve().parents[1] / "data" / "manuals"
LOGGER = logging.getLogger(__name__)


def load_chunks(directory: Path = MANUALS) -> list[Document]:
    """Load this corpus's Markdown, split at level-two headings, then chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = []
    for path in sorted(directory.glob("*.md")):
        sections = re.split(r"^##\s+([^\n]+)\n", path.read_text(encoding="utf-8"), flags=re.M)
        sections = ["Overview", sections[0], *sections[1:]]
        for section_index, (title, body) in enumerate(zip(sections[::2], sections[1::2])):
            for chunk_index, text in enumerate(splitter.split_text(body)):
                chunk_id = f"{path.stem}:{section_index}:{chunk_index}"
                chunks.append(Document(id=chunk_id, page_content=text, metadata={
                    "source": path.name,
                    "document_id": path.stem,
                    "section": title.strip(),
                    "equipment_type": "centrifugal pump",
                    "chunk_id": chunk_id,
                }))
    return chunks


@dataclass(frozen=True)
class SearchHit:
    document: Document
    vector_score: float
    rerank_score: float | None = None


class KnowledgeBase:
    def __init__(
        self, embeddings: Embeddings, directory: Path = MANUALS,
        reranker: SiliconFlowReranker | None = None,
        min_score: float = 0.50,
    ):
        self.store = InMemoryVectorStore(embeddings)
        self.reranker = reranker
        self.min_score = min_score
        chunks = load_chunks(directory)
        if chunks:
            self.store.add_documents(chunks)

    @classmethod
    def from_settings(cls, settings: Settings, directory: Path = MANUALS):
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            check_embedding_ctx_length=False,
            timeout=30,
            max_retries=0,
            http_client=Client(follow_redirects=False),
        )
        reranker = SiliconFlowReranker(settings) if settings.rerank_enabled else None
        return cls(embeddings, directory, reranker, min_score=settings.retrieval_min_score)

    def vector_search(self, query: str) -> list[SearchHit]:
        if not query.strip() or not self.store.store:
            return []
        return [
            SearchHit(document, score)
            for document, score in self.store.similarity_search_with_score(query.strip(), k=5)
            if score >= self.min_score
        ]

    def rerank(self, query: str, candidates: list[SearchHit]) -> list[SearchHit]:
        return self._rerank(query, candidates)[0]

    def _rerank(self, query: str, candidates: list[SearchHit]) -> tuple[list[SearchHit], str]:
        if self.reranker is None:
            return candidates, "disabled"
        if not candidates:
            return candidates, "no_candidates"
        try:
            ranking = self.reranker.rank(
                query.strip(), [hit.document.page_content for hit in candidates],
                top_n=min(3, len(candidates)),
            )
        except RerankError as error:
            LOGGER.warning("Reranking failed; using vector-only results (%s)", error)
            return candidates, "fallback"
        return [replace(candidates[index], rerank_score=score) for index, score in ranking], "applied"

    def search_with_status(self, query: str) -> tuple[list[SearchHit], str]:
        return self._rerank(query, self.vector_search(query))

    def search(self, query: str) -> list[SearchHit]:
        return self.search_with_status(query)[0]
