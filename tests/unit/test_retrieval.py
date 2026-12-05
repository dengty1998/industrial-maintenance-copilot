from unittest.mock import Mock, patch

import pytest
import requests
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.evaluation import metrics
from app.knowledge_base import KnowledgeBase, load_chunks
from app.reranker import SiliconFlowReranker


class FixtureEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [
            [1.0, 0.0] if "rough or rumbling noise" in text else [0.0, 1.0]
            for text in texts
        ]

    def embed_query(self, text):
        return [0.8, 0.6] if text == "bearing symptoms" else [-1.0, -1.0]


def test_vector_search_and_metadata():
    hits = KnowledgeBase(FixtureEmbeddings()).search("bearing symptoms")
    assert len(hits) == 5
    assert hits[0].vector_score == pytest.approx(0.8)
    assert hits[0].document.metadata == {
        "source": "vibration_troubleshooting.md",
        "document_id": "vibration_troubleshooting",
        "section": "Bearing failure symptoms",
        "equipment_type": "centrifugal pump",
        "chunk_id": "vibration_troubleshooting:3:0",
    }


def test_blank_irrelevant_and_missing_manuals(tmp_path):
    embeddings = FixtureEmbeddings()
    reranker = Mock()
    kb = KnowledgeBase(embeddings, reranker=reranker)
    assert kb.search("  ") == []
    assert kb.search("printer ink") == []
    reranker.rank.assert_not_called()
    with patch.object(embeddings, "embed_query", side_effect=AssertionError):
        assert KnowledgeBase(embeddings, tmp_path / "missing").search("bearings") == []


def test_score_gate_filters_low_scoring_candidates():
    kb = KnowledgeBase(FixtureEmbeddings(), min_score=0.7)
    hits = kb.search("bearing symptoms")
    assert [hit.document.id for hit in hits] == ["vibration_troubleshooting:3:0"]


def test_chunk_overlap_and_stable_ids(tmp_path):
    content = " ".join(f"term{i:03d}" for i in range(100))
    (tmp_path / "pump.md").write_text(f"## Bearing checks\n{content}", encoding="utf-8")
    chunks = load_chunks(tmp_path)
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert chunks[1].page_content.split()[0] in chunks[0].page_content.split()[-12:]
    assert [chunk.id for chunk in chunks] == [chunk.id for chunk in load_chunks(tmp_path)]


def test_rerank_maps_indices_and_preserves_vector_score():
    reranker = SiliconFlowReranker(Settings(llm_api_key="test-key"))
    kb = KnowledgeBase(FixtureEmbeddings(), reranker=reranker)
    candidates = kb.vector_search("bearing symptoms")
    response = Mock(status_code=200)
    response.json.return_value = {"results": [
        {"index": 3, "relevance_score": 0.9},
        {"index": 1, "relevance_score": 0.8},
        {"index": 0, "relevance_score": 0.7},
    ]}
    with patch("app.reranker.requests.post", return_value=response) as post:
        hits = kb.rerank("bearing symptoms", candidates)
    assert hits[0].document == candidates[3].document
    assert hits[0].vector_score == candidates[3].vector_score
    assert hits[0].rerank_score == 0.9
    payload = post.call_args.kwargs["json"]
    assert payload["documents"][3] == candidates[3].document.page_content
    assert payload["top_n"] == 3 and payload["return_documents"] is False
    assert payload["instruction"]


@pytest.mark.parametrize("failure", ["timeout", "http", "invalid_index"])
def test_rerank_failure_returns_original_results(failure, caplog):
    kb = KnowledgeBase(
        FixtureEmbeddings(), reranker=SiliconFlowReranker(Settings(llm_api_key="test-key")),
    )
    candidates = kb.vector_search("bearing symptoms")
    response = Mock(status_code=503 if failure == "http" else 200)
    response.json.return_value = {"results": [{"index": 99, "relevance_score": 1.0}] * 3}
    error = requests.Timeout("test-key") if failure == "timeout" else None
    with patch("app.reranker.requests.post", return_value=response, side_effect=error):
        assert kb.rerank("bearing symptoms", candidates) == candidates
    assert "using vector-only results" in caplog.text
    assert "test-key" not in caplog.text


def test_embedding_failure_propagates():
    embeddings = FixtureEmbeddings()
    kb = KnowledgeBase(embeddings)
    with patch.object(embeddings, "embed_query", side_effect=RuntimeError("embedding unavailable")):
        with pytest.raises(RuntimeError, match="embedding unavailable"):
            kb.search("bearing symptoms")


def test_metrics_distinguish_source_from_chunk_relevance():
    hits = KnowledgeBase(FixtureEmbeddings()).search("bearing symptoms")
    case = {
        "chunk_ids": [hits[1].document.id, "absent"],
        "document_ids": [hits[0].document.metadata["document_id"]],
    }
    assert metrics(case, hits) == (0.5, 0.5, True)
