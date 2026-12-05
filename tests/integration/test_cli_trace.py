import json
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app.cli import display_assessment, run_step
from app.graph import build_graph
from app.knowledge_base import SearchHit
from app.tools import build_tools
from app.tracing import JsonlTrace


def test_cli_trace_records_tool_source_usage_and_resume_without_content(tmp_path, capsys):
    question = "Private question about bearings"
    excerpt = "private manual excerpt"
    model = Mock()
    model.bind_tools.return_value.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            {"name": "search_manual", "args": {"query": question}, "id": "call-1"},
        ], usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}),
        AIMessage(content="private planning text"),
    ]
    model.invoke.return_value = AIMessage(content=json.dumps({
        "asset_id": None, "issue_summary": "Bearing investigation", "severity": "low",
        "supporting_evidence": [{"source_id": "pump_manual:1:0", "fact": excerpt}],
        "interpretation": "More evidence is needed", "recommended_checks": [],
        "source_references": ["pump_manual:1:0"], "limitations": ["One source"],
        "confidence": 0.2, "requires_human_review": True,
    }))
    kb = Mock()
    kb.search_with_status.return_value = ([SearchHit(Document(page_content=excerpt, metadata={
        "document_id": "pump_manual", "chunk_id": "pump_manual:1:0",
        "source": "pump_manual.md", "section": "Bearings",
    }), 0.8)], "fallback")
    graph = build_graph(model, build_tools(kb))
    config = {"configurable": {"thread_id": "private-thread-name"}}
    path = tmp_path / "trace.jsonl"
    trace = JsonlTrace(path, "example-model")

    pending = run_step(graph, {"question": question}, config, trace)
    assert pending.interrupts
    final = run_step(graph, Command(resume="approve"), config, trace).values
    display_assessment(final["final_assessment"], final["retrieved_documents"], final["review_status"])
    output = capsys.readouterr().out
    assert "Tool search_manual: ok" in output
    assert "pump_manual.md / Bearings" in output and "Human review: approved" in output

    raw = path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines()]
    assert len({record["run_id"] for record in records}) == 1
    assert all(record["timestamp"] and record["model"] == "example-model" for record in records)
    assert any(record.get("token_usage", {}).get("total_tokens") == 13 for record in records)
    tool, = [record for record in records if record.get("event") == "tool_result"]
    assert tool["document_ids"] == ["pump_manual"]
    assert tool["chunk_ids"] == ["pump_manual:1:0"]
    assert tool["reranking"] == "fallback" and "rerank_fallback" in tool["errors"]
    assert tool["elapsed_ms"] >= 0
    assert records[-1]["review_status"] == "approved"
    assert all(secret not in raw for secret in (question, excerpt, "private planning text", "private-thread-name"))


def test_provider_failure_logs_code_without_provider_response(tmp_path):
    model = Mock()
    error = RuntimeError("private authorization value")
    error.status_code = 401
    model.bind_tools.return_value.invoke.side_effect = error
    graph = build_graph(model, build_tools(Mock()))
    path = tmp_path / "trace.jsonl"
    result = run_step(
        graph, {"question": "Check the pump"},
        {"configurable": {"thread_id": "test-auth"}}, JsonlTrace(path, "example-model"),
    )
    raw = path.read_text(encoding="utf-8")
    assert "private authorization value" not in raw
    assert json.loads(raw.splitlines()[-1])["errors"] == ["provider_http_401"]
    assert not result.interrupts
