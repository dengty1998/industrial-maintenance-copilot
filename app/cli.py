"""Local conversational entry point and review interaction."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from langsmith import tracing_context
from pydantic import ValidationError

from app.config import load_settings
from app.graph import RECURSION_LIMIT, build_graph
from app.knowledge_base import KnowledgeBase
from app.llm import create_chat_model
from app.models import SearchArguments
from app.tools import build_tools
from app.tracing import DEFAULT_TRACE_PATH, JsonlTrace


def run_step(graph, graph_input, config, trace=None):
    """Print metadata-only stream events and return the checkpoint."""
    previous = perf_counter()
    run_id = None
    if isinstance(graph_input, Command):
        run_id = graph.get_state(config).values.get("execution", {}).get("run_id")
    tool_count = 0
    error_count = 0
    try:
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            now = perf_counter()
            for node, change in update.items():
                change = change if isinstance(change, dict) else {}
                run_id = change.get("execution", {}).get("run_id", run_id)
                batch = []
                if node == "collect_evidence":
                    batch = change["tool_results"][tool_count:]
                    tool_count += len(batch)
                if trace is not None:
                    errors = change.get("errors", [])
                    trace.write(
                        run_id, node, {**change, "errors": errors[error_count:]},
                        elapsed_ms=round((now - previous) * 1000, 1), tools=batch,
                    )
                    error_count = max(error_count, len(errors))
                for item in batch:
                    print(f"Tool {item['tool']}: {item['status']}", flush=True)
            previous = now
    except Exception as error:
        if trace is not None:
            trace.write(run_id, "workflow_error", error=type(error).__name__)
        raise
    return graph.get_state(config)


def display_assessment(assessment, documents, review_status):
    print(f"Human review: {review_status}")
    print(json.dumps(assessment, indent=2, ensure_ascii=False))
    cited = set(assessment["source_references"])
    cited.update(check["reference_source"] for check in assessment.get("reference_checks", []))
    references = {
        metadata["chunk_id"]: metadata
        for document in documents
        if (metadata := document["metadata"])["chunk_id"] in cited
    }
    if references:
        print("Supporting manual sources")
        for identifier, metadata in references.items():
            print(f"- {metadata['source']} / {metadata['section']} ({identifier})")
    else:
        print("Supporting manual sources: none cited.")


@tracing_context(enabled=False)
def main():
    parser = argparse.ArgumentParser(description="Simulated pump maintenance assistant")
    parser.add_argument("--thread-id", default="local")
    parser.add_argument("--show-graph", action="store_true", help="Print the compiled graph as Mermaid")
    parser.add_argument("--trace-file", type=Path, default=DEFAULT_TRACE_PATH, help="Local JSONL trace path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    config = {"configurable": {"thread_id": args.thread_id}, "recursion_limit": RECURSION_LIMIT}
    try:
        settings = load_settings()
        trace = JsonlTrace(args.trace_file, settings.llm_model)
        if not settings.llm_api_key:
            print("Configure LLM_API_KEY before starting the CLI.")
            return 1
        model = create_chat_model(settings, enable_thinking=False)
        kb = KnowledgeBase.from_settings(settings)
        graph = build_graph(
            model, build_tools(kb),
            assessment_model=create_chat_model(settings, enable_thinking=False, streaming=True),
        )
    except Exception as error:
        if "trace" in locals():
            trace.write(None, "initialization", error=type(error).__name__)
        print(f"Initialization failed ({type(error).__name__}).")
        return 1
    if args.show_graph:
        print(graph.get_graph().draw_mermaid())

    while True:
        try:
            snapshot = graph.get_state(config)
            if snapshot.interrupts:
                print("Proposed assessment (pending review):")
                display_assessment(snapshot.interrupts[0].value["assessment"],
                                   snapshot.values["retrieved_documents"], "pending")
                decision = input("Review [approve/reject]: ").strip().lower()
                if decision == "/quit":
                    return 0
                if decision not in {"approve", "reject"}:
                    print("Enter approve or reject.")
                    continue
                result = run_step(graph, Command(resume=decision), config, trace).values
                if result.get("final_assessment"):
                    print("Approved assessment:")
                    display_assessment(result["final_assessment"], result["retrieved_documents"], "approved")
                else:
                    print("Human review: rejected. Assessment not published.")
                continue
            question = input("Maintenance question (or /quit): ")
            if question.strip() == "/quit":
                return 0
            if question.strip().lower() in {"approve", "reject"}:
                print("There is no assessment awaiting review.")
                continue
            question = SearchArguments(query=question).query
            result = run_step(graph, {"question": question}, config, trace)
            failure = result.values.get("execution", {}).get("assessment_failure")
            if failure:
                print(f"Draft validation: {failure}")
            missing = result.values.get("execution", {}).get("missing_assets", [])
            if missing:
                print(f"Assets not found: {', '.join(missing)}")
            if not result.interrupts:
                print("No assessment generated.", ", ".join(result.values.get("errors", [])))
        except ValidationError:
            print("Question must be 1–1000 characters.")
        except (EOFError, KeyboardInterrupt):
            return 0
        except GraphRecursionError:
            print("Graph execution limit reached.")
            return 1
        except Exception as error:
            print(f"Workflow stopped ({type(error).__name__}).")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
