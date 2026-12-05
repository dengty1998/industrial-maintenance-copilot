"""Local conversational entry point and review interaction."""

import argparse
import json
import logging
from time import perf_counter

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import ValidationError

from app.config import load_settings
from app.graph import RECURSION_LIMIT, build_graph
from app.knowledge_base import KnowledgeBase
from app.llm import create_chat_model
from app.models import SearchArguments
from app.tools import build_tools


def run_step(graph, graph_input, config):
    """Print metadata-only stream events and return the checkpoint."""
    previous = perf_counter()
    run_id = graph.get_state(config).values.get("execution", {}).get("run_id")
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        now = perf_counter()
        for node, change in update.items():
            event = {"node": node, "elapsed_ms": round((now - previous) * 1000, 1)}
            if isinstance(change, dict):
                if "execution" in change:
                    event.update(change["execution"])
                    run_id = change["execution"]["run_id"]
                if node == "collect_evidence":
                    event["tools_so_far"] = [
                        {"name": item["tool"], "status": item["status"]}
                        for item in change["tool_results"]
                    ]
                if change.get("errors"):
                    event["errors"] = change["errors"]
                if "review_status" in change:
                    event["review_status"] = change["review_status"]
            print(f"TRACE {json.dumps({'run_id': run_id, **event})}", flush=True)
        previous = now
    return graph.get_state(config)


def main():
    parser = argparse.ArgumentParser(description="Simulated pump maintenance assistant")
    parser.add_argument("--thread-id", default="local")
    parser.add_argument("--show-graph", action="store_true", help="Print the compiled graph as Mermaid")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    config = {"configurable": {"thread_id": args.thread_id}, "recursion_limit": RECURSION_LIMIT}
    try:
        settings = load_settings()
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
        print(f"Initialization failed ({type(error).__name__}).")
        return 1
    if args.show_graph:
        print(graph.get_graph().draw_mermaid())

    while True:
        try:
            snapshot = graph.get_state(config)
            if snapshot.interrupts:
                print("Proposed assessment (pending review):")
                print(json.dumps(snapshot.interrupts[0].value["assessment"], indent=2, ensure_ascii=False))
                decision = input("Review [approve/reject]: ").strip().lower()
                if decision == "/quit":
                    return 0
                if decision not in {"approve", "reject"}:
                    print("Enter approve or reject.")
                    continue
                result = run_step(graph, Command(resume=decision), config).values
                if result.get("final_assessment"):
                    print("Approved assessment:")
                    print(json.dumps(result["final_assessment"], indent=2, ensure_ascii=False))
                else:
                    print("Assessment rejected.")
                continue
            question = input("Maintenance question (or /quit): ")
            if question.strip() == "/quit":
                return 0
            if question.strip().lower() in {"approve", "reject"}:
                print("There is no assessment awaiting review.")
                continue
            question = SearchArguments(query=question).query
            result = run_step(graph, {"question": question}, config)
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
