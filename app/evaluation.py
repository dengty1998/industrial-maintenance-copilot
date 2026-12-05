"""Compare paired vector and reranked retrieval runs."""

import json
import logging
from pathlib import Path
from statistics import mean
from time import perf_counter
from langsmith import tracing_context

from app.config import load_settings
from app.knowledge_base import KnowledgeBase, load_chunks


CASES = Path(__file__).resolve().parents[1] / "data" / "retrieval_cases.jsonl"


def metrics(case, hits):
    relevant = set(case["chunk_ids"])
    ids = [hit.document.metadata["chunk_id"] for hit in hits[:3]]
    reciprocal_rank = next((1 / rank for rank, item in enumerate(ids, 1) if item in relevant), 0)
    source_correct = bool(hits and hits[0].document.metadata["document_id"] in case["document_ids"])
    return len(relevant.intersection(ids)) / len(relevant), reciprocal_rank, source_correct


def evaluate(kb, cases):
    baseline, reranked = [], []
    for case in cases:
        start = perf_counter()
        candidates = kb.vector_search(case["query"])
        vector_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        hits = kb.rerank(case["query"], candidates)
        total_ms = vector_ms + (perf_counter() - start) * 1000
        baseline.append((*metrics(case, candidates), vector_ms))
        if hits and all(hit.rerank_score is not None for hit in hits):
            reranked.append((*metrics(case, hits), total_ms))
    return baseline, reranked


@tracing_context(enabled=False)
def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        settings = load_settings()
        if not settings.llm_api_key or not settings.rerank_enabled:
            print("Evaluation requires a local LLM_API_KEY and RERANK_ENABLED=true.")
            return 1
        cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
        known_sources = {doc.id: doc.metadata["document_id"] for doc in load_chunks()}
        if not cases or not all(
            case["chunk_ids"] and all(identifier in known_sources for identifier in case["chunk_ids"])
            and {known_sources[identifier] for identifier in case["chunk_ids"]} == set(case["document_ids"])
            for case in cases
        ):
            print("Evaluation dataset is empty or contains inconsistent source and chunk labels.")
            return 1
        kb = KnowledgeBase.from_settings(settings)
        baseline, reranked = evaluate(kb, cases)
    except Exception as error:
        status = getattr(error, "status_code", None)
        detail = f", HTTP {status}" if isinstance(status, int) else ""
        print(f"Retrieval evaluation failed ({type(error).__name__}{detail}).")
        return 1

    print("| Mode | Recall@3 | MRR@3 | Top-1 source accuracy | Mean latency (ms) |")
    print("|---|---:|---:|---:|---:|")
    recall, mrr, accuracy, latency = map(mean, zip(*baseline))
    print(f"| Vector | {recall:.3f} | {mrr:.3f} | {accuracy:.3f} | {latency:.1f} |")
    if len(reranked) != len(baseline):
        print("| Vector + rerank | N/A | N/A | N/A | N/A |")
        print(f"Reranking completed for {len(reranked)}/{len(baseline)} queries; comparison incomplete.")
        return 1
    recall, mrr, accuracy, latency = map(mean, zip(*reranked))
    print(f"| Vector + rerank | {recall:.3f} | {mrr:.3f} | {accuracy:.3f} | {latency:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
