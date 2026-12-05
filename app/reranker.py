"""SiliconFlow reranking adapter."""

import math
from collections.abc import Sequence

import requests

from app.config import Settings


class RerankError(Exception):
    """A provider failure with a message suitable for logging."""


class SiliconFlowReranker:
    def __init__(self, settings: Settings):
        self.settings = settings

    def rank(
        self, query: str, documents: Sequence[str], top_n: int,
    ) -> list[tuple[int, float]]:
        payload = {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
            "return_documents": False,
        }
        if self.settings.rerank_model in {
            "Qwen/Qwen3-Reranker-0.6B", "Qwen/Qwen3-Reranker-4B", "Qwen/Qwen3-Reranker-8B",
        }:
            payload["instruction"] = "Rank maintenance manual passages by relevance to the query."
        try:
            response = requests.post(
                f"{self.settings.llm_base_url}/rerank",
                headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                json=payload,
                timeout=15,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise RerankError(f"request failed ({type(error).__name__})") from None
        if not 200 <= response.status_code < 300:
            raise RerankError(f"HTTP {response.status_code}")
        try:
            results = response.json()["results"]
            if not isinstance(results, list) or len(results) != top_n:
                raise ValueError
            ranked = []
            seen = set()
            for result in results:
                index, score = result["index"], result["relevance_score"]
                if type(index) is not int or not 0 <= index < len(documents) or index in seen:
                    raise ValueError
                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError
                seen.add(index)
                ranked.append((index, float(score)))
            return sorted(ranked, key=lambda result: result[1], reverse=True)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise RerankError("invalid rerank response") from None
