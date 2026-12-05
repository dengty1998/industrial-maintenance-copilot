"""Local JSONL execution events. Log only explicitly selected metadata."""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from app.tools import TOOL_NAMES


DEFAULT_TRACE_PATH = Path(__file__).resolve().parents[1] / "logs" / "execution.jsonl"
LOGGER = logging.getLogger(__name__)


class JsonlTrace:
    def __init__(self, path: Path, model: str):
        self.path = path
        self.model = model
        self.unavailable = False

    def write(self, run_id, node, change=None, *, elapsed_ms=None, tools=(), error=None):
        if self.unavailable:
            return
        change = change or {}
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "node": node,
            "model": self.model,
            "elapsed_ms": elapsed_ms,
        }
        if change.get("review_status"):
            event["review_status"] = change["review_status"]
        counts = change.get("execution", {})
        if "assessment_failure" in counts:
            event["assessment_failure"] = counts["assessment_failure"]
        for field in ("tool_rounds", "tool_calls"):
            if field in counts:
                event[field] = counts[field]
        usage = {
            name: count for name, count in change.get("token_usage", {}).items()
            if name in {"input_tokens", "output_tokens", "total_tokens"}
            and type(count) is int and count >= 0
        }
        if usage:
            event["token_usage"] = usage
        errors = [*change.get("errors", []), *([error] if error else [])]
        if errors:
            event["errors"] = errors
        records = [event]
        for item in tools:
            metadata = [document["metadata"] for document in item.get("documents", [])]
            tool_event = {
                **{key: event[key] for key in ("timestamp", "run_id", "node", "model")},
                "event": "tool_result",
                "elapsed_ms": item.get("execution_ms"),
                "tool": item["tool"] if item["tool"] in TOOL_NAMES else "unknown_tool",
                "tool_status": item["status"],
                "document_ids": list(dict.fromkeys(
                    identifier for entry in metadata
                    if re.fullmatch(r"[a-z0-9_-]+", identifier := entry.get("document_id", ""))
                )),
                "chunk_ids": [
                    identifier for entry in metadata
                    if re.fullmatch(r"[a-z0-9_-]+:[0-9]+:[0-9]+",
                                    identifier := entry.get("chunk_id", ""))
                ],
            }
            if item["status"] in {"invalid_arguments", "tool_execution_error", "knowledge_unavailable", "unknown_tool"}:
                tool_event["errors"] = [item["status"]]
            if "reranking" in item:
                tool_event["reranking"] = item["reranking"]
                if item["reranking"] == "fallback":
                    tool_event.setdefault("errors", []).append("rerank_fallback")
            records.append(tool_event)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
        except OSError:
            self.unavailable = True
            LOGGER.warning("Local trace file is unavailable; tracing disabled for this session.")
