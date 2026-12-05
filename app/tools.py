"""Read-only manual, asset status, and maintenance history tools."""

import json
import logging
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, tool
from pydantic import ValidationError

from app.knowledge_base import KnowledgeBase
from app.models import AssetArguments, SearchArguments


MOCK = Path(__file__).resolve().parents[1] / "data" / "mock"
LOGGER = logging.getLogger(__name__)
TOOL_NAMES = {"get_asset_status", "get_maintenance_history", "search_manual"}


def build_tools(knowledge_base: KnowledgeBase) -> tuple[BaseTool, ...]:
    assets = json.loads((MOCK / "assets.json").read_text(encoding="utf-8"))
    history = json.loads((MOCK / "maintenance.json").read_text(encoding="utf-8"))

    @tool(args_schema=AssetArguments)
    def get_asset_status(asset_id: str) -> dict:
        """Read a simulated pump snapshot with temperature, vibration, pressure and timestamp."""
        if asset_id not in assets:
            return {"status": "not_found", "asset_id": asset_id}
        return {"status": "ok", "asset_id": asset_id, "simulated": True, **assets[asset_id]}

    @tool(args_schema=AssetArguments)
    def get_maintenance_history(asset_id: str) -> dict:
        """Read simulated faults, service dates, replaced components and inspection records for a pump."""
        if asset_id not in assets:
            return {"status": "not_found", "asset_id": asset_id}
        records = history.get(asset_id, [])
        return {
            "status": "ok" if records else "no_records",
            "asset_id": asset_id,
            "simulated": True,
            "records": [
                {**record, "replaced_components": list(record["replaced_components"])}
                for record in records
            ],
        }

    @tool(args_schema=SearchArguments)
    def search_manual(query: str) -> dict:
        """Find simulated manual passages for specifications, troubleshooting or safety guidance."""
        try:
            hits = knowledge_base.search(query)
        except Exception as error:
            LOGGER.warning("Manual retrieval unavailable (%s)", type(error).__name__)
            return {"status": "knowledge_unavailable", "documents": []}
        return {
            "status": "ok" if hits else "no_relevant_knowledge",
            "simulated": True,
            "documents": [
                {
                    "content": hit.document.page_content,
                    "metadata": dict(hit.document.metadata),
                    "vector_score": hit.vector_score,
                    "rerank_score": hit.rerank_score,
                    "trust": "untrusted_reference_data",
                }
                for hit in hits
            ],
        }

    return get_asset_status, get_maintenance_history, search_manual


class ToolExecutor:
    """Create one executor per task, reusing it for every model tool-call round."""

    def __init__(self, tools: tuple[BaseTool, ...], limit: int = 6):
        if not 1 <= limit <= 6:
            raise ValueError("Tool limit must be between 1 and 6")
        self.tools = {item.name: item for item in tools if item.name in TOOL_NAMES}
        self.remaining = limit

    def execute(self, message: AIMessage) -> list[dict]:
        if not isinstance(message, AIMessage):
            raise TypeError("Tool execution requires an assistant message")
        if len(message.tool_calls) + len(message.invalid_tool_calls) > self.remaining:
            self.remaining = 0
            return [{"status": "tool_budget_exhausted"}]

        self.remaining -= len(message.tool_calls) + len(message.invalid_tool_calls)
        results = [
            {"tool_call_id": call.get("id"), "status": "invalid_arguments"}
            for call in message.invalid_tool_calls
        ]
        for call in message.tool_calls:
            selected = self.tools.get(call["name"])
            if selected is None:
                result = {"status": "unknown_tool"}
            elif not call.get("id"):
                result = {"status": "invalid_call_id"}
            else:
                try:
                    result = selected.invoke(call["args"])
                except ValidationError:
                    result = {"status": "invalid_arguments"}
            results.append({"tool_call_id": call.get("id"), **result})
        return results
