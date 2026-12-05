"""Run live SiliconFlow diagnostics with python -m scripts.check_provider."""

import json
import math
import sys
from urllib.parse import urlsplit

import requests
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import load_settings


QUERY = "How do I investigate abnormal pump vibration?"
DOCUMENTS = ["Inspect pump bearings and alignment.", "Check the office printer."]
QUESTION = "What is the current operating temperature of pump P-102? Use the get_asset_status tool."
TOOL = {
    "type": "function",
    "function": {
        "name": "get_asset_status",
        "description": "Look up the operating status of a simulated pump.",
        "parameters": {
            "type": "object",
            "properties": {"asset_id": {"type": "string"}},
            "required": ["asset_id"],
        },
    },
}
CHECKS = (
    "Chat Completion", "Embedding", "Reranking", "Native Tool Calling",
    "ChatOpenAI", "OpenAIEmbeddings",
)


class DiagnosticError(Exception):
    """A diagnostic failure with a safe, fixed message."""


def require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def validate_vectors(vectors, count, dimension=None):
    require(len(vectors) == count, "Unexpected number of embedding vectors")
    for vector in vectors:
        require(isinstance(vector, list) and bool(vector), "Empty or invalid embedding vector")
        dimension = dimension if dimension is not None else len(vector)
        require(len(vector) == dimension, "Inconsistent embedding dimensions")
        require(
            all(type(value) in (int, float) and math.isfinite(value) for value in vector),
            "Embedding contains a non-finite or non-numeric value",
        )
    return dimension


def validate_tool(name, arguments, call_id):
    require(name == "get_asset_status", "Unexpected tool name")
    require(arguments == {"asset_id": "P-102"}, "Unexpected tool arguments")
    require(isinstance(call_id, str) and bool(call_id.strip()), "Missing tool-call ID")


def validate_ranking(results, count):
    require(len(results) == count, "Unexpected number of rerank results")
    indices = set()
    previous_score = math.inf
    for item in results:
        index, score = item["index"], item["relevance_score"]
        require(
            type(index) is int and 0 <= index < count and index not in indices,
            "Duplicate or out-of-range document index",
        )
        require(type(score) in (int, float) and math.isfinite(score), "Invalid relevance score")
        require(score <= previous_score, "Rerank results are not in descending score order")
        indices.add(index)
        previous_score = score


class ProviderChecks:
    def __init__(self, settings):
        self.settings = settings
        self.tool_options = {}
        self.embedding_dimension = None

    def post(self, endpoint, payload):
        response = requests.post(
            f"{self.settings.llm_base_url}/{endpoint}",
            headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
            json=payload,
            timeout=30,
            allow_redirects=False,
        )
        if not response.ok or response.is_redirect:
            raise DiagnosticError(http_reason(response.status_code))
        return response.json()

    def message(self, prompt, **options):
        return self.post("chat/completions", {
            "model": self.settings.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": 128,
            **options,
        })["choices"][0]["message"]

    def chat(self):
        content = self.message("Reply briefly with the word OK.")["content"]
        require(isinstance(content, str) and bool(content.strip()), "Missing chat text")

    def embedding(self):
        dimension = None
        for inputs, count in ((DOCUMENTS[0], 1), (DOCUMENTS, 2), (QUERY, 1)):
            data = self.post("embeddings", {
                "model": self.settings.embedding_model, "input": inputs,
            })["data"]
            require(
                sorted(item["index"] for item in data) == list(range(count)),
                "Unexpected embedding response indices",
            )
            dimension = validate_vectors([item["embedding"] for item in data], count, dimension)
        self.embedding_dimension = dimension
        return f"Observed dimension: {dimension}"

    def rerank(self):
        data = self.post("rerank", {
            "model": self.settings.rerank_model,
            "query": QUERY,
            "documents": DOCUMENTS,
            "top_n": len(DOCUMENTS),
        })
        validate_ranking(data["results"], len(DOCUMENTS))

    def native_tool(self):
        try:
            self.check_native_tool()
        except DiagnosticError as error:
            if str(error) != "Expected one structured tool call":
                raise
            self.tool_options = {"enable_thinking": False}
            try:
                self.check_native_tool()
            except Exception:
                self.tool_options = {}
                raise
            return "Structured call received with enable_thinking=false after default mode returned none"
        return "Structured call received in default thinking mode"

    def check_native_tool(self):
        message = self.message(QUESTION, tools=[TOOL], **self.tool_options)
        calls = message.get("tool_calls") or []
        require(len(calls) == 1, "Expected one structured tool call")
        call = calls[0]
        require(call["type"] == "function", "Unexpected tool-call type")
        function = call["function"]
        validate_tool(function["name"], json.loads(function["arguments"]), call.get("id"))

    def client_options(self):
        return {
            "api_key": self.settings.llm_api_key,
            "base_url": self.settings.llm_base_url,
            "timeout": 30,
            "max_retries": 0,
        }

    def langchain_chat(self):
        chat = ChatOpenAI(
            model=self.settings.llm_model, streaming=False, max_tokens=128,
            use_responses_api=False, **self.client_options(),
        )
        reply = chat.invoke("Reply briefly with the word OK.")
        require(bool(reply.text.strip()), "Missing ChatOpenAI text")
        reply = chat.bind_tools([TOOL], extra_body=self.tool_options).invoke(QUESTION)
        require(
            len(reply.tool_calls) == 1 and not reply.invalid_tool_calls,
            "Expected one parsed AIMessage.tool_calls entry",
        )
        call = reply.tool_calls[0]
        validate_tool(call["name"], call["args"], call.get("id"))

    def langchain_embeddings(self):
        embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            check_embedding_ctx_length=False,
            **self.client_options(),
        )
        dimension = validate_vectors(
            embeddings.embed_documents(DOCUMENTS), len(DOCUMENTS), self.embedding_dimension,
        )
        validate_vectors([embeddings.embed_query(QUERY)], 1, dimension)
        return f"Observed dimension: {dimension}"


def http_reason(status):
    reason = {
        400: "request rejected; check endpoint parameters and model compatibility",
        401: "authentication rejected",
        402: "payment or balance required",
        403: "access forbidden",
        404: "endpoint or model unavailable",
        422: "request validation failed",
        429: "rate limit or quota exceeded",
    }.get(status, "provider request failed")
    return f"HTTP {status}: {reason}"


def safe_error(error):
    if isinstance(error, DiagnosticError):
        return str(error)
    if isinstance(error, requests.Timeout) or type(error).__name__ == "APITimeoutError":
        return "Provider request timed out"
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return http_reason(status)
    if isinstance(error, requests.ConnectionError) or type(error).__name__ == "APIConnectionError":
        return "Connection failed; check network, proxy and TLS"
    if isinstance(error, (KeyError, IndexError, TypeError, json.JSONDecodeError)):
        return "Unexpected response schema or invalid JSON"
    return f"Diagnostic raised {type(error).__name__}"


def main():
    # Keep verbose SDK and HTTP logging from exposing request details.
    import logging

    logging.disable(logging.CRITICAL)
    blocked = None
    try:
        settings = load_settings()
        url = urlsplit(settings.llm_base_url)
        require(bool(settings.llm_api_key), "LLM_API_KEY is missing; live checks were not run")
        require(
            url.scheme == "https" and url.hostname and not url.username
            and not url.password and not url.query and not url.fragment,
            "LLM_BASE_URL must be an HTTPS API base URL without credentials, query or fragment",
        )
    except DiagnosticError as error:
        blocked = str(error)
    except ValueError:
        blocked = "Invalid configuration; check LLM_BASE_URL, RERANK_ENABLED and RETRIEVAL_MIN_SCORE"

    results = []
    if blocked:
        results = [(name, "FAIL", blocked) for name in CHECKS]
    else:
        checks = ProviderChecks(settings)
        for name, check in zip(CHECKS, (
            checks.chat, checks.embedding, checks.rerank, checks.native_tool,
            checks.langchain_chat, checks.langchain_embeddings,
        ), strict=True):
            try:
                results.append((name, "PASS", check()))
            except Exception as error:
                results.append((name, "FAIL", safe_error(error)))

    print("| Capability | Result |")
    print("|---|---|")
    for name, result, _ in results:
        print(f"| {name} | {result} |")
    for name, _, detail in results:
        if detail:
            print(f"- {name}: {detail}")
    return int(any(result == "FAIL" for _, result, _ in results))


if __name__ == "__main__":
    sys.exit(main())
