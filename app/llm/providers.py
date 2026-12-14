"""LLM provider adapters with streaming + tool calling + structured output.

Two wire protocols cover most deployments:

* OpenAI-compatible Chat Completions: OpenAI, Azure OpenAI (v1 endpoint),
  Groq, Ollama (`http://localhost:11434/v1`), vLLM, LM Studio ...
* Anthropic Messages API.

Internally the agent uses one provider-neutral message format:
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}

`stream()` yields provider-neutral events:
    {"type": "text", "text": str}
    {"type": "tool_call", "id": str, "name": str, "arguments": dict}
    {"type": "usage", "input_tokens": int|None, "output_tokens": int|None}
    {"type": "stop", "reason": str|None}
"""
from __future__ import annotations

import json
import re
from typing import AsyncIterator, Dict, List, Optional

import httpx


class LLMError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def _error_message(status: int, body: bytes) -> str:
    try:
        data = json.loads(body)
        err = data.get("error", data)
        msg = err.get("message") if isinstance(err, dict) else str(err)
    except (ValueError, AttributeError):
        msg = body[:300].decode("utf-8", "replace")
    hint = {401: "（API 金鑰無效或未設定）", 403: "（沒有權限）", 404: "（模型名稱或 base_url 錯誤）",
            429: "（超過速率限制或額度）"}.get(status, "")
    return f"HTTP {status}{hint}：{msg}"


def _parse_json_args(raw: str) -> Dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {"_value": val}
    except ValueError:
        return {"_raw": raw, "_error": "工具參數不是合法的 JSON"}


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    return m.group(1) if m else text


async def _iter_sse_data(resp: httpx.Response) -> AsyncIterator[str]:
    async for line in resp.aiter_lines():
        line = line.strip()
        if line.startswith("data:"):
            yield line[5:].strip()


# --------------------------------------------------------------------------- #
class OpenAICompatibleProvider:
    kind = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 90.0,
                 client: Optional[httpx.AsyncClient] = None, include_usage: Optional[bool] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client
        self.include_usage = ("api.openai.com" in self.base_url) if include_usage is None else include_usage

    @property
    def label(self) -> str:
        host = re.sub(r"^https?://", "", self.base_url).split("/")[0]
        return f"OpenAI 相容（{host}）"

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
            if "azure.com" in self.base_url:
                h["api-key"] = self.api_key
        return h

    def _client_ctx(self):
        return self._client if self._client is not None else httpx.AsyncClient(timeout=self.timeout)

    @staticmethod
    def convert_messages(system: str, messages: List[Dict]) -> List[Dict]:
        out: List[Dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                msg: Dict = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                          "function": {"name": tc["name"],
                                                       "arguments": json.dumps(tc["arguments"], ensure_ascii=False)}}
                                         for tc in m["tool_calls"]]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return out

    @staticmethod
    def convert_tools(tools: List[Dict]) -> List[Dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["parameters"]}} for t in tools]

    async def stream(self, system: str, messages: List[Dict], tools: List[Dict],
                     max_tokens: int = 1200, temperature: float = 0.2,
                     tool_choice: str = "auto") -> AsyncIterator[Dict]:
        payload: Dict = {"model": self.model, "messages": self.convert_messages(system, messages),
                         "stream": True, "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            payload["tools"] = self.convert_tools(tools)
            payload["tool_choice"] = tool_choice
        if self.include_usage:
            payload["stream_options"] = {"include_usage": True}
        client = self._client_ctx()
        try:
            async with client.stream("POST", f"{self.base_url}/chat/completions", json=payload,
                                     headers=self._headers()) as resp:
                if resp.status_code >= 400:
                    raise LLMError(_error_message(resp.status_code, await resp.aread()), resp.status_code)
                calls: Dict[int, Dict] = {}
                finish = None
                async for data in _iter_sse_data(resp):
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise LLMError(str(chunk["error"]))
                    usage = chunk.get("usage")
                    if usage:
                        yield {"type": "usage", "input_tokens": usage.get("prompt_tokens"),
                               "output_tokens": usage.get("completion_tokens")}
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield {"type": "text", "text": delta["content"]}
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name") and not slot["name"]:
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["args"] += fn["arguments"]
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                for idx in sorted(calls):
                    slot = calls[idx]
                    yield {"type": "tool_call", "id": slot["id"] or f"call_{idx}", "name": slot["name"],
                           "arguments": _parse_json_args(slot["args"])}
                yield {"type": "stop", "reason": finish}
        except httpx.HTTPError as exc:
            raise LLMError(f"連線失敗：{exc.__class__.__name__}: {exc}") from exc
        finally:
            if self._client is None:
                await client.aclose()

    async def complete_json(self, system: str, user: str, schema: Dict, name: str,
                            max_tokens: int = 1200) -> Dict:
        """Structured output: json_schema (strict) first, json_object as fallback."""
        base = {"model": self.model, "temperature": 0.1, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        attempts = [
            {**base, "response_format": {"type": "json_schema",
                                         "json_schema": {"name": name, "schema": schema, "strict": True}}},
            {**base, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system + "\n\n請只輸出符合以下 JSON Schema 的 JSON：\n"
                           + json.dumps(schema, ensure_ascii=False)},
                          {"role": "user", "content": user}]},
        ]
        client = self._client_ctx()
        last_err: Optional[LLMError] = None
        try:
            for payload in attempts:
                try:
                    resp = await client.post(f"{self.base_url}/chat/completions", json=payload,
                                             headers=self._headers())
                except httpx.HTTPError as exc:
                    raise LLMError(f"連線失敗：{exc}") from exc
                if resp.status_code == 400:      # provider does not support this response_format
                    last_err = LLMError(_error_message(400, resp.content), 400)
                    continue
                if resp.status_code >= 400:
                    raise LLMError(_error_message(resp.status_code, resp.content), resp.status_code)
                data = resp.json()
                content = data["choices"][0]["message"].get("content") or ""
                usage = data.get("usage") or {}
                return {"data": json.loads(_strip_fences(content)),
                        "usage": {"input_tokens": usage.get("prompt_tokens"),
                                  "output_tokens": usage.get("completion_tokens")},
                        "method": payload["response_format"]["type"]}
        finally:
            if self._client is None:
                await client.aclose()
        raise last_err or LLMError("結構化輸出失敗")


# --------------------------------------------------------------------------- #
class AnthropicProvider:
    kind = "anthropic"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.anthropic.com",
                 version: str = "2023-06-01", timeout: float = 90.0,
                 client: Optional[httpx.AsyncClient] = None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.version = version
        self.timeout = timeout
        self._client = client

    @property
    def label(self) -> str:
        return "Anthropic"

    def _headers(self) -> Dict[str, str]:
        return {"x-api-key": self.api_key, "anthropic-version": self.version, "content-type": "application/json"}

    def _client_ctx(self):
        return self._client if self._client is not None else httpx.AsyncClient(timeout=self.timeout)

    @staticmethod
    def convert_messages(messages: List[Dict]) -> List[Dict]:
        out: List[Dict] = []

        def add_user(blocks: List[Dict]) -> None:
            if out and out[-1]["role"] == "user":
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": "user", "content": list(blocks)})

        for m in messages:
            if m["role"] == "assistant":
                blocks: List[Dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                add_user([{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}])
            else:
                add_user([{"type": "text", "text": m["content"]}])
        return out

    @staticmethod
    def convert_tools(tools: List[Dict]) -> List[Dict]:
        return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools]

    async def stream(self, system: str, messages: List[Dict], tools: List[Dict],
                     max_tokens: int = 1200, temperature: float = 0.2,
                     tool_choice: str = "auto") -> AsyncIterator[Dict]:
        # tool_choice is accepted for interface parity; the agent also adds an explicit
        # "answer now" instruction on the final step, which works for every model.
        payload: Dict = {"model": self.model, "system": system, "messages": self.convert_messages(messages),
                         "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        if tools:
            payload["tools"] = self.convert_tools(tools)
        client = self._client_ctx()
        try:
            async with client.stream("POST", f"{self.base_url}/v1/messages", json=payload,
                                     headers=self._headers()) as resp:
                if resp.status_code >= 400:
                    raise LLMError(_error_message(resp.status_code, await resp.aread()), resp.status_code)
                blocks: Dict[int, Dict] = {}
                in_tok = out_tok = None
                stop = None
                async for data in _iter_sse_data(resp):
                    try:
                        ev = json.loads(data)
                    except ValueError:
                        continue
                    t = ev.get("type")
                    if t == "message_start":
                        usage = (ev.get("message") or {}).get("usage") or {}
                        in_tok = usage.get("input_tokens")
                        out_tok = usage.get("output_tokens")
                    elif t == "content_block_start":
                        cb = ev.get("content_block") or {}
                        blocks[ev.get("index", 0)] = {"type": cb.get("type"), "id": cb.get("id"),
                                                      "name": cb.get("name"), "json": ""}
                        if cb.get("type") == "text" and cb.get("text"):
                            yield {"type": "text", "text": cb["text"]}
                    elif t == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta":
                            yield {"type": "text", "text": d.get("text", "")}
                        elif d.get("type") == "input_json_delta":
                            blocks.setdefault(ev.get("index", 0), {"type": "tool_use", "json": ""})
                            blocks[ev.get("index", 0)]["json"] += d.get("partial_json", "")
                    elif t == "content_block_stop":
                        b = blocks.get(ev.get("index", 0))
                        if b and b.get("type") == "tool_use":
                            yield {"type": "tool_call", "id": b.get("id"), "name": b.get("name"),
                                   "arguments": _parse_json_args(b.get("json", ""))}
                    elif t == "message_delta":
                        stop = (ev.get("delta") or {}).get("stop_reason", stop)
                        out_tok = (ev.get("usage") or {}).get("output_tokens", out_tok)
                    elif t == "error":
                        raise LLMError((ev.get("error") or {}).get("message", "Anthropic 串流錯誤"))
                yield {"type": "usage", "input_tokens": in_tok, "output_tokens": out_tok}
                yield {"type": "stop", "reason": stop}
        except httpx.HTTPError as exc:
            raise LLMError(f"連線失敗：{exc.__class__.__name__}: {exc}") from exc
        finally:
            if self._client is None:
                await client.aclose()

    async def complete_json(self, system: str, user: str, schema: Dict, name: str,
                            max_tokens: int = 1200) -> Dict:
        """Structured output via a forced tool call whose input_schema is the schema."""
        payload = {"model": self.model, "system": system, "max_tokens": max_tokens, "temperature": 0.1,
                   "messages": [{"role": "user", "content": user}],
                   "tools": [{"name": name, "description": "以結構化格式提交結果", "input_schema": schema}],
                   "tool_choice": {"type": "tool", "name": name}}
        client = self._client_ctx()
        try:
            try:
                resp = await client.post(f"{self.base_url}/v1/messages", json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                raise LLMError(f"連線失敗：{exc}") from exc
            if resp.status_code >= 400:
                raise LLMError(_error_message(resp.status_code, resp.content), resp.status_code)
            data = resp.json()
        finally:
            if self._client is None:
                await client.aclose()
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                usage = data.get("usage") or {}
                return {"data": block.get("input") or {},
                        "usage": {"input_tokens": usage.get("input_tokens"),
                                  "output_tokens": usage.get("output_tokens")},
                        "method": "forced_tool"}
        raise LLMError("模型沒有回傳結構化結果")
