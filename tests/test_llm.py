"""LLM integration tested against mocked OpenAI / Anthropic servers (no network).

The mocks speak the real wire formats: OpenAI Chat Completions SSE with
incremental tool-call deltas, and Anthropic Messages SSE with
content_block / input_json_delta events.
"""
import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm.agent import Agent, llm_tool_specs
from app.llm.prompts import REVIEW_NARRATIVE_SCHEMA
from app.llm.providers import AnthropicProvider, OpenAICompatibleProvider
from app.schemas import ReviewNarrative


def run(coro):
    return asyncio.run(coro)


def oa_sse(chunks):
    return ("".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def an_sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def collect(agent, question):
    async def go():
        return [ev async for ev in agent.stream(question, [])]
    return run(go())


# ----------------------------------------------------------------- OpenAI
def openai_handler(seen):
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        if any(m["role"] == "tool" for m in body["messages"]):
            tool_msg = next(m for m in body["messages"] if m["role"] == "tool")
            assert "82.66" in tool_msg["content"]           # real tool result went back to the model
            chunks = [{"choices": [{"index": 0, "delta": {"content": "f3 約 82.7 Hz（工具計算）"}}]},
                      {"choices": [{"index": 0, "delta": {"content": "，Qtc ≈ 0.606 [1]。"}}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": 1500, "completion_tokens": 30}}]
        else:
            args = json.dumps({"fs_hz": 40, "qts": 0.35, "vas_l": 30, "vb_l": 15})
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": "closed_box_response", "arguments": ""}}]}}]},
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[:20]}}]}}]},
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[20:]}}]}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 40}},
            ]
        return httpx.Response(200, content=oa_sse(chunks), headers={"content-type": "text/event-stream"})
    return handler


def test_openai_tool_calling_stream(kb):
    seen = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(openai_handler(seen)))
    provider = OpenAICompatibleProvider("https://api.openai.com/v1", "sk-test", "gpt-test", client=client)
    events = collect(Agent(kb, provider, Settings()), "Fs=40Hz、Qts=0.35、Vas=30L 放進 15L 密閉箱，f3？")
    types = [e["type"] for e in events]
    assert types[:2] == ["meta", "retrieval"]
    assert "tool_call" in types and "tool_result" in types and types[-1] == "done"
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["arguments"] == {"fs_hz": 40, "qts": 0.35, "vas_l": 30, "vb_l": 15}   # re-assembled from deltas
    result = next(e for e in events if e["type"] == "tool_result")["result"]
    assert result["results"]["f3_hz"] == 82.66
    done = events[-1]
    assert done["answer"].startswith("f3 約 82.7 Hz")
    assert done["citations"][0]["n"] == 1 and not done["invalid_citations"]
    assert done["usage"] == {"input_tokens": 2700, "output_tokens": 70, "estimated": False}
    # request shape
    first = seen[0]
    assert first["stream"] is True and first["stream_options"] == {"include_usage": True}
    assert first["messages"][0]["role"] == "system" and "<context>" in first["messages"][-1]["content"]
    assert {t["function"]["name"] for t in first["tools"]} >= {"closed_box_response", "search_knowledge_base"}
    second = seen[1]
    assert second["messages"][-2]["tool_calls"][0]["function"]["name"] == "closed_box_response"


def test_llm_failure_falls_back_to_offline(kb):
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(401, json={"error": {"message": "Incorrect API key"}})))
    provider = OpenAICompatibleProvider("https://api.openai.com/v1", "bad", "gpt-test", client=client)
    events = collect(Agent(kb, provider, Settings()), "Cpk 怎麼算？")
    warn = next(e for e in events if e["type"] == "warning")
    assert "HTTP 401" in warn["message"] and "API 金鑰" in warn["message"]
    assert events[-1]["type"] == "done" and events[-1]["mode"] == "offline"


def test_invalid_citation_numbers_are_reported(kb):
    def handler(request):
        chunks = [{"choices": [{"index": 0, "delta": {"content": "答案 [1][99]"}}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
        return httpx.Response(200, content=oa_sse(chunks))
    provider = OpenAICompatibleProvider("http://localhost:11434/v1", "", "qwen2.5",
                                        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    done = collect(Agent(kb, provider, Settings()), "THD 是什麼？")[-1]
    assert done["invalid_citations"] == [99]
    assert done["usage"]["estimated"] is True          # Ollama-style: no usage chunk -> estimated


# -------------------------------------------------------------- Anthropic
def anthropic_handler(seen):
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["x-api-key"] == "ak-test"
        assert request.headers["anthropic-version"] == "2023-06-01"
        last = body["messages"][-1]
        has_result = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in last["content"])
        if has_result:
            events = [
                {"type": "message_start", "message": {"usage": {"input_tokens": 1800, "output_tokens": 1}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "共振約 2.64 kHz"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "（工具計算）[1]。"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 25}},
                {"type": "message_stop"},
            ]
        else:
            events = [
                {"type": "message_start", "message": {"usage": {"input_tokens": 1500, "output_tokens": 1}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "我先計算。"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1,
                 "content_block": {"type": "tool_use", "id": "toolu_1", "name": "helmholtz_resonance", "input": {}}},
                {"type": "content_block_delta", "index": 1,
                 "delta": {"type": "input_json_delta", "partial_json": "{\"volume_cc\": 0.2, \"neck_diameter_mm\""}},
                {"type": "content_block_delta", "index": 1,
                 "delta": {"type": "input_json_delta", "partial_json": ": 2, \"neck_length_mm\": 5}"}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 60}},
                {"type": "message_stop"},
            ]
        return httpx.Response(200, content=an_sse(events), headers={"content-type": "text/event-stream"})
    return handler


def test_anthropic_tool_use_stream(kb):
    seen = []
    provider = AnthropicProvider("ak-test", "claude-test",
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler(seen))))
    events = collect(Agent(kb, provider, Settings()), "前腔 0.2 cc、導管直徑 2 mm、長 5 mm 共振在哪？")
    result = next(e for e in events if e["type"] == "tool_result")["result"]
    assert result["results"]["resonance_hz"] == pytest.approx(2644.9)
    done = events[-1]
    assert done["answer"] == "我先計算。共振約 2.64 kHz（工具計算）[1]。"
    assert done["usage"]["input_tokens"] == 3300 and done["usage"]["output_tokens"] == 85
    second = seen[1]
    assert second["system"].startswith("你是「電聲設計 AI 助理」")
    assistant = second["messages"][-2]
    assert assistant["role"] == "assistant" and assistant["content"][1]["type"] == "tool_use"
    tool_result = second["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert all("input_schema" in t for t in second["tools"])


def test_anthropic_message_conversion_merges_user_turns():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "x", "arguments": {}},
                                                                {"id": "b", "name": "y", "arguments": {}}]},
            {"role": "tool", "tool_call_id": "a", "name": "x", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "name": "y", "content": "2"},
            {"role": "user", "content": "請直接回答"}]
    out = AnthropicProvider.convert_messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert [b["type"] for b in out[2]["content"]] == ["tool_result", "tool_result", "text"]


def test_tool_schemas_sent_to_llm_are_sanitized():
    text = json.dumps(llm_tool_specs())
    assert "exclusiveMinimum" not in text and "search_knowledge_base" in text


# ------------------------------------------------------ structured output
GOOD = {"summary": "f3 未達規格。", "risks": [{"finding_id": "CB-F3", "severity": "error", "explanation": "f3 偏高"},
                                          {"finding_id": "MADE-UP", "severity": "info", "explanation": "x"}],
        "recommendations": [{"action": "加大箱體", "reason": "降低 Qtc", "citations": [1, 42]}],
        "questions_for_engineer": ["是否可增加箱體深度？"], "confidence": "medium"}
SPEC = {"type": "closed_box", "fs_hz": 40, "qts": 0.5, "vas_l": 40, "vb_l": 10, "qes": 0.55, "target_f3_hz": 60}


def test_review_structured_output_openai_with_retry(kb):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        content = {"summary": "缺欄位"} if len(calls) == 1 else GOOD      # 1st answer fails validation
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}],
                                         "usage": {"prompt_tokens": 900, "completion_tokens": 120}})

    provider = OpenAICompatibleProvider("https://api.openai.com/v1", "sk", "gpt-test",
                                        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    report = run(Agent(kb, provider, Settings()).review(SPEC))
    assert len(calls) == 2 and "未通過 JSON Schema 驗證" in calls[1]["messages"][1]["content"]
    assert report["narrative_source"] == "llm" and report["verdict"] == "fail"
    assert [r["finding_id"] for r in report["narrative"]["risks"]] == ["CB-F3"]       # unknown ids dropped
    assert all(c <= len(report["citations"]) for c in report["narrative"]["recommendations"][0]["citations"])


def test_review_json_object_fallback_when_schema_unsupported(kb):
    def handler(request):
        body = json.loads(request.content)
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(400, json={"error": {"message": "response_format json_schema not supported"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "```json\n" + json.dumps(GOOD) + "\n```"}}]})
    provider = OpenAICompatibleProvider("http://localhost:11434/v1", "", "llama",
                                        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    report = run(Agent(kb, provider, Settings()).review(SPEC))
    assert report["structured_output_method"] == "json_object" and report["narrative"]["confidence"] == "medium"


def test_review_structured_output_anthropic_forced_tool(kb):
    def handler(request):
        body = json.loads(request.content)
        assert body["tool_choice"] == {"type": "tool", "name": "design_review_narrative"}
        assert body["tools"][0]["input_schema"] == REVIEW_NARRATIVE_SCHEMA
        return httpx.Response(200, json={"content": [{"type": "tool_use", "id": "t", "name": "design_review_narrative",
                                                      "input": GOOD}], "usage": {"input_tokens": 1, "output_tokens": 2}})
    provider = AnthropicProvider("ak", "claude-test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    report = run(Agent(kb, provider, Settings()).review(SPEC))
    assert report["structured_output_method"] == "forced_tool"


def test_review_without_llm_is_rules_only(kb):
    report = run(Agent(kb, None, Settings()).review(SPEC))
    assert report["narrative"] is None and report["narrative_source"] == "rules"


def test_pydantic_model_matches_json_schema():
    props = REVIEW_NARRATIVE_SCHEMA["properties"].keys()
    assert set(ReviewNarrative.model_fields.keys()) == set(props)
    assert set(REVIEW_NARRATIVE_SCHEMA["required"]) == set(props)
