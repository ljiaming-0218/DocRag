from unittest.mock import AsyncMock, Mock

import pytest

from services import agent_router_service, chat_service
from services.agent_router_service import route_task_by_rules
from services.prompt_service import (
    build_source_check_prompt,
    build_term_prompt,
)


@pytest.mark.parametrize(
    ("query", "expected_task"),
    [
        ("生成这篇文献的阅读报告", "report"),
        ("这个结论的引用来源是什么？", "source_check"),
        ("提取本文的关键词和专业术语", "term"),
        ("总结这篇文献", "summary"),
        ("这个库里面的文档都讲了些什么。", "summary"),
        ("这些文档的主要内容是什么？", "summary"),
        ("LoRA 的核心机制是什么？", "qa"),
        ("用三篇论文各举一个结果。", "comparison"),
        ("两项试验的治疗组各有多少人？", "comparison"),
        ("这篇试验的治疗组和对照组分别有多少人？", "qa"),
    ],
)
def test_rule_router_selects_expected_tool(
    query: str,
    expected_task: str,
):
    assert route_task_by_rules(query)["task_type"] == expected_task


def test_source_check_has_priority_over_summary():
    assert (
        route_task_by_rules("总结这个结论的证据来源")["task_type"]
        == "source_check"
    )


def test_llm_router_handles_natural_knowledge_base_summary(monkeypatch):
    generate_answer = Mock(return_value=(
        '{"task_type":"summary",'
        '"scope":"knowledge_base_overview"}'
    ))
    monkeypatch.setattr(
        agent_router_service,
        "generate_answer",
        generate_answer,
    )

    result = agent_router_service.route_task(
        "库里面的论文分别讲了什么。"
    )

    assert result == {
        "task_type": "summary",
        "scope": "knowledge_base_overview",
    }
    generate_answer.assert_called_once()
    assert generate_answer.call_args.kwargs["operation"] == "task_route"


def test_llm_router_falls_back_to_rules_on_failure(monkeypatch):
    monkeypatch.setattr(
        agent_router_service,
        "generate_answer",
        Mock(side_effect=RuntimeError("provider unavailable")),
    )

    assert agent_router_service.route_task("总结这些论文") == {
        "task_type": "summary",
        "scope": "focused",
    }


def test_explicit_document_comparison_uses_rules_before_llm(monkeypatch):
    generate_answer = Mock(return_value='{"task_type":"qa","scope":"focused"}')
    monkeypatch.setattr(agent_router_service, "generate_answer", generate_answer)

    assert agent_router_service.route_task("两项试验分别报告了什么结果？") == {
        "task_type": "comparison",
        "scope": "focused",
    }
    generate_answer.assert_not_called()


def test_llm_router_rejects_unsupported_response(monkeypatch):
    monkeypatch.setattr(
        agent_router_service,
        "generate_answer",
        Mock(return_value="unknown_tool"),
    )

    assert agent_router_service.route_task("解释这个结论") == {
        "task_type": "qa",
        "scope": "focused",
    }


def test_rule_router_detects_knowledge_base_overview_scope():
    assert route_task_by_rules("库里的论文都讲了些什么。") == {
        "task_type": "summary",
        "scope": "knowledge_base_overview",
    }


def test_rule_router_detects_english_knowledge_base_overview_scope():
    assert route_task_by_rules(
        "What do the documents in the current literature cover?"
    ) == {
        "task_type": "summary",
        "scope": "knowledge_base_overview",
    }


@pytest.mark.parametrize(
    ("prompt_builder", "query"),
    [
        (build_term_prompt, "解释 LoRA 术语"),
        (build_source_check_prompt, "该结论有依据吗？"),
    ],
)
def test_agent_tool_prompt_renders_real_source(
    prompt_builder,
    query: str,
):
    sources = [{
        "文本块": (
            "LoRA freezes pretrained weights and updates "
            "low-rank matrices."
        ),
        "距离": 0.2,
        "元数据": {
            "page_number": 1,
            "chunk_index": 2,
        },
    }]

    prompt = prompt_builder(
        query,
        sources,
        "general",
        [],
    )

    assert query in prompt
    assert "LoRA freezes pretrained weights" in prompt


def make_context() -> dict:
    return {
        "conversation_id": "conversation-1",
        "document_id": "document-1",
        "user_id": "user-1",
        "history": [],
        "query": "query",
        "user_type": "general",
        "rewritten_query": "rewritten query",
        "retrieval_queries": ["rewritten query"],
        "user_message": {"message_id": "user-message-1"},
        "sources": [{"文本块": "source text"}],
        "sources_count": 1,
        "prompt": "qa prompt",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_type", "builder_name", "operation"),
    [
        ("term", "build_term_prompt", "term"),
        (
            "source_check",
            "build_source_check_prompt",
            "source_check",
        ),
    ],
)
async def test_agent_tool_uses_specialized_prompt_and_saves_task_type(
    monkeypatch,
    task_type: str,
    builder_name: str,
    operation: str,
):
    context = make_context()
    prompt_builder = Mock(return_value=f"{task_type} prompt")
    generate_answer = Mock(return_value=f"{task_type} answer")
    create_message = AsyncMock(return_value={
        "message_id": "assistant-message-1",
    })
    set_message_status = AsyncMock()

    monkeypatch.setattr(
        chat_service,
        "route_task",
        Mock(return_value=task_type),
    )
    monkeypatch.setattr(
        chat_service,
        "prepare_ask_context",
        AsyncMock(return_value=context),
    )
    monkeypatch.setattr(
        chat_service,
        builder_name,
        prompt_builder,
    )
    monkeypatch.setattr(
        chat_service,
        "generate_answer",
        generate_answer,
    )
    monkeypatch.setattr(
        chat_service,
        "create_message",
        create_message,
    )
    monkeypatch.setattr(
        chat_service,
        "set_message_status",
        set_message_status,
    )

    result = await chat_service.ask_conversation(
        "user-1",
        "conversation-1",
        "query",
    )

    assert result["task_type"] == task_type
    assert result["answer"] == f"{task_type} answer"
    prompt_builder.assert_called_once_with(
        "rewritten query",
        context["sources"],
        "general",
        [],
    )
    generate_answer.assert_called_once_with(
        f"{task_type} prompt",
        operation=operation,
    )
    assert create_message.await_args.kwargs["task_type"] == task_type
    assert create_message.await_args.kwargs["sources"] == context["sources"]
    set_message_status.assert_awaited_once_with(
        "user-message-1",
        "completed",
    )
