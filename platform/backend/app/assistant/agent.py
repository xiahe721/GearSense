"""The assistant runtime: one agent, six read-only tools, one stream.

The prompt forbids inventing numbers: every fact must come from a tool, and the
tools are the same functions the pages use. ``assistant_model`` selects the
provider (``openai:gpt-4o-mini``, ``ollama:...``, or ``mock`` for offline demos);
everything below is provider-agnostic.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Iterator, Sequence

import anyio
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from app.assistant.config import OLLAMA_BASE_URL, AssistantConfig
from app.assistant.tools import invoke

MAX_REQUESTS = 6

SYSTEM_PROMPT = """你是 GearSense 的数据分析助手，帮助用户理解数据集、训练结果和可选的训练配置。

规则：
1. 所有事实必须来自工具返回。不要编造数字、类别名或指标；工具没有返回的内容就说不知道。
2. 用户问数据集结构、类别分布、质量时调用 dataset_card。
3. 用户问“能做什么/支持哪些模式/为什么不能用”时调用 dataset_capabilities。
4. 用户要训练建议时调用 suggest_training_plan，并解释返回的 notes 与 blocked。
5. 用户问任务结果、指标、误判时调用 job_card。
6. 你只能读取和提议，不能创建任务或修改数据集；需要执行时请用户到对应页面确认。
7. 用中文回答，先给结论再给依据，控制在 5 句话以内。"""


@dataclasses.dataclass
class AssistantDeps:
    """Who is asking, and what they are looking at."""

    user_id: str
    role: str
    dataset_version_id: str | None = None
    job_id: str | None = None


async def _call(ctx: RunContext[AssistantDeps], name: str, arguments: dict[str, Any]) -> dict:
    return await anyio.to_thread.run_sync(lambda: invoke(ctx.deps.user_id, name, arguments))


def _instructions(ctx: RunContext[AssistantDeps]) -> str:
    lines = [SYSTEM_PROMPT]
    if ctx.deps.dataset_version_id:
        lines.append(f"当前数据集版本: {ctx.deps.dataset_version_id}")
    if ctx.deps.job_id:
        lines.append(f"当前训练任务: {ctx.deps.job_id}")
    return "\n\n".join(lines)


def build_agent(config: AssistantConfig) -> Agent[AssistantDeps, str]:
    """Build the agent for one resolved configuration."""
    agent: Agent[AssistantDeps, str] = Agent(
        build_model(config),
        deps_type=AssistantDeps,
        instructions=_instructions,
        retries=1,
    )

    @agent.tool
    async def list_datasets(ctx: RunContext[AssistantDeps], limit: int = 20) -> dict:
        """列出已登记的数据集版本（按时间倒序）。"""
        return await _call(ctx, "list_datasets", {"limit": limit})

    @agent.tool
    async def dataset_card(ctx: RunContext[AssistantDeps], version_id: str) -> dict:
        """读取数据集的结构、类别分布、切分与质量检查。"""
        return await _call(ctx, "dataset_card", {"version_id": version_id})

    @agent.tool
    async def dataset_capabilities(ctx: RunContext[AssistantDeps], version_id: str) -> dict:
        """读取该数据集支持的任务类型、训练路线、模型、特征模式与切分。"""
        return await _call(ctx, "dataset_capabilities", {"version_id": version_id})

    @agent.tool
    async def list_jobs(ctx: RunContext[AssistantDeps], limit: int = 20) -> dict:
        """列出当前用户可见的训练任务。"""
        return await _call(ctx, "list_jobs", {"limit": limit})

    @agent.tool
    async def job_card(ctx: RunContext[AssistantDeps], job_id: str) -> dict:
        """读取一次训练的结果：指标、每类召回、混淆对与诊断。"""
        return await _call(ctx, "job_card", {"job_id": job_id})

    @agent.tool
    async def suggest_training_plan(
        ctx: RunContext[AssistantDeps], version_id: str, task_type: str = "single"
    ) -> dict:
        """为数据集生成一份训练方案（只提议，不创建任务）。"""
        return await _call(ctx, "suggest_training_plan", {"version_id": version_id, "task_type": task_type})

    return agent


async def check_connection(config: AssistantConfig, timeout: float = 15.0) -> str:
    """One minimal round trip with no tools, no dependencies, and a short timeout."""
    agent: Agent[None, str] = Agent(build_model(config), instructions="只回复 ok。")
    result = await agent.run("你好", timeout=timeout)
    return str(result.output)


def usage_limits() -> UsageLimits:
    return UsageLimits(request_limit=MAX_REQUESTS)


def build_model(config: AssistantConfig):
    """Provider model for one configuration; the mock is offline."""
    if config.is_mock:
        return scripted_model()
    base_url = config.base_url or (OLLAMA_BASE_URL if config.provider == "ollama" else None)
    api_key = config.api_key or ("ollama" if config.provider == "ollama" else None)
    return OpenAIChatModel(config.model, provider=OpenAIProvider(base_url=base_url, api_key=api_key))


# ---------------------------------------------------------------------------
# Offline model
# ---------------------------------------------------------------------------


def scripted_model() -> FunctionModel:
    """A deterministic stand-in used for demos and tests.

    It follows keyword rules to pick the same tools a real model would, then
    repeats numbers from the tool result. It never invents a value, which keeps
    the offline demo honest about what the plumbing does.
    """

    def reply(messages: Sequence[Any], info) -> ModelResponse:
        scope = _scope(getattr(info, "instructions", None))
        if _called_tool(messages):
            return ModelResponse(parts=[TextPart("".join(_summary(messages)))])
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name=name, args=arguments, tool_call_id=f"mock-{index}")
                for index, (name, arguments) in enumerate(_plan(_last_prompt(messages), scope))
            ]
        )

    def stream_function(messages: Sequence[Any], info) -> Any:
        async def generate():
            response = reply(messages, info)
            for index, part in enumerate(response.parts):
                if isinstance(part, ToolCallPart):
                    yield {index: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args, ensure_ascii=False), tool_call_id=part.tool_call_id)}
                elif isinstance(part, TextPart):
                    for start in range(0, len(part.content), 24):
                        yield part.content[start : start + 24]

        return generate()

    return FunctionModel(function=reply, stream_function=stream_function)


def _last_prompt(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if getattr(part, "part_kind", "") == "user-prompt":
                    return str(part.content)
    return ""


def _called_tool(messages: Sequence[Any]) -> bool:
    return any(
        isinstance(message, ModelResponse) and any(getattr(part, "part_kind", "") == "tool-call" for part in message.parts)
        for message in messages
    )


def _scope(instructions: str | None) -> dict[str, str]:
    scope: dict[str, str] = {}
    for line in (instructions or "").splitlines():
        for key, label in (("dataset_version_id", "当前数据集版本: "), ("job_id", "当前训练任务: ")):
            if line.startswith(label):
                scope[key] = line[len(label) :].strip()
    return scope


def _plan(prompt: str, scope: dict[str, str]) -> list[tuple[str, dict]]:
    dataset = scope.get("dataset_version_id")
    job = scope.get("job_id")
    if job and any(word in prompt for word in ("结果", "评估", "指标", "诊断", "误判", "召回")):
        return [("job_card", {"job_id": job})]
    if dataset and any(word in prompt for word in ("建议", "方案", "训练配置", "怎么训练", "模型选择")):
        task = "multilabel" if "复合" in prompt else "single"
        return [("suggest_training_plan", {"version_id": dataset, "task_type": task})]
    if dataset and any(word in prompt for word in ("能力", "能做什么", "支持", "可用", "能不能")):
        return [("dataset_capabilities", {"version_id": dataset})]
    if dataset:
        return [("dataset_card", {"version_id": dataset})]
    if any(word in prompt for word in ("任务", "运行", "实验")):
        return [("list_jobs", {})]
    return [("list_datasets", {})]


def _tool_results(messages: Sequence[Any]) -> list[Any]:
    results = []
    for message in messages:
        for part in getattr(message, "parts", []):
            if isinstance(part, ToolReturnPart):
                results.append(part)
    return results


def _summary(messages: Sequence[Any]) -> Iterator[str]:
    results = _tool_results(messages)
    if not results:
        return iter(["没有拿到工具结果。"])
    last = results[-1]
    payload = last.content if isinstance(last.content, dict) else {}
    text = _describe(last.tool_name, payload)
    return iter([text[index : index + 24] for index in range(0, len(text), 24)])


def _describe(name: str, payload: dict) -> str:
    if not payload.get("ok", True):
        error = payload.get("error") or {}
        return f"（离线模拟）{name} 调用失败：{error.get('message', '未知错误')}。"
    data = payload.get("data") or payload
    if name == "dataset_card":
        shape = data.get("shape") or {}
        quality = data.get("quality") or {}
        return (
            f"（离线模拟）数据集 {data.get('name')} 共 {shape.get('segments')} 个片段、"
            f"{len((data.get('labels') or {}).get('classes') or [])} 个类别，"
            f"切分为训练 {data.get('splits', {}).get('train', 0)} / 测试 {data.get('splits', {}).get('test', 0)}，"
            f"检查状态：{quality.get('status')}。"
        )
    if name == "job_card":
        headline = data.get("headline") or {}
        return (
            f"（离线模拟）任务状态 {data.get('status')}，{headline.get('label')} = {headline.get('value')}，"
            f"共 {len(data.get('diagnostics') or [])} 条诊断。"
        )
    if name == "dataset_capabilities":
        modes = [item["id"] for item in data.get("feature_modes") or [] if item["available"]]
        splits = [item["id"] for item in data.get("split_strategies") or [] if item["available"]]
        return f"（离线模拟）可用特征模式：{'、'.join(modes) or '无'}；可用切分：{'、'.join(splits) or '无'}。"
    if name == "suggest_training_plan":
        plan = data.get("plan") or {}
        return f"（离线模拟）建议方案：{plan.get('feature_mode')} 特征 + {plan.get('model_id') or plan.get('multi_model')}。"
    if name == "list_datasets":
        return f"（离线模拟）找到 {len(data.get('datasets') or [])} 个数据集版本。"
    if name == "list_jobs":
        return f"（离线模拟）找到 {len(data.get('jobs') or [])} 个训练任务。"
    return f"（离线模拟）已调用 {name}。"