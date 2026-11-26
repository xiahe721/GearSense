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

#: columns the offline demo never treats as channels
_TIME_COLUMNS = {"t", "time", "timestamp", "index", "sample", "时间"}

SYSTEM_PROMPT = """你是 GearSense 的数据分析助手，帮助用户理解数据集、训练结果和可选的训练配置。

规则：
1. 所有事实必须来自工具返回。不要编造数字、类别名或指标；工具没有返回的内容就说不知道。
2. 用户问数据集结构、类别分布、质量时调用 dataset_card。
3. 用户问“能做什么/支持哪些模式/为什么不能用”时调用 dataset_capabilities。
4. 用户要训练建议时调用 suggest_training_plan，并解释返回的 notes 与 blocked。
   用户问“下一轮怎么改/还能怎么优化”时，先确认任务已完成，再调用
   propose_next_experiment，用 changes 逐条说明改了什么、为什么。
5. 用户问任务结果、指标、误判时调用 job_card。
6. 用户想推断导入映射时，先调用 import_probe 查看列名与线索，再调用
   propose_import_mapping 提交你的判断。工具会真实跑一次预览；如果返回错误，
   根据错误信息修正参数后重试，最多 3 次，仍失败就说明原因并请用户手动填写。
7. 不要编造列名、采样率或标签；工具没有提供的信息就问用户。
8. 你只能读取和提议，不能创建任务或修改数据集；需要执行时请用户到对应页面确认。
9. 用中文回答，先给结论再给依据，控制在 5 句话以内。"""


@dataclasses.dataclass
class AssistantDeps:
    """Who is asking, and what they are looking at."""

    user_id: str
    role: str
    dataset_version_id: str | None = None
    job_id: str | None = None
    upload_id: str | None = None


async def _call(ctx: RunContext[AssistantDeps], name: str, arguments: dict[str, Any]) -> dict:
    return await anyio.to_thread.run_sync(lambda: invoke(ctx.deps.user_id, name, arguments))


def _instructions(ctx: RunContext[AssistantDeps]) -> str:
    lines = [SYSTEM_PROMPT]
    if ctx.deps.dataset_version_id:
        lines.append(f"当前数据集版本: {ctx.deps.dataset_version_id}")
    if ctx.deps.job_id:
        lines.append(f"当前训练任务: {ctx.deps.job_id}")
    if ctx.deps.upload_id:
        lines.append(f"当前上传会话: {ctx.deps.upload_id}")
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
    async def import_probe(ctx: RunContext[AssistantDeps], upload_id: str) -> dict:
        """列出上传会话中的文件、列名、数值列与文件名线索。"""
        return await _call(ctx, "import_probe", {"upload_id": upload_id})

    @agent.tool
    async def propose_import_mapping(
        ctx: RunContext[AssistantDeps],
        upload_id: str,
        channel_columns: list[str],
        sample_rate_hz: float,
        window_length: int = 2048,
        hop_length: int | None = None,
        label_column: str | None = None,
        task_type: str = "single",
        files: list[str] | None = None,
        file_labels: dict[str, str] | None = None,
        channel_roles: dict[str, str] | None = None,
    ) -> dict:
        """提交字段映射并立即试跑预览；成功返回可应用的提案。"""
        return await _call(
            ctx,
            "propose_import_mapping",
            {
                "upload_id": upload_id,
                "channel_columns": channel_columns,
                "sample_rate_hz": sample_rate_hz,
                "window_length": window_length,
                "hop_length": hop_length,
                "label_column": label_column,
                "task_type": task_type,
                "files": files,
                "file_labels": file_labels,
                "channel_roles": channel_roles,
            },
        )

    @agent.tool
    async def propose_next_experiment(
        ctx: RunContext[AssistantDeps],
        job_id: str,
        model_id: str | None = None,
        feature_mode: str | None = None,
        split_strategy: str | None = None,
    ) -> dict:
        """根据一次已完成训练的诊断，生成下一轮配置建议（只提议，不入队）。"""
        return await _call(
            ctx,
            "propose_next_experiment",
            {
                "job_id": job_id,
                "model_id": model_id,
                "feature_mode": feature_mode,
                "split_strategy": split_strategy,
            },
        )

    @agent.tool
    async def suggest_training_plan(
        ctx: RunContext[AssistantDeps], version_id: str, task_type: str = "single"
    ) -> dict:
        """为数据集生成一份训练方案（只提议，不创建任务）。"""
        return await _call(ctx, "suggest_training_plan", {"version_id": version_id, "task_type": task_type})

    @agent.tool
    async def plan_schema(ctx: RunContext[AssistantDeps], version_id: str) -> dict:
        """读取当前数据集的 plan-schema：可用任务、表征、参数、模型与限制。"""
        return await _call(ctx, "plan_schema", {"version_id": version_id})

    @agent.tool
    async def preview_plan(ctx: RunContext[AssistantDeps], version_id: str, plan: dict) -> dict:
        """解析并预览一个草案；返回维度、样本数、告警与阻塞。不会提交。"""
        return await _call(ctx, "preview_plan", {"version_id": version_id, "plan": plan})

    @agent.tool
    async def validate_custom_code(
        ctx: RunContext[AssistantDeps], kind: str, source: str, output_names: list[str] | None = None
    ) -> dict:
        """静态校验并试跑一小段自定义特征/变换代码。"""
        return await _call(ctx, "validate_custom_code", {"kind": kind, "source": source, "output_names": output_names})

    @agent.tool
    async def propose_plan_patch(
        ctx: RunContext[AssistantDeps],
        version_id: str,
        plan: dict,
        patch: list[dict],
        notes: list[str] | None = None,
    ) -> dict:
        """按点路径修改草案并校验；只提案，不提交。"""
        return await _call(ctx, "propose_plan_patch", {"version_id": version_id, "plan": plan, "patch": patch, "notes": notes})

    @agent.tool
    async def propose_custom_code(
        ctx: RunContext[AssistantDeps],
        kind: str,
        target: str,
        source: str,
        output_names: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> dict:
        """提交自定义代码提案；应用与提交仍由用户完成。"""
        return await _call(
            ctx,
            "propose_custom_code",
            {"kind": kind, "target": target, "source": source, "output_names": output_names, "notes": notes},
        )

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
        calls = _tool_names(messages)
        plan = _plan(_last_prompt(messages), scope, calls, _last_payload(messages))
        if not plan:
            return ModelResponse(parts=[TextPart("".join(_summary(messages)))])
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name=name, args=arguments, tool_call_id=f"mock-{len(calls) + index}")
                for index, (name, arguments) in enumerate(plan)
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


def _tool_names(messages: Sequence[Any]) -> list[str]:
    return [
        part.tool_name
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if getattr(part, "part_kind", "") == "tool-call"
    ]


def _last_payload(messages: Sequence[Any]) -> dict:
    results = _tool_results(messages)
    if not results:
        return {}
    content = results[-1].content
    return content if isinstance(content, dict) else {}


def _scope(instructions: str | None) -> dict[str, str]:
    scope: dict[str, str] = {}
    for line in (instructions or "").splitlines():
        for key, label in (
            ("dataset_version_id", "当前数据集版本: "),
            ("job_id", "当前训练任务: "),
            ("upload_id", "当前上传会话: "),
        ):
            if line.startswith(label):
                scope[key] = line[len(label) :].strip()
    return scope


def _plan(prompt: str, scope: dict[str, str], calls: list[str], payload: dict) -> list[tuple[str, dict]]:
    upload = scope.get("upload_id")
    if upload and "propose_import_mapping" not in calls:
        if not calls and any(word in prompt for word in ("映射", "字段", "列", "通道", "导入", "采样率")):
            return [("import_probe", {"upload_id": upload})]
        if calls and calls[-1] == "import_probe":
            call = _import_call(upload, payload)
            if call is not None:
                return [call]
    if calls:
        return []  # one tool is enough for the other questions; answer from its result
    dataset = scope.get("dataset_version_id")
    job = scope.get("job_id")
    if job and any(word in prompt for word in ("下一轮", "下次", "再训练", "改进", "优化", "迭代")):
        return [("propose_next_experiment", {"job_id": job})]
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


def _import_call(upload_id: str, payload: dict) -> tuple[str, dict] | None:
    """A first mapping the mock can defend: numeric columns, hinted rate, filename labels."""
    data = payload.get("data") or {}
    files = [item for item in data.get("files") or [] if not item.get("error")]
    if not files:
        return None
    first = files[0]
    all_columns = [str(column) for column in first.get("columns") or []]
    label_column = next(
        (
            name
            for name in all_columns
            if name.lower() in {"label", "class", "cls", "fault", "condition", "state"}
        ),
        None,
    )
    columns = [
        str(column)
        for column in first.get("numeric_columns") or []
        if str(column).lower() not in _TIME_COLUMNS and str(column) != label_column
    ]
    if not columns:
        return None
    hint = (data.get("hints") or [{}])[0]
    sample_rate = hint.get("sample_rate_hz") or 12800
    file_labels: dict[str, str] = {}
    multilabel = False
    for item in files[:20]:
        tokens = item.get("suggested_labels") or []
        multilabel = multilabel or len(tokens) > 1
        if tokens:
            file_labels[item["file"]] = "＋".join(tokens)
        elif item.get("suggested_label"):
            file_labels[item["file"]] = item["suggested_label"]
    roles = {
        column: ("vibration" if any(token in column.lower() for token in ("vib", "accel")) else "signal")
        for column in columns
    }
    return (
        "propose_import_mapping",
        {
            "upload_id": upload_id,
            "channel_columns": columns[:8],
            "sample_rate_hz": float(sample_rate),
            "label_column": label_column,
            "task_type": "multilabel" if multilabel else "single",
            "file_labels": file_labels or None,
            "channel_roles": roles or None,
        },
    )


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
    if name == "propose_next_experiment":
        changes = data.get("changes") or []
        if not changes:
            return "（离线模拟）这次结果没有触发可执行的改动，建议先补充数据再训练。"
        parts = "；".join(f"{item['field']} → {item['value']}" for item in changes)
        return f"（离线模拟）下一轮建议：{parts}。"
    if name == "suggest_training_plan":
        plan = data.get("plan") or {}
        return f"（离线模拟）建议方案：{plan.get('feature_mode')} 特征 + {plan.get('model_id') or plan.get('multi_model')}。"
    if name == "import_probe":
        files = data.get("files") or []
        columns = files[0].get("columns") if files else []
        return f"（离线模拟）共 {len(files)} 个文件，首个文件有 {len(columns or [])} 列。"
    if name == "propose_import_mapping":
        mapping = data.get("mapping") or {}
        preview = data.get("preview") or {}
        return (
            f"（离线模拟）建议映射：{len(mapping.get('channel_columns') or [])} 个通道，"
            f"采样率 {mapping.get('sample_rate_hz')} Hz，预计 {preview.get('segments')} 个片段、"
            f"{len(preview.get('classes') or [])} 个类别。"
        )
    if name == "list_datasets":
        return f"（离线模拟）找到 {len(data.get('datasets') or [])} 个数据集版本。"
    if name == "list_jobs":
        return f"（离线模拟）找到 {len(data.get('jobs') or [])} 个训练任务。"
    return f"（离线模拟）已调用 {name}。"