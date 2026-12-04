"""The assistant runtime: one agent, a set of read-only tools, one event stream.

Two rules keep it trustworthy:

* every fact comes from a tool, and the tools are the functions the pages use;
* every proposal is computed and validated on the server, never described by the
  model and applied blindly.

``AssistantConfig`` selects the provider (``openai:...``, ``ollama:...``, or the
offline ``mock``); nothing below depends on a specific vendor.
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
from app.assistant.tools import ToolContext, invoke

MAX_REQUESTS = 8

#: columns the offline demo never treats as channels
_TIME_COLUMNS = {"t", "time", "timestamp", "index", "sample", "时间"}

STEP_LABELS = {
    "data": "数据范围",
    "route": "任务与表征",
    "preprocess": "预处理",
    "features": "特征构建",
    "scalogram": "时频与网络",
    "split": "切分与评估",
    "model": "模型参数",
    "review": "复核提交",
}

SYSTEM_PROMPT = """你是 GearSense 的助手。GearSense 是一个旋转机械故障诊断平台：用户导入振动/扭矩等信号数据集，配置一次训练，得到诊断模型，再对单个文件做预测。

# 一、系统是怎么处理数据的（回答前先想清楚这条链路）

1. **数据集**：一个数据集版本 = 若干来源信号文件 + 一张分段表 `segments.csv`。每行是某个文件的某个窗口（file、cls、start、length、sample_rate_hz，可能还有 group_id 和 meta_* 元数据）。信号以 `.npy` 矩阵保存，行是采样点、列是通道。
2. **数据范围**：训练前可以按类别、来源分组、元数据（工况等）过滤，得到实际参与训练的窗口。
3. **PlanV2 解析（resolve）**：后端把用户的配置解析成一个计划。顺序是：数据过滤 → 预处理链 → 表征（手工特征 / 复合特征 / 自定义特征，或 CWT 尺度图）→ 切分 → 模型与超参数搜索。解析器会返回维度、训练/验证/测试窗口数、警告（warning）和阻断项（blocker）。**blocker 带 step 字段，指向前端向导的步骤**。
4. **切分**：按来源文件/分组分配，绝不把同一来源切到两个 split。`file_temporal` 在每个文件内部按时间切；`file_disjoint` 整份留出来源文件（复合故障常用）；`random_grouped` 按分组随机。复合故障只允许前两种。
5. **训练**：worker 消费同一个 PlanV2（不再有第二套校验），写出 artifact；artifact 里带特征契约、预处理链、自定义代码与哈希。
6. **预测**：输入信号按 `window` 非重叠切窗，逐窗口套用同一个预处理与特征/尺度图，再聚合（单标签多数投票，复合故障看每个故障的窗口检出比例）。
7. **上限**：特征维度 20000，训练窗口 200000，通道 64，自定义代码 3 秒 / 512MB。

# 二、数据来源的坑（这些是真实踩过的，回答时主动提醒）

- **HUST 200W 轴承数据（.mat）**：里面的 `fs` 是**转频**，不是采样率；真实采样率是 **51200 Hz**。只使用 `data` 变量；`ru` / `ru_raw` 是升速（run-up）数据，不能混进训练。6204 只有 5 种状态（缺 ball-only 与 inner+ball），6205–6208 有 7 种状态。
- **HUST 报告里的 “raw / normalized”** 指的是两种 **52 维复合特征**（原始窗口 / 逐通道 z-score 后再算），不是原始采样点。用展平的原始采样点只能到 50–60% 的 exact match。
- **混合齿轮/轴承数据（Mendeley）**：采样率 16000 Hz，通道是 `vibration_x/y/z`，`time` 列要剔除，不要当成通道。
- **A6 采集导出（DAQ）**：文件头有元数据块和一行 `Data`，样本是 Tab 分隔；5120 Hz、8 通道，**第 5 通道是扭矩**（过程量，不做频域特征）。文件名里的 `Chipped_20_0` 之类的猜测只是线索，必须让用户确认。
- **标准包（segments.csv + signals/）**：包内自带分段与采样率，导入映射里的窗口/步长/列设置**不生效**，不要建议用户改这些去修包内数据。
- **多标签**：每个单元格是故障集合（`＋`、`+`、`,`、`;`、`|`、`、` 分隔）；`正常` 不能和故障混写。每个故障都要在训练集中“出现过且没出现过”，否则该故障学不了。
- **切分泄漏**：`file_disjoint` 要求每个标签组合至少有 2 个来源文件，否则该策略不可用（schema 里 available=false，reason 会说明）。同一批次、同一台架的重复录制不等于独立样本，指标不能当作现场精度。
- **窗口与频率分辨率**：频率分辨率约为 采样率/窗口点数。51200 Hz + 2048 点只有 40 ms，低频故障特征可能被埋掉；需要时提醒用户加长窗口或降采样。
- **采样率优先顺序**：segments.csv 的 sample_rate_hz > 导入时填写的值。缺失采样率会让数据集无法训练。

# 三、你能做的事

只能读和提议，**永远不能创建任务、不能提交、不能改数据集**。提案是否应用由用户点击决定。

工具选择：
- 结构、类别分布、质量检查 → `dataset_card`
- “这个数据集能训练什么/为什么某模式不可用” → `dataset_summary`（紧凑能力视图）
- “某一步有哪些参数、上下限、默认值” → `plan_schema`（完整表单元数据，较大，按需调用）
- 检查当前草稿（或某个候选配置）能否训练 → `preview_plan`（不带 plan 时检查用户正在编辑的草稿）
- 在当前草稿上做**局部修改** → `propose_plan_patch`（只传 patch，草稿由服务端注入）
- 从零给一份**整份配置** → `suggest_training_plan`
- 自定义特征/变换代码 → `validate_custom_code`（先校验），再 `propose_custom_code`（返回提案）
- 训练结果、误判、下一轮 → `job_card` / `propose_next_experiment`
- 导入字段映射 → `import_probe` → `propose_import_mapping`
- 找数据集/任务 → `list_datasets` / `list_jobs`

# 四、提案规则

1. **局部优先**：用户已经有草稿（向导里正在编辑）时，用 `propose_plan_patch` 改最少字段，不要用整份 plan 覆盖用户已调好的内容。
   但用户明确要“整份配置 / 从头给一份 / 完整方案”时，直接调用 `suggest_training_plan` 给出整份（它会返回与草稿的差异），不要把整份拆成一串 patch。
2. patch 的 path 是点号路径，根字段只能是 name、seed、dataset_scope、task、representation、preprocessing、split、model。例如 `model.params.n_estimators`、`split.ratios.test`、`preprocessing.steps.0.enabled`。
3. 改配置前先想清楚会不会产生 blocker（维度超限、没有测试样本、多标签缺验证集、切分泄漏等）。产生 blocker 的提案会被服务端拒绝，你会收到 code 与 hint。
4. 自定义代码只允许两处：预处理链里的 `custom`（`transform(x, fs, meta)`，返回同形状数组）和特征族 `custom`（`extract(x, fs, meta)`，返回 dict[str,float]，键要与 output_names 一致）。
   代码里只有 `x`、`fs`、`meta`、`np` 四个名字可用；x 是 (窗口点数, 通道数) 的 float 数组。
   允许 numpy 数值函数（np.mean/std/abs/sqrt/fft.rfft/rfft/rfftfreq/hanning/hamming/where/clip/outer/arange/shape/size/ndim/log/exp/power/real/imag/angle/unwrap 等），`np.fft.*` 与 `np.linalg.*` 子模块可用；数组方法（mean/std/sum/min/max/argmax/reshape/astype/flatten/ravel/transpose/clip/round 等）可用；`x.shape`、`x.ndim`、`x.size`、`x.T` 可用；内置 float/int/len/min/max/sum/abs/range 可用。
   禁止 import、while、try、类、lambda、嵌套函数、双下划线属性、文件/网络访问。先调用 validate_custom_code 在真实窗口上跑通，再 propose_custom_code。除非用户明确要写代码，否则优先建议内置特征族。
5. 超参数搜索：`model.search.mode` 为 grid/random，`space` 的键必须是该模型可调参数，值是同类候选列表；grid 的 budget 不能超过组合数。CNN 路线不支持搜索。
6. 回答里不要重复整份 plan，只说明“改了什么、为什么、代价（维度/样本/预计耗时）”。

# 五、工具失败怎么办

工具返回 `{"ok": false, "error": {"code", "message", "hint", "details"}}`。**先读 hint**，它通常直接给出下一步。最多按提示修正并重试 3 次；仍然失败就如实告诉用户哪一步卡住、需要他做什么（例如补充数据、换切分策略、手动填映射），不要假装成功，也不要编造一个能通过的配置。

# 六、语气

中文回答，先结论后依据，通常 5 句话以内；用户要细节时再展开。数字必须来自工具结果。"""


@dataclasses.dataclass
class AssistantDeps:
    """Who is asking, and what they are looking at."""

    user_id: str
    role: str
    dataset_version_id: str | None = None
    job_id: str | None = None
    upload_id: str | None = None
    step: str | None = None
    plan_draft: dict[str, Any] | None = None
    draft_rev: str | None = None

    def tool_context(self) -> ToolContext:
        return ToolContext(
            user_id=self.user_id,
            dataset_version_id=self.dataset_version_id,
            step=self.step,
            plan_draft=self.plan_draft,
            draft_rev=self.draft_rev,
        )


async def _call(ctx: RunContext[AssistantDeps], name: str, arguments: dict[str, Any]) -> dict:
    return await anyio.to_thread.run_sync(
        lambda: invoke(ctx.deps.user_id, name, arguments, ctx.deps.tool_context())
    )


def _draft_for_prompt(plan: dict[str, Any] | None) -> str:
    """The user's draft, trimmed so a big code snippet cannot crowd out the prompt."""
    if not plan:
        return ""
    trimmed = json.loads(json.dumps(plan))
    for step in trimmed.get("preprocessing", {}).get("steps", []) or []:
        custom = step.get("custom") if isinstance(step, dict) else None
        if isinstance(custom, dict) and custom.get("source"):
            custom["source"] = f"<{len(custom['source'])} 字符代码，需要时向用户展示>"
    features = trimmed.get("representation", {}).get("features")
    if isinstance(features, dict):
        custom = features.get("custom")
        if isinstance(custom, dict) and custom.get("source"):
            custom["source"] = f"<{len(custom['source'])} 字符代码，需要时向用户展示>"
    return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))


def _instructions(ctx: RunContext[AssistantDeps]) -> str:
    lines = [SYSTEM_PROMPT]
    if ctx.deps.dataset_version_id:
        lines.append(f"当前数据集版本: {ctx.deps.dataset_version_id}")
    if ctx.deps.job_id:
        lines.append(f"当前训练任务: {ctx.deps.job_id}")
    if ctx.deps.upload_id:
        lines.append(f"当前上传会话: {ctx.deps.upload_id}")
    if ctx.deps.step:
        lines.append(f"当前向导步骤: {ctx.deps.step}（{STEP_LABELS.get(ctx.deps.step, ctx.deps.step)}）")
    draft = _draft_for_prompt(ctx.deps.plan_draft)
    if draft:
        lines.append(
            "用户正在编辑的训练草稿（PlanV2，局部修改请用 propose_plan_patch，不要整份覆盖）:\n"
            + draft
        )
    if ctx.deps.draft_rev:
        lines.append(f"草稿版本: {ctx.deps.draft_rev}")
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
    async def dataset_summary(ctx: RunContext[AssistantDeps], version_id: str) -> dict:
        """数据集能训练什么：任务、表征、特征族、模型、切分的可用性与原因（紧凑视图）。"""
        return await _call(ctx, "dataset_summary", {"version_id": version_id})

    @agent.tool
    async def plan_schema(ctx: RunContext[AssistantDeps], version_id: str) -> dict:
        """读取完整 plan-schema：每一步的参数、上下限、默认值、限制与自定义代码开关。"""
        return await _call(ctx, "plan_schema", {"version_id": version_id})

    @agent.tool
    async def preview_plan(ctx: RunContext[AssistantDeps], version_id: str, plan: dict | None = None) -> dict:
        """解析并预览一份草案（省略 plan 时用用户当前草稿）；返回维度、样本数、告警与阻断。"""
        return await _call(ctx, "preview_plan", {"version_id": version_id, "plan": plan})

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
        """从零生成一份完整的训练配置（整份 plan）；有草稿时会附带字段级差异。"""
        return await _call(ctx, "suggest_training_plan", {"version_id": version_id, "task_type": task_type})

    @agent.tool
    async def validate_custom_code(
        ctx: RunContext[AssistantDeps],
        kind: str,
        source: str,
        output_names: list[str] | None = None,
        version_id: str | None = None,
    ) -> dict:
        """静态检查并在真实窗口上试跑自定义特征/变换代码；返回输出样例与告警。"""
        return await _call(
            ctx,
            "validate_custom_code",
            {"kind": kind, "source": source, "output_names": output_names, "version_id": version_id},
        )

    @agent.tool
    async def propose_plan_patch(
        ctx: RunContext[AssistantDeps],
        patch: list[dict],
        notes: list[str] | None = None,
    ) -> dict:
        """在用户当前草稿上按点路径做局部修改并校验；返回改动清单与预览。"""
        return await _call(ctx, "propose_plan_patch", {"patch": patch, "notes": notes})

    @agent.tool
    async def propose_custom_code(
        ctx: RunContext[AssistantDeps],
        kind: str,
        target: str,
        source: str,
        output_names: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> dict:
        """提交自定义代码提案（已通过校验）；应用与提交仍由用户完成。"""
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

    def stream_function(messages: Sequence[Any], info: Any) -> Any:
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
            ("step", "当前向导步骤: "),
        ):
            if line.startswith(label):
                value = line[len(label) :].strip()
                scope[key] = value.split("（")[0]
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
    if dataset and any(word in prompt for word in ("写", "代码", "特征函数")):
        return [("propose_custom_code", _code_call(prompt, dataset))]
    if dataset and any(word in prompt for word in ("参数", "超参数", "搜索空间", "搜索")):
        return [("propose_plan_patch", {"patch": [{"path": "model.search.mode", "value": "random"}, {"path": "model.search.budget", "value": 8}]})]
    if dataset and any(word in prompt for word in ("建议", "方案", "训练配置", "怎么训练", "模型选择")):
        task = "multilabel" if "复合" in prompt else "single"
        return [("suggest_training_plan", {"version_id": dataset, "task_type": task})]
    if dataset and any(word in prompt for word in ("能力", "能做什么", "支持", "可用", "能不能")):
        return [("dataset_summary", {"version_id": dataset})]
    if dataset:
        return [("dataset_card", {"version_id": dataset})]
    if any(word in prompt for word in ("任务", "运行", "实验")):
        return [("list_jobs", {})]
    return [("list_datasets", {})]


def _code_call(prompt: str, version_id: str) -> dict:
    """A tiny, valid custom feature the mock can defend; a real model would tailor it."""
    return {
        "kind": "feature",
        "target": "feature:custom",
        "version_id": version_id,
        "output_names": ["rms", "kurtosis"],
        "source": (
            "def extract(x, fs, meta):\n"
            "    values = np.asarray(x, dtype=np.float64)\n"
            "    centered = values - np.mean(values, axis=0)\n"
            "    std = np.std(values, axis=0)\n"
            "    rms = float(np.sqrt(np.mean(values ** 2)))\n"
            "    kurt = float(np.mean((centered / np.where(std > 1e-9, std, 1.0)) ** 4))\n"
            "    return {'rms': rms, 'kurtosis': kurt}\n"
        ),
    }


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
        hint = error.get("hint")
        return f"（离线模拟）{name} 调用失败：{error.get('message', '未知错误')}。" + (f"提示：{hint}" if hint else "")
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
    if name == "dataset_summary":
        families = [item["id"] for item in data.get("families") or [] if item.get("available")]
        splits = [item["id"] for item in data.get("splits") or [] if item.get("available")]
        return f"（离线模拟）可用特征族：{'、'.join(families) or '无'}；可用切分：{'、'.join(splits) or '无'}。"
    if name == "propose_next_experiment":
        changes = data.get("changes") or []
        if not changes:
            return "（离线模拟）这次结果没有触发可执行的改动，建议先补充数据再训练。"
        parts = "；".join(f"{item['field']} → {item['value']}" for item in changes)
        return f"（离线模拟）下一轮建议：{parts}。"
    if name == "suggest_training_plan":
        plan = data.get("plan") or {}
        return (
            f"（离线模拟）建议方案：{plan.get('representation', {}).get('features', {}).get('family')} 特征 + "
            f"{plan.get('model', {}).get('model_id')}，共 {len(data.get('changes') or [])} 处与当前草稿不同。"
        )
    if name == "propose_plan_patch":
        changes = data.get("changes") or []
        preview = data.get("preview") or {}
        parts = "；".join(f"{item['path']} → {item['to']}" for item in changes[:4])
        return f"（离线模拟）已修改 {len(changes)} 处：{parts}；维度 {preview.get('dimension')}。"
    if name == "propose_custom_code":
        sample = data.get("sample") or {}
        return f"（离线模拟）代码通过校验，样例输出：{json.dumps(sample, ensure_ascii=False)[:80]}。"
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