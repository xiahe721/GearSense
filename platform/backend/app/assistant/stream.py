"""Server-sent events for one assistant turn.

Five events are enough for the panel: ``start``, ``tool_call``, ``tool_result``,
``text``, ``done`` (plus ``error``). Mapping them onto AG-UI later is a
translation of this stream, not a rewrite of the runtime.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)

from app.assistant.agent import AssistantDeps, usage_limits

#: tools whose successful result is a proposal the UI can render and apply
PROPOSAL_TOOLS = {
    "propose_import_mapping",
    "suggest_training_plan",
    "propose_next_experiment",
    "propose_plan_patch",
    "propose_custom_code",
}


def event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _tool_args(part: Any) -> dict:
    args = getattr(part, "args", None)
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return {"raw": args}
    return {}


async def turn(agent, deps: AssistantDeps, message: str) -> AsyncIterator[str]:
    """Run one turn and yield it as server-sent events."""
    tools: list[dict] = []
    yield event(
        "start",
        {
            "scope": {
                "dataset_version_id": deps.dataset_version_id,
                "job_id": deps.job_id,
                "upload_id": deps.upload_id,
                "step": deps.step,
            },
            "draft_rev": deps.draft_rev,
        },
    )
    try:
        async with agent.run_stream_events(message, deps=deps, usage_limits=usage_limits()) as stream:
            async for item in stream:
                if isinstance(item, FunctionToolCallEvent):
                    call_id = getattr(item.part, "tool_call_id", None)
                    tools.append({"id": call_id, "name": item.part.tool_name, "ok": None})
                    yield event(
                        "tool_call",
                        {
                            "id": call_id,
                            "name": item.part.tool_name,
                            "arguments": _tool_args(item.part),
                        },
                    )
                elif isinstance(item, FunctionToolResultEvent):
                    payload = item.part.content if isinstance(item.part.content, dict) else {}
                    ok = bool(payload.get("ok", True))
                    call_id = getattr(item.part, "tool_call_id", None)
                    # Match by call id: a model may request several tools at once
                    # and their results do not arrive in request order.
                    entry = next(
                        (tool for tool in tools if tool["id"] == call_id and tool["ok"] is None),
                        None,
                    ) or next(
                        (
                            tool
                            for tool in reversed(tools)
                            if tool["name"] == item.part.tool_name and tool["ok"] is None
                        ),
                        None,
                    )
                    if entry is not None:
                        entry["ok"] = ok
                    yield event(
                        "tool_result",
                        {
                            "id": call_id,
                            "name": item.part.tool_name,
                            "ok": ok,
                            "error": (payload.get("error") or {}).get("message") if not ok else None,
                            "hint": (payload.get("error") or {}).get("hint") if not ok else None,
                        },
                    )
                    if ok and item.part.tool_name in PROPOSAL_TOOLS:
                        yield event("proposal", {"proposal": payload.get("data") or {}})
                elif isinstance(item, PartStartEvent) and isinstance(item.part, TextPart):
                    if item.part.content:
                        yield event("text", {"delta": item.part.content})
                elif isinstance(item, PartDeltaEvent) and isinstance(item.delta, TextPartDelta):
                    if item.delta.content_delta:
                        yield event("text", {"delta": item.delta.content_delta})
            result = stream.result
        # A call whose result never arrived (the run ended early, or the model
        # dropped it) must not be reported as still running.
        for tool in tools:
            if tool["ok"] is None:
                tool["ok"] = False
                tool["error"] = tool.get("error") or "未返回结果"
        yield event(
            "done",
            {
                "message": result.output if result is not None else "",
                "tools": tools,
            },
        )
    except Exception as exc:  # noqa: BLE001 - one bad turn must not kill the stream
        yield event("error", {"code": "ASSISTANT_FAILED", "message": str(exc)})