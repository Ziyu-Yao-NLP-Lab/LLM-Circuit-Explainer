import json
import logging
import os

from hyve.logger import log_llm_call, log_tool_call, log_tool_result
from openai import OpenAI

AGENTIC_MAX_TOKENS = 8192
SINGLE_SHOT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.8
DEFAULT_EXTRA_BODY = {"top_k": 20, "repetition_penalty": 1.05}

_log = logging.getLogger(__name__)


def _log_qwen_response(stage: str, response) -> None:
    try:
        choice = response.choices[0]
        msg = choice.message
        content_len = len(msg.content or "")
        reasoning_len = len(getattr(msg, "reasoning_content", None) or "")
        finish = getattr(choice, "finish_reason", None)
        usage = getattr(response, "usage", None)
        usage_str = ""
        if usage is not None:
            usage_str = (
                f" usage(prompt={getattr(usage, 'prompt_tokens', '?')},"
                f" completion={getattr(usage, 'completion_tokens', '?')},"
                f" total={getattr(usage, 'total_tokens', '?')})"
            )
        _log.info(
            "[qwen %s] finish=%s content_len=%d reasoning_len=%d%s",
            stage, finish, content_len, reasoning_len, usage_str,
        )
    except Exception as e:
        _log.warning("[qwen %s] response logging failed: %s", stage, e)

_qwen_client = None


def _get_qwen_client():
    global _qwen_client
    if _qwen_client is None:
        base_url = os.environ.get("QWEN_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "QWEN_BASE_URL is not set."
            )
        api_key = os.environ.get("QWEN_API_KEY", "EMPTY")
        _qwen_client = OpenAI(base_url=base_url, api_key=api_key)
    return _qwen_client


def _served_model_name(model: str) -> str:
    served = os.environ.get("QWEN_MODEL_NAME")
    if served:
        return served
    return model


def _to_chatcompletions_tools(tools: list) -> list:
    out = []
    for t in tools:
        out.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        })
    return out


def _strip_property_ordering(value):
    if isinstance(value, dict):
        return {
            key: _strip_property_ordering(item)
            for key, item in value.items()
            if key != "propertyOrdering"
        }
    if isinstance(value, list):
        return [_strip_property_ordering(item) for item in value]
    return value


def _to_response_format(response_schema: dict | None) -> dict | None:
    if response_schema is None:
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "agent_response",
            "schema": _strip_property_ordering(response_schema),
            "strict": True,
        },
    }


def _response_format_kwargs(response_schema: dict | None) -> dict:
    response_format = _to_response_format(response_schema)
    return {"response_format": response_format} if response_format else {}


def _create_no_tools_completion(
    client,
    served: str,
    messages: list[dict],
    response_schema: dict | None,
    stage: str,
) -> str:
    kwargs = {
        "model": served,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "max_tokens": AGENTIC_MAX_TOKENS,
        "extra_body": DEFAULT_EXTRA_BODY,
        "messages": messages,
        "tool_choice": "none",
    }
    kwargs.update(_response_format_kwargs(response_schema))
    response = client.chat.completions.create(**kwargs)
    _log_qwen_response(stage, response)
    return response.choices[0].message.content or ""


def _finalize_agentic_response(
    client,
    served: str,
    messages: list[dict],
    response_schema: dict | None,
    stage: str,
    draft_content: str | None = None,
) -> str:
    final_messages = list(messages)
    if draft_content:
        final_messages.append({"role": "assistant", "content": draft_content})
    final_messages.append({
        "role": "user",
        "content": "Return the final answer now as JSON matching the required schema. "
                   "Do not call any tools.",
    })
    return _create_no_tools_completion(
        client, served, final_messages, response_schema, stage,
    )


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str = None,
    temperature: float = DEFAULT_TEMPERATURE,
    response_schema: dict | None = None,
) -> str:
    client = _get_qwen_client()
    served = _served_model_name(model or "")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    kwargs = {
        "model": served,
        "temperature": temperature,
        "top_p": DEFAULT_TOP_P,
        "max_tokens": SINGLE_SHOT_MAX_TOKENS,
        "extra_body": DEFAULT_EXTRA_BODY,
        "messages": messages,
    }
    kwargs.update(_response_format_kwargs(response_schema))
    response = client.chat.completions.create(**kwargs)
    _log_qwen_response("call_llm", response)
    choice = response.choices[0]
    content = choice.message.content or ""
    finish = getattr(choice, "finish_reason", None)

    if finish == "length":
        _log.warning("[qwen call_llm] finish=length; retrying with concise nudge")
        nudge_messages = messages + [{
            "role": "user",
            "content": "Be concise. Return the JSON object only, with no filler whitespace.",
        }]
        retry_kwargs = {
            "model": served,
            "temperature": temperature,
            "top_p": DEFAULT_TOP_P,
            "max_tokens": SINGLE_SHOT_MAX_TOKENS,
            "extra_body": {**DEFAULT_EXTRA_BODY, "min_p": 0.05},
            "messages": nudge_messages,
        }
        retry_kwargs.update(_response_format_kwargs(response_schema))
        response = client.chat.completions.create(**retry_kwargs)
        _log_qwen_response("call_llm retry(length)", response)
        return response.choices[0].message.content or ""

    if content:
        return content
    _log.warning("[qwen call_llm] empty content; retrying once")
    kwargs = {
        "model": served,
        "temperature": temperature,
        "top_p": DEFAULT_TOP_P,
        "max_tokens": SINGLE_SHOT_MAX_TOKENS,
        "extra_body": DEFAULT_EXTRA_BODY,
        "messages": messages,
    }
    kwargs.update(_response_format_kwargs(response_schema))
    response = client.chat.completions.create(**kwargs)
    _log_qwen_response("call_llm retry", response)
    return response.choices[0].message.content or ""


def call_llm_agentic(
    system_prompt: str,
    user_prompt: str,
    tool_executor,
    tools: list,
    model: str = None,
    max_tool_rounds: int = 12,
    max_execute_rounds: int = 5,
    response_schema: dict | None = None,
) -> tuple[str, list[dict]]:
    client = _get_qwen_client()
    served = _served_model_name(model or "")
    cc_tools = _to_chatcompletions_tools(tools)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    trace = []
    execute_count = 0

    for i in range(max_tool_rounds):
        log_llm_call(
            iter_num=i + 1,
            history_size=len(messages),
            executes_used=execute_count,
            max_executes=max_execute_rounds,
        )

        if execute_count >= max_execute_rounds:
            messages.append({
                "role": "user",
                "content": "You have used all your code execution attempts. "
                           "Please conclude now based on the results gathered so far.",
            })
            return (
                _create_no_tools_completion(
                    client, served, messages, response_schema,
                    "agentic force-conclude",
                ),
                trace,
            )

        response = client.chat.completions.create(
            model=served,
            temperature=DEFAULT_TEMPERATURE,
            top_p=DEFAULT_TOP_P,
            max_tokens=AGENTIC_MAX_TOKENS,
            extra_body=DEFAULT_EXTRA_BODY,
            messages=messages,
            tools=cc_tools,
            tool_choice="auto",
        )
        _log_qwen_response(f"agentic iter={i + 1}", response)

        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            content = message.content or ""
            if response_schema is None:
                return content, trace
            return (
                _finalize_agentic_response(
                    client, served, messages, response_schema,
                    "agentic final(schema)", content,
                ),
                trace,
            )

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                result_str = "ERROR: malformed tool arguments, could not parse JSON."
                trace.append({"tool": name, "args": args, "result": result_str})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                })
                continue

            if name == "execute_python":
                execute_count += 1
            log_tool_call(name, args)

            result_str = tool_executor(name, args)
            trace.append({"tool": name, "args": args, "result": result_str})
            log_tool_result(name, result_str)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })

    if response_schema is not None:
        return (
            _finalize_agentic_response(
                client, served, messages, response_schema,
                "agentic exhausted(schema)",
            ),
            trace,
        )
    return (response.choices[0].message.content or ""), trace
