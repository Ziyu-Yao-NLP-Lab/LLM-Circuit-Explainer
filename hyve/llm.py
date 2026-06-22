import json
import os
import re
from openai import OpenAI
import anthropic
from google import genai
from google.genai import types

from hyve.logger import log_llm_call, log_tool_call, log_tool_result
import hyve.llm_qwen as llm_qwen


DEFAULT_MODEL = "gpt-5.4"
DEFAULT_MAX_TOKENS = 4096
GEMINI_MAX_OUTPUT_TOKENS = 32768

_openai_client = None
_anthropic_client = None
_gemini_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _openai_client


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _anthropic_client


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
        if use_vertex:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-east1")
            if not project:
                raise RuntimeError(
                    "GOOGLE_GENAI_USE_VERTEXAI is set but GOOGLE_CLOUD_PROJECT is not. "
                    "Set it to your GCP project ID (visible in the GCP console URL or "
                    "via `gcloud projects list`)."
                )
            _gemini_client = genai.Client(vertexai=True, project=project, location=location)
        else:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "No Gemini credentials found. Either set GEMINI_API_KEY (AI Studio path) "
                    "or set GOOGLE_GENAI_USE_VERTEXAI=true together with GOOGLE_CLOUD_PROJECT "
                    "(Vertex AI path, requires `gcloud auth application-default login`)."
                )
            _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _is_claude(model: str) -> bool:
    return model.startswith("claude-")


def _is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


def _is_qwen(model: str) -> bool:
    return model.startswith("qwen-")


def model_tag(model: str) -> str:
    if _is_claude(model):
        return "claude"
    if _is_gemini(model):
        return "gemini"
    if _is_qwen(model):
        return "qwen"
    return "gpt"


def _to_claude_tools(tools: list) -> list:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in tools
    ]


def _to_gemini_tool(tools: list):
    return types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters=t["parameters"],
        )
        for t in tools
    ])

def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str = None,
    temperature: float = 0.0,
    response_schema: dict | None = None,
) -> str:
    """Call the LLM and return the raw text response."""
    if model is None:
        model = DEFAULT_MODEL
    if _is_qwen(model):
        if temperature == 0.0:
            return llm_qwen.call_llm(
                system_prompt, user_prompt, model,
                response_schema=response_schema,
            )
        return llm_qwen.call_llm(
            system_prompt, user_prompt, model, temperature,
            response_schema=response_schema,
        )
    if _is_claude(model):
        return _call_llm_claude(system_prompt, user_prompt, model, temperature)
    if _is_gemini(model):
        return _call_llm_gemini(system_prompt, user_prompt, model, temperature, response_schema)
    return _call_llm_openai(system_prompt, user_prompt, model, temperature)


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
    if model is None:
        model = DEFAULT_MODEL
    if _is_qwen(model):
        return llm_qwen.call_llm_agentic(
            system_prompt, user_prompt, tool_executor, tools,
            model, max_tool_rounds, max_execute_rounds, response_schema,
        )
    if _is_claude(model):
        return _call_llm_agentic_claude(
            system_prompt, user_prompt, tool_executor, tools,
            model, max_tool_rounds, max_execute_rounds,
        )
    if _is_gemini(model):
        return _call_llm_agentic_gemini(
            system_prompt, user_prompt, tool_executor, tools,
            model, max_tool_rounds, max_execute_rounds, response_schema,
        )
    return _call_llm_agentic_openai(
        system_prompt, user_prompt, tool_executor, tools,
        model, max_tool_rounds, max_execute_rounds,
    )


def parse_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if fenced:
        text = fenced.group(1)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]+\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    tail = text[-200:] if len(text) > 500 else ""
    raise ValueError(
        f"Could not parse JSON from LLM response (len={len(text)}):\n"
        f"HEAD: {text[:500]}\n"
        f"TAIL: {tail}"
    )


def _call_llm_openai(system_prompt, user_prompt, model, temperature):
    response = _get_openai_client().responses.create(
        model=model,
        temperature=temperature,
        instructions=system_prompt,
        input=user_prompt,
        store=False,
    )
    return response.output_text


def _call_llm_agentic_openai(
    system_prompt, user_prompt, tool_executor, tools,
    model, max_tool_rounds, max_execute_rounds,
):
    client = _get_openai_client()
    input_items = [{"role": "user", "content": user_prompt}]
    trace = []
    execute_count = 0

    for i in range(max_tool_rounds):
        log_llm_call(
            iter_num=i + 1,
            history_size=len(input_items),
            executes_used=execute_count,
            max_executes=max_execute_rounds,
        )
        if execute_count >= max_execute_rounds:
            input_items.append({
                "role": "user",
                "content": "You have used all your code execution attempts. "
                           "Please conclude now based on the results gathered so far.",
            })
            response = client.responses.create(
                model=model,
                temperature=0.0,
                instructions=system_prompt,
                input=input_items,
                store=False,
                tool_choice="none",
            )
            return response.output_text or "", trace

        response = client.responses.create(
            model=model,
            temperature=0.0,
            instructions=system_prompt,
            input=input_items,
            store=False,
            tools=tools,
            tool_choice="auto",
        )

        tool_call_items = [
            item for item in response.output if item.type == "function_call"
        ]

        if not tool_call_items:
            return response.output_text or "", trace

        # Accumulate response output into conversation context
        input_items += response.output

        for tc in tool_call_items:
            name = tc.name
            try:
                args = json.loads(tc.arguments)
            except json.JSONDecodeError:
                args = {}
                result_str = "ERROR: malformed tool arguments, could not parse JSON."
                trace.append({"tool": name, "args": args, "result": result_str})
                input_items.append({
                    "type": "function_call_output",
                    "call_id": tc.call_id,
                    "output": result_str,
                })
                continue

            if name == "execute_python":
                execute_count += 1
            log_tool_call(name, args)

            result_str = tool_executor(name, args)
            trace.append({"tool": name, "args": args, "result": result_str})
            log_tool_result(name, result_str)

            input_items.append({
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": result_str,
            })

    return response.output_text or "", trace


def _call_llm_claude(system_prompt, user_prompt, model, temperature):
    response = _get_anthropic_client().messages.create(
        model=model,
        max_tokens=DEFAULT_MAX_TOKENS,
        temperature=temperature,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


def _call_llm_agentic_claude(
    system_prompt, user_prompt, tool_executor, tools,
    model, max_tool_rounds, max_execute_rounds,
):
    client = _get_anthropic_client()
    claude_tools = _to_claude_tools(tools)
    messages = [{"role": "user", "content": user_prompt}]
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
            response = client.messages.create(
                model=model,
                max_tokens=DEFAULT_MAX_TOKENS,
                temperature=0.0,
                system=system_prompt,
                messages=messages,
            )
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, trace

        response = client.messages.create(
            model=model,
            max_tokens=DEFAULT_MAX_TOKENS,
            temperature=0.0,
            system=system_prompt,
            messages=messages,
            tools=claude_tools,
            tool_choice={"type": "auto"},
        )

        tool_blocks = [b for b in response.content if b.type == "tool_use"]

        if not tool_blocks:
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, trace

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in tool_blocks:
            name = block.name
            args = block.input

            if name == "execute_python":
                execute_count += 1
            log_tool_call(name, args)

            result_str = tool_executor(name, args)
            is_error = result_str.startswith("ERROR")
            trace.append({"tool": name, "args": args, "result": result_str})
            log_tool_result(name, result_str)

            tool_result = {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result_str,
            }
            if is_error:
                tool_result["is_error"] = True
            tool_results.append(tool_result)

        if execute_count >= max_execute_rounds:
            tool_results.append({
                "type": "text",
                "text": "You have used all your code execution attempts. "
                        "Please conclude now based on the results gathered so far.",
            })
        messages.append({"role": "user", "content": tool_results})

    text = "".join(b.text for b in response.content if b.type == "text")
    return text, trace


def _gemini_config_kwargs(system_prompt, response_schema=None):
    kwargs = {
        "system_instruction": system_prompt,
        "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
        "thinking_config": types.ThinkingConfig(thinking_level="medium"),
    }
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_json_schema"] = response_schema
    return kwargs


def _call_llm_gemini(system_prompt, user_prompt, model, temperature, response_schema=None):
    response = _get_gemini_client().models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(**_gemini_config_kwargs(system_prompt, response_schema)),
    )
    return response.text or ""


def _call_llm_agentic_gemini(
    system_prompt, user_prompt, tool_executor, tools,
    model, max_tool_rounds, max_execute_rounds, response_schema=None,
):

    client = _get_gemini_client()
    gemini_tool = _to_gemini_tool(tools)
    base_config_kwargs = _gemini_config_kwargs(system_prompt, response_schema)
    base_config_kwargs.update({
        "tools": [gemini_tool],
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
    })
    base_config = types.GenerateContentConfig(**base_config_kwargs)
    no_tools_config = types.GenerateContentConfig(
        **_gemini_config_kwargs(system_prompt, response_schema)
    )

    contents = [types.Content(role="user", parts=[types.Part(text=user_prompt)])]
    trace = []
    execute_count = 0

    for i in range(max_tool_rounds):
        log_llm_call(
            iter_num=i + 1,
            history_size=len(contents),
            executes_used=execute_count,
            max_executes=max_execute_rounds,
        )
        if execute_count >= max_execute_rounds:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=no_tools_config,
            )
            return response.text or "", trace

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=base_config,
        )

        assistant_content = response.candidates[0].content
        function_calls = [
            p.function_call for p in (assistant_content.parts or [])
            if getattr(p, "function_call", None) is not None
        ]

        if not function_calls:
            return response.text or "", trace

        contents.append(assistant_content)

        response_parts = []
        for fc in function_calls:
            name = fc.name
            args = dict(fc.args) if fc.args else {}

            if name == "execute_python":
                execute_count += 1
            log_tool_call(name, args)

            result_str = tool_executor(name, args)
            trace.append({"tool": name, "args": args, "result": result_str})
            log_tool_result(name, result_str)
            response_parts.append(types.Part(
                function_response=types.FunctionResponse(
                    id=fc.id,
                    name=name,
                    response={"result": result_str},
                )
            ))

        if execute_count >= max_execute_rounds:
            response_parts.append(types.Part(text=(
                "You have used all your code execution attempts. "
                "Please conclude now based on the results gathered so far."
            )))

        contents.append(types.Content(role="user", parts=response_parts))

    return response.text or "", trace
