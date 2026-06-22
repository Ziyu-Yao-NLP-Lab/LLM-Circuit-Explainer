import hashlib
import json
import logging
from typing import Optional

_log = logging.getLogger(__name__)

_last_system_prompt_hash: Optional[str] = None


def reset_prompt_log_state() -> None:
    global _last_system_prompt_hash
    _last_system_prompt_hash = None


def elide_plan(plan: dict, anchor: str) -> tuple[str, str]:
    return (
        json.dumps(plan, indent=2),
        f"<plan elided: see [{anchor}] log entry above>",
    )


def log_prompt(
    stage: str,
    system: str,
    user: str,
    elisions: Optional[list[tuple[str, str]]] = None,
) -> None:
    global _last_system_prompt_hash
    h = hashlib.md5(system.encode("utf-8")).hexdigest()[:8]
    if h != _last_system_prompt_hash:
        _log.debug(f"  [PROMPT SYSTEM hash={h}]\n{system}")
        _last_system_prompt_hash = h
    else:
        _log.debug(f"  [PROMPT SYSTEM hash={h}] <unchanged from previous>")

    user_for_log = user
    if elisions:
        for search, replacement in elisions:
            user_for_log = user_for_log.replace(search, replacement)
    _log.debug(f"  [PROMPT USER {stage}]\n{user_for_log}")


def log_llm_call(
    iter_num: int,
    history_size: int,
    executes_used: int,
    max_executes: int,
) -> None:
    _log.debug(
        f"  [LLM CALL] iter={iter_num}, history_items={history_size}, "
        f"executes_used={executes_used}/{max_executes}"
    )


def log_tool_call(name: str, args: dict) -> None:
    if name == "execute_python":
        code = args.get("code", "")
        _log.info(f"  [TOOL CALL] execute_python ({len(code)} chars)")
        _log.debug(f"  [TOOL CALL CODE]\n{code}")
    else:
        _log.info(f"  [TOOL CALL] {name}({args})")


def log_tool_result(name: str, result_str: str) -> None:
    _log.info(f"  [TOOL RESULT] {len(result_str)} chars")
    if name != "read_file":
        _log.debug(f"  [TOOL RESULT]\n{result_str}")
