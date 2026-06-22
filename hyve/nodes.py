import json
import logging
import re
from pathlib import Path

from hyve.state import AgentState
from hyve.llm import call_llm, call_llm_agentic, parse_json
from hyve.logger import log_prompt, elide_plan
import hyve.prompts as prompts
from hyve.response_schemas import (
    HYPOTHESIS_SCHEMA,
    OBSERVATION_PLAN_SCHEMA,
    OBSERVATION_SCHEMA,
    VALIDATION_PLAN_SCHEMA,
    VALIDATION_VERDICT_SCHEMA,
    build_classification_schema,
    build_role_describe_schema,
    build_summary_schema,
)
from hyve.tools import TOOLS

logger = logging.getLogger(__name__)

_TEMPLATE_PLACEHOLDER_RE = re.compile(r"<[^>]+>")


def _normalize_validation_verdict(parsed: dict) -> dict:
    if not isinstance(parsed, dict):
        raise ValueError("validation response is not a JSON object")

    decision = parsed.get("decision")
    explanation = parsed.get("explanation")
    ruling_out = parsed.get("ruling_out", "")

    if not isinstance(decision, str):
        raise ValueError("decision is missing or not a string")
    decision = decision.strip().lower()
    if decision not in ("support", "refute"):
        raise ValueError(f"decision must be support or refute, got {decision!r}")

    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("explanation is missing or empty")
    explanation = explanation.strip()

    if ruling_out is None:
        ruling_out = ""
    if not isinstance(ruling_out, str):
        raise ValueError("ruling_out must be a string")
    ruling_out = ruling_out.strip()

    for field_name, value in (
        ("decision", decision),
        ("explanation", explanation),
        ("ruling_out", ruling_out),
    ):
        if _TEMPLATE_PLACEHOLDER_RE.search(value):
            raise ValueError(f"{field_name} contains template placeholder text")

    if decision == "refute" and not ruling_out:
        raise ValueError("ruling_out is required for refute")

    return {
        "decision": decision,
        "explanation": explanation,
        "ruling_out": ruling_out,
    }


def _strip_read_file_results(trace: list[dict]) -> list[dict]:
    return [
        {**t, "result": "<omitted>"} if t["tool"] == "read_file" else t
        for t in trace
    ]

def node_obs_plan(state: AgentState) -> dict:
    """Generate an observation plan for the current component."""
    logger.info(f"\n[OBS PLAN] Component: {state['current_component']}")
    system, user = prompts.obs_plan_prompt(state)
    log_prompt("obs_plan", system, user)
    response = call_llm(system, user, response_schema=OBSERVATION_PLAN_SCHEMA)
    plan = parse_json(response)
    logger.info(f"  Observation plan: {plan}")
    return {"observation_plan": plan}


def node_obs_agentic(state: AgentState, tool_executor) -> dict:
    logger.info(f"[OBS AGENTIC] Component: {state['current_component']}")
    system, user = prompts.obs_agentic_prompt(state, state["observation_plan"])
    log_prompt(
        "obs_agentic", system, user,
        elisions=[elide_plan(state["observation_plan"], "OBS PLAN")],
    )

    final_text, trace = call_llm_agentic(
        system, user, tool_executor, tools=TOOLS,
        max_execute_rounds=state["max_execute_rounds"],
        response_schema=OBSERVATION_SCHEMA,
    )
    tools_used = [t["tool"] for t in trace]
    logger.info(f"  Tools called: {tools_used}")

    try:
        parsed = parse_json(final_text)
        logger.info(f"  Observation: {parsed}")
        obs = parsed["observation"]
    except Exception:
        obs = final_text

    exec_calls = [t for t in trace if t["tool"] == "execute_python"]
    last_exec = exec_calls[-1] if exec_calls else None

    return {
        "observation_nl": obs,
        "observation_code": last_exec["args"]["code"] if last_exec else None,
        "observation_result": last_exec["result"] if last_exec else None,
        "obs_tool_trace": _strip_read_file_results(trace),
    }

def node_hyp_gen(state: AgentState) -> dict:
    iteration = state.get("hypothesis_iteration", 0)
    logger.info(f"[HYP GEN] Component: {state['current_component']}, iteration {iteration}")
    system, user = prompts.hyp_gen_prompt(state)
    log_prompt("hyp_gen", system, user)
    response = call_llm(system, user, response_schema=HYPOTHESIS_SCHEMA)
    parsed = parse_json(response)
    hypothesis = parsed["hypothesis"]
    logger.info(f"  Hypothesis: {parsed}")
    updates = {
        "current_hypothesis": hypothesis,
        "hypothesis_iteration": iteration + 1,
    }
    if state.get("skip_validation"):
        validated = dict(state.get("validated_hypotheses", {}))
        validated[state["current_component"]] = hypothesis
        updates["validated_hypotheses"] = validated
    return updates


def node_val_plan(state: AgentState) -> dict:
    logger.info(f"[VAL PLAN] Component: {state['current_component']}")
    system, user = prompts.val_plan_prompt(state)
    log_prompt("val_plan", system, user)
    response = call_llm(system, user, response_schema=VALIDATION_PLAN_SCHEMA)
    plan = parse_json(response)
    logger.info(f"  Plan: {plan}")
    return {"validation_plan": plan}


def node_val_agentic(state: AgentState, tool_executor) -> dict:
    logger.info(f"[VAL AGENTIC] Component: {state['current_component']}")
    system, user = prompts.val_agentic_prompt(state, state["validation_plan"])
    log_prompt(
        "val_agentic", system, user,
        elisions=[elide_plan(state["validation_plan"], "VAL PLAN")],
    )

    final_text, trace = call_llm_agentic(
        system, user, tool_executor, tools=TOOLS,
        max_execute_rounds=state["max_execute_rounds"],
        response_schema=VALIDATION_VERDICT_SCHEMA,
    )
    tools_used = [t["tool"] for t in trace]
    logger.info(f"  Tools called: {tools_used}")

    try:
        parsed = parse_json(final_text)
        parsed = _normalize_validation_verdict(parsed)
        logger.info(f"  Hypothesis validation: {parsed}")
    except Exception as e:
        raw_preview = final_text[:200] if final_text else "empty response"
        parsed = {
            "decision": "refute",
            "explanation": f"Invalid validation response ({type(e).__name__}: {e}). Raw response: {raw_preview}",
            "ruling_out": "invalid validation response",
        }

    decision = parsed.get("decision", "refute")
    explanation = parsed.get("explanation", "")
    ruling_out = parsed.get("ruling_out", "")

    logger.info(f"  Decision: {decision} | {explanation}")

    exec_calls = [t for t in trace if t["tool"] == "execute_python"]
    last_exec = exec_calls[-1] if exec_calls else None

    updates = {
        "validation_decision": decision,
        "validation_explanation": explanation,
        "validation_code": last_exec["args"]["code"] if last_exec else None,
        "validation_result": last_exec["result"] if last_exec else None,
        "val_tool_trace": _strip_read_file_results(trace),
    }

    if decision == "support":
        validated = dict(state.get("validated_hypotheses", {}))
        validated[state["current_component"]] = state["current_hypothesis"]
        updates["validated_hypotheses"] = validated
    else:
        refuted = list(state.get("refuted_hypotheses", []))
        refuted.append(f"{state['current_hypothesis']} [RULED OUT: {ruling_out}]")
        updates["refuted_hypotheses"] = refuted

    return updates

def node_next_component(state: AgentState) -> dict:
    next_idx = state["component_idx"] + 1
    all_comps = state["all_components"]

    if next_idx < len(all_comps):
        logger.info(f"\n[NEXT] Moving to component: {all_comps[next_idx]}")
    else:
        logger.info("\n[NEXT] All components done. Proceeding to summarization.")

    artifact = {
        "component": state["current_component"],
        "observation_plan": state.get("observation_plan"),
        "observation_nl": state.get("observation_nl"),
        "observation_code": state.get("observation_code"),
        "observation_result": state.get("observation_result"),
        "obs_tool_trace": state.get("obs_tool_trace"),
        "hypothesis_iteration": state.get("hypothesis_iteration", 0),
        "refuted_hypotheses": list(state.get("refuted_hypotheses", [])),
        "final_hypothesis": state.get("current_hypothesis"),
        "validation_plan": state.get("validation_plan"),
        "validation_decision": state.get("validation_decision"),
        "validation_explanation": state.get("validation_explanation"),
        "validation_code": state.get("validation_code"),
        "validation_result": state.get("validation_result"),
        "val_tool_trace": state.get("val_tool_trace"),
    }
    updated_artifacts = list(state.get("component_artifacts", [])) + [artifact]

    return {
        "component_idx": next_idx,
        "current_component": all_comps[next_idx] if next_idx < len(all_comps) else "__done__",
        "component_artifacts": updated_artifacts,
        "observation_plan": None,
        "observation_code": None,
        "observation_result": None,
        "observation_nl": None,
        "current_hypothesis": None,
        "refuted_hypotheses": [],
        "hypothesis_iteration": 0,
        "validation_plan": None,
        "validation_code": None,
        "validation_result": None,
        "validation_decision": None,
        "validation_explanation": None,
        "error": None,
    }


def node_classify(state: AgentState) -> dict:
    logger.info(f"\n[CLASSIFY] Task {state['task_id']}")
    system, user = prompts.classify_prompt(state)
    log_prompt("classify", system, user)
    response = call_llm(
        system, user,
        response_schema=build_classification_schema(state["all_components"]),
    )
    parsed = parse_json(response)
    logger.info(f"  Classifications: {parsed}")

    try:
        _write_pre_summarize_checkpoint(state, "component_classifications", parsed)
    except Exception as e:
        logger.warning(f"  [CHECKPOINT] write failed: {e}")

    return {"component_classifications": parsed}


def node_role_describe(state: AgentState) -> dict:
    logger.info(f"\n[ROLE DESCRIBE] Task {state['task_id']}")
    system, user = prompts.role_describe_prompt(state)
    log_prompt("role_describe", system, user)
    response = call_llm(
        system, user,
        response_schema=build_role_describe_schema(state["all_components"]),
    )
    parsed = parse_json(response)
    logger.info(f"  Role descriptions: {parsed}")

    try:
        _write_pre_summarize_checkpoint(state, "component_role_descriptions", parsed)
    except Exception as e:
        logger.warning(f"  [CHECKPOINT] write failed: {e}")

    return {"component_role_descriptions": parsed}


def _write_pre_summarize_checkpoint(state: AgentState, finalize_field: str, finalize_value: dict) -> None:
    output_dir = state.get("output_dir")
    if not output_dir:
        return
    checkpoint = {
        "task_id": state["task_id"],
        "task_description": state["task_description"],
        "task_examples": state["task_examples"],
        "all_components": state["all_components"],
        "model_name": state["model_name"],
        "prompt_meta": state["prompt_meta"],
        "current_component": state.get("current_component", "__done__"),
        "hide_task_description": state.get("hide_task_description", False),
        "skip_validation": state.get("skip_validation", False),
        "validated_hypotheses": state.get("validated_hypotheses", {}),
        finalize_field: finalize_value,
        "component_artifacts": state.get("component_artifacts", []),
    }
    path = Path(output_dir) / "checkpoint_pre_summarize.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"  [CHECKPOINT] wrote {path}")


def node_summarize(state: AgentState) -> dict:
    logger.info(f"\n[SUMMARIZE] Task {state['task_id']}")
    system, user = prompts.summarize_prompt(state)
    log_prompt("summarize", system, user)
    response = call_llm(
        system, user,
        response_schema=build_summary_schema(
            state["all_components"],
            state.get("hide_task_description", False),
        ),
    )
    logger.debug(f"  [SUMMARIZE RAW RESPONSE len={len(response)}]\n{response}")
    parsed = parse_json(response)
    logger.info(f"  Summary: {parsed}")
    return {"circuit_summary": parsed}


def route_after_decision(state: AgentState) -> str:
    if state["validation_decision"] == "support":
        return "next_component"

    if state["hypothesis_iteration"] >= state["max_hypothesis_iterations"]:
        logger.info(
            f"  [ROUTE] Max iterations ({state['max_hypothesis_iterations']}) reached. "
            "Moving on anyway."
        )
        return "next_component"

    return "hyp_gen"


def route_after_next(state: AgentState) -> str:
    if state["component_idx"] >= len(state["all_components"]):
        return "finalize"
    return "obs_plan"
