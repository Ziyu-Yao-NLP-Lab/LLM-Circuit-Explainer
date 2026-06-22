import json
from functools import lru_cache
from pathlib import Path

from hyve.state import AgentState

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def _validated_block(state: AgentState) -> str:
    validated = state.get("validated_hypotheses", {})
    if not validated:
        return "None yet."
    lines = "\n".join(f"- {comp}: {hyp}" for comp, hyp in validated.items())
    return lines + (
        "\nUse the above information to reason about what the target component "
        "receives as input from upstream components and what it is expected to pass "
        "forward to downstream components. Do not re-derive or question roles that "
        "have already been validated."
    )


def _task_info_block(state: AgentState) -> str:
    examples_str = "\n".join(
        f'  {{"input": "{ex["input"]}", "output": "{ex["output"]}"}}'
        for ex in state["task_examples"]
    )
    is_categorical = str(state["prompt_meta"]["is_categorical"]).lower()
    if state.get("hide_task_description"):
        return (
            f'{{\n'
            f'  "is_categorical": {is_categorical},\n'
            f'  "examples": [\n'
            f'{examples_str}\n'
            f'  ]\n'
            f'}}'
        )
    return (
        f'{{\n'
        f'  "description": "{state["task_description"]}",\n'
        f'  "is_categorical": {is_categorical},\n'
        f'  "examples": [\n'
        f'{examples_str}\n'
        f'  ]\n'
        f'}}'
    )


def build_system_prompt(state: AgentState) -> str:
    meta = state["prompt_meta"]
    hide = state.get("hide_task_description")

    if state.get("taxonomy"):
        finalize_step = (
            "Component Classification: After all components are validated, assign each "
            "a functional role tag from a fixed taxonomy and a concise functional role "
            "note, grounded in its validated hypothesis."
        )
        summarize_step = (
            "Circuit Summarization: Once all components are classified, synthesize how "
            "the information flows through the localized circuit."
        )
    else:
        finalize_step = (
            "Role Description: After all components are analyzed, write a free-form "
            "natural-language role description for each component, grounded in its "
            "validated hypothesis."
        )
        summarize_step = (
            "Circuit Summarization: Once all components are described, synthesize how "
            "the information flows through the localized circuit."
        )

    summarization_clause = (
        " Finally, write a description of the task being performed by the model, "
        "cross-checked against every I/O example."
        if hide else ""
    )
    hidden_description_note = (
        "\n\nNote: At the Circuit Summarization stage you will need to define the "
        "underlying task of the model i.e. what the model computes when it generates a "
        "certain output from the given input. By using the I/O examples above with the "
        "validated mechanisms of the components you analyze. Keep this downstream "
        "requirement in mind as you observe and validate."
        if hide else ""
    )

    return _template("system").format(
        arch_facts=meta["arch_facts"],
        component_ids=", ".join(state["all_components"]),
        current_component=state["current_component"],
        validated_block=_validated_block(state),
        finalize_step=finalize_step,
        summarize_step=summarize_step,
        summarization_clause=summarization_clause,
        task_info_block=_task_info_block(state),
        hidden_description_note=hidden_description_note,
    )


def obs_plan_prompt(state: AgentState) -> tuple[str, str]:
    comp = state["current_component"]
    plan_example = (
        f'{{\n'
        f'  "stage": "OBSERVATION PLAN for {comp}",\n'
        f'  "goal": "<What aspect of {comp} do you want to characterize, and why is it relevant?>",\n'
        f'  "procedure": ["Step 1: ...", "Step 2: ...", "Step 3: ..."],\n'
        f'  "inputs": "<Which model tensors, hooks, or cached activations are required?>",\n'
        f'  "expected_result": "<What pattern or value would you expect to see, and how would you interpret it?>"\n'
        f'}}'
    )
    user = _template("obs_plan").format(comp=comp, plan_example=plan_example)
    return build_system_prompt(state), user


def obs_agentic_prompt(state: AgentState, plan: dict) -> tuple[str, str]:
    comp = state["current_component"]
    meta = state["prompt_meta"]
    output_example = (
        f'{{"observation": "<concise natural language description of what was observed about {comp}>"}}'
    )
    user = _template("obs_agentic").format(
        plan_json=json.dumps(plan, indent=2),
        tokenizer_doc=meta["tokenizer_doc"],
        decode_doc=meta["decode_doc"],
        max_execute_rounds=state["max_execute_rounds"],
        agentic_notes=meta["agentic_notes"],
        comp=comp,
        output_example=output_example,
    )
    return build_system_prompt(state), user


def hyp_gen_prompt(state: AgentState) -> tuple[str, str]:
    comp = state["current_component"]
    refuted = state.get("refuted_hypotheses", [])
    refuted_str = "\n".join(f"- {h}" for h in refuted) if refuted else "None."
    hyp_example = (
        f'{{\n'
        f'  "hypothesis": "<your hypothesis about the functional role of {comp}>",\n'
        f'  "reasoning": "<1-3 sentences explaining why this hypothesis is consistent with the observation>"\n'
        f'}}'
    )
    user = _template("hyp_gen").format(
        comp=comp,
        observation_nl=state.get("observation_nl", "No observation available."),
        refuted_str=refuted_str,
        hyp_example=hyp_example,
    )
    return build_system_prompt(state), user


def val_plan_prompt(state: AgentState) -> tuple[str, str]:
    comp = state["current_component"]
    plan_example = (
        f'{{\n'
        f'  "stage": "VALIDATION PLAN for {comp}",\n'
        f'  "goal": "<What specific prediction of the hypothesis are you testing?>",\n'
        f'  "procedure": ["Step 1: ...", "Step 2: ...", "Step 3: ..."],\n'
        f'  "inputs": "<Which model tensors, hooks, or cached activations are required?>",\n'
        f'  "expected_result": "<If the hypothesis is correct, what should appear in results?>"\n'
        f'}}'
    )
    user = _template("val_plan").format(
        comp=comp,
        current_hypothesis=state["current_hypothesis"],
        observation_nl=state.get("observation_nl", "None."),
        plan_example=plan_example,
    )
    return build_system_prompt(state), user


def val_agentic_prompt(state: AgentState, plan: dict) -> tuple[str, str]:
    meta = state["prompt_meta"]
    verdict_example = (
        '{"decision": "<support or refute>",\n'
        '"explanation": "<2-3 sentences explaining what the results showed and why>",\n'
        '"ruling_out": "<only if refute: what specific claim in the hypothesis is contradicted?>"}'
    )
    user = _template("val_agentic").format(
        current_hypothesis=state["current_hypothesis"],
        plan_json=json.dumps(plan, indent=2),
        tokenizer_doc=meta["tokenizer_doc"],
        decode_doc=meta["decode_doc"],
        metric_doc=meta["metric_doc"],
        max_execute_rounds=state["max_execute_rounds"],
        agentic_notes=meta["agentic_notes"],
        verdict_example=verdict_example,
    )
    return build_system_prompt(state), user


def _evidence_by_component(state: AgentState) -> str:
    artifacts_by_comp = {a["component"]: a for a in state.get("component_artifacts", [])}
    validated = state.get("validated_hypotheses", {})
    lines = []
    for comp in state["all_components"]:
        artifact = artifacts_by_comp.get(comp, {})
        if comp in validated:
            status = "supported"
            hypothesis = validated[comp]
        else:
            status = f"unsupported ({artifact.get('validation_decision') or 'not validated'})"
            hypothesis = artifact.get("final_hypothesis") or "No hypothesis available."
        observation = artifact.get("observation_nl") or "No observation available."
        validation = artifact.get("validation_explanation") or "No validation explanation available."
        lines.append(
            f"- {comp}\n"
            f"  Status: {status}\n"
            f"  Observation: {observation}\n"
            f"  Hypothesis: {hypothesis}\n"
            f"  Validation: {validation}"
        )
    return "\n".join(lines)


def role_describe_prompt(state: AgentState) -> tuple[str, str]:
    role_template_example = "{" + ", ".join(
        f'"{c}": {{"description": "<1-3 sentence role description>"}}'
        for c in state["all_components"]
    ) + "}"
    user = _template("role_describe").format(
        evidence=_evidence_by_component(state),
        role_template_example=role_template_example,
    )
    return build_system_prompt(state), user


def classify_prompt(state: AgentState) -> tuple[str, str]:
    artifacts_by_comp = {a["component"]: a for a in state.get("component_artifacts", [])}
    validated = state.get("validated_hypotheses", {})

    hyp_lines = []
    for comp in state["all_components"]:
        if comp in validated:
            hyp_lines.append(f"- {comp}: {validated[comp]}")
        else:
            artifact = artifacts_by_comp.get(comp, {})
            fallback = artifact.get("final_hypothesis") or "No hypothesis available."
            hyp_lines.append(f"- {comp} [unresolved]: {fallback}")
    hyp_str = "\n".join(hyp_lines)

    class_template_example = "{" + ", ".join(
        f'"{c}": {{"tag": "<tag>", "description": "<1 sentence>"}}'
        for c in state["all_components"]
    ) + "}"

    user = _template("classify").format(
        taxonomy=_template("taxonomy"),
        hyp_str=hyp_str,
        class_template_example=class_template_example,
    )
    return build_system_prompt(state), user


def summarize_prompt(state: AgentState) -> tuple[str, str]:
    validated = state.get("validated_hypotheses", {})
    hyp_str = "\n".join(f"- {comp}: {hyp}" for comp, hyp in validated.items())

    if state.get("taxonomy"):
        finalize_verb = "classified"
        finalize_label = "Classified Component Roles"
        classifications = state.get("component_classifications") or {}
        finalize_body = "\n".join(
            f"- {comp}: [{info['tag']}] {info['description']}"
            for comp, info in classifications.items()
        ) if classifications else "None."
    else:
        finalize_verb = "described"
        finalize_label = "Component Role Descriptions"
        role_descriptions = state.get("component_role_descriptions") or {}
        finalize_body = "\n".join(
            f"- {comp}: {info.get('description', '')}"
            for comp, info in role_descriptions.items()
        ) if role_descriptions else "None."

    comp_ids = "{" + ", ".join(f'"{c}": "<one sentence role>"' for c in state["all_components"]) + "}"

    if state.get("hide_task_description"):
        derived_field = (
            ',\n  "derived_task_description": "<1-2 sentences stating what sequential task the model performs>"'
        )
        derived_instruction = (
            "3. `derived_task_description`: Define the underlying task of the model. "
            "Use both (a) every I/O example pair in the system prompt, and (b) the validated component mechanisms and classified roles listed above. "
            "If a validated mechanism conflicts with what the examples show, prioritize the examples. "
            "Before committing, pick one example and one non-boundary position in it, state what your description predicts at that position, and confirm it equals the shown output; repeat the check with a different example at a different position, and revise if either check fails. "
            "Write one-two short sentences in the style of a concise task specification. Do not include checks or verification related words. "
            "Do not copy example values literally, do not restate component-level operations (the `information_flow` field covers mechanism), and do not mention BOS, specific position indices, or mechanism unless strictly required by the task."
        )
    else:
        derived_field = ""
        derived_instruction = ""

    summary_example = (
        f'{{\n'
        f'  "component_roles": {comp_ids},\n'
        f'  "information_flow": "<1-2 sentences describing sequential dependencies>"{derived_field}\n'
        f'}}'
    )

    user = _template("summarize").format(
        finalize_verb=finalize_verb,
        component_ids=", ".join(state["all_components"]),
        finalize_label=finalize_label,
        finalize_body=finalize_body,
        hyp_str=hyp_str,
        derived_instruction=derived_instruction,
        summary_example=summary_example,
    )
    return build_system_prompt(state), user
