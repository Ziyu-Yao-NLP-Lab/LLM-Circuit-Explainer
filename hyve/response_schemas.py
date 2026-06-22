OBSERVATION_PLAN_SCHEMA = {
    "type": "object",
    "description": "Plan for the observation stage.",
    "properties": {
        "stage": {
            "type": "string",
            "description": "Stage label for the observation plan.",
            "maxLength": 80,
        },
        "goal": {
            "type": "string",
            "description": "What aspect of the component to characterize and why.",
            "maxLength": 800,
        },
        "procedure": {
            "type": "array",
            "description": "Concrete steps to execute during observation.",
            "items": {"type": "string", "maxLength": 1100},
            "maxItems": 8,
        },
        "inputs": {
            "type": "string",
            "description": "Required model tensors, hooks, cached activations, or inputs.",
            "maxLength": 600,
        },
        "expected_result": {
            "type": "string",
            "description": "Expected pattern or value and how it would be interpreted.",
            "maxLength": 1000,
        },
    },
    "required": ["stage", "goal", "procedure", "inputs", "expected_result"],
    "additionalProperties": False,
    "propertyOrdering": ["stage", "goal", "procedure", "inputs", "expected_result"],
}

OBSERVATION_SCHEMA = {
    "type": "object",
    "description": "Final natural-language observation from the obs_agentic loop.",
    "properties": {
        "observation": {
            "type": "string",
            "description": "Concise natural-language summary of what the executed observation code revealed about the current component's behavior.",
        },
    },
    "required": ["observation"],
    "additionalProperties": False,
    "propertyOrdering": ["observation"],
}

HYPOTHESIS_SCHEMA = {
    "type": "object",
    "description": "Hypothesis about the current component's role.",
    "properties": {
        "hypothesis": {
            "type": "string",
            "description": "A single falsifiable claim about the component's function.",
        },
        "reasoning": {
            "type": "string",
            "description": "Why this hypothesis is consistent with the observation.",
        },
    },
    "required": ["hypothesis", "reasoning"],
    "additionalProperties": False,
    "propertyOrdering": ["hypothesis", "reasoning"],
}

VALIDATION_PLAN_SCHEMA = {
    "type": "object",
    "description": "Plan for the hypothesis validation stage.",
    "properties": {
        "stage": {
            "type": "string",
            "description": "Stage label for the validation plan.",
            "maxLength": 80,
        },
        "goal": {
            "type": "string",
            "description": "Specific prediction of the hypothesis being tested.",
            "maxLength": 800,
        },
        "procedure": {
            "type": "array",
            "description": "Concrete causal or interventional validation steps.",
            "items": {"type": "string", "maxLength": 1100},
            "maxItems": 8,
        },
        "inputs": {
            "type": "string",
            "description": "Required model tensors, hooks, cached activations, or metrics.",
            "maxLength": 600,
        },
        "expected_result": {
            "type": "string",
            "description": "What result would support the hypothesis.",
            "maxLength": 1000,
        },
    },
    "required": ["stage", "goal", "procedure", "inputs", "expected_result"],
    "additionalProperties": False,
    "propertyOrdering": ["stage", "goal", "procedure", "inputs", "expected_result"],
}

VALIDATION_VERDICT_SCHEMA = {
    "type": "object",
    "description": "Final verdict for a hypothesis validation run.",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["support", "refute"],
            "description": "Whether the validation results support or refute the current hypothesis.",
        },
        "explanation": {
            "type": "string",
            "description": "Two to three sentences summarizing the observed tool results and why they support the verdict.",
        },
        "ruling_out": {
            "type": "string",
            "description": "For refute, the specific claim contradicted by the results. For support, use an empty string.",
        },
    },
    "required": ["decision", "explanation", "ruling_out"],
    "additionalProperties": False,
    "propertyOrdering": ["decision", "explanation", "ruling_out"],
}

CLASSIFICATION_TAGS = ["INDICATOR", "AGGREGATOR", "ROUTER", "MAPPER", "COMBINER"]


def build_classification_schema(components: list[str]) -> dict:
    component_schema = {
        "type": "object",
        "properties": {
            "tag": {
                "type": "string",
                "enum": CLASSIFICATION_TAGS,
                "description": "Functional taxonomy tag for this component.",
            },
            "description": {
                "type": "string",
                "description": "One-sentence description of the component's role.",
            },
        },
        "required": ["tag", "description"],
        "additionalProperties": False,
        "propertyOrdering": ["tag", "description"],
    }
    return {
        "type": "object",
        "description": "Functional role classification for each localized component.",
        "properties": {component: component_schema for component in components},
        "required": list(components),
        "additionalProperties": False,
        "propertyOrdering": list(components),
    }


def build_role_describe_schema(components: list[str]) -> dict:
    component_schema = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "1-3 sentence role description grounded in validated evidence.",
            },
        },
        "required": ["description"],
        "additionalProperties": False,
        "propertyOrdering": ["description"],
    }
    return {
        "type": "object",
        "description": "Free-form role description for each localized component.",
        "properties": {component: component_schema for component in components},
        "required": list(components),
        "additionalProperties": False,
        "propertyOrdering": list(components),
    }


def build_summary_schema(
    components: list[str],
    include_derived_task_description: bool = False,
) -> dict:
    component_roles_schema = {
        "type": "object",
        "description": "One-sentence natural-language role for each component.",
        "properties": {
            component: {
                "type": "string",
                "description": "One-sentence role for this component.",
            }
            for component in components
        },
        "required": list(components),
        "additionalProperties": False,
        "propertyOrdering": list(components),
    }

    properties = {
        "component_roles": component_roles_schema,
        "information_flow": {
            "type": "string",
            "description": "One to two sentences describing sequential dependencies in the circuit.",
        },
    }
    required = ["component_roles", "information_flow"]
    property_ordering = ["component_roles", "information_flow"]

    if include_derived_task_description:
        properties["derived_task_description"] = {
            "type": "string",
            "description": "One to two sentences stating what sequential task the model performs.",
        }
        required.append("derived_task_description")
        property_ordering.append("derived_task_description")

    return {
        "type": "object",
        "description": "Circuit-level summary of component roles and information flow.",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
        "propertyOrdering": property_ordering,
    }
