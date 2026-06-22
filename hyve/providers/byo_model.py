from __future__ import annotations

from pathlib import Path

import torch
from transformer_lens import HookedTransformer

from hyve.providers.base import CircuitSpec, ModelBundle, PromptMeta
from hyve.sandbox_codes.byo import observation_tools as obs
from hyve.sandbox_codes.byo import validation_tools as val

DEFAULT_MODEL_NAME = "meta-llama/Meta-Llama-3-8B"
SANDBOX_CODES_DIR = Path(__file__).resolve().parent.parent / "sandbox_codes" / "byo"

# Generic, true-for-any-model guidance. Architecture specifics that the agent
# would otherwise have to guess come from the spec's optional task.arch_facts (see
# circuits/llama3_abc.json); without it the agent is told to read model.cfg.
DEFAULT_ARCH_FACTS = (
    "A decoder-only transformer loaded via TransformerLens. Inspect `model.cfg` "
    "for its exact layer, head, and dimension counts (n_layers, n_heads, d_model, d_mlp)."
)
AGENTIC_NOTES = (
    "Code generation scope:\n"
    "    - Run a small targeted experiment that characterizes the behavior described in the plan.\n"
    "    - Use a representative prompt set large enough to estimate the effect reliably, typically under ~50.\n"
    "    - Do not return full tensors, logits, attention matrices, or long tables.\n"
    "    - Keep the `result` dict compact with necessary metrics and some representative examples.\n"
    "\n"
    "Tokenizer notes:\n"
    '    - `tokenize(prompt)` prepends BOS, so `tokenize("x")[0, 0]` is BOS, not your first '
    "content token. To get a target answer token id, use "
    "`model.tokenizer.encode(answer, add_special_tokens=False)[0]`.\n"
    "    - Sanity-check the target token id before any intervention: "
    "verify `model.tokenizer.decode([target_id]).strip() == answer`.\n"
    "\n"
)


def load_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> HookedTransformer:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained(
        model_name,
        fold_ln=True,
        center_unembed=True,
        center_writing_weights=True,
        device=device,
        dtype=dtype,
    )
    model.eval()
    model.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model


def make_tokenizer(model: HookedTransformer):
    def tokenize(prompts) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        token_lists = [model.to_tokens(p, prepend_bos=True) for p in prompts]
        lengths = {t.shape[1] for t in token_lists}
        if len(lengths) != 1:
            raise ValueError(
                "tokenize() requires all prompts in one call to have equal "
                f"tokenized length; got lengths {sorted(lengths)}. Group prompts "
                "by length and call tokenize() once per group, or choose prompts "
                "that tokenize to the same length."
            )
        return torch.cat(token_lists, dim=0).to(model.cfg.device)

    return tokenize


def _normalize_example(ex: dict) -> dict:
    """Accept either {input, output} or {prompt, answer}; emit {input, output}."""
    if "input" in ex and "output" in ex:
        return {"input": str(ex["input"]), "output": str(ex["output"])}
    return {"input": str(ex["prompt"]), "output": str(ex["answer"])}


def decode(logits) -> list[int]:
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3:
        raise ValueError(f"decode() expects logits of rank 2 or 3, got {logits.ndim}")
    return logits[:, -1, :].argmax(dim=-1).tolist()


class BYOModelProvider:
    provider_name = "byo"
    sandbox_codes_dir = SANDBOX_CODES_DIR
    sandbox_tools = {
        "get_attention_patterns": obs.get_attention_patterns,
        "get_mlp_activation_profile": obs.get_mlp_activation_profile,
        "get_residual_transitions": obs.get_residual_transitions,
        "ablate": val.ablate,
        "activation_patch": val.activation_patch,
        "interchange": val.interchange,
    }

    def __init__(self, spec_dict: dict):
        task = spec_dict["task"]
        self.model_ref = task["model"]
        self.spec = CircuitSpec(
            task_id=task["id"],
            task_description=task["summary"],
            examples=[_normalize_example(ex) for ex in task.get("examples", [])],
            components=spec_dict.get("components", []),
            model_ref=self.model_ref,
            provider=self.provider_name,
        )
        self.prompt_meta = PromptMeta(
            arch_facts=task.get("arch_facts") or DEFAULT_ARCH_FACTS,
            tokenizer_doc=(
                "`tokenize(prompts)`: takes a raw string or list of raw prompt strings "
                "and returns a `[batch, seq]` token tensor. All prompts in one call "
                "must tokenize to equal length; if they differ, group them by length "
                "and call tokenize() once per group"
            ),
            decode_doc=(
                "`decode(logits)`: returns the top-1 token id at the final prompt "
                "position for each row. Convert ids to strings with "
                "`model.tokenizer.decode([id]).strip()` when needed"
            ),
            metric_doc=(
                "Define your own `metric_fn(logits) -> float`; use `decode(logits)` for "
                "final-position token ids and build target ids from your chosen prompts. "
                "For head-level interventions, pass the component's `hook` to "
                "TransformerLens and slice the target `head` inside the hook callback."
            ),
            agentic_notes=AGENTIC_NOTES,
            is_categorical=False,
        )

    def load_model_bundle(self) -> ModelBundle:
        model = load_model(self.model_ref)
        return ModelBundle(model, make_tokenizer(model), decode)
