"""Minimal bring-your-own-model example.

Point HyVE at any TransformerLens-loadable model plus a localized circuit and let the agent explain each component. This uses the built-in `byo` provider (native
tokenizer, next-token / last-position decode), which is the one-line path for next-token-prediction circuits. For a different output shape (multi-position,
custom vocab, seq-to-seq) you write a small provider exposing the same surface as the built-ins: `.spec`, `.prompt_meta`, `.sandbox_tools`, `.sandbox_codes_dir`,
`.provider_name`, and `.load_model_bundle() -> ModelBundle`. 
Run from the repo root (needs an LLM API key in .env, and downloads gpt2 weights):
    python -m examples.bring_your_own_model
"""
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from hyve.api import explain_circuit
from hyve.providers import get_provider


# A bring-your-own circuit: model name + the localized components.
SPEC = {
    "task": {
        "id": "gpt2_demo",
        "summary": (
            "Next-token prediction on short English prompts. The behavior of "
            "interest is the next-token prediction at the final prompt position."
        ),
        "provider": "byo",
        "model": "gpt2",
        "examples": [
            {"prompt": "The capital of France is", "answer": " Paris"},
            {"prompt": "The opposite of hot is", "answer": " cold"},
        ],
    },
    "components": [
        {"id": "L6_MLP", "hook": "blocks.6.hook_mlp_out", "layer": 6, "head": None},
        {"id": "L9_MLP", "hook": "blocks.9.hook_mlp_out", "layer": 9, "head": None},
    ],
}


def main():
    provider = get_provider(SPEC)
    final_state = explain_circuit(provider, max_iter=2, max_execute_rounds=4)
    print("\nRole descriptions:")
    for comp, info in (final_state.get("component_role_descriptions") or {}).items():
        print(f"- {comp}: {info['description']}")
    print("\nCircuit summary:")
    print(final_state.get("circuit_summary"))


if __name__ == "__main__":
    main()
