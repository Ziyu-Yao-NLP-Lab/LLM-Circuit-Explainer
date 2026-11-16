# LLM-Circuit-Explainer

Paper: https://arxiv.org/pdf/2606.24026 (accepted to Findings of ACL: EMNLP 2026)

Dataset: https://huggingface.co/datasets/Antik/AgenticInterpBench

Code for **HyVE**, an LLM agent that explains localized transformer circuits. Given a circuit, the agent works through each component in an observation - hypothesis - validation loop and emits a per-component role description and a circuit-level summary.

This repository contains the agent package (`hyve/`), example circuits (`circuits/`), a bring-your-own example (`examples/`), and the InterpBench per-case data (`case_data/`); the gold annotations live in the `Antik/AgenticInterpBench` HF dataset and download on first run. There are two separate tracks:

- **InterpBench** - tiny synthetic Tracr/SIIT models, selected by case id.
- **bring-your-own** - any TransformerLens-loadable model plus a circuit spec.

## Repository layout

```text
HyVE/
|-- hyve/                   # the agent package
|   |-- run.py              # CLI entry point (python -m hyve.run)
|   |-- api.py              # explain_circuit(...) programmatic entry
|   |-- graph.py nodes.py state.py
|   |-- llm.py llm_qwen.py  # model dispatch (OpenAI / Anthropic / Gemini / Qwen)
|   |-- prompts.py          # loads and fills the prompt templates
|   |-- prompts/            # one .txt template per stage, with {named} slots
|   |-- providers/          # model backends: interpbench.py, byo_model.py
|   `-- sandbox_codes/      # per-track helper tools exposed to execute_python
|-- circuits/
|   `-- llama3_abc.json     # example bring-your-own circuit (Llama-3-8B A+B+C)
|-- examples/
|   `-- bring_your_own_model.py
|-- case_data/              # InterpBench per-case encoder data + config metadata csv
`-- requirements.txt
```

## Entry points

The package runs as a module from the repo root: `python -m hyve.run`. The track is chosen based on either of the following two arguments:

- `--case_id N` / `--cases ...` route to the `interpbench` provider; model weights download from the `cybershiptrooper/InterpBench` HF repo and gold annotations from the `Antik/AgenticInterpBench` HF dataset.
- `--circuit path.json` runs a custom circuit from a spec file. The spec file's `task.provider` field picks the backend (one of the built-in providers, `interpbench` or `byo`) that loads the model.

`hyve/api.py` exposes the same pipeline programmatically: `explain_circuit(provider, ...)` takes a resolved provider and returns the final agent state.
`examples/bring_your_own_model.py` is a self-contained use of it with a `gpt2` spec.

## Command-line arguments

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--case_id` | one of these three | - | Single InterpBench case id. |
| `--cases` | one of these three | - | Comma-separated case ids, or `all`. |
| `--circuit` | one of these three | - | Path to a circuit spec JSON. |
| `--model` | no | `gpt-5.4` | LLM model name (e.g. `gpt-5.4`, `claude-sonnet-4-6`, `gemini-...`, `qwen-...`). |
| `--max_iter` | no | `3` | Max hypothesis-validation iterations per component. |
| `--max_execute_rounds` | no | `5` | Max `execute_python` attempts per agentic stage. |
| `--hide_task_description` | no | off | Omit the task description from the system prompt. |
| `--skip_validation` | no | off | Skip validation; the first hypothesis is final. |
| `--taxonomy` | no | off | Finalize with the 5-class taxonomy instead of free-form role descriptions. |
| `--only COMPONENT ...` | no | all | Restrict the run to the named component id(s). |
| `--output_dir` | no | `results/` | Output root; each run writes to `<output_dir>/task_{id}/`. |

`--case_id`, `--cases`, and `--circuit` are mutually exclusive and exactly one is required; every other flag is optional and falls back to its default. `model_tag` in `hyve/llm.py` routes the model by prefix (`claude-`, `gemini-`, `qwen-`,
otherwise OpenAI).

## Providers - loading the model

A **spec** is the JSON that contains task specifications: the model, a short description of the behavior, the components to explain, and a few example prompts (see [Circuit spec](#circuit-spec); `circuits/llama3_abc.json` is one). A *provider* is the backend that reads a spec and loads its model.
`get_provider(spec)` returns the provider named in the spec's `task.provider` field, and weights load only when the run starts. Each provider exposes
`.spec`, `.prompt_meta`, `.sandbox_tools`, `.sandbox_codes_dir`, `.provider_name`, and `.load_model_bundle()`.

The built-in `byo` (bring-your-own) provider uses the model's native tokenizer and decodes the next token at the last position. Other output shapes (multi-position labels, a custom vocab,
seq-to-seq) call for a provider exposing the same surface with its own `decode`.

## Circuit spec

A bring-your-own spec (see `circuits/llama3_abc.json`) carries the task and the localized components:

```json
{
  "task": { "id": "...", "summary": "...", "provider": "byo", "model": "gpt2",
            "examples": [ { "prompt": "...", "answer": "..." } ] },
  "components": [ { "id": "L9H9_ATTN", "hook": "blocks.9.attn.hook_z", "layer": 9, "head": 9 } ]
}
```

**Required:**

- `task.provider` - the backend that loads the model (`byo` for any TransformerLens-loadable model).
- `task.model` - the name passed to `HookedTransformer.from_pretrained`.
- `task.id` - short identifier; names the output directory and result files.
- `task.summary` - one-line description of the behavior the circuit implements.
- `task.examples` - at least one `{prompt, answer}` (or `{input, output}`) pair; the agent probes the model on these, so a run with no examples has nothing to observe.
- `components[].id` - one id per component to explain, encoding its location with the `L{layer}H{head}_ATTN` / `L{layer}_MLP` convention. The agent derives the TransformerLens hook from this id.

**Optional:**

- `task.arch_facts` - architecture hint for the system prompt; without it the agent is told to read `model.cfg`.
- `components[].hook` / `layer` / `head` - descriptive annotations for human readers; the runtime does not read them.

The minimal run is just the spec path - every other flag has a default:

```bash
python -m hyve.run --circuit circuits/your_circuit.json
```

The gold reference annotation for `circuits/llama3_abc.json` lives in the `Antik/AgenticInterpBench` dataset at `real_circuits/llama3_abc_annotations.json`.

## Prompts

Stage prompts live in `hyve/prompts/*.txt` as plain text with `{named}` slots, loaded and filled by `hyve/prompts.py`. Track-specific wording (architecture facts, tokenizer/decode docs) comes from the provider's `PromptMeta`, so the templates carry no model-specific text.

## Finalize modes

The default finalize stage produces a free-form natural-language role description per component. `--taxonomy` selects the 5-class functional taxonomy classification used for benchmark scoring.

## Output

Each run writes to `results/task_{id}/` (or `<output_dir>/task_{id}/`): a `.log` file and a JSON result named `task_{id}_{model_tag}[...].json` holding the task description, component role descriptions or classifications, the circuit summary, and per-component artifacts (observation/validation plans, code, and results).

## Configuration

API keys and other settings are read from a `.env` file at the repo root (loaded in `hyve/run.py`):

- `OPENAI_API_KEY` - OpenAI / GPT models (the default model is GPT).
- `ANTHROPIC_API_KEY` - Claude models.
- `GEMINI_API_KEY` - Gemini models.
- `HF_TOKEN` - gated Hugging Face weights (e.g. Llama-3).
- `HF_HOME` - relocates the Hugging Face download cache (default `~/.cache/huggingface`).

## Dependencies

Listed in `requirements.txt` (`torch`, `transformer_lens`, `huggingface_hub`, `numpy`, the `openai` / `anthropic` / `google-genai` SDKs, `langgraph`, `langchain-core`,
`python-dotenv`); Python 3.10+.

`requirements.txt` pins no torch build, so a plain install resolves to the default (CPU on most platforms). InterpBench models and GPT-2 run on CPU. Larger models (e.g. Llama-3-8B, bf16, ~16GB VRAM) need a CUDA build of torch and an `HF_TOKEN`. HyVE ships no launcher or scheduler integration; the GPU path is the same `python -m hyve.run --circuit ...` invocation under whatever GPU environment is provided.

## Citation

If you use this code, the benchmark, or the HyVE agent, please cite:

```bibtex
@inproceedings{khan-etal-2026-language,
    title = "Can Language Model Agents be Helpful Circuit Explainers in Mechanistic Interpretability?",
    author = "Khan, Ayan Antik  and
      Kohli, Harsh  and
      Yao, Yuekun  and
      Sun, Huan  and
      Yao, Ziyu",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.725/",
    doi = "10.18653/2026.findings-emnlp.725",
    pages = "15237--15261",
    ISBN = "979-8-89176-462-0"
}

```
