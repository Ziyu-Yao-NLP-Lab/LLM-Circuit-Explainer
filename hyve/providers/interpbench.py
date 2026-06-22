from __future__ import annotations

import csv
import json
import pickle
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformer_lens import HookedTransformer, HookedTransformerConfig

from hyve.providers.base import CircuitSpec, ModelBundle, PromptMeta
from hyve.sandbox_codes.interpbench import observation_tools as obs
from hyve.sandbox_codes.interpbench import validation_tools as val

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CASE_DATA_DIR = REPO_ROOT / "case_data"
METADATA_CSV = CASE_DATA_DIR / "benchmark_cases_metadata.csv"
HF_CACHE_DIR = REPO_ROOT / "hf_cache"
HF_REPO = "cybershiptrooper/InterpBench"
DATASET_REPO = "Antik/AgenticInterpBench"
SANDBOX_CODES_DIR = Path(__file__).resolve().parent.parent / "sandbox_codes" / "interpbench"


# Gold annotations come from the dataset on the Hub; encoder data and the cfg
# metadata csv stay local in case_data/.
@lru_cache(maxsize=None)
def _annotation_dir() -> Path:
    root = snapshot_download(DATASET_REPO, repo_type="dataset", cache_dir=str(HF_CACHE_DIR))
    return Path(root) / "annotations"


def list_case_ids() -> list:
    ids = []
    for p in _annotation_dir().glob("case_*.json"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            pass
    return sorted(ids)


@lru_cache(maxsize=None)
def _load_encoder_data(case_id: int) -> dict:
    path = CASE_DATA_DIR / str(case_id) / "encoder_data.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(case_id: int, device: str = "cpu") -> HookedTransformer:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    case_name = str(case_id)

    model_file = hf_hub_download(
        HF_REPO, subfolder=case_name, filename="ll_model.pth",
        cache_dir=str(HF_CACHE_DIR), force_download=False,
    )
    cfg_file = hf_hub_download(
        HF_REPO, subfolder=case_name, filename="ll_model_cfg.pkl",
        cache_dir=str(HF_CACHE_DIR), force_download=False,
    )

    with open(cfg_file, "rb") as f:
        cfg_dict = pickle.load(f)
    if isinstance(cfg_dict, dict):
        cfg = HookedTransformerConfig.from_dict(cfg_dict)
    else:
        assert isinstance(cfg_dict, HookedTransformerConfig)
        cfg = cfg_dict
    cfg.device = device

    model = HookedTransformer(cfg)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()
    model.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model


def make_tokenizer(case_id: int):
    encoding_map = _load_encoder_data(case_id)["input_encoding_map"]

    def _encode_one(seq):
        ids = []
        for tok in seq:
            key = str(tok)
            if key not in encoding_map:
                raise KeyError(f"Token {tok!r} not in input_encoding_map for case {case_id}")
            ids.append(encoding_map[key])
        return ids

    def tokenize(sequences):
        return torch.tensor([_encode_one(seq) for seq in sequences])

    return tokenize


def make_decoder(case_id: int, skip_bos: bool = True):
    data = _load_encoder_data(case_id)
    is_categorical = bool(data["is_categorical"])
    bos_token = data["bos_token"]
    decoding_map = data.get("output_decoding_map")

    def _decode_seq(ids_or_vals):
        if is_categorical:
            return [decoding_map[str(int(i))] for i in ids_or_vals]
        return list(ids_or_vals)

    def _decode_one(logits: torch.Tensor) -> list:
        if is_categorical:
            reduced = logits.argmax(dim=-1)
        else:
            reduced = logits.squeeze(dim=-1)
        reduced = reduced[:, 1:]
        seq = _decode_seq(reduced[0].tolist())
        if not skip_bos:
            seq = [bos_token] + seq
        return seq

    def decode(logits: torch.Tensor) -> list:
        if logits.dim() == 2:
            logits = logits.unsqueeze(0)
        if logits.shape[0] > 1:
            return [_decode_one(logits[i:i + 1]) for i in range(logits.shape[0])]
        return _decode_one(logits)

    return decode


def _load_model_cfg_from_csv(case_id: int) -> dict:
    target = str(case_id)
    with open(METADATA_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("case_id") == target:
                return {
                    "n_layers": int(row["transformer_cfg.n_layers"]),
                    "n_heads": int(row["transformer_cfg.n_heads"]),
                    "d_model": int(row["transformer_cfg.d_model"]),
                    "d_mlp": int(row["transformer_cfg.d_mlp"]),
                }
    raise KeyError(f"case_id {case_id} not found in {METADATA_CSV}")


def _load_case_metadata(case_id: int) -> dict:
    annotation_path = _annotation_dir() / f"case_{case_id}.json"
    with open(annotation_path, encoding="utf-8") as f:
        json_file = json.load(f)

    task = json_file["task"]
    examples = [
        {"input": str(ex["input"]), "output": str(ex["output"])}
        for ex in task["examples"]
    ]
    all_components = [comp["id"] for comp in json_file["components"]]

    return {
        "task_description": task["summary"],
        "examples": examples,
        "is_categorical": task["is_categorical"],
        "all_components": all_components,
        "model_cfg": _load_model_cfg_from_csv(case_id),
    }


def _arch_facts(cfg: dict) -> str:
    return (
        f"A small decoder-only transformer with {cfg['n_layers']} layers, "
        f"{cfg['n_heads']} attention heads per layer, and an MLP sublayer in each block."
    )


class InterpBenchProvider:
    provider_name = "interpbench"
    sandbox_codes_dir = SANDBOX_CODES_DIR
    sandbox_tools = {
        "get_attention_patterns": obs.get_attention_patterns,
        "get_mlp_activation_profile": obs.get_mlp_activation_profile,
        "get_residual_transitions": obs.get_residual_transitions,
        "ablate": val.ablate,
        "activation_patch": val.activation_patch,
        "interchange": val.interchange,
    }

    def __init__(self, case_id: int):
        self.case_id = case_id
        meta = _load_case_metadata(case_id)
        self.task_description = meta["task_description"]
        self.examples = meta["examples"]
        self.is_categorical = meta["is_categorical"]
        self.all_components = meta["all_components"]
        self.model_cfg = meta["model_cfg"]

        self.spec = CircuitSpec(
            task_id=str(case_id),
            task_description=self.task_description,
            examples=self.examples,
            components=[{"id": c} for c in self.all_components],
            model_ref=str(case_id),
            provider=self.provider_name,
        )
        self.prompt_meta = PromptMeta(
            arch_facts=_arch_facts(self.model_cfg),
            tokenizer_doc=(
                "`tokenize(sequences)`: takes a **list of token lists** (each starting "
                "with `'BOS'`, using tokens from the task vocabulary shown in the system "
                "prompt) and returns a single `[batch, seq_len]` tensor"
            ),
            decode_doc=(
                "`decode(logits)`: converts model output logits to task-semantic values "
                'in the same format as the "output" field in the task examples; BOS '
                "position (index 0) excluded by default. For single-sequence logits "
                "`[1, seq, d_vocab]` returns a flat list; for batched logits "
                "`[batch, seq, d_vocab]` returns a list of lists, one per sequence"
            ),
            metric_doc=(
                "`metric_fn` signature: `fn(logits: Tensor) -> float`. Evaluate all "
                "output-bearing positions; exclude BOS (position 0). Use `decode()` "
                "inside `metric_fn` to convert logits to task values."
            ),
            agentic_notes="",
            is_categorical=self.is_categorical,
        )

    def load_model_bundle(self) -> ModelBundle:
        model = load_model(self.case_id)
        return ModelBundle(model, make_tokenizer(self.case_id), make_decoder(self.case_id))
