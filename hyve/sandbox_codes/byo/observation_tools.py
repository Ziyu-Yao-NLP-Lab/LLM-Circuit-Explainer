from typing import Optional

import numpy as np
import torch
from transformer_lens import HookedTransformer


def get_attention_patterns(
    model: HookedTransformer,
    clean_tokens: torch.Tensor,
    layer: int,
    head: int,
    corr_tokens: Optional[torch.Tensor] = None,
) -> dict:
    """Attention pattern of one head on the (single) clean input, and
    optionally the same on a corrupted input plus their difference.

    Args:
        model: pre-loaded HookedTransformer.
        clean_tokens: shape `[1, seq]` (one prompt at a time).
        layer: 0-indexed block.
        head: 0-indexed head within the block.
        corr_tokens: optional same-shape corrupted input.

    Returns:
        {
          "clean":     [seq, seq] np.ndarray (attn from query i to key j),
          "corrupted":  [seq, seq] or None,
          "difference": clean - corrupted, or None,
          "layer": int, "head": int, "seq_len": int,
        }
    """
    hook_name = f"blocks.{layer}.attn.hook_pattern"

    _, clean_cache = model.run_with_cache(
        clean_tokens, names_filter=lambda n: n == hook_name
    )
    clean_pattern = clean_cache[hook_name][0, head].float().cpu().numpy()

    corrupted_pattern = None
    difference = None
    if corr_tokens is not None:
        _, corr_cache = model.run_with_cache(
            corr_tokens, names_filter=lambda n: n == hook_name
        )
        corrupted_pattern = corr_cache[hook_name][0, head].float().cpu().numpy()
        difference = clean_pattern - corrupted_pattern

    return {
        "clean": clean_pattern,
        "corrupted": corrupted_pattern,
        "difference": difference,
        "layer": layer,
        "head": head,
        "seq_len": clean_pattern.shape[0],
    }


def get_mlp_activation_profile(
    model: HookedTransformer,
    tokens: torch.Tensor,
    layer: int,
    hook: str = "hook_mlp_out",
) -> dict:
    """Profile the MLP at `layer` over a batch of prompts.

    By default operates on `blocks.{L}.hook_mlp_out`, the block-level MLP
    output written to the residual stream. Set `hook="mlp.hook_post"` for the
    finer per-neuron post-nonlinearity surface.

    Args:
        model: pre-loaded HookedTransformer.
        tokens: shape `[batch, seq]`.
        layer: 0-indexed block.
        hook: one of `"hook_mlp_out"` (default) or `"mlp.hook_post"`.

    Returns:
        {
          "hook": full TL hook name,
          "layer": int,
          "activation_norms": [batch, seq] np.ndarray (L2 norm per position),
          "top_neurons": list[batch] of list[seq] of [(neuron_idx, value), ...]
                         (top-5 by absolute magnitude; only meaningful for
                         `mlp.hook_post`; for `hook_mlp_out` these index
                         d_model channels of the block output and are usually
                         not a clean "neuron").
          "final_pos_norms": [batch] np.ndarray (L2 norm at the last token position).
        }
    """
    if hook not in ("hook_mlp_out", "mlp.hook_post"):
        raise ValueError(f"hook must be 'hook_mlp_out' or 'mlp.hook_post', got {hook!r}")
    full_hook = f"blocks.{layer}.{hook}"

    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n == full_hook)
    acts = cache[full_hook].float().cpu() # [batch, seq, d]

    norms = acts.norm(dim=-1).numpy() # [batch, seq]
    final_norms = norms[:, -1] # [batch]
    acts_np = acts.numpy()

    top_neurons_all = []
    for b in range(acts_np.shape[0]):
        per_pos = []
        for pos in range(acts_np.shape[1]):
            top_idx = np.argsort(np.abs(acts_np[b, pos]))[::-1][:5]
            per_pos.append([(int(i), float(acts_np[b, pos, i])) for i in top_idx])
        top_neurons_all.append(per_pos)

    return {
        "hook": full_hook,
        "layer": layer,
        "activation_norms": norms,
        "final_pos_norms": final_norms,
        "top_neurons": top_neurons_all,
    }


def get_residual_transitions(
    model: HookedTransformer,
    tokens: torch.Tensor,
    layer: int,
    top_k: int = 10,
) -> dict:
    """Logit-lens view of what attention and MLP write into the residual stream
    at block `layer`, for each input.
    Args:
        model: pre-loaded HookedTransformer.
        tokens: shape `[batch, seq]`.
        layer: 0-indexed block.
        top_k: number of top tokens per position (default 10).

    Returns:
        For each of the four surfaces (`attention_contribution`,
        `mlp_contribution`, `resid_mid`, `resid_post`), a list of length
        `batch`, each entry a list of length `seq`, each entry:
            {"ids": [k ints], "tokens": [k strings], "logits": [k floats]}
        Plus `"layer": int`.
    """
    hook_pre = f"blocks.{layer}.hook_resid_pre"
    hook_mid = f"blocks.{layer}.hook_resid_mid"
    hook_post = f"blocks.{layer}.hook_resid_post"

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: n in (hook_pre, hook_mid, hook_post),
        )
        pre = cache[hook_pre]
        mid = cache[hook_mid]
        post = cache[hook_post]

        attn_contrib = mid - pre
        mlp_contrib = post - mid

    def _lens(vec: torch.Tensor) -> list[list[dict]]:
        with torch.no_grad():
            normalized = model.ln_final(vec)
            logits = normalized @ model.W_U
            top = torch.topk(logits, k=top_k, dim=-1)
            top_ids = top.indices.cpu().tolist()
            top_logits = top.values.float().cpu().tolist()
        out = []
        for b in range(len(top_ids)):
            per_pos = []
            for pos in range(len(top_ids[b])):
                ids = top_ids[b][pos]
                per_pos.append({
                    "ids": ids,
                    "tokens": [model.tokenizer.decode([i]) for i in ids],
                    "logits": top_logits[b][pos],
                })
            out.append(per_pos)
        return out

    return {
        "layer": layer,
        "top_k": top_k,
        "attention_contribution": _lens(attn_contrib),
        "mlp_contribution": _lens(mlp_contrib),
        "resid_mid": _lens(mid),
        "resid_post": _lens(post),
    }
