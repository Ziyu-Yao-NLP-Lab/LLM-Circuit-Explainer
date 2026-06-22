"""
Causal intervention templates for hypothesis validation.

Hook name quick reference (TransformerLens):
    Attention head output : blocks.{layer}.attn.hook_result # (batch, seq, n_heads, d_model)
    Attention pattern : blocks.{layer}.attn.hook_pattern # (batch, n_heads, seq_q, seq_k)
    MLP output : blocks.{layer}.hook_mlp_out # (batch, seq, d_model)
    Residual post-block : blocks.{layer}.hook_resid_post # (batch, seq, d_model)

metric_fn signature: fn(model_output: Tensor) -> float
    Evaluate all output-bearing positions. Exclude BOS (position 0).
    Use the pre-loaded `decode` to convert model output to task values.
"""

import torch
import torch.nn.functional as F
from typing import Callable, Optional
from transformer_lens import HookedTransformer, ActivationCache

MetricFn = Callable[[torch.Tensor], float]
HookFn = Callable[[torch.Tensor, object], torch.Tensor]
PatchFn = Callable[[ActivationCache, torch.Tensor, object], torch.Tensor]

def ablate(
    model: HookedTransformer,
    hook_name: str,
    hook_fn: HookFn,
    tokens: torch.Tensor,
    metric_fn: MetricFn,
) -> dict:
    """
    Run a single ablation experiment.

    The caller supplies hook_fn to define the ablation strategy.
    Common patterns:
        - Zero ablation: return torch.zeros_like(value)
        - Mean ablation: return value.mean(dim=..., keepdim=True).expand_as(value)
        - Head-specific ablation: modify only one head slice and return the tensor

    Args:
        model: HookedTransformer instance.
        hook_name: TransformerLens hook point to intervene on.
        hook_fn: fn(value, hook) -> Tensor. Defines the ablation.
        tokens: Input token tensor, shape (batch, seq).
        metric_fn: fn(model_output) -> float. Evaluate all output-bearing positions.

    Returns:
        {
            "baseline": metric on clean run,
            "ablated": metric after ablation,
            "delta": ablated - baseline,
        }
    """
    with torch.no_grad():
        baseline_out = model(tokens)
        ablated_out = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, hook_fn)])

    baseline = metric_fn(baseline_out)
    ablated = metric_fn(ablated_out)
    return {"baseline": baseline, "ablated": ablated, "delta": ablated - baseline}


def activation_patch(
    model: HookedTransformer,
    hook_name: str,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    metric_fn: MetricFn,
    patch_fn: Optional[PatchFn] = None,
) -> dict:
    """
    Run a single activation patching experiment.

    Args:
        model: HookedTransformer instance.
        hook_name: Hook point to patch.
        clean_tokens: Tokens for the reference / correct input.
        corrupted_tokens: Tokens for the counterfactual / broken input.
        metric_fn: fn(model_output) -> float. Evaluate all output-bearing positions.
        patch_fn: Optional fn(clean_cache, value, hook) -> Tensor. Use this to patch only a subset (e.g. one head or one position). If None, the full activation at hook_name is replaced.

    Returns:
        {
            "clean": metric on clean run,
            "corrupted": metric on corrupted run,
            "patched": metric after patching,
            "normalized_effect": (float) (patched - corrupted) / (clean - corrupted)
        }
    """
    with torch.no_grad():
        clean_out, clean_cache = model.run_with_cache(clean_tokens)
        corrupted_out = model(corrupted_tokens)

    if patch_fn is None:
        clean_act = clean_cache[hook_name]
        def hook_fn(value, hook):
            return clean_act.to(value.device)
    else:
        def hook_fn(value, hook):
            return patch_fn(clean_cache, value, hook)

    with torch.no_grad():
        patched_out = model.run_with_hooks(
            corrupted_tokens, fwd_hooks=[(hook_name, hook_fn)]
        )

    clean_m = metric_fn(clean_out)
    corrupted_m = metric_fn(corrupted_out)
    patched_m = metric_fn(patched_out)
    denom = clean_m - corrupted_m
    normalized = (patched_m - corrupted_m) / denom if abs(denom) > 1e-8 else 0.0

    return {
        "clean": clean_m,
        "corrupted": corrupted_m,
        "patched": patched_m,
        "normalized_effect": normalized,
    }


def interchange(
    model: HookedTransformer,
    hook_name: str,
    tokens_a: torch.Tensor,
    tokens_b: torch.Tensor,
    metric_fn_a: MetricFn,
    metric_fn_b: MetricFn,
) -> dict:
    """
    Run an interchange intervention between two inputs.

    Args:
        model: HookedTransformer instance.
        hook_name: Hook point to interchange.
        tokens_a: Input tokens for condition A.
        tokens_b: Input tokens for condition B.
        metric_fn_a: fn(logits) -> float. High = A-type behavior.
        metric_fn_b: fn(logits) -> float. High = B-type behavior.

    Returns:
        {
            "baseline_a": metric_a on clean run A,
            "baseline_b": metric_b on clean run B,
            "a_with_b": metric_a on run A with B's activation injected,
            "b_with_a": metric_b on run B with A's activation injected,
            "causal_effect": mean drop in the two metrics after the swap,
        }
    """
    with torch.no_grad():
        out_a, cache_a = model.run_with_cache(tokens_a) 
        out_b, cache_b = model.run_with_cache(tokens_b)

    act_a = cache_a[hook_name]
    act_b = cache_b[hook_name]

    def inject_b(value, hook):
        return act_b.to(value.device)

    def inject_a(value, hook):
        return act_a.to(value.device)

    with torch.no_grad():
        a_with_b_out = model.run_with_hooks(tokens_a, fwd_hooks=[(hook_name, inject_b)])
        b_with_a_out = model.run_with_hooks(tokens_b, fwd_hooks=[(hook_name, inject_a)])

    base_a = metric_fn_a(out_a)
    base_b = metric_fn_b(out_b)
    a_after = metric_fn_a(a_with_b_out)
    b_after = metric_fn_b(b_with_a_out)

    return {
        "baseline_a": base_a,
        "baseline_b": base_b,
        "a_with_b": a_after,
        "b_with_a": b_after,
        "causal_effect": ((base_a - a_after) + (base_b - b_after)) / 2.0,
    }