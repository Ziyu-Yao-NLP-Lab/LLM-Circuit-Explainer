"""
Causal intervention templates for hypothesis validation.

Three primitives: `ablate`, `activation_patch`, `interchange`, adapt
hook names, positions, and metric functions to the specific hypothesis being
tested. All operate on `torch.Tensor` of shape `[batch, seq]` produced by
`tokenize(prompts)` over raw prompt strings.

To get a `metric_fn(logits)` of the right shape, compare `decode(logits)` to
the target token ids or decoded answer strings for prompts chosen by the agent:
    metric_fn = lambda logits: (
        sum(p == a for p, a in zip(decode(logits), target_ids))
        / len(target_ids)
    )

Hook name quick reference (TransformerLens):
    Attention head output : blocks.{L}.attn.hook_result # [batch, seq, n_heads, d_model]
    Attention z (pre-W_O) : blocks.{L}.attn.hook_z # [batch, seq, n_heads, d_head]
    Attention pattern : blocks.{L}.attn.hook_pattern  # [batch, n_heads, seq_q, seq_k]
    MLP output : blocks.{L}.hook_mlp_out # [batch, seq, d_model]
    Residual post-block : blocks.{L}.hook_resid_post # [batch, seq, d_model]
"""

from typing import Callable, Optional

import torch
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
    """Single ablation experiment. Tests necessity. A strongly negative delta
    means the component is required.

    The caller supplies `hook_fn` to define the ablation strategy:
        - Zero ablation: `return torch.zeros_like(value)`
        - Mean ablation: `return value.mean(dim=0, keepdim=True).expand_as(value)`
        - Head-only zero: slice value[..., head_idx, :] and zero that slice

    Args:
        model: HookedTransformer.
        hook_name: TL hook point (use the bare hook, e.g. `"blocks.15.attn.hook_z"`,
                   not `"hook_z[3]"` - slice the head inside `hook_fn`).
        hook_fn: fn(value, hook) -> Tensor.
        tokens: [batch, seq].
        metric_fn: fn(logits) -> float.

    Returns:
        {"baseline": float, "ablated": float, "delta": ablated - baseline}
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
    """Single activation-patching experiment. Tests sufficiency. A
    `normalized_effect` near 1.0 means this component alone carries enough
    information to restore the clean behavior.

    Args:
        model: HookedTransformer.
        hook_name: TL hook point.
        clean_tokens: reference / correct input, [batch, seq].
        corrupted_tokens: counterfactual / broken input, same shape.
        metric_fn: fn(logits) -> float.
        patch_fn: optional fn(clean_cache, value, hook) -> Tensor. Patches a
                  subset (e.g. one head or one position). If None, the full
                  activation at `hook_name` is replaced.

    Returns:
        {"clean": float, "corrupted": float, "patched": float,
         "normalized_effect": (patched - corrupted) / (clean - corrupted)}
    """
    if clean_tokens.shape != corrupted_tokens.shape:
        raise ValueError(
            f"clean/corrupted shape mismatch: {tuple(clean_tokens.shape)} vs "
            f"{tuple(corrupted_tokens.shape)}"
        )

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
    """Interchange intervention between two inputs. Tests causal role.

    Args:
        model: HookedTransformer.
        hook_name: TL hook point.
        tokens_a, tokens_b: [batch, seq], equal shape.
        metric_fn_a, metric_fn_b: fn(logits) -> float. High = A-/B-type behavior.

    Returns:
        {"baseline_a": float, "baseline_b": float,
         "a_with_b": float, "b_with_a": float,
         "causal_effect": mean drop in the two metrics after the swap}
    """
    if tokens_a.shape != tokens_b.shape:
        raise ValueError(
            f"tokens_a/tokens_b shape mismatch: {tuple(tokens_a.shape)} vs "
            f"{tuple(tokens_b.shape)}"
        )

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
