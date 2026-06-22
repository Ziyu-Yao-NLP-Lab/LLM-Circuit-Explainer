"""
Utility functions for the Observation stage of the circuit explanation pipeline.
These functions provide descriptive, non-interventional analyses of model components.

All functions operate on a pre-loaded HookedTransformer model and accept
tokenized inputs as torch.Tensor of shape [1, seq_len]. Each function returns
a dict containing the relevant data and metadata for analysis.
"""

import torch
import numpy as np
from typing import Optional
from transformer_lens import HookedTransformer

def get_attention_patterns(
    model: HookedTransformer,
    clean_tokens: torch.Tensor,
    layer: int,
    head: int,
    corr_tokens: Optional[torch.Tensor] = None,
) -> dict:
    """
    Returns the attention pattern for a given attention head on clean (and
    optionally corrupted) inputs. Also computes the difference if both are
    provided.

    Args:
        model: Pre-loaded HookedTransformer model.
        clean_tokens: Tokenized clean input, shape [1, seq_len].
        layer: Layer index (0-indexed) of the attention head.
        head: Head index (0-indexed) within the layer.
        corr_tokens: Optional tokenized corrupted input, same shape as clean_tokens. If provided, the difference (clean - corrupted) is also returned.

    Returns:
        A dict with keys:
            "clean": np.ndarray of shape [seq_len, seq_len]. Entry [i, j] is the attention weight from query position i to key position j.
            "corrupted": np.ndarray of shape [seq_len, seq_len], or None if corr_tokens was not provided.
            "difference": np.ndarray of shape [seq_len, seq_len] (clean - corrupted), or None if corr_tokens was not provided.
            "layer": int, the layer index.
            "head": int, the head index.
            "seq_len": int, the sequence length.

    Example:
        result = get_attention_patterns(model, clean_tokens, layer=1, head=2)
        # result["clean"][i][j] = attention weight from position i to position j
    """
    hook_name = f"blocks.{layer}.attn.hook_pattern"

    _, clean_cache = model.run_with_cache(
        clean_tokens, names_filter=lambda n: n == hook_name
    )
    clean_pattern = clean_cache[hook_name][0, head].cpu().numpy()  # [Q, K]

    corrupted_pattern = None
    difference = None

    if corr_tokens is not None:
        _, corr_cache = model.run_with_cache(
            corr_tokens, names_filter=lambda n: n == hook_name
        )
        corrupted_pattern = corr_cache[hook_name][0, head].cpu().numpy()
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
    token_inputs: list,
    layer: int,
) -> dict:
    """
    Profiles the MLP at a given layer across multiple tokenized input sequences to reveal what the component computes.

    Args:
        model: Pre-loaded HookedTransformer model.
        token_inputs: List of pre-tokenized tensors, each shape [1, seq_len].
        layer: Layer index (0-indexed) of the MLP to inspect.

    Returns:
        A dict with keys:
        "activation_norms":
            list of np.ndarray, one per input, shape [seq_len]. L2 norm of hook_post activations per position.    
        "top_neurons":
            list of lists, one per input. Each inner list has seq_len entries, each a list of (neuron_index, activation_value) tuples for the top-5 most active neurons at that position by absolute magnitude.
        "layer":
            int, the layer index.
    Example:
        inputs = tokenize([
            ['BOS', token_1, token_2, token_3, token_4],
            ...,
            ['BOS', token_1_alt, token_2_alt, token_3_alt, token_4_alt],
        ])
        result = get_mlp_activation_profile(model, inputs, layer=0)
    """
    hook_post = f"blocks.{layer}.mlp.hook_post"

    activation_norms = []
    top_neurons_all = []

    for x in token_inputs:
        _, cache = model.run_with_cache(
            x, names_filter=lambda n: n == hook_post
        )
        mlp_out = cache[hook_post][0].cpu()      # [seq_len, d_mlp]

        norms = mlp_out.norm(dim=-1).detach().numpy()
        acts_np = mlp_out.detach().numpy()

        top_neurons_per_pos = []
        for pos in range(acts_np.shape[0]):
            top_idx = np.argsort(np.abs(acts_np[pos]))[::-1][:5]
            top_neurons_per_pos.append([
                (int(idx), float(acts_np[pos, idx]))
                for idx in top_idx
            ])

        activation_norms.append(norms)
        top_neurons_all.append(top_neurons_per_pos)

    return {
        "activation_norms": activation_norms,
        "top_neurons": top_neurons_all,
        "layer": layer,
    }


def get_residual_transitions(
    model: HookedTransformer,
    token_inputs: list,
    layer: int,
) -> dict:
    """
    Returns projected residual stream transitions within a transformer block. Exposes what the attention and MLP sublayers each write to the residual stream, and the resulting residual stream after each sublayer, projected through W_U.

    Args:
        model: Pre-loaded HookedTransformer model.
        token_inputs: List of pre-tokenized tensors, each shape [1, seq_len].
        layer: Layer index (0-indexed) of the block to inspect.

    Returns:
        A dict with keys:

        "attention_contribution_projected":
            list of np.ndarray, one per input, shape [seq_len] (d_output=1)
            or [seq_len, d_output]. What the attention sublayer writes to the residual stream.

        "mlp_contribution_projected":
            list of np.ndarray, one per input, shape [seq_len] (d_output=1)
            or [seq_len, d_output]. What the MLP sublayer writes to the residual stream,
        
        "resid_mid_projected":
            list of np.ndarray, one per input, shape [seq_len] (d_output=1)
            or [seq_len, d_output]. Residual stream after attention, before MLP.

        "resid_post_projected":
            list of np.ndarray, one per input, shape [seq_len] (d_output=1)
            or [seq_len, d_output]. Residual stream after the full block.

        "layer":
            int, the layer index.

    Example:
        inputs = tokenize([
            ['BOS', token_1, token_2, token_3, token_4],
            ...,
            ['BOS', token_1_alt, token_2_alt, token_3_alt, token_4_alt],
        ])
        result = get_residual_transitions(model, inputs, layer=0)
        # result["mlp_contribution_projected"][0] = MLP write per position,
        #   first input
    """
    hook_pre = f"blocks.{layer}.hook_resid_pre"
    hook_mid = f"blocks.{layer}.hook_resid_mid"
    hook_post = f"blocks.{layer}.hook_resid_post"
    W_U = model.unembed.W_U  # [d_model, d_output]

    attn_contrib_projected = []
    mlp_contrib_projected = []
    resid_mid_projected = []
    resid_post_projected = []

    def _project(x: torch.Tensor):
        out = x @ W_U
        if out.shape[-1] == 1:
            return out[:, 0].detach().numpy()
        return out.detach().numpy()

    for x in token_inputs:
        _, cache = model.run_with_cache(
            x,
            names_filter=lambda n: n in (hook_pre, hook_mid, hook_post)
        )
        pre = cache[hook_pre][0].cpu()
        mid = cache[hook_mid][0].cpu()
        post = cache[hook_post][0].cpu()

        attn_contrib_projected.append(_project(mid - pre))
        mlp_contrib_projected.append(_project(post - mid))
        resid_mid_projected.append(_project(mid))
        resid_post_projected.append(_project(post))

    return {
        "attention_contribution_projected": attn_contrib_projected,
        "mlp_contribution_projected": mlp_contrib_projected,
        "resid_mid_projected": resid_mid_projected,
        "resid_post_projected": resid_post_projected,
        "layer": layer,
    }
