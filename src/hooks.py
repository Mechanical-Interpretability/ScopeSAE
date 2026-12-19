"""
Activation writeback for fixed-layer, routed and per-token SAEs.
"""

from __future__ import annotations

import argparse
from typing import List, Sequence, Union

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from .model import RouteSAE
from .utils import pre_process


class TokenLayerInterventionHook:
    """
    Replace (or zero) layer outputs at token positions selected by layer map.

    Args:
        layer_hidden_index: target hidden-state index in outputs.hidden_states
        selected_hidden_index: [B, S] selected hidden-state index per token
        replacement: [B, S, H] replacement residual stream values
        is_zero: if True, zero out selected positions instead of replacement
    """

    def __init__(
        self,
        layer_hidden_index: int,
        selected_hidden_index: torch.Tensor,
        replacement: torch.Tensor,
        is_zero: bool = False,
    ) -> None:
        self.layer_hidden_index = layer_hidden_index
        self.selected_hidden_index = selected_hidden_index
        self.replacement = replacement
        self.is_zero = is_zero

    def __call__(self, _module: nn.Module, _inputs, outputs):
        layer_mask = self.selected_hidden_index == self.layer_hidden_index
        if not layer_mask.any():
            return outputs

        if isinstance(outputs, tuple):
            outputs_list = list(outputs)
            output_tensor = outputs_list[0]
        else:
            outputs_list = None
            output_tensor = outputs

        if output_tensor.dim() != 3:
            return outputs
        if output_tensor.shape[:2] != layer_mask.shape:
            return outputs

        expanded_mask = layer_mask.unsqueeze(-1).expand_as(output_tensor)
        if self.is_zero:
            patched = torch.where(expanded_mask, torch.zeros_like(output_tensor), output_tensor)
        else:
            # torch.where is differentiable → gradients flow to self.replacement (decoder)
            patched = torch.where(expanded_mask, self.replacement, output_tensor)

        if outputs_list is not None:
            outputs_list[0] = patched
            return tuple(outputs_list)
        return patched


def register_token_layer_hooks(
    language_model: nn.Module,
    selected_hidden_index: torch.Tensor,
    replacement: torch.Tensor,
    candidate_hidden_indices: Sequence[int],
    is_zero: bool = False,
) -> List[RemovableHandle]:
    """
    Register hooks on all candidate layers that are selected in current batch.
    """
    handles: List[RemovableHandle] = []
    try:
        for hidden_idx in candidate_hidden_indices:
            if hidden_idx < 1:
                continue
            if not (selected_hidden_index == hidden_idx).any():
                continue

            model_layer_idx = hidden_idx - 1
            layer_module = language_model.get_submodule(f"model.layers.{model_layer_idx}")
            hook = TokenLayerInterventionHook(
                layer_hidden_index=hidden_idx,
                selected_hidden_index=selected_hidden_index,
                replacement=replacement,
                is_zero=is_zero,
            )
            handles.append(layer_module.register_forward_hook(hook))
        return handles
    except Exception:
        remove_handles(handles)
        raise


def remove_handles(handles: Sequence[RemovableHandle]) -> None:
    """Safely remove a list of hook handles."""
    for handle in handles:
        handle.remove()


# Fixed-layer and routed writeback adapted from RouteSAE Contributors (MIT).
def hook_SAE(
    cfg: argparse.Namespace, model: nn.Module, hooked_module: nn.Module, is_zero: bool = False
) -> List[RemovableHandle]:
    def hook(module: nn.Module, _, outputs):
        # Handle both single tensor and tuple outputs
        if isinstance(outputs, tuple):
            unpack_outputs = list(outputs)
        else:
            unpack_outputs = [outputs]

        if is_zero:
            unpack_outputs[0] = torch.zeros_like(unpack_outputs[0])
        else:
            # Normalize, encode, intervene, decode, denormalize
            x, mu, std = pre_process(unpack_outputs[0].float())
            latents = model.encode(x, cfg.infer_k, cfg.theta)

            x_hat = model.decode(latents)
            unpack_outputs[0] = (x_hat * std + mu).to(unpack_outputs[0].dtype)

        return tuple(unpack_outputs) if isinstance(outputs, tuple) else unpack_outputs[0]

    return [hooked_module.register_forward_hook(hook)]


class RouteHook:
    """Forward hook for layer-specific RouteSAE interventions."""

    def __init__(
        self,
        cfg: argparse.Namespace,
        layer_idx: int,
        model: RouteSAE,
        batch_layer_weights: torch.Tensor,
        is_zero: bool = False,
    ) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.model = model
        self.batch_layer_weights = batch_layer_weights
        self.is_zero = is_zero

    def __call__(
        self, module: nn.Module, inputs: tuple, outputs: Union[torch.Tensor, tuple]
    ) -> Union[torch.Tensor, tuple]:
        """Apply SAE intervention to specified layer positions."""
        # Extract layer mask
        layer_mask = self.batch_layer_weights[
            :, :, self.layer_idx - self.model.start_layer + 1
        ].bool()

        if not layer_mask.any():
            return outputs

        # Unpack outputs
        if isinstance(outputs, tuple):
            outputs = list(outputs)
            output_tensor = outputs[0]
        else:
            output_tensor = outputs

        if output_tensor.shape[1] != layer_mask.shape[1]:
            return outputs

        if self.is_zero:
            # Zero out masked positions
            replace_mask = layer_mask.unsqueeze(-1).expand_as(output_tensor)
            output_tensor = output_tensor.clone()
            output_tensor[replace_mask] = 0
        else:
            # SAE intervention
            x, mu, std = pre_process(output_tensor.float())
            latents = self.model.sae.encode(x, self.cfg.infer_k, self.cfg.theta)

            x_hat = self.model.sae.decode(latents)
            reconstruct = x_hat * std + mu

            # Replace masked positions with reconstructions
            replace_mask = layer_mask.unsqueeze(-1).expand_as(reconstruct)
            output_tensor = output_tensor.clone()
            output_tensor[replace_mask] = reconstruct[replace_mask].to(output_tensor.dtype)

        # IMPORTANT: when module output is a tuple, write back modified tensor.
        if isinstance(outputs, list):
            outputs[0] = output_tensor
            return tuple(outputs)
        return output_tensor


def hook_RouteSAE(
    cfg: argparse.Namespace,
    model: RouteSAE,
    language_model: nn.Module,
    batch_layer_weights: torch.Tensor,
    is_zero: bool = False,
) -> List[RemovableHandle]:
    handles = []
    num_layers = batch_layer_weights.size(-1)

    try:
        for layer_idx in range(model.start_layer - 1, num_layers + model.start_layer - 1):
            # Only register hook if this layer has any interventions
            if batch_layer_weights[:, :, layer_idx - model.start_layer + 1].any():
                layer_name = f"model.layers.{layer_idx}"
                try:
                    module = language_model.get_submodule(layer_name)
                except AttributeError:
                    raise ValueError(f"Submodule {layer_name} not found in language_model")

                hook_fn = RouteHook(
                    cfg=cfg,
                    layer_idx=layer_idx,
                    model=model,
                    batch_layer_weights=batch_layer_weights,
                    is_zero=is_zero,
                )
                handles.append(module.register_forward_hook(hook_fn))
        return handles
    except Exception:
        remove_handles(handles)
        raise
