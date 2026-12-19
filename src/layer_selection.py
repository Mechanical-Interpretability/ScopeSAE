"""
Select a layer for each token using gradient attribution.

Gradient attribution scores the residual stream by its dot product with the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class LayerSelectionOutput:
    """
    Unified output object for all selection methods.

    Shapes:
        candidate_activations: [B, S, L, H]
        layer_scores_raw: [B, S, L]
        layer_scores_aggregated: [B, S, L]
        layer_scores_normalized: [B, S, L]
        selected_layer_local: [B, S]  (index in candidate list)
        selected_hidden_index: [B, S] (index in outputs.hidden_states)
        target_mask: [B, S]           (positions used by selector objective)
        clean_logits: [B, S, V]
    """

    candidate_hidden_indices: List[int]
    candidate_activations: torch.Tensor
    layer_scores_raw: torch.Tensor
    layer_scores_aggregated: torch.Tensor
    layer_scores_normalized: torch.Tensor
    selected_layer_local: torch.Tensor
    selected_hidden_index: torch.Tensor
    target_mask: torch.Tensor
    clean_logits: torch.Tensor


def gather_selected_activations(
    candidate_activations: torch.Tensor,
    selected_layer_local: torch.Tensor,
) -> torch.Tensor:
    """
    Gather per-token selected layer activations.

    Args:
        candidate_activations: [B, S, L, H]
        selected_layer_local: [B, S]

    Returns:
        selected_activations: [B, S, H]
    """
    if candidate_activations.dim() != 4:
        raise ValueError("candidate_activations must be 4D [B, S, L, H].")
    if selected_layer_local.dim() != 2:
        raise ValueError("selected_layer_local must be 2D [B, S].")
    if candidate_activations.shape[:2] != selected_layer_local.shape:
        raise ValueError("Batch/sequence dims mismatch between activations and selected indices.")

    hidden_size = candidate_activations.size(-1)
    gather_idx = selected_layer_local.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, hidden_size)
    return torch.gather(candidate_activations, 2, gather_idx).squeeze(2)


def _compute_token_log_probs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Compute next-token log probabilities for each position.

    Returns:
        token_log_probs: [B, S-1], where position t scores P(x[t+1] | x[:t])
    """
    if logits.dim() != 3:
        raise ValueError("logits must be [B, S, V].")
    if input_ids.dim() != 2:
        raise ValueError("input_ids must be [B, S].")
    if logits.size(0) != input_ids.size(0) or logits.size(1) != input_ids.size(1):
        raise ValueError("logits/input_ids shape mismatch.")

    log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    labels = input_ids[:, 1:].unsqueeze(-1)
    return log_probs.gather(dim=-1, index=labels).squeeze(-1)


def _build_target_mask(
    attention_mask: torch.Tensor,
    selection_target: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build token masks for selection objective.

    Returns:
        pred_mask: [B, S-1] mask on next-token prediction positions
        full_mask: [B, S] mask aligned to hidden-state sequence positions
    """
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be [B, S].")

    # A prediction at position t is valid iff both token t and label token t+1 exist.
    pred_mask = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
    full_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
    full_mask[:, :-1] = pred_mask
    return pred_mask, full_mask


def _normalize_layer_scores(scores: torch.Tensor, method: str) -> torch.Tensor:
    """
    Normalize scores over layer dimension.

    Args:
        scores: [B, S, L]
        method: none|max|zscore
    """
    if method == "none":
        return scores
    if method == "max":
        # Use absolute max for numerical stability when scores are signed.
        denom = scores.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        return scores / denom
    if method == "zscore":
        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-8)
        return (scores - mean) / std
    raise ValueError(f"Unsupported normalization method: {method}")


def _aggregate_by_granularity(scores, mask_full, granularity):
    if granularity != "token":
        raise ValueError("Only token-level selection is supported.")
    return scores


class BaseLayerSelector(nn.Module):
    """Base class for interpretable layer selectors."""

    def __init__(
        self,
        language_model: nn.Module,
        candidate_hidden_indices: Sequence[int],
        selection_norm: str = "none",
        selection_granularity: str = "token",
        selection_target: str = "all",
        selection_topk: int = 1,
        selection_stability_method: str = "none",
        selection_lcb_beta: float = 0.99,
        selection_lcb_lambda: float = 1.0,
        selection_lcb_warmup_steps: int = 100,
        selection_lcb_score_source: str = "aggregated",
    ) -> None:
        super().__init__()
        if not candidate_hidden_indices:
            raise ValueError("candidate_hidden_indices cannot be empty.")
        self.language_model = language_model
        self.candidate_hidden_indices = list(candidate_hidden_indices)
        self.selection_norm = selection_norm
        self.selection_granularity = selection_granularity
        self.selection_target = selection_target

        # LCB stability parameters
        self.selection_topk = selection_topk
        self.selection_stability_method = selection_stability_method
        self.selection_lcb_beta = selection_lcb_beta
        self.selection_lcb_lambda = selection_lcb_lambda
        self.selection_lcb_warmup_steps = selection_lcb_warmup_steps
        self.selection_lcb_score_source = selection_lcb_score_source

        # LCB statistics state (persistent across batches)
        self.lcb_step_count = 0
        n_layers = len(candidate_hidden_indices)
        self.register_buffer("lcb_ema_mean", torch.zeros(n_layers, dtype=torch.float32))
        self.register_buffer("lcb_ema_second_moment", torch.zeros(n_layers, dtype=torch.float32))

    def select(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> LayerSelectionOutput:
        raise NotImplementedError

    def _finalize_selection(
        self,
        candidate_activations: torch.Tensor,
        layer_scores_raw: torch.Tensor,
        clean_logits: torch.Tensor,
        attention_mask: torch.Tensor,
        target_mask_full: torch.Tensor,
    ) -> LayerSelectionOutput:
        """
        Apply aggregation/normalization/stability selection to produce final selection map.
        """
        scores_aggregated = _aggregate_by_granularity(
            layer_scores_raw,
            target_mask_full,
            self.selection_granularity,
        )
        scores_normalized = _normalize_layer_scores(scores_aggregated, self.selection_norm)

        # Update LCB statistics if in training mode and stability method is LCB
        if self.training and self.selection_stability_method == "lcb":
            self._update_lcb_statistics(
                layer_scores_raw=layer_scores_raw,
                layer_scores_aggregated=scores_aggregated,
                layer_scores_normalized=scores_normalized,
                target_mask_full=target_mask_full,
            )

        # Select layer using top-k + stability method
        selected_local = self._select_with_topk_and_stability(
            scores_normalized=scores_normalized,
            attention_mask=attention_mask,
        )

        hidden_index_table = torch.tensor(
            self.candidate_hidden_indices,
            device=selected_local.device,
            dtype=torch.long,
        )
        selected_hidden = hidden_index_table[selected_local]

        # For padded positions, force deterministic first-layer fallback.
        attn_bool = attention_mask > 0
        if not attn_bool.all():
            selected_local = selected_local.clone()
            selected_hidden = selected_hidden.clone()
            selected_local[~attn_bool] = 0
            selected_hidden[~attn_bool] = self.candidate_hidden_indices[0]

        return LayerSelectionOutput(
            candidate_hidden_indices=self.candidate_hidden_indices,
            candidate_activations=candidate_activations.detach(),
            layer_scores_raw=layer_scores_raw.detach(),
            layer_scores_aggregated=scores_aggregated.detach(),
            layer_scores_normalized=scores_normalized.detach(),
            selected_layer_local=selected_local.detach(),
            selected_hidden_index=selected_hidden.detach(),
            target_mask=target_mask_full.detach(),
            clean_logits=clean_logits.detach(),
        )

    def _update_lcb_statistics(
        self,
        layer_scores_raw: torch.Tensor,
        layer_scores_aggregated: torch.Tensor,
        layer_scores_normalized: torch.Tensor,
        target_mask_full: torch.Tensor,
    ) -> None:
        """
        Update EMA statistics (mean, second_moment) for LCB calculation.

        Args:
            layer_scores_raw: [B, S, L]
            layer_scores_aggregated: [B, S, L]
            layer_scores_normalized: [B, S, L]
            target_mask_full: [B, S] bool mask
        """
        # Select score source for EMA updates
        if self.selection_lcb_score_source == "raw":
            scores = layer_scores_raw
        elif self.selection_lcb_score_source == "aggregated":
            scores = layer_scores_aggregated
        elif self.selection_lcb_score_source == "normalized":
            scores = layer_scores_normalized
        else:
            scores = layer_scores_aggregated  # fallback

        # Compute mask-aware mean per layer: [L]
        # IMPORTANT: detach scores to prevent computation graph accumulation across steps
        scores = scores.detach()
        mask_float = target_mask_full.float().unsqueeze(-1)  # [B, S, 1]
        denom = mask_float.sum().clamp_min(1.0)
        batch_layer_mean = (scores * mask_float).sum(dim=(0, 1)) / denom  # [L]

        # Update EMA for mean
        beta = self.selection_lcb_beta
        self.lcb_ema_mean = beta * self.lcb_ema_mean + (1 - beta) * batch_layer_mean

        # Update EMA for second moment
        batch_layer_second = ((scores**2) * mask_float).sum(dim=(0, 1)) / denom  # [L]
        self.lcb_ema_second_moment = (
            beta * self.lcb_ema_second_moment + (1 - beta) * batch_layer_second
        )

        self.lcb_step_count += 1

    def _select_with_topk_and_stability(
        self,
        scores_normalized: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Select layer using top-k candidates + stability method.

        Args:
            scores_normalized: [B, S, L]
            attention_mask: [B, S]

        Returns:
            selected_layer_local: [B, S], local index (0-based in candidate list)
        """
        k = min(self.selection_topk, scores_normalized.size(-1))

        # If top-1 or no stability method, use simple argmax
        if k == 1 or self.selection_stability_method == "none":
            return scores_normalized.argmax(dim=-1)

        # Get top-k candidate indices (sorted by current score)
        topk_vals, topk_indices = torch.topk(scores_normalized, k=k, dim=-1)  # [B, S, k]

        # Apply stability method
        if self.selection_stability_method == "lcb":
            if self.lcb_step_count < self.selection_lcb_warmup_steps:
                # During warmup: select best from top-k based on current score
                best_in_topk = topk_indices[..., 0]  # [B, S]
            else:
                # Compute LCB = mean - lambda * std
                var = (self.lcb_ema_second_moment - self.lcb_ema_mean**2).clamp_min(0)
                std = torch.sqrt(var + 1e-8)
                lcb_scores = self.lcb_ema_mean - self.selection_lcb_lambda * std  # [L]

                # Select layer with highest LCB within top-k candidates
                lcb_for_topk = lcb_scores[topk_indices]  # [B, S, k]
                best_idx_in_k = lcb_for_topk.argmax(dim=-1)  # [B, S]
                best_in_topk = torch.gather(
                    topk_indices, dim=-1, index=best_idx_in_k.unsqueeze(-1)
                ).squeeze(-1)

            return best_in_topk

        else:
            # Fallback to top-1 from top-k
            return topk_indices[..., 0]


class GradResidualSelector(BaseLayerSelector):
    """
    Layer selector using first-order attribution: (grad * residual).sum(-1).
    """

    def _target_log_probs(self, logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return _compute_token_log_probs(logits, input_ids)

    def select(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> LayerSelectionOutput:
        pred_mask, target_mask_full = _build_target_mask(attention_mask, self.selection_target)
        pred_mask_float = pred_mask.float()

        outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        clean_logits = outputs.logits
        token_log_probs = self._target_log_probs(clean_logits, input_ids)

        denom = pred_mask_float.sum().clamp_min(1.0)
        objective = (token_log_probs * pred_mask_float).sum() / denom

        hidden_list = [outputs.hidden_states[idx] for idx in self.candidate_hidden_indices]
        grads = torch.autograd.grad(
            objective,
            hidden_list,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )

        candidate_activations = torch.stack(hidden_list, dim=2)
        raw_scores = torch.stack(
            [(g * h).sum(dim=-1) for g, h in zip(grads, hidden_list)],
            dim=-1,
        )

        # Do not force raw scores on non-target positions to zero.
        # They still provide useful context for per-token training input selection.
        return self._finalize_selection(
            candidate_activations=candidate_activations,
            layer_scores_raw=raw_scores,
            clean_logits=clean_logits,
            attention_mask=attention_mask,
            target_mask_full=target_mask_full,
        )


def compute_model_argmax_token_log_probs(
    logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return log P(argmax token) and detached argmax token IDs for each position."""
    if logits.dim() != 3:
        raise ValueError("logits must be [B, S, V].")

    prediction_logits = logits[:, :-1, :]
    pseudo_labels = prediction_logits.detach().argmax(dim=-1)
    token_log_probs = (
        torch.log_softmax(prediction_logits, dim=-1)
        .gather(
            dim=-1,
            index=pseudo_labels.unsqueeze(-1),
        )
        .squeeze(-1)
    )
    return token_log_probs, pseudo_labels


class ModelArgmaxGradResidualSelector(GradResidualSelector):
    """Use the model's most likely next token as the attribution target."""

    selection_label_source = "model_argmax"

    def _target_log_probs(self, logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        token_log_probs, _ = compute_model_argmax_token_log_probs(logits)
        return token_log_probs


class ActivationPatchingSelector(BaseLayerSelector):
    """Score the clean residual stream by skipping each candidate block."""

    def _build_skip_layer_hook(self):
        """Build a hook that replaces a decoder block output with its input residual."""

        def hook(_module, inputs, outputs):
            is_tuple = isinstance(outputs, tuple)
            if is_tuple:
                outputs_list = list(outputs)
                output_tensor = outputs_list[0]
            else:
                output_tensor = outputs

            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError("Skip-layer patching requires the layer input hidden state.")

            input_tensor = inputs[0]
            if output_tensor.dim() != 3 or input_tensor.dim() != 3:
                raise RuntimeError(
                    "Skip-layer patching requires 3D [batch, sequence, hidden] tensors."
                )
            if output_tensor.shape != input_tensor.shape:
                raise RuntimeError(
                    "Skip-layer patching requires matching layer input/output shapes; "
                    f"got input={tuple(input_tensor.shape)}, output={tuple(output_tensor.shape)}."
                )

            patched = output_tensor.clone()
            input_residual = input_tensor.to(device=patched.device, dtype=patched.dtype)
            patched.copy_(input_residual)
            if is_tuple:
                outputs_list[0] = patched
                return tuple(outputs_list)
            return patched

        return hook

    @torch.no_grad()
    def select(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> LayerSelectionOutput:
        pred_mask, target_mask_full = _build_target_mask(attention_mask, self.selection_target)

        clean_outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        clean_logits = clean_outputs.logits
        clean_token_log_probs = _compute_token_log_probs(clean_logits, input_ids)
        candidate_activations = torch.stack(
            [clean_outputs.hidden_states[idx] for idx in self.candidate_hidden_indices],
            dim=2,
        )

        bsz, seq_len = input_ids.shape
        n_layers = len(self.candidate_hidden_indices)
        raw_scores = torch.zeros(
            bsz,
            seq_len,
            n_layers,
            device=input_ids.device,
            dtype=clean_token_log_probs.dtype,
        )

        for local_idx, hidden_idx in enumerate(self.candidate_hidden_indices):
            module_idx = hidden_idx - 1
            layer_module = self.language_model.get_submodule(f"model.layers.{module_idx}")
            handle = layer_module.register_forward_hook(self._build_skip_layer_hook())
            try:
                patched_logits = self.language_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                ).logits
            finally:
                handle.remove()

            patched_token_log_probs = _compute_token_log_probs(patched_logits, input_ids)
            contribution = clean_token_log_probs - patched_token_log_probs
            raw_scores[:, :-1, local_idx] = contribution

        return self._finalize_selection(
            candidate_activations=candidate_activations,
            layer_scores_raw=raw_scores,
            clean_logits=clean_logits,
            attention_mask=attention_mask,
            target_mask_full=target_mask_full,
        )


def build_layer_selector(
    language_model: nn.Module,
    candidate_hidden_indices: Sequence[int],
    selection_method: str,
    selection_norm: str,
    selection_granularity: str,
    selection_target: str,
    selection_topk: int = 1,
    selection_stability_method: str = "none",
    selection_lcb_beta: float = 0.99,
    selection_lcb_lambda: float = 1.0,
    selection_lcb_warmup_steps: int = 100,
    selection_lcb_score_source: str = "aggregated",
    label_source: str = "ground_truth",
) -> BaseLayerSelector:
    if selection_method == "activation_patching":
        return ActivationPatchingSelector(
            language_model,
            candidate_hidden_indices,
            selection_norm,
            selection_granularity,
            selection_target,
        )
    if selection_method != "grad_residual":
        raise ValueError(selection_method)
    selector = (
        ModelArgmaxGradResidualSelector if label_source == "model_argmax" else GradResidualSelector
    )
    return selector(
        language_model=language_model,
        candidate_hidden_indices=candidate_hidden_indices,
        selection_norm=selection_norm,
        selection_granularity=selection_granularity,
        selection_target=selection_target,
        selection_topk=selection_topk,
        selection_stability_method=selection_stability_method,
        selection_lcb_beta=selection_lcb_beta,
        selection_lcb_lambda=selection_lcb_lambda,
        selection_lcb_warmup_steps=selection_lcb_warmup_steps,
        selection_lcb_score_source=selection_lcb_score_source,
    )
