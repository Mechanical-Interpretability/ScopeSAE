"""Evaluate one SAE metric per pass over the data or decoder weights."""

from __future__ import annotations
import logging
import os

import numpy as np
import torch
from torch.nn import functional as F

from .data import loader_for
from .hooks import hook_SAE, hook_RouteSAE, register_token_layer_hooks, remove_handles
from .scope import ScopeSAEBase, ScopeBatchForward
from .utils import (
    ScopeArtifactRecorder,
    get_outputs,
    load_baseline,
    load_language_model,
    masked_normalized_mse,
    normalized_mse,
    pre_process,
    set_seed,
)

logger = logging.getLogger(__name__)


def dict_cosine_similarity(decoder_weight: torch.Tensor) -> float:
    """Compute mean absolute cosine similarity between decoder columns (off-diagonal)."""
    W = decoder_weight / decoder_weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
    cos_sim = W.T @ W
    D = cos_sim.size(0)
    mask = ~torch.eye(D, dtype=torch.bool, device=cos_sim.device)
    return cos_sim[mask].abs().mean().item()


def shifted_ce(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute next-token cross-entropy over all positions, including padding."""
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1)
    )


def delta_ce(
    logits_original: torch.Tensor, logits_reconstruct: torch.Tensor, input_ids: torch.Tensor
) -> torch.Tensor:
    original = shifted_ce(logits_original, input_ids)
    return shifted_ce(logits_reconstruct, input_ids) - original


def recovered(
    logits_original: torch.Tensor,
    logits_reconstruct: torch.Tensor,
    logits_zero: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    original = shifted_ce(logits_original, input_ids)
    recon = shifted_ce(logits_reconstruct, input_ids)
    zero = shifted_ce(logits_zero, input_ids)
    return 1 - (recon - original) / (zero - original + 1e-8)


def update_feature_usage(usage: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
    """Accumulate positive activations across all batch and sequence positions."""
    return usage | (latents > 0).any(dim=0).any(dim=0)


def kl_div(logits_original: torch.Tensor, logits_reconstruct: torch.Tensor) -> torch.Tensor:
    probs_original = F.softmax(logits_original, dim=-1)
    log_probs_reconstruct = F.log_softmax(logits_reconstruct, dim=-1)
    return F.kl_div(log_probs_reconstruct, probs_original, reduction="batchmean")


class ScopeEvaluator(ScopeSAEBase):
    """Evaluation pipeline for ScopeSAE checkpoints."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.load_for_inference(cfg.SAE_path)
        self.dataloader = loader_for(cfg, self.tokenizer)

        sae_name = os.path.splitext(os.path.basename(cfg.SAE_path))[0]
        data_name = os.path.basename(cfg.data_path.rstrip("/"))
        auto_title = f"{sae_name}_{data_name}_{cfg.metric}"
        self.title = cfg.run_name if cfg.run_name else auto_title
        self.recorder = ScopeArtifactRecorder(
            results_dir=cfg.results_dir,
            run_name=self.title,
            mode="evaluate",
            candidate_hidden_indices=self.layer_spec.hidden_state_indices,
            config_dict=vars(cfg),
            save_score_tensors=bool(cfg.save_score_tensors),
            score_tensor_max_batches=cfg.score_tensor_max_batches,
        )

    def _forward_with_intervention(
        self,
        batch_forward: ScopeBatchForward,
        is_zero: bool = False,
    ) -> torch.Tensor:
        # Hooks are registered only on layers that appear in the current selection map.
        handles = register_token_layer_hooks(
            language_model=self.language_model,
            selected_hidden_index=batch_forward.selected_hidden_index,
            replacement=batch_forward.x_hat_raw,
            candidate_hidden_indices=batch_forward.candidate_hidden_indices,
            is_zero=is_zero,
        )
        try:
            with torch.no_grad():
                logits = self.language_model(
                    input_ids=batch_forward.input_ids,
                    attention_mask=batch_forward.attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                ).logits
        finally:
            remove_handles(handles)
        return logits

    def run(self) -> float:
        set_seed(self.cfg.seed)
        total_loss = 0.0
        num_batches = 0
        max_steps = getattr(self.cfg, "max_steps", None)

        # DictCosSim only needs model weights, no data iteration required
        if self.cfg.metric == "DictCosSim":
            result = dict_cosine_similarity(self.sae.decoder.weight)
            self.recorder.save_summary(
                extra_summary={
                    "metric": self.cfg.metric,
                    "avg_metric_value": float(result),
                }
            )
            logger.info("Evaluation complete. %s=%.6f", self.cfg.metric, result)
            del self.sae
            if hasattr(self, "language_model"):
                del self.language_model
            torch.cuda.empty_cache()
            return result

        # FeatureUtil needs cumulative tracking across all batches
        if self.cfg.metric == "FeatureUtil":
            ever_activated = torch.zeros(self.cfg.latent_size, dtype=torch.bool, device=self.device)

        for batch_idx, (input_ids, attention_mask) in enumerate(self.dataloader):
            if max_steps is not None and batch_idx >= max_steps:
                break
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            batch_forward = self._sae_forward_on_selected(input_ids, attention_mask)

            if self.cfg.metric == "NormMSE":
                loss = masked_normalized_mse(
                    batch_forward.x_norm,
                    batch_forward.x_hat_norm,
                    attention_mask.bool(),
                )
            elif self.cfg.metric == "FeatureUtil":
                ever_activated = update_feature_usage(ever_activated, batch_forward.latents)
                loss = torch.tensor(0.0)
            else:
                logits_original = batch_forward.clean_logits
                logits_reconstruct = self._forward_with_intervention(batch_forward, is_zero=False)

                if self.cfg.metric == "KLDiv":
                    loss = kl_div(logits_original, logits_reconstruct)
                elif self.cfg.metric == "DeltaCE":
                    loss = delta_ce(logits_original, logits_reconstruct, input_ids)
                elif self.cfg.metric == "Recovered":
                    logits_zero = self._forward_with_intervention(batch_forward, is_zero=True)
                    loss = recovered(logits_original, logits_reconstruct, logits_zero, input_ids)
                else:
                    raise ValueError(f"Unsupported metric: {self.cfg.metric}")

            total_loss += loss.item()
            num_batches += 1
            self.recorder.update_batch(
                batch_loss=loss.item(),
                layer_scores_raw=batch_forward.layer_scores_raw,
                layer_scores_normalized=batch_forward.layer_scores_normalized,
                selected_layer_local=batch_forward.selected_layer_local,
                attention_mask=batch_forward.attention_mask,
                target_mask=batch_forward.target_mask,
            )

            if batch_idx % 10 == 0:
                logger.info(
                    "Batch %d/%d Loss %.6f", batch_idx + 1, len(self.dataloader), loss.item()
                )

        # Compute final result
        if self.cfg.metric == "FeatureUtil":
            avg_loss = ever_activated.float().mean().item()
        else:
            avg_loss = total_loss / max(1, num_batches)

        self.recorder.save_summary(
            extra_summary={
                "metric": self.cfg.metric,
                "avg_metric_value": float(avg_loss),
            }
        )
        self.recorder.save_score_tensors_file()
        logger.info("Evaluation complete. %s=%.6f", self.cfg.metric, avg_loss)
        # Release GPU memory before process exits
        del self.sae
        if hasattr(self, "language_model"):
            del self.language_model
        torch.cuda.empty_cache()
        return avg_loss


class BaselineEvaluator:
    """Fixed-layer and RouteSAE metrics (RouteSAE Contributors, MIT)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.tokenizer, self.language_model = load_language_model(cfg, self.device)
        self.model = load_baseline(cfg, self.device)
        self.dataloader = loader_for(cfg, self.tokenizer)
        self.layer_weights = np.zeros(cfg.n_layers // 2 + 1, dtype=float)
        if cfg.model != "RouteSAE":
            self.hooked_module = self.language_model.get_submodule(f"model.layers.{cfg.layer-1}")
        self.num_batches = 0
        self.total_loss = 0.0
        self.total_counts = 0.0

    def _forward(self, ids, mask, weights, zero=False):
        if self.cfg.model == "RouteSAE":
            handles = hook_RouteSAE(
                self.cfg, self.model, self.language_model, weights, is_zero=zero
            )
        else:
            handles = hook_SAE(self.cfg, self.model, self.hooked_module, is_zero=zero)
        try:
            return self.language_model(input_ids=ids, attention_mask=mask).logits
        finally:
            remove_handles(handles)

    @torch.no_grad()
    def run(self):
        metric = self.cfg.metric
        if metric == "DictCosSim":
            decoder = self.model.sae.decoder if self.cfg.model == "RouteSAE" else self.model.decoder
            return dict_cosine_similarity(decoder.weight)
        max_steps = getattr(self.cfg, "max_steps", None)

        # FeatureUtil needs cumulative tracking
        if self.cfg.metric == "FeatureUtil":
            ever_activated = torch.zeros(self.cfg.latent_size, dtype=torch.bool, device=self.device)

        for batch_idx, batch in enumerate(self.dataloader):
            if max_steps is not None and batch_idx >= max_steps:
                break
            input_ids, attention_mask, outputs, hidden_states = get_outputs(
                self.cfg, batch, self.language_model, self.device
            )
            x, _, _ = pre_process(hidden_states)

            # Forward pass with SAE encoding
            if self.cfg.model == "RouteSAE":
                batch_layer_weights, x, latents, x_hat, _ = self.model(
                    x, self.cfg.aggre, self.cfg.routing, self.cfg.infer_k, self.cfg.theta
                )
                self.layer_weights += batch_layer_weights.sum(dim=(0, 1)).detach().cpu().numpy()
            else:
                latents, x_hat = self.model(x, self.cfg.infer_k, self.cfg.theta)
                batch_layer_weights = None

            # Compute metrics
            if self.cfg.metric == "NormMSE":
                loss = normalized_mse(x, x_hat)
            elif self.cfg.metric == "FeatureUtil":
                ever_activated = update_feature_usage(ever_activated, latents)
                loss = torch.tensor(0.0)
            else:
                original = outputs.logits
                recon = self._forward(input_ids, attention_mask, batch_layer_weights)
                if metric == "DeltaCE":
                    loss = delta_ce(original, recon, input_ids)
                elif metric == "Recovered":
                    zero = self._forward(input_ids, attention_mask, batch_layer_weights, True)
                    loss = recovered(original, recon, zero, input_ids)
                    del zero
                elif metric == "KLDiv":
                    loss = kl_div(original, recon)
                else:
                    raise ValueError(metric)
                del original, recon
            self.num_batches += 1
            self.total_loss += loss.item()
            del outputs, latents, x, x_hat
        if metric == "FeatureUtil":
            return ever_activated.float().mean().item()
        return self.total_loss / self.num_batches
