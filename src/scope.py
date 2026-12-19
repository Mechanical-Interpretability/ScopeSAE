"""Shared ScopeSAE forward and checkpoint checks."""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Dict, Any
import torch
from .config import LayerSelectionSpec, resolve_layer_selection_spec
from .layer_selection import build_layer_selector, gather_selected_activations
from .model import TopK, build_sae
from .utils import load_language_model, pre_process

logger = logging.getLogger(__name__)


@dataclass
class ScopeBatchForward:
    """Cached tensors from a scope forward pass."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    selected_layer_local: torch.Tensor
    selected_hidden_index: torch.Tensor
    candidate_hidden_indices: List[int]
    target_mask: torch.Tensor
    layer_scores_raw: torch.Tensor
    layer_scores_normalized: torch.Tensor
    clean_logits: torch.Tensor
    x_norm: torch.Tensor
    x_mu: torch.Tensor
    x_std: torch.Tensor
    x_hat_norm: torch.Tensor
    x_hat_raw: torch.Tensor
    latents: torch.Tensor


class ScopeSAEBase:
    """Shared activation selection, SAE forward pass and checkpoint handling."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.tokenizer, self.language_model = load_language_model(cfg, self.device)
        self.language_model.eval()
        # For activation-patching selection we never backprop through LM, so freezing
        # saves memory. For grad-residual selection we keep gradients enabled.
        if cfg.selection_method == "activation_patching":
            for p in self.language_model.parameters():
                p.requires_grad_(False)
        elif cfg.selection_method == "grad_residual":
            # Enable gradient checkpointing to reduce VRAM usage during backward pass.
            # Trades compute for memory: recomputes activations instead of storing them.
            # use_reentrant=False is required for compatibility with torch.autograd.grad()
            self.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.n_layers = cfg.n_layers or int(self.language_model.config.num_hidden_layers)
        self.layer_spec: LayerSelectionSpec = resolve_layer_selection_spec(
            selection_layer_mode=cfg.selection_layer_mode,
            n_layers=self.n_layers,
            selection_custom_layers=cfg.selection_custom_layers,
        )

        self.selector = build_layer_selector(
            language_model=self.language_model,
            candidate_hidden_indices=self.layer_spec.hidden_state_indices,
            selection_method=cfg.selection_method,
            selection_norm=cfg.selection_norm,
            selection_granularity=cfg.selection_granularity,
            selection_target=cfg.selection_target,
            selection_topk=cfg.selection_topk,
            selection_stability_method=cfg.selection_stability_method,
            selection_lcb_beta=cfg.selection_lcb_beta,
            selection_lcb_lambda=cfg.selection_lcb_lambda,
            selection_lcb_warmup_steps=cfg.selection_lcb_warmup_steps,
            selection_lcb_score_source=cfg.selection_lcb_score_source,
            label_source=cfg.label_source,
        ).to(self.device)

        self.sae = build_sae(cfg).to(self.device)

    def load_for_inference(self, path: str) -> None:
        """Restore SAE weights and any selector statistics, then freeze EMA updates."""
        metadata = self._load_checkpoint_to_sae(self.sae, path, self.device)
        self._validate_checkpoint_compatibility(metadata)
        state = metadata.get("selector_state")
        if state is not None:
            self.selector.lcb_step_count = state["lcb_step_count"]
            self.selector.lcb_ema_mean = state["lcb_ema_mean"].to(self.device)
            self.selector.lcb_ema_second_moment = state["lcb_ema_second_moment"].to(self.device)
        self.selector.eval()
        self.sae.eval()

    def _sae_forward_on_selected(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_infer_controls: bool = True,
    ) -> ScopeBatchForward:
        selection = self.selector.select(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        selected_activations = gather_selected_activations(
            candidate_activations=selection.candidate_activations,
            selected_layer_local=selection.selected_layer_local,
        )
        lm_dtype = selected_activations.dtype

        selected_activations_fp32 = selected_activations.to(dtype=torch.float32)
        x_norm, mu, std = pre_process(selected_activations_fp32)

        infer_k = self.cfg.infer_k if use_infer_controls else None
        theta = self.cfg.theta if use_infer_controls else None
        latents, x_hat_norm = self.sae(x_norm, infer_k, theta)
        x_hat_raw_fp32 = x_hat_norm * std + mu
        x_hat_raw = x_hat_raw_fp32.to(dtype=lm_dtype)

        return ScopeBatchForward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            selected_layer_local=selection.selected_layer_local,
            selected_hidden_index=selection.selected_hidden_index,
            candidate_hidden_indices=selection.candidate_hidden_indices,
            target_mask=selection.target_mask,
            layer_scores_raw=selection.layer_scores_raw,
            layer_scores_normalized=selection.layer_scores_normalized,
            clean_logits=selection.clean_logits,
            x_norm=x_norm,
            x_mu=mu,
            x_std=std,
            x_hat_norm=x_hat_norm,
            x_hat_raw=x_hat_raw,
            latents=latents,
        )

    @staticmethod
    def _load_checkpoint_to_sae(sae: TopK, path: str, device: torch.device) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        metadata: Dict[str, Any] = {}
        if isinstance(ckpt, dict) and "sae_state_dict" in ckpt:
            sae.load_state_dict(ckpt["sae_state_dict"])
            metadata = {k: v for k, v in ckpt.items() if k != "sae_state_dict"}
        else:
            sae.load_state_dict(ckpt)
        return metadata

    def _validate_checkpoint_compatibility(self, ckpt_meta: Dict[str, Any]) -> None:
        """
        Ensure runtime config matches checkpoint metadata by default.
        """
        if not ckpt_meta:
            return
        issues: List[str] = []

        ckpt_candidate = ckpt_meta.get("candidate_hidden_indices")
        if ckpt_candidate is not None:
            if list(ckpt_candidate) != list(self.layer_spec.hidden_state_indices):
                issues.append(
                    f"candidate_hidden_indices mismatch: ckpt={ckpt_candidate}, "
                    f"runtime={self.layer_spec.hidden_state_indices}"
                )

        ckpt_cfg = ckpt_meta.get("config", {})
        if isinstance(ckpt_cfg, dict):
            for key in (
                "selection_method",
                "selection_norm",
                "selection_granularity",
                "selection_target",
            ):
                if key in ckpt_cfg and hasattr(self.cfg, key):
                    if ckpt_cfg[key] != getattr(self.cfg, key):
                        issues.append(
                            f"{key} mismatch: ckpt={ckpt_cfg[key]}, runtime={getattr(self.cfg, key)}"
                        )
            if "hidden_size" in ckpt_cfg and ckpt_cfg["hidden_size"] != self.cfg.hidden_size:
                issues.append(
                    f"hidden_size mismatch: ckpt={ckpt_cfg['hidden_size']}, runtime={self.cfg.hidden_size}"
                )
            if "latent_size" in ckpt_cfg and ckpt_cfg["latent_size"] != self.cfg.latent_size:
                issues.append(
                    f"latent_size mismatch: ckpt={ckpt_cfg['latent_size']}, runtime={self.cfg.latent_size}"
                )

        if issues:
            raise ValueError(
                "Checkpoint/runtime configuration mismatch detected:\n- " + "\n- ".join(issues)
            )
