"""Model loading, numerical helpers and run statistics. Based on RouteSAE."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from .config import read_checkpoint
from .model import Gated, RouteSAE, TopK, Vanilla, build_sae


def set_seed(seed: int) -> None:
    """Set deterministic seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_language_model(cfg, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        torch_dtype=getattr(torch, cfg.model_dtype),
        local_files_only=True,
        output_hidden_states=True,
        return_dict_in_generate=True,
    )
    if (lm.config.hidden_size, lm.config.num_hidden_layers) != (cfg.hidden_size, cfg.n_layers):
        raise ValueError("Local model dimensions differ from --language_model")
    return tokenizer, lm.to(device).eval()


def load_baseline(cfg, device):
    """Load a fixed-layer or routed model, including checkpoints that contain only weights."""
    model = build_sae(cfg)
    state = read_checkpoint(cfg.SAE_path)
    model.load_state_dict(state.get("sae_state_dict", state))
    return model.eval().to(device)


def get_outputs(
    cfg: argparse.Namespace,
    batch: Tuple[torch.Tensor, torch.Tensor],
    language_model: nn.Module,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
    """Extract model outputs and hidden states from batch."""
    input_ids, attention_mask = batch
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.no_grad():
        outputs = language_model(input_ids=input_ids, attention_mask=attention_mask)

    # Select hidden states based on model type
    if cfg.model != "RouteSAE":
        hidden_states = outputs.hidden_states[cfg.layer]
    else:
        start_layer = cfg.n_layers // 4
        end_layer = cfg.n_layers * 3 // 4 + 1
        hidden_states = torch.stack(outputs.hidden_states[start_layer:end_layer], dim=0).permute(
            1, 2, 0, 3
        )

    return input_ids, attention_mask, outputs, hidden_states.float()


# Scope uses masked losses and guards zero-norm decoder columns.
def pre_process(
    hidden_states: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalize hidden states to zero mean / unit std at token level.
    """
    mean = hidden_states.mean(dim=-1, keepdim=True)
    std = hidden_states.std(dim=-1, keepdim=True)
    x = (hidden_states - mean) / (std + eps)
    return x, mean, std


def masked_normalized_mse(x: torch.Tensor, x_hat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Normalized MSE with sequence masking.

    The mask excludes padded positions from loss/metric accumulation.
    """
    per_token = ((x_hat - x) ** 2).mean(dim=-1) / (x.pow(2).mean(dim=-1).clamp_min(1e-8))
    mask_float = mask.float()
    return (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)


@torch.no_grad()
def normalize_scope_decoder(sae: TopK) -> None:
    """Normalize decoder columns to unit norm to stabilize SAE training."""
    sae.decoder.weight.data /= sae.decoder.weight.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


# Baseline losses include padding. Normalized MSE divides by the input mean square without an epsilon.
def l1_loss(latents: torch.Tensor) -> torch.Tensor:
    """Compute mean L1 loss for sparsity regularization."""
    return latents.abs().mean()


def normalized_mse(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Compute normalized MSE loss (normalized by input variance)."""
    return (((x_hat - x) ** 2).mean(dim=-1) / (x**2).mean(dim=-1)).mean()


@torch.no_grad()
def normalize_baseline_decoder(model: nn.Module) -> None:
    """Normalize decoder weights to unit norm (prevents feature suppression)."""
    if isinstance(model, (Vanilla, Gated, TopK)):
        model.decoder.weight.data /= model.decoder.weight.data.norm(dim=0, keepdim=True)
    elif isinstance(model, RouteSAE):
        model.sae.decoder.weight.data /= model.sae.decoder.weight.data.norm(dim=0, keepdim=True)


class LinearWarmupLR(LambdaLR):
    """Linear warmup + stable phase + final linear decay scheduler."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
    ) -> None:
        self.num_warmup_steps = num_warmup_steps
        self.num_training_steps = num_training_steps
        super().__init__(optimizer, self.lr_lambda)

    def lr_lambda(self, step: int) -> float:
        if step < self.num_warmup_steps:
            return float(step) / float(max(1, self.num_warmup_steps))
        plateau_end = self.num_training_steps - self.num_training_steps // 5
        if step < plateau_end:
            return 1.0
        decay_steps = self.num_training_steps // 5
        steps_into_decay = step - plateau_end
        return max(0.0, 1.0 - float(steps_into_decay) / float(max(1, decay_steps)))


# Local run outputs
def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def log_step(cfg, step, loss, optimizer, **extra):
    with open(os.path.join(cfg.run_dir, "training_metrics.jsonl"), "a") as stream:
        stream.write(
            json.dumps(dict(step=step, loss=loss, lr=optimizer.param_groups[0]["lr"], **extra))
            + "\n"
        )


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class ScopeArtifactRecorder:
    """
    Collect and persist run artifacts.

    Saved files under: results_dir/run_name/
    - metadata.json: config + run identity + candidate layers
    - summary.json: final aggregated metrics and layer usage
    - score_tensors.pt: compact score tensors (optional)
    """

    def __init__(
        self,
        results_dir: str,
        run_name: str,
        mode: str,
        candidate_hidden_indices: List[int],
        config_dict: Dict[str, Any],
        save_score_tensors: bool = True,
        score_tensor_max_batches: int = 20,
    ) -> None:
        self.results_dir = results_dir
        self.run_name = run_name
        self.mode = mode
        self.candidate_hidden_indices = list(candidate_hidden_indices)
        self.save_score_tensors = save_score_tensors
        self.score_tensor_max_batches = max(0, score_tensor_max_batches)

        self.run_dir = os.path.join(results_dir, run_name)
        # Avoid accidental overwrite when the same run name is reused.
        if os.path.exists(self.run_dir) and os.listdir(self.run_dir):
            self.run_name = f"{run_name}_{_now_stamp()}"
            self.run_dir = os.path.join(results_dir, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        self.batch_count = 0
        self.total_loss = 0.0
        self.layer_usage_counts = np.zeros(len(candidate_hidden_indices), dtype=np.float64)
        self.per_batch_loss: List[float] = []
        self.per_batch_layer_score_raw_mean: List[torch.Tensor] = []
        self.per_batch_layer_score_norm_mean: List[torch.Tensor] = []
        self.per_batch_layer_selection_hist: List[torch.Tensor] = []
        self.sampled_token_level_raw_scores: List[torch.Tensor] = []
        self.sampled_token_level_norm_scores: List[torch.Tensor] = []
        self.sampled_token_level_selected_local: List[torch.Tensor] = []

        # Layer switching rate tracking
        self.total_switches = 0
        self.total_valid_pairs = 0
        self.prev_selected_layer_local: Optional[torch.Tensor] = None

        metadata = {
            "created_at": _now_stamp(),
            "mode": mode,
            "run_name": self.run_name,
            "candidate_hidden_indices": candidate_hidden_indices,
            "config": config_dict,
        }
        save_json(metadata, os.path.join(self.run_dir, "metadata.json"))

    def update_batch(
        self,
        batch_loss: float,
        layer_scores_raw: torch.Tensor,
        layer_scores_normalized: torch.Tensor,
        selected_layer_local: torch.Tensor,
        attention_mask: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Update per-batch statistics.

        Args:
            layer_scores_raw: [B, S, L]
            layer_scores_normalized: [B, S, L]
            selected_layer_local: [B, S]
            attention_mask: [B, S]
            target_mask: optional [B, S], defaults to attention_mask if None
        """
        self.batch_count += 1
        self.total_loss += float(batch_loss)
        self.per_batch_loss.append(float(batch_loss))

        mask = target_mask if target_mask is not None else (attention_mask > 0)
        mask_float = mask.float().unsqueeze(-1)
        denom = mask_float.sum().clamp_min(1.0)
        raw_mean = (layer_scores_raw * mask_float).sum(dim=(0, 1)) / denom
        norm_mean = (layer_scores_normalized * mask_float).sum(dim=(0, 1)) / denom
        self.per_batch_layer_score_raw_mean.append(raw_mean.detach().cpu())
        self.per_batch_layer_score_norm_mean.append(norm_mean.detach().cpu())

        # Layer usage histogram counts token-level selections.
        hist = torch.bincount(
            selected_layer_local[attention_mask > 0].reshape(-1),
            minlength=len(self.candidate_hidden_indices),
        ).to(torch.float64)
        self.layer_usage_counts += hist.cpu().numpy()
        self.per_batch_layer_selection_hist.append(hist.cpu())

        if (
            self.save_score_tensors
            and len(self.sampled_token_level_raw_scores) < self.score_tensor_max_batches
        ):
            self.sampled_token_level_raw_scores.append(layer_scores_raw.detach().cpu())
            self.sampled_token_level_norm_scores.append(layer_scores_normalized.detach().cpu())
            self.sampled_token_level_selected_local.append(selected_layer_local.detach().cpu())

        # Track layer switching rate (adjacent token changes)
        if self.prev_selected_layer_local is not None:
            # Check if layer changed between adjacent tokens [B, S-1]
            switched = selected_layer_local[:, 1:] != self.prev_selected_layer_local[:, :-1]
            # Only count valid (non-padded) adjacent pairs
            valid = (attention_mask[:, 1:] > 0) & (attention_mask[:, :-1] > 0)
            self.total_switches += (switched & valid).sum().item()
            self.total_valid_pairs += valid.sum().item()

        self.prev_selected_layer_local = selected_layer_local.detach().clone()

    def save_summary(self, extra_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        avg_loss = self.total_loss / max(1, self.batch_count)
        total_selected = float(self.layer_usage_counts.sum())
        if total_selected > 0:
            layer_usage_ratio = (self.layer_usage_counts / total_selected).tolist()
        else:
            layer_usage_ratio = [0.0 for _ in self.candidate_hidden_indices]

        summary = {
            "mode": self.mode,
            "run_name": self.run_name,
            "num_batches": self.batch_count,
            "avg_loss": avg_loss,
            "candidate_hidden_indices": self.candidate_hidden_indices,
            "layer_usage_counts": self.layer_usage_counts.tolist(),
            "layer_usage_ratio": layer_usage_ratio,
        }

        # Add layer switching rate if tracked
        if self.total_valid_pairs > 0:
            summary["layer_switching_rate"] = self.total_switches / self.total_valid_pairs
            summary["total_switches"] = self.total_switches
            summary["total_valid_pairs"] = self.total_valid_pairs

        if extra_summary:
            summary.update(extra_summary)

        save_json(summary, os.path.join(self.run_dir, "summary.json"))
        return summary

    def save_score_tensors_file(self) -> Optional[str]:
        if not self.save_score_tensors:
            return None

        payload = {
            "per_batch_loss": torch.tensor(self.per_batch_loss, dtype=torch.float32),
            "per_batch_layer_score_raw_mean": (
                torch.stack(self.per_batch_layer_score_raw_mean, dim=0)
                if self.per_batch_layer_score_raw_mean
                else torch.empty(0)
            ),
            "per_batch_layer_score_norm_mean": (
                torch.stack(self.per_batch_layer_score_norm_mean, dim=0)
                if self.per_batch_layer_score_norm_mean
                else torch.empty(0)
            ),
            "per_batch_layer_selection_hist": (
                torch.stack(self.per_batch_layer_selection_hist, dim=0)
                if self.per_batch_layer_selection_hist
                else torch.empty(0)
            ),
            "sampled_token_level_raw_scores": self.sampled_token_level_raw_scores,
            "sampled_token_level_norm_scores": self.sampled_token_level_norm_scores,
            "sampled_token_level_selected_local": self.sampled_token_level_selected_local,
            "candidate_hidden_indices": self.candidate_hidden_indices,
            "saved_at": _now_stamp(),
        }

        output_path = os.path.join(self.run_dir, "score_tensors.pt")
        torch.save(payload, output_path)
        return output_path
