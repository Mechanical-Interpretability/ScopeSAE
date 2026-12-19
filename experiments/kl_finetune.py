from __future__ import annotations
import os
import logging
import torch
from tqdm import tqdm
from src.data import loader_for
from src.scope import ScopeSAEBase, ScopeBatchForward


from .common import parse_experiment
import numpy as np
from torch.optim import Adam
import torch.nn.functional as F
from src.utils import (
    ScopeArtifactRecorder,
    normalize_scope_decoder,
    masked_normalized_mse,
    LinearWarmupLR,
    set_seed,
    log_step,
)
from src.hooks import register_token_layer_hooks, remove_handles


logger = logging.getLogger(__name__)


class ScopeKLFineTuner(ScopeSAEBase):
    """Phase 2: freeze encoder, fine-tune decoder with MSE + KL loss.

    Loads a Phase 1 checkpoint, freezes encoder/pre_bias/latent_bias,
    and optimizes only the decoder to minimize:
        loss = MSE(x, x_hat) + lambda_kl * KL(P_orig || P_recon)
    """

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # ---- Load Phase 1 checkpoint ----
        if not cfg.SAE_path:
            raise ValueError(
                "Phase 2 (phase2_kl) requires --SAE_path pointing to a Phase 1 checkpoint."
            )
        ckpt_meta = self._load_checkpoint_to_sae(self.sae, cfg.SAE_path, self.device)
        self._validate_checkpoint_compatibility(ckpt_meta)
        logger.info("Loaded Phase 1 checkpoint from %s", cfg.SAE_path)

        # ---- Freeze everything except decoder ----
        self.sae.encoder.weight.requires_grad_(False)
        self.sae.pre_bias.requires_grad_(False)
        self.sae.latent_bias.requires_grad_(False)
        # decoder.weight stays requires_grad=True

        trainable = [p for p in self.sae.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in trainable)
        total_count = sum(p.numel() for p in self.sae.parameters())
        logger.info(
            "Phase 2: training %d / %d SAE params (decoder only)",
            trainable_count,
            total_count,
        )

        # ---- Freeze LM by default (re-enabled temporarily for grad_residual selection) ----
        for p in self.language_model.parameters():
            p.requires_grad_(False)
        self._selection_needs_lm_grad = cfg.selection_method == "grad_residual"

        # ---- Disable gradient checkpointing for Phase 2 ----
        # Hooks + gradient checkpointing causes tensor count mismatch during recomputation.
        # Phase 2 only trains decoder (~8M params), so memory is not a concern.
        if getattr(self.language_model, "is_gradient_checkpointing", False):
            self.language_model.gradient_checkpointing_disable()
            logger.info("Disabled gradient checkpointing for Phase 2 (hook compatibility)")

        # ---- Optimizer only covers decoder ----
        self.dataloader = loader_for(cfg, self.tokenizer)
        self.optimizer = Adam(trainable, lr=cfg.lr, betas=cfg.betas)
        max_steps = getattr(cfg, "max_steps", None)
        total_steps = max_steps if max_steps else max(1, cfg.num_epochs * len(self.dataloader))
        self.scheduler = LinearWarmupLR(
            optimizer=self.optimizer,
            num_warmup_steps=int(0.05 * total_steps),
            num_training_steps=total_steps,
        )

        data_name = os.path.basename(cfg.data_path.rstrip("/"))
        phase1_name = os.path.splitext(os.path.basename(cfg.SAE_path))[0]
        auto_title = f"{phase1_name}_kl"
        self.title = cfg.run_name if cfg.run_name else auto_title
        self.lambda_kl = cfg.lambda_kl
        self.layer_hist = np.zeros(len(self.layer_spec.hidden_state_indices), dtype=np.float64)
        self.recorder = ScopeArtifactRecorder(
            results_dir=cfg.results_dir,
            run_name=self.title,
            mode="train",
            candidate_hidden_indices=self.layer_spec.hidden_state_indices,
            config_dict=vars(cfg),
            save_score_tensors=bool(cfg.save_score_tensors),
            score_tensor_max_batches=cfg.score_tensor_max_batches,
        )

    def _enable_lm_grad(self) -> None:
        """Temporarily enable LM gradients for grad_residual selection."""
        if self._selection_needs_lm_grad:
            for p in self.language_model.parameters():
                p.requires_grad_(True)

    def _disable_lm_grad(self) -> None:
        """Re-freeze LM after selection."""
        if self._selection_needs_lm_grad:
            for p in self.language_model.parameters():
                p.requires_grad_(False)

    def _compute_kl_loss(self, batch_forward: ScopeBatchForward) -> torch.Tensor:
        """Run LM with SAE-reconstructed activations and compute KL divergence."""
        handles = register_token_layer_hooks(
            language_model=self.language_model,
            selected_hidden_index=batch_forward.selected_hidden_index,
            replacement=batch_forward.x_hat_raw,  # retains grad → decoder
            candidate_hidden_indices=batch_forward.candidate_hidden_indices,
        )
        # NO torch.no_grad — gradient must flow through hook to decoder
        try:
            logits_recon = self.language_model(
                input_ids=batch_forward.input_ids,
                attention_mask=batch_forward.attention_mask,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            ).logits
        finally:
            remove_handles(handles)

        kl = F.kl_div(
            F.log_softmax(logits_recon, dim=-1),
            F.softmax(batch_forward.clean_logits.detach(), dim=-1),
            reduction="batchmean",
        )
        return kl

    def run(self) -> float:
        set_seed(self.cfg.seed)
        self.sae.train()
        self.selector.train()
        normalize_scope_decoder(self.sae)

        last_loss = 0.0
        max_steps = getattr(self.cfg, "max_steps", None)
        global_step = 0

        for epoch in range(self.cfg.num_epochs):
            pbar_total = (
                min(max_steps - global_step, len(self.dataloader))
                if max_steps
                else len(self.dataloader)
            )
            pbar = tqdm(
                self.dataloader,
                desc=f"KL-FT Epoch {epoch+1}/{self.cfg.num_epochs}",
                unit="batch",
                total=pbar_total,
            )
            for batch_idx, (input_ids, attention_mask) in enumerate(pbar):
                if max_steps is not None and global_step >= max_steps:
                    break
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)

                # ---- Layer selection (may need LM grad temporarily) ----
                self._enable_lm_grad()
                batch_forward = self._sae_forward_on_selected(
                    input_ids,
                    attention_mask,
                    use_infer_controls=False,
                )
                self._disable_lm_grad()

                # ---- MSE loss (same as Phase 1) ----
                mse_loss = masked_normalized_mse(
                    batch_forward.x_norm,
                    batch_forward.x_hat_norm,
                    attention_mask.bool(),
                )

                # ---- KL loss ----
                kl_loss = self._compute_kl_loss(batch_forward)

                loss = mse_loss + self.lambda_kl * kl_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()

                if batch_idx % self.cfg.steps == 0:
                    normalize_scope_decoder(self.sae)

                with torch.no_grad():
                    for local_idx, hidden_idx in enumerate(batch_forward.candidate_hidden_indices):
                        self.layer_hist[local_idx] += (
                            (batch_forward.selected_hidden_index == hidden_idx).sum().item()
                        )

                last_loss = loss.item()
                mse_val = mse_loss.item()
                kl_val = kl_loss.item()
                self.recorder.update_batch(
                    batch_loss=last_loss,
                    layer_scores_raw=batch_forward.layer_scores_raw,
                    layer_scores_normalized=batch_forward.layer_scores_normalized,
                    selected_layer_local=batch_forward.selected_layer_local,
                    attention_mask=batch_forward.attention_mask,
                    target_mask=batch_forward.target_mask,
                )

                # Release tensor references and clear cache to reduce fragmentation
                del batch_forward, mse_loss, kl_loss, loss
                if batch_idx % 20 == 0:
                    torch.cuda.empty_cache()
                pbar.set_postfix(loss=f"{last_loss:.4f}", mse=f"{mse_val:.4f}", kl=f"{kl_val:.2f}")
                log_step(
                    self.cfg, global_step + 1, last_loss, self.optimizer, mse=mse_val, kl=kl_val
                )

                global_step += 1

            if max_steps is not None and global_step >= max_steps:
                logger.info(f"Reached max_steps={max_steps}. Stopping Phase 2.")
                break

        summary = self.recorder.save_summary(
            extra_summary={
                "final_total_loss": float(last_loss),
                "final_mse": float(mse_val),
                "final_kl": float(kl_val),
                "lambda_kl": self.lambda_kl,
            }
        )
        score_path = self.recorder.save_score_tensors_file()

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        save_path = os.path.join(self.cfg.output_dir, f"{self.title}.pt")
        torch.save(
            {
                "sae_state_dict": self.sae.state_dict(),
                "candidate_hidden_indices": self.layer_spec.hidden_state_indices,
                "config": vars(self.cfg),
                "artifact_summary": summary,
                "score_tensor_path": score_path,
                "phase1_checkpoint": self.cfg.SAE_path,
                "selector_state": {
                    "lcb_step_count": self.selector.lcb_step_count,
                    "lcb_ema_mean": self.selector.lcb_ema_mean.cpu(),
                    "lcb_ema_second_moment": self.selector.lcb_ema_second_moment.cpu(),
                },
            },
            save_path,
        )
        logger.info("Phase 2 KL fine-tuning complete. Model saved to %s", save_path)
        return last_loss


if __name__ == "__main__":
    ScopeKLFineTuner(parse_experiment("kl_finetune", "train")).run()
