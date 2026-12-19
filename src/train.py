"""Train ScopeSAE and baseline sparse autoencoders."""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
from torch.optim import Adam
from tqdm import tqdm

from .data import loader_for
from .model import build_sae
from .scope import ScopeSAEBase
from .utils import (
    LinearWarmupLR,
    ScopeArtifactRecorder,
    get_outputs,
    l1_loss,
    load_language_model,
    log_step,
    masked_normalized_mse,
    normalize_baseline_decoder,
    normalized_mse,
    pre_process,
    save_json,
    set_seed,
    normalize_scope_decoder,
)

logger = logging.getLogger(__name__)


class ScopeTrainer(ScopeSAEBase):
    """Training pipeline for ScopeSAE (TopK SAE + interpretable selection)."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.dataloader = loader_for(cfg, self.tokenizer)
        self.optimizer = Adam(self.sae.parameters(), lr=cfg.lr, betas=cfg.betas)
        max_steps = getattr(cfg, "max_steps", None)
        total_steps = max_steps if max_steps else max(1, cfg.num_epochs * len(self.dataloader))
        self.scheduler = LinearWarmupLR(
            optimizer=self.optimizer,
            num_warmup_steps=int(0.05 * total_steps),
            num_training_steps=total_steps,
        )

        self.title = cfg.run_name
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

    def run(self) -> tuple[float, str]:
        set_seed(self.cfg.seed)
        self.sae.train()
        self.selector.train()  # Enable LCB statistics updates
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
                desc=f"Epoch {epoch+1}/{self.cfg.num_epochs}",
                unit="batch",
                total=pbar_total,
            )
            for batch_idx, (input_ids, attention_mask) in enumerate(pbar):
                if max_steps is not None and global_step >= max_steps:
                    break
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)

                batch_forward = self._sae_forward_on_selected(
                    input_ids,
                    attention_mask,
                    use_infer_controls=False,
                )
                loss = masked_normalized_mse(
                    batch_forward.x_norm,
                    batch_forward.x_hat_norm,
                    attention_mask.bool(),
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()

                if batch_idx % self.cfg.steps == 0:
                    normalize_scope_decoder(self.sae)

                # Clear CUDA cache periodically to reduce fragmentation
                if batch_idx % 50 == 0:
                    torch.cuda.empty_cache()

                with torch.no_grad():
                    for local_idx, hidden_idx in enumerate(batch_forward.candidate_hidden_indices):
                        self.layer_hist[local_idx] += (
                            (batch_forward.selected_hidden_index == hidden_idx).sum().item()
                        )
                last_loss = loss.item()
                self.recorder.update_batch(
                    batch_loss=last_loss,
                    layer_scores_raw=batch_forward.layer_scores_raw,
                    layer_scores_normalized=batch_forward.layer_scores_normalized,
                    selected_layer_local=batch_forward.selected_layer_local,
                    attention_mask=batch_forward.attention_mask,
                    target_mask=batch_forward.target_mask,
                )
                pbar.set_postfix(loss=f"{last_loss:.6f}")
                log_step(self.cfg, global_step + 1, last_loss, self.optimizer)

                global_step += 1

            if max_steps is not None and global_step >= max_steps:
                logger.info(f"Reached max_steps={max_steps}. Stopping training.")
                break

        summary = self.recorder.save_summary(extra_summary={"final_train_loss": float(last_loss)})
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
                "selector_state": {
                    "lcb_step_count": self.selector.lcb_step_count,
                    "lcb_ema_mean": self.selector.lcb_ema_mean.cpu(),
                    "lcb_ema_second_moment": self.selector.lcb_ema_second_moment.cpu(),
                },
            },
            save_path,
        )
        logger.info("ScopeSAE training complete. Model saved to %s", save_path)
        return last_loss, save_path


def train_baseline(cfg):
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    tokenizer, lm = load_language_model(cfg, device)
    dataloader = loader_for(cfg, tokenizer)
    model = build_sae(cfg).to(device)
    model.train()
    optimizer = Adam(model.parameters(), lr=cfg.lr, betas=cfg.betas)
    scheduler = LinearWarmupLR(optimizer, int(cfg.max_steps * 0.05), cfg.max_steps)
    normalize_baseline_decoder(model)
    hist = np.zeros(cfg.n_layers // 2 + 1, dtype=float)
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training")):
        _, _, _, hidden_states = get_outputs(cfg, batch, lm, device)
        x, _, _ = pre_process(hidden_states)

        # Forward pass
        if cfg.model == "RouteSAE":
            batch_layer_weights, x, _, x_hat, _ = model(x, cfg.aggre, cfg.routing)
            hist += batch_layer_weights.sum(dim=(0, 1)).detach().cpu().numpy()
        else:
            latents, x_hat = model(x)

        # Compute loss
        mse_loss = normalized_mse(x, x_hat)

        if cfg.model in ["ReLU", "Gated"]:
            loss = mse_loss + cfg.lamda * l1_loss(latents)
        else:
            loss = mse_loss

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        curr_loss = mse_loss.item()

        if batch_idx % cfg.steps == 0:
            normalize_baseline_decoder(model)
        log_step(cfg, batch_idx + 1, curr_loss, optimizer, objective=loss.item())
    normalize_baseline_decoder(model)
    if cfg.model == "RouteSAE":
        save_json(
            {"candidate_counts": hist.tolist()}, os.path.join(cfg.run_dir, "layer_statistics.json")
        )
    path = os.path.join(cfg.output_dir, cfg.run_name + ".pt")
    torch.save({"sae_state_dict": model.state_dict(), "config": vars(cfg)}, path)
    return curr_loss, path
