"""Shared context collection with separate ScopeSAE and baseline forward paths."""

from __future__ import annotations

from collections import defaultdict
import heapq
import logging
import os
from typing import List, Optional, Tuple

import torch
from tqdm import tqdm
from .data import loader_for
from .scope import ScopeSAEBase
from .utils import (
    ScopeArtifactRecorder,
    get_outputs,
    load_baseline,
    load_language_model,
    masked_normalized_mse,
    pre_process,
    save_json,
)

logger = logging.getLogger(__name__)


class ContextCollector:
    """Keep the strongest contexts for each feature and lowercased token class."""

    def __init__(self, tokenizer, threshold, max_length, max_per_token, lines):
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.max_length = max_length
        self.max_per_token = max_per_token
        self.lines = lines
        self.contexts = defaultdict(lambda: defaultdict(list))

    def add_batch(self, input_ids, latents):
        positions = latents > self.threshold
        for i in range(input_ids.size(0)):
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[i].detach().cpu().numpy())
            for pos in torch.nonzero(positions[i], as_tuple=False):
                seq_pos, latent_dim = pos.tolist()
                activation = latents[i, seq_pos, latent_dim].item()
                self.add_context(latent_dim, seq_pos, activation, tokens)

    @staticmethod
    def find_sentence_bounds(seq_pos: int, tokens: List[str]) -> Tuple[int, int]:
        sentence_enders = {".", "!", "?", "<|end_of_text|>", '"'}
        start = seq_pos
        while start > 0 and tokens[start - 1] not in sentence_enders:
            start -= 1
        end = seq_pos
        while end < len(tokens) - 1 and tokens[end] not in sentence_enders:
            end += 1
        if end < len(tokens):
            end += 1
        return start, end

    def add_context(
        self, latent_dim: int, seq_pos: int, activation: float, tokens: List[str]
    ) -> None:
        max_length = self.max_length
        half_len = max_length // 2
        start, end = self.find_sentence_bounds(seq_pos, tokens)
        sentence_tokens = tokens[start:end]
        if len(sentence_tokens) > max_length:
            activated_idx = seq_pos - start
            left = max(0, activated_idx - half_len)
            right = min(len(sentence_tokens), activated_idx + half_len + 1)
            context_tokens = sentence_tokens[left:right]
            activated_idx -= left
        else:
            context_tokens = sentence_tokens
            activated_idx = seq_pos - start

        if not (0 <= activated_idx < len(context_tokens)):
            return
        context_tokens = context_tokens.copy()
        raw_token = context_tokens[activated_idx]
        context_tokens[activated_idx] = f"<ACTIVATED>{raw_token}</ACTIVATED>"
        while context_tokens and context_tokens[0] in {"<|end_of_text|>", " ", ""}:
            context_tokens.pop(0)
            activated_idx -= 1
        while context_tokens and context_tokens[-1] in {"<|end_of_text|>", " ", ""}:
            context_tokens.pop()
        if not context_tokens or not (0 <= activated_idx < len(context_tokens)):
            return

        text = self.tokenizer.convert_tokens_to_string(context_tokens).strip().strip('"')
        if not text:
            return
        activated_token = context_tokens[activated_idx]
        if activated_token.startswith("<ACTIVATED>") and activated_token.endswith("</ACTIVATED>"):
            raw_token = activated_token[len("<ACTIVATED>") : -len("</ACTIVATED>")].strip()
        else:
            raw_token = activated_token.strip()
        token_class = raw_token.lower()

        heap = self.contexts[latent_dim][token_class]
        heapq.heappush(heap, (activation, text))
        if len(heap) > self.max_per_token:
            heapq.heappop(heap)

    def finalize(self, selection_method=None):
        """Filter features by context count and token diversity, then rank contexts by activation."""
        filtered = {}
        for latent_dim, token_dict in self.contexts.items():
            if len(token_dict) > 32:
                continue
            total_contexts = sum(len(v) for v in token_dict.values())
            if total_contexts <= self.lines:
                continue
            sorted_token_dict = {}
            for token_class, heap in token_dict.items():
                vals = list(heap)
                vals.sort(key=lambda x: x[0], reverse=True)
                sorted_token_dict[token_class] = [
                    {"context": ctx, "activation": act} for act, ctx in vals
                ]
            filtered[latent_dim] = dict(sorted(sorted_token_dict.items()))

        report = {
            "total_latents": len(filtered),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "max_per_token": self.max_per_token,
            "lines": self.lines,
        }
        if selection_method is not None:
            report["selection_method"] = selection_method
        report["latent_context_map"] = dict(sorted(filtered.items()))
        return report


class ScopeApplier(ScopeSAEBase):
    """Context extraction for ScopeSAE."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.load_for_inference(cfg.SAE_path)

    def get_context(
        self,
        threshold: float = 15.0,
        max_length: int = 64,
        max_per_token: int = 2,
        lines: int = 4,
        output_path: Optional[str] = None,
    ) -> Tuple[int, str]:
        if not output_path:
            raise ValueError("Provide output_path")
        sae_name = os.path.splitext(os.path.basename(self.cfg.SAE_path))[0]
        data_name = os.path.basename(self.cfg.data_path.rstrip("/"))
        auto_run_name = f"{sae_name}_{data_name}_context_{self.cfg.selection_method}_th{threshold}"
        recorder = ScopeArtifactRecorder(
            results_dir=self.cfg.results_dir,
            run_name=self.cfg.run_name if self.cfg.run_name else auto_run_name,
            mode="apply_context",
            candidate_hidden_indices=self.layer_spec.hidden_state_indices,
            config_dict=vars(self.cfg),
            save_score_tensors=bool(self.cfg.save_score_tensors),
            score_tensor_max_batches=self.cfg.score_tensor_max_batches,
        )

        dataloader = loader_for(self.cfg, self.tokenizer)
        collector = ContextCollector(self.tokenizer, threshold, max_length, max_per_token, lines)
        max_steps = getattr(self.cfg, "max_steps", None)
        total_batches = min(max_steps, len(dataloader)) if max_steps else len(dataloader)
        logger.info("Context extraction: %d batches (max_steps=%s)", total_batches, max_steps)

        pbar = tqdm(
            enumerate(dataloader), total=total_batches, desc="Extracting contexts", unit="batch"
        )
        for batch_idx, (input_ids, attention_mask) in pbar:
            if max_steps and batch_idx >= max_steps:
                break
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            batch_forward = self._sae_forward_on_selected(input_ids, attention_mask)
            batch_loss = masked_normalized_mse(
                batch_forward.x_norm,
                batch_forward.x_hat_norm,
                attention_mask.bool(),
            ).item()
            recorder.update_batch(
                batch_loss=batch_loss,
                layer_scores_raw=batch_forward.layer_scores_raw,
                layer_scores_normalized=batch_forward.layer_scores_normalized,
                selected_layer_local=batch_forward.selected_layer_local,
                attention_mask=batch_forward.attention_mask,
                target_mask=batch_forward.target_mask,
            )
            collector.add_batch(input_ids, batch_forward.latents)
            if (batch_idx + 1) % 50 == 0:
                pbar.set_postfix({"features_so_far": len(collector.contexts)})

        output_data = collector.finalize(self.cfg.selection_method)
        count = output_data["total_latents"]
        save_json(output_data, output_path)
        recorder.save_summary(
            extra_summary={
                "threshold": threshold,
                "total_latents": count,
                "context_output_path": output_path,
            }
        )
        recorder.save_score_tensors_file()
        logger.info("Saved contexts to %s (features=%d)", output_path, count)
        return count, output_path


class BaselineApplier:
    """Context extraction adapted from RouteSAE Contributors (MIT)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model = load_baseline(cfg, self.device)

    @torch.no_grad()
    def get_context(
        self,
        threshold: float = 15.0,
        max_length: int = 64,
        max_per_token: int = 2,
        lines: int = 4,
        output_path: Optional[str] = None,
    ) -> Tuple[int, str]:
        """
        Extract top-k activation contexts for each latent feature.

        Returns:
            (total_latents, output_path): Number of features found and path to saved JSON
        """
        if output_path is None:
            raise ValueError("Provide output_path")

        logger.info(f"Extracting feature contexts (threshold={threshold})")
        self.tokenizer, self.language_model = load_language_model(self.cfg, self.device)
        dataloader = loader_for(self.cfg, self.tokenizer)
        collector = ContextCollector(self.tokenizer, threshold, max_length, max_per_token, lines)
        max_steps = getattr(self.cfg, "max_steps", None)
        total_batches = min(max_steps, len(dataloader)) if max_steps else len(dataloader)
        logger.info(f"Processing {total_batches} batches (max_steps={max_steps})")

        pbar = tqdm(
            enumerate(dataloader), total=total_batches, desc="Extracting contexts", unit="batch"
        )
        for batch_idx, batch in pbar:
            if max_steps and batch_idx >= max_steps:
                break
            input_ids, _, _, hidden_states = get_outputs(
                self.cfg, batch, self.language_model, self.device
            )
            x, _, _ = pre_process(hidden_states)

            if self.cfg.model == "RouteSAE":
                _, _, latents, _, _ = self.model(
                    x, self.cfg.aggre, self.cfg.routing, self.cfg.infer_k, self.cfg.theta
                )
            else:
                latents, _ = self.model(x, self.cfg.infer_k, self.cfg.theta)
            collector.add_batch(input_ids, latents)
            if (batch_idx + 1) % 50 == 0:
                pbar.set_postfix({"features_so_far": len(collector.contexts)})

        output_data = collector.finalize()
        total_latents = output_data["total_latents"]
        save_json(output_data, output_path)
        logger.info(f"Extracted {total_latents} features with sufficient contexts")
        return total_latents, output_path
