from __future__ import annotations

import csv
import json
import logging
import os
import time
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.hooks import register_token_layer_hooks, remove_handles
from src.scope import ScopeSAEBase
from src.utils import set_seed
from src.evaluate import shifted_ce
from src.data import loader_for
from .common import parse_experiment
from src.layer_selection import _compute_token_log_probs

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


MAIN_CONDITIONS = [
    "original_hook",
    "sae_recon",
    "recon_plus_r_perp",
    "recon_plus_r_parallel",
]


def project_parallel(v: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Project v onto the direction vector."""
    d_norm_sq = (direction * direction).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    coeff = (v * direction).sum(dim=-1, keepdim=True) / d_norm_sq
    return coeff * direction


def eval_style_ce(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    """
    Compute next-token cross-entropy including padding, as in DeltaCE and Recovered.
    """
    return shifted_ce(logits, input_ids).item()


class ExactEvalCausalExperiment(ScopeSAEBase):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        self.load_for_inference(cfg.SAE_path)
        self.dataloader = loader_for(cfg, self.tokenizer)

    def _forward_with_replacement(
        self,
        batch_forward,
        replacement: torch.Tensor,
        is_zero: bool = False,
    ) -> torch.Tensor:
        handles = register_token_layer_hooks(
            language_model=self.language_model,
            selected_hidden_index=batch_forward.selected_hidden_index,
            replacement=replacement,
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

    def _compute_selected_hidden_and_grad(
        self,
        batch_forward,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Re-run a clean forward/backward to compute selected-layer hidden states and
        gradients, while preserving the exact selected layer map from _sae_forward_on_selected().
        """
        outputs = self.language_model(
            input_ids=batch_forward.input_ids,
            attention_mask=batch_forward.attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        hidden_list = [outputs.hidden_states[idx] for idx in batch_forward.candidate_hidden_indices]
        token_log_probs = _compute_token_log_probs(outputs.logits, batch_forward.input_ids)
        pred_mask = batch_forward.target_mask[:, :-1].float()
        denom = pred_mask.sum().clamp_min(1.0)
        objective = (token_log_probs * pred_mask).sum() / denom

        grads = torch.autograd.grad(
            objective,
            hidden_list,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )

        hidden_stack = torch.stack(hidden_list, dim=2).detach()
        grad_stack = torch.stack(list(grads), dim=2).detach()

        bsz, seq_len = batch_forward.input_ids.shape
        hidden_size = hidden_stack.size(-1)
        gather_idx = (
            batch_forward.selected_layer_local.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(bsz, seq_len, 1, hidden_size)
        )
        z_t = torch.gather(hidden_stack, 2, gather_idx).squeeze(2)
        g_t = torch.gather(grad_stack, 2, gather_idx).squeeze(2)
        return z_t, g_t

    def analyze_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Dict[str, Any]:
        batch_forward = self._sae_forward_on_selected(input_ids, attention_mask)

        ce_clean = eval_style_ce(batch_forward.clean_logits, input_ids)

        # Measure activations and gradients at the same layers used for reconstruction.
        z_t, g_t = self._compute_selected_hidden_and_grad(batch_forward)
        z_hat_t = batch_forward.x_hat_raw.detach()

        r_t = z_t - z_hat_t
        r_parallel = project_parallel(r_t, g_t)
        r_perp = r_t - r_parallel

        hooked_replacements = {
            "original_hook": z_t,
            "sae_recon": z_hat_t,
            "recon_plus_r_perp": z_hat_t + r_perp,
            "recon_plus_r_parallel": z_hat_t + r_parallel,
        }

        ce_results: Dict[str, float] = {"clean": ce_clean}
        for cond_name, replacement in hooked_replacements.items():
            logits_cond = self._forward_with_replacement(batch_forward, replacement, is_zero=False)
            ce_results[cond_name] = eval_style_ce(logits_cond, input_ids)

        del batch_forward, z_t, g_t, z_hat_t, r_t, r_parallel, r_perp

        return {
            "ce": ce_results,
            "valid_tokens": int(attention_mask.sum().item()),
        }

    def run(self) -> Dict[str, Any]:
        set_seed(self.cfg.seed)
        os.makedirs(self.cfg.output_dir, exist_ok=True)

        max_steps = self.cfg.max_steps
        logger.info(
            "Running exact-eval-aligned causal injection | selection_mode=%s | infer_k=%s | max_steps=%s",
            self.cfg.selection_mode,
            self.cfg.infer_k,
            max_steps,
        )

        batch_results: List[Dict[str, Any]] = []
        t_start = time.time()

        pbar = tqdm(
            enumerate(self.dataloader),
            total=min(max_steps, len(self.dataloader)),
            desc="Exp3-ExactEval",
            unit="batch",
        )

        for batch_idx, (input_ids, attention_mask) in pbar:
            if batch_idx >= max_steps:
                break

            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)

            result = self.analyze_batch(input_ids, attention_mask)
            batch_row = {
                "batch_idx": batch_idx,
                "valid_tokens": result["valid_tokens"],
            }
            for name, value in result["ce"].items():
                batch_row[f"ce_{name}"] = value
            for name in MAIN_CONDITIONS:
                batch_row[f"delta_ce_{name}_vs_clean"] = result["ce"][name] - result["ce"]["clean"]
            batch_results.append(batch_row)

            if batch_idx % 3 == 0:
                torch.cuda.empty_cache()

            pbar.set_postfix(
                clean=f'{result["ce"]["clean"]:.4f}',
                recon=f'{result["ce"]["sae_recon"]:.4f}',
                delta=f'{result["ce"]["sae_recon"] - result["ce"]["clean"]:+.4f}',
            )

        elapsed = time.time() - t_start

        all_names = ["clean"] + MAIN_CONDITIONS
        mean_ce = {}
        std_ce = {}
        for name in all_names:
            vals = [row[f"ce_{name}"] for row in batch_results]
            mean_ce[name] = float(np.mean(vals))
            std_ce[name] = float(np.std(vals))

        delta_ce_vs_clean = {name: mean_ce[name] - mean_ce["clean"] for name in all_names}
        delta_ce_vs_original_hook = {
            name: mean_ce[name] - mean_ce["original_hook"] for name in all_names
        }
        hook_bias = mean_ce["original_hook"] - mean_ce["clean"]

        agg = {
            "num_batches": len(batch_results),
            "elapsed_seconds": elapsed,
            "mean_ce": mean_ce,
            "std_ce": std_ce,
            "delta_ce_vs_clean": delta_ce_vs_clean,
            "delta_ce_vs_recon": {
                key: value - mean_ce["sae_recon"] for key, value in mean_ce.items()
            },
            "delta_ce_vs_original_hook": delta_ce_vs_original_hook,
            "hook_bias": hook_bias,
            "aggregation": "simple batch mean (eval-aligned)",
            "ce_definition": "full padded-batch cross-entropy (eval-aligned, unmasked)",
            "config": vars(self.cfg),
        }

        csv_path = os.path.join(self.cfg.output_dir, "per_batch_details.csv")
        fieldnames = (
            ["batch_idx", "valid_tokens"]
            + [f"ce_{name}" for name in all_names]
            + [f"delta_ce_{name}_vs_clean" for name in MAIN_CONDITIONS]
        )
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(batch_results)

        json_path = os.path.join(self.cfg.output_dir, "causal_injection_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=4, ensure_ascii=False)

        plot_path = os.path.join(self.cfg.output_dir, "causal_injection_barplot.png")
        self._plot_barplot(agg, plot_path)

        print("\n" + "=" * 78)
        print("EXPERIMENT 3 (EXACT-EVAL ALIGNED) — RESIDUAL COMPONENT CAUSAL INJECTION")
        print("=" * 78)
        print(f"  Batches          : {len(batch_results)}")
        print(f"  Elapsed          : {elapsed:.1f}s")
        print(f"  Aggregation      : {agg['aggregation']}")
        print(f"  CE definition    : {agg['ce_definition']}")
        print()
        print(f"  {'Condition':<28} {'Mean CE':>10}  {'ΔCE vs clean':>14}")
        print(f"  {'─' * 28} {'─' * 10}  {'─' * 14}")
        for name in all_names:
            print(f"  {name:<28} {mean_ce[name]:10.6f}  {delta_ce_vs_clean[name]:+14.6f}")
        print()
        print(f"  Hook bias (original_hook - clean) = {hook_bias:+.6f}")
        print("=" * 78)
        print("  Outputs:")
        print(f"    {csv_path}")
        print(f"    {json_path}")
        print(f"    {plot_path}")
        print("=" * 78)

        return agg

    @staticmethod
    def _plot_barplot(agg: Dict[str, Any], output_path: str) -> None:
        plot_names = MAIN_CONDITIONS
        display_names = [
            "Original hook\n($z_t$)",
            "SAE Recon\n($\\hat{z}_t$)",
            "Recon + $r^{\\perp}$",
            "Recon + $r^{\\parallel}$",
        ]
        colors = ["#95a5a6", "#2ecc71", "#e74c3c", "#3498db"]

        ces = [agg["mean_ce"][name] for name in plot_names]
        stds = [agg["std_ce"][name] for name in plot_names]
        deltas = [agg["delta_ce_vs_clean"][name] for name in plot_names]

        fig, ax = plt.subplots(figsize=(10, 6))
        x_pos = range(len(plot_names))
        bars = ax.bar(
            x_pos, ces, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.5
        )

        for i, (bar, dc) in enumerate(zip(bars, deltas)):
            y_top = bar.get_height() + stds[i] + 0.003
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_top,
                f"ΔCE={dc:+.4f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        ax.axhline(
            agg["mean_ce"]["clean"],
            color="#f39c12",
            linestyle="--",
            linewidth=1.2,
            label="Clean baseline",
        )
        ax.set_xticks(list(x_pos))
        ax.set_xticklabels(display_names, fontsize=12)
        ax.set_ylabel("Cross-Entropy", fontsize=13)
        ax.set_title("Experiment 3 (Exact-Eval aligned): CE by Condition", fontsize=14)
        ax.legend(fontsize=10)

        ymin = min(ces + [agg["mean_ce"]["clean"]]) - max(stds) - 0.02
        ymax = max(ces + [agg["mean_ce"]["clean"]]) + max(stds) + 0.04
        ax.set_ylim(ymin, ymax)

        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        logger.info("Barplot saved to %s", output_path)


def main():
    cfg = parse_experiment("causal_injection")
    experiment = ExactEvalCausalExperiment(cfg)
    experiment.run()


if __name__ == "__main__":
    main()
