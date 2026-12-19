from __future__ import annotations
from transformers import AutoModelForCausalLM, AutoTokenizer

import csv
import json
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from src.utils import pre_process
from .common import load_scope, parse_experiment
from src.data import loader_for
from src.model import TopK

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
#  Core analysis logic for a single batch
# ---------------------------------------------------------------------------


def analyze_batch(
    language_model: AutoModelForCausalLM,
    sae: TopK,
    tokenizer: AutoTokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    candidate_hidden_indices: List[int],
    selection_norm: str,
    infer_k: Optional[int],
) -> List[Dict[str, Any]]:
    """Run forward+backward, select layers, reconstruct, compute cosines."""

    device = input_ids.device
    B, S = input_ids.shape

    # --- 1. LLM forward ---
    outputs = language_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    logits = outputs.logits
    hidden_list = [outputs.hidden_states[idx] for idx in candidate_hidden_indices]

    # --- 2. Compute log p(y_true) and backward to get gradients ---
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    labels = input_ids[:, 1:].unsqueeze(-1)
    token_log_probs = log_probs.gather(dim=-1, index=labels).squeeze(-1)

    pred_mask = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
    pred_mask_float = pred_mask.float()
    denom = pred_mask_float.sum().clamp_min(1.0)
    objective = (token_log_probs * pred_mask_float).sum() / denom

    grads = torch.autograd.grad(
        objective,
        hidden_list,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )

    # --- 3. Compute layer scores → select layer per token ---
    # raw_scores: [B, S, L]
    raw_scores = torch.stack(
        [(g * h).sum(dim=-1) for g, h in zip(grads, hidden_list)],
        dim=-1,
    )

    if selection_norm == "zscore":
        mu = raw_scores.mean(dim=-1, keepdim=True)
        sd = raw_scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-8)
        scores_norm = (raw_scores - mu) / sd
    elif selection_norm == "max":
        denom_n = raw_scores.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scores_norm = raw_scores / denom_n
    else:
        scores_norm = raw_scores

    selected_local = scores_norm.argmax(dim=-1)  # [B, S]

    # --- 4. Gather per-token z_t and g_t from selected layer ---
    n_layers = len(candidate_hidden_indices)
    H = hidden_list[0].shape[-1]

    # Stack into [B, S, L, H]
    hidden_stack = torch.stack(hidden_list, dim=2).detach()
    grad_stack = torch.stack(list(grads), dim=2).detach()

    gather_idx = selected_local.unsqueeze(-1).unsqueeze(-1).expand(B, S, 1, H)
    z_t = torch.gather(hidden_stack, 2, gather_idx).squeeze(2)  # [B, S, H]
    g_t = torch.gather(grad_stack, 2, gather_idx).squeeze(2)  # [B, S, H]

    # --- 5. SAE forward ---
    with torch.no_grad():
        x_norm, mu_x, std_x = pre_process(z_t.float())
        latents, x_hat_norm = sae(x_norm, infer_k=infer_k)
        z_hat_t = x_hat_norm * std_x + mu_x  # [B, S, H]

    # --- 6. Residual and cosine similarities ---
    r_t = z_t - z_hat_t

    def batch_cos(a, b):
        num = (a * b).sum(dim=-1)
        den = a.norm(dim=-1) * b.norm(dim=-1) + 1e-12
        return num / den

    cos_rg = batch_cos(r_t, g_t)  # [B, S]
    cos_zg = batch_cos(z_t, g_t)  # [B, S]
    cos_zhg = batch_cos(z_hat_t, g_t)  # [B, S]

    # --- 7. Build per-token records for non-padding positions ---
    valid_mask = attention_mask.bool()
    hidden_idx_table = torch.tensor(candidate_hidden_indices, device=device)
    selected_hidden = hidden_idx_table[selected_local]

    records = []
    for b in range(B):
        tokens = tokenizer.convert_ids_to_tokens(input_ids[b].cpu().numpy())
        for s in range(S):
            if not valid_mask[b, s]:
                continue
            records.append(
                {
                    "token_text": tokens[s],
                    "token_id": input_ids[b, s].item(),
                    "seq_pos": s,
                    "selected_layer": selected_hidden[b, s].item(),
                    "cos_residual_grad": cos_rg[b, s].item(),
                    "cos_original_grad": cos_zg[b, s].item(),
                    "cos_recon_grad": cos_zhg[b, s].item(),
                    "abs_cos_residual_grad": abs(cos_rg[b, s].item()),
                    "abs_cos_original_grad": abs(cos_zg[b, s].item()),
                    "abs_cos_recon_grad": abs(cos_zhg[b, s].item()),
                    "norm_residual": r_t[b, s].norm().item(),
                    "norm_original": z_t[b, s].norm().item(),
                    "norm_gradient": g_t[b, s].norm().item(),
                    "norm_recon": z_hat_t[b, s].norm().item(),
                }
            )

    return records


# ---------------------------------------------------------------------------
#  Aggregate statistics + visualization
# ---------------------------------------------------------------------------


def compute_chance_level(dim: int, n_empirical: int = 50000) -> Tuple[float, float]:
    analytical = math.sqrt(2.0 / (math.pi * dim))
    a = torch.randn(n_empirical, dim)
    b = torch.randn(n_empirical, dim)
    cos_ab = F.cosine_similarity(a, b, dim=-1).abs()
    empirical = cos_ab.mean().item()
    return analytical, empirical


def compute_aggregate(records: List[Dict[str, Any]], dim: int) -> Dict[str, Any]:
    n = len(records)
    chance_analytical, chance_empirical = compute_chance_level(dim)

    def stats(key):
        vals = np.array([r[key] for r in records])
        abs_vals = np.abs(vals)
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "abs_mean": float(np.mean(abs_vals)),
            "abs_std": float(np.std(abs_vals)),
            "abs_median": float(np.median(abs_vals)),
            "percentiles": {str(p): float(np.percentile(vals, p)) for p in [5, 25, 50, 75, 95]},
            "abs_percentiles": {
                str(p): float(np.percentile(abs_vals, p)) for p in [5, 25, 50, 75, 95]
            },
        }

    layer_counts: Dict[int, int] = {}
    for r in records:
        l = r["selected_layer"]
        layer_counts[l] = layer_counts.get(l, 0) + 1

    return {
        "num_tokens": n,
        "hidden_dim": dim,
        "chance_level_analytical": chance_analytical,
        "chance_level_empirical": chance_empirical,
        "cos_residual_grad": stats("cos_residual_grad"),
        "cos_original_grad": stats("cos_original_grad"),
        "cos_recon_grad": stats("cos_recon_grad"),
        "norm_residual": {
            "mean": float(np.mean([r["norm_residual"] for r in records])),
            "std": float(np.std([r["norm_residual"] for r in records])),
        },
        "norm_original": {
            "mean": float(np.mean([r["norm_original"] for r in records])),
            "std": float(np.std([r["norm_original"] for r in records])),
        },
        "norm_gradient": {
            "mean": float(np.mean([r["norm_gradient"] for r in records])),
            "std": float(np.std([r["norm_gradient"] for r in records])),
        },
        "layer_usage": {str(k): v for k, v in sorted(layer_counts.items())},
    }


def plot_histogram(records: List[Dict[str, Any]], chance_level: float, output_path: str):
    abs_rg = np.array([r["abs_cos_residual_grad"] for r in records])
    abs_zg = np.array([r["abs_cos_original_grad"] for r in records])
    abs_zhg = np.array([r["abs_cos_recon_grad"] for r in records])

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 1, 120)
    ax.hist(
        abs_rg,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#e74c3c",
        label=f"|cos(residual, grad)| — mean={abs_rg.mean():.4f}",
    )
    ax.hist(
        abs_zg,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2ecc71",
        label=f"|cos(original, grad)| — mean={abs_zg.mean():.4f}",
    )
    ax.hist(
        abs_zhg,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#3498db",
        label=f"|cos(recon, grad)| — mean={abs_zhg.mean():.4f}",
    )

    ax.axvline(
        chance_level,
        color="grey",
        linestyle="--",
        linewidth=1.5,
        label=f"chance level = {chance_level:.4f}",
    )

    ax.set_xlabel("|cos α|", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("Experiment 1: Residual–Gradient Orthogonality Analysis", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlim(0, max(0.5, np.percentile(abs_zg, 99.5) * 1.1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("Histogram saved to %s", output_path)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------


def main():
    cfg = parse_experiment("orthogonality")
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    tokenizer, language_model, sae, selector, layer_spec = load_scope(cfg)
    candidate_hidden_indices = layer_spec.hidden_state_indices
    dataloader = loader_for(cfg, tokenizer)
    dataset = dataloader.dataset
    logger.info("Dataset: %d chunks, target ≈ %d valid tokens", len(dataset), cfg.target_tokens)

    # ---- Estimate max batches from target token count ----
    effective_tokens_per_batch = cfg.batch_size * cfg.max_length * 0.7
    max_batches = max(1, int(math.ceil(cfg.target_tokens / effective_tokens_per_batch)))
    logger.info(
        "Estimated max batches: %d (%.0f effective tokens/batch)",
        max_batches,
        effective_tokens_per_batch,
    )

    # ---- Run analysis ----
    all_records: List[Dict[str, Any]] = []
    t_start = time.time()

    pbar = tqdm(
        enumerate(dataloader),
        total=min(max_batches, len(dataloader)),
        desc="Analyzing",
        unit="batch",
    )
    for batch_idx, (input_ids, attention_mask) in pbar:
        if batch_idx >= max_batches:
            break
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        records = analyze_batch(
            language_model=language_model,
            sae=sae,
            tokenizer=tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            candidate_hidden_indices=candidate_hidden_indices,
            selection_norm=cfg.selection_norm,
            infer_k=cfg.infer_k,
        )
        all_records.extend(records)

        if batch_idx % 5 == 0:
            torch.cuda.empty_cache()

        n_so_far = len(all_records)
        pbar.set_postfix(tokens=n_so_far)

        if n_so_far >= cfg.target_tokens:
            logger.info("Reached %d tokens (target %d). Stopping.", n_so_far, cfg.target_tokens)
            break

    elapsed = time.time() - t_start
    logger.info(
        "Analysis done: %d tokens in %.1f seconds (%.0f tokens/sec)",
        len(all_records),
        elapsed,
        len(all_records) / max(elapsed, 1),
    )

    # ---- Save per-token CSV ----
    csv_path = os.path.join(cfg.output_dir, "token_details.csv")
    fieldnames = [
        "token_text",
        "token_id",
        "seq_pos",
        "selected_layer",
        "cos_residual_grad",
        "cos_original_grad",
        "cos_recon_grad",
        "abs_cos_residual_grad",
        "abs_cos_original_grad",
        "abs_cos_recon_grad",
        "norm_residual",
        "norm_original",
        "norm_gradient",
        "norm_recon",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)
    logger.info("Per-token CSV saved to %s (%d rows)", csv_path, len(all_records))

    # ---- Compute & save aggregate stats ----
    if not all_records:
        raise ValueError("No valid tokens for orthogonality analysis")
    agg = compute_aggregate(all_records, cfg.hidden_size)
    agg["elapsed_seconds"] = elapsed
    agg["config"] = vars(cfg)

    json_path = os.path.join(cfg.output_dir, "aggregate_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=4, ensure_ascii=False)
    logger.info("Aggregate stats saved to %s", json_path)

    # ---- Plot histogram ----
    plot_path = os.path.join(cfg.output_dir, "orthogonality_histogram.png")
    plot_histogram(all_records, agg["chance_level_analytical"], plot_path)

    # ---- Print summary to stdout ----
    print("\n" + "=" * 70)
    print("EXPERIMENT 1 — RESIDUAL-GRADIENT ORTHOGONALITY ANALYSIS — RESULTS")
    print("=" * 70)
    print(f"  Total tokens analyzed   : {agg['num_tokens']:,}")
    print(f"  Hidden dim              : {agg['hidden_dim']}")
    print(f"  Chance level (analytic) : {agg['chance_level_analytical']:.6f}")
    print(f"  Chance level (empiric)  : {agg['chance_level_empirical']:.6f}")
    print()
    for name, key in [
        ("cos(residual, grad)", "cos_residual_grad"),
        ("cos(original, grad)", "cos_original_grad"),
        ("cos(recon, grad)", "cos_recon_grad"),
    ]:
        s = agg[key]
        print(f"  {name}:")
        print(f"    signed   mean ± std  = {s['mean']:.6f} ± {s['std']:.6f}")
        print(f"    |cos|    mean ± std  = {s['abs_mean']:.6f} ± {s['abs_std']:.6f}")
        print()
    print(f"  Layer usage: {agg['layer_usage']}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print("=" * 70)
    print(f"  Outputs:")
    print(f"    {csv_path}")
    print(f"    {json_path}")
    print(f"    {plot_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
