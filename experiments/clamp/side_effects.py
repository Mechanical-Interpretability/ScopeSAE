from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import defaultdict
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.utils import pre_process
from src.layer_selection import gather_selected_activations
from src.hooks import register_token_layer_hooks, remove_handles
from src.data import loader_for
from ..common import load_discovery, parse_experiment, load_scope

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Metrics
# ---------------------------------------------------------------------------


def compute_per_token_ce(logits, input_ids, attention_mask):
    """Return (sum_ce, n_tokens) for masked CE computation."""
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    pred_mask = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape)
    masked_sum = (per_token_loss * pred_mask.float()).sum().item()
    n_tokens = pred_mask.float().sum().item()
    return masked_sum, n_tokens


def compute_all_metrics(
    logits_orig, logits_clamped, hidden_orig, hidden_clamped, input_ids, attention_mask
):
    """Accumulate prediction statistics and final-layer cosine similarity for one batch."""
    pred_mask = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
    mask_float = pred_mask.float()
    n_tokens = mask_float.sum().item()

    # --- CE (for PPL) ---
    shift_logits_orig = logits_orig[:, :-1].contiguous()
    shift_logits_clamp = logits_clamped[:, :-1].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    ce_orig = F.cross_entropy(
        shift_logits_orig.view(-1, shift_logits_orig.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape)
    ce_clamp = F.cross_entropy(
        shift_logits_clamp.view(-1, shift_logits_clamp.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape)

    ce_sum_orig = (ce_orig * mask_float).sum().item()
    ce_sum_clamp = (ce_clamp * mask_float).sum().item()

    # --- Top-1 preservation ---
    top1_orig = logits_orig[:, :-1].argmax(dim=-1)  # [B, S-1]
    top1_clamp = logits_clamped[:, :-1].argmax(dim=-1)
    top1_match = ((top1_orig == top1_clamp).float() * mask_float).sum().item()

    # --- Cosine similarity of final hidden states ---
    # hidden shape: [B, S, D] — use all positions with valid mask
    full_mask = (attention_mask > 0).float()  # [B, S]
    h_orig_norm = F.normalize(hidden_orig, dim=-1)
    h_clamp_norm = F.normalize(hidden_clamped, dim=-1)
    cos_per_token = (h_orig_norm * h_clamp_norm).sum(dim=-1)  # [B, S]
    cos_sum = (cos_per_token * full_mask).sum().item()
    n_tokens_cos = full_mask.sum().item()

    # --- Entropy change ---
    log_p_orig = F.log_softmax(logits_orig[:, :-1], dim=-1)
    log_p_clamp = F.log_softmax(logits_clamped[:, :-1], dim=-1)
    p_orig = log_p_orig.exp()
    entropy_orig = -(p_orig * log_p_orig).sum(dim=-1)  # [B, S-1]
    p_clamp = log_p_clamp.exp()
    entropy_clamp = -(p_clamp * log_p_clamp).sum(dim=-1)
    abs_entropy_delta = (entropy_clamp - entropy_orig).abs()
    entropy_delta_sum = (abs_entropy_delta * mask_float).sum().item()

    return {
        "ce_sum_orig": ce_sum_orig,
        "ce_sum_clamp": ce_sum_clamp,
        "top1_match": top1_match,
        "cos_sum": cos_sum,
        "n_tokens_cos": n_tokens_cos,
        "entropy_delta_sum": entropy_delta_sum,
        "n_tokens": n_tokens,
    }


# ---------------------------------------------------------------------------
#  Clamped forward pass (per SAE type)
# ---------------------------------------------------------------------------


def _clamped_forward_scope(
    input_ids,
    attention_mask,
    language_model,
    sae,
    selector,
    set_high,
    set_low,
    device,
    infer_k,
    theta,
):
    """ScopeSAE: layer selector → SAE → intervene → hook."""
    selection = selector.select(input_ids=input_ids, attention_mask=attention_mask)
    selected_activations = gather_selected_activations(
        candidate_activations=selection.candidate_activations,
        selected_layer_local=selection.selected_layer_local,
    )
    x_norm, mu, std = pre_process(selected_activations.float())
    with torch.no_grad():
        latents, _ = sae(x_norm, infer_k=infer_k, theta=theta)

    modified = latents.clone()
    if set_high:
        for idx, val, mode in set_high:
            if mode == 0:
                modified[..., idx] += val
            else:
                modified[..., idx] *= val
    if set_low:
        for idx, val, mode in set_low:
            if mode == 0:
                modified[..., idx] -= val
            elif val != 0:
                modified[..., idx] /= val

    with torch.no_grad():
        x_hat_norm = sae.decode(modified)
    x_hat_raw = x_hat_norm * std + mu

    handles = register_token_layer_hooks(
        language_model=language_model,
        selected_hidden_index=selection.selected_hidden_index,
        replacement=x_hat_raw.to(selected_activations.dtype),
        candidate_hidden_indices=selection.candidate_hidden_indices,
        is_zero=False,
    )
    try:
        with torch.no_grad():
            out = language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
    finally:
        remove_handles(handles)
    return out.logits, out.hidden_states[-1]


def measure_side_effects_for_feature(
    feature_idx: int,
    strength: float,
    direction: str,
    language_model,
    sae,
    cfg,
    selector,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> Dict[str, float]:
    """Measure all metrics for a single (feature, strength, direction) config."""

    if direction == "amplify":
        set_high = [(feature_idx, strength, 0)]
        set_low = None
    else:
        set_high = None
        set_low = [(feature_idx, strength, 0)]

    accum = defaultdict(float)

    for batch_idx, (input_ids, attention_mask) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        # Original forward (with hidden states for cosine sim)
        with torch.no_grad():
            orig_out = language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        logits_orig = orig_out.logits
        hidden_orig = orig_out.hidden_states[-1]

        # Clamped forward
        logits_clamped, hidden_clamped = _clamped_forward_scope(
            input_ids,
            attention_mask,
            language_model,
            sae,
            selector,
            set_high,
            set_low,
            device,
            cfg.infer_k,
            cfg.theta,
        )

        metrics = compute_all_metrics(
            logits_orig,
            logits_clamped,
            hidden_orig,
            hidden_clamped,
            input_ids,
            attention_mask,
        )
        for k, v in metrics.items():
            accum[k] += v

    n_tok = accum["n_tokens"]
    if n_tok == 0:
        return {
            "ppl_ratio": 1.0,
            "top1_preservation": 1.0,
            "cosine_similarity": 1.0,
            "entropy_change": 0.0,
            "n_tokens": 0,
        }

    mean_ce_orig = accum["ce_sum_orig"] / n_tok
    mean_ce_clamp = accum["ce_sum_clamp"] / n_tok
    ppl_orig = math.exp(min(mean_ce_orig, 20.0))
    ppl_clamp = math.exp(min(mean_ce_clamp, 20.0))

    return {
        "ppl_ratio": ppl_clamp / max(ppl_orig, 1e-8),
        "top1_preservation": accum["top1_match"] / n_tok,
        "cosine_similarity": accum["cos_sum"] / max(accum["n_tokens_cos"], 1e-8),
        "entropy_change": accum["entropy_delta_sum"] / n_tok,
        "n_tokens": int(n_tok),
    }


def main():
    cfg = parse_experiment("side_effects")
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ---- Load discovery results ----
    logger.info("Loading feature discovery from %s", cfg.discovery_path)
    discovery = load_discovery(cfg)
    all_features = (
        discovery["chosen_preferring_features"] + discovery["rejected_preferring_features"]
    )

    tokenizer, language_model, sae, selector, layer_spec = load_scope(cfg)
    dataloader = loader_for(cfg, tokenizer)
    dataset = dataloader.dataset
    effective_tokens_per_batch = cfg.batch_size * cfg.max_length * 0.7
    max_batches = max(1, int(math.ceil(cfg.target_tokens / effective_tokens_per_batch)))
    logger.info("Dataset: %d chunks | max %d batches per config", len(dataset), max_batches)

    # ---- Measure side effects ----
    total_configs = len(all_features) * len(cfg.strengths) * 2
    logger.info(
        "Total configs: %d features × %d strengths × 2 dirs = %d",
        len(all_features),
        len(cfg.strengths),
        total_configs,
    )

    results = []
    t_start = time.time()
    pbar = tqdm(total=total_configs, desc="Side effects", unit="config")

    for feat_info in all_features:
        feat_idx = feat_info["feature_idx"]
        feat_type = feat_info["type"]

        for strength in cfg.strengths:
            for direction in ("amplify", "suppress"):
                metrics = measure_side_effects_for_feature(
                    feature_idx=feat_idx,
                    strength=strength,
                    direction=direction,
                    language_model=language_model,
                    sae=sae,
                    cfg=cfg,
                    selector=selector,
                    dataloader=dataloader,
                    device=device,
                    max_batches=max_batches,
                )
                results.append(
                    {
                        "feature_idx": feat_idx,
                        "feature_type": feat_type,
                        "direction": direction,
                        "strength": strength,
                        **metrics,
                    }
                )
                pbar.update(1)
                pbar.set_postfix(
                    ppl_ratio=f"{metrics['ppl_ratio']:.3f}",
                    entropy_change=f"{metrics['entropy_change']:.4f}",
                    cos=f"{metrics['cosine_similarity']:.4f}",
                    top1=f"{metrics['top1_preservation']:.3f}",
                )
                torch.cuda.empty_cache()

    pbar.close()
    elapsed = time.time() - t_start

    # ---- Aggregate by (type, direction, strength) ----
    agg_groups = defaultdict(lambda: {k: [] for k in cfg.metrics})
    for r in results:
        key = (r["feature_type"], r["direction"], r["strength"])
        for k in cfg.metrics:
            agg_groups[key][k].append(r[k])

    aggregate = []
    for (feat_type, direction, strength), vals in sorted(agg_groups.items()):
        entry = {
            "feature_type": feat_type,
            "direction": direction,
            "strength": strength,
            "n_features": len(vals["ppl_ratio"]),
        }
        for k in cfg.metrics:
            arr = np.array(vals[k])
            entry[f"{k}_mean"] = float(arr.mean())
            entry[f"{k}_std"] = float(arr.std())
        aggregate.append(entry)

    # ---- Save ----
    output = {
        "sae_type": cfg.sae_type,
        "total_configs": len(results),
        "elapsed_seconds": elapsed,
        "target_tokens_per_config": cfg.target_tokens,
        "aggregate": aggregate,
        "per_feature_results": results,
        "config": {k: v for k, v in vars(cfg).items()},
    }
    output_path = os.path.join(cfg.output_dir, cfg.output_name)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Saved to %s", output_path)

    # ---- Print summary ----
    print("\n" + "=" * 79)
    print(f"CLAMP — SIDE EFFECT MEASUREMENT [{cfg.sae_type.upper()}]")
    print("=" * 79)
    print(f"  Configs: {len(results)}  |  Elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print()
    header = (
        f"  {'Type':<22} {'Dir':<10} {'Str':>5} {'PPL ratio':>10} "
        f"{'|ΔH|':>8} {'CosSim':>8} {'Top-1':>8}"
    )
    print(header)
    print("─" * len(header))
    for a in aggregate:
        print(
            f"  {a['feature_type']:<22} {a['direction']:<10} {a['strength']:5.0f} "
            f"{a['ppl_ratio_mean']:10.4f} {a['entropy_change_mean']:8.4f} "
            f"{a['cosine_similarity_mean']:8.4f} {a['top1_preservation_mean']:8.4f}"
        )
    print("=" * len(header))


if __name__ == "__main__":
    main()
