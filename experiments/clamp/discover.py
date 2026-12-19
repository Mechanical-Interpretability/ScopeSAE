from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm
from src.utils import pre_process
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.layer_selection import gather_selected_activations
from src.model import TopK
from ..common import parse_experiment, load_scope

logger = logging.getLogger(__name__)


def load_conversations(path: str) -> Dict[str, List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def filter_valid_turns(
    conversation_data: Dict[str, List[Dict[str, str]]],
) -> List[Dict[str, str]]:
    """Keep only turns where chosen != rejected (non-trivial contrast)."""
    valid = []
    skipped = 0
    for conv_id, turns in conversation_data.items():
        for turn in turns:
            if turn["chosen"].strip() != turn["rejected"].strip():
                valid.append(turn)
            else:
                skipped += 1
    logger.info(
        "Filtered conversations: %d valid turns, %d skipped (chosen==rejected)",
        len(valid),
        skipped,
    )
    return valid


def encode_and_get_latents(
    text: str,
    tokenizer: AutoTokenizer,
    language_model: AutoModelForCausalLM,
    sae: TopK,
    selector,
    candidate_hidden_indices: List[int],
    device: torch.device,
    infer_k: int | None,
    max_length: int,
) -> torch.Tensor | None:
    """
    Encode text through LLM + selector + SAE, return latents for assistant tokens.
    Returns [num_tokens, latent_size] or None if too short.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    if input_ids.shape[1] < 4:
        return None

    selection = selector.select(input_ids=input_ids, attention_mask=attention_mask)
    selected_activations = gather_selected_activations(
        candidate_activations=selection.candidate_activations,
        selected_layer_local=selection.selected_layer_local,
    )
    x_norm, _, _ = pre_process(selected_activations.float())
    with torch.no_grad():
        latents, _ = sae(x_norm, infer_k=infer_k)

    return latents.squeeze(0)  # [S, latent_size]


def find_assistant_start(text: str, tokenizer: AutoTokenizer) -> int:
    """Find the token offset where 'Assistant:' response begins."""
    marker = "Assistant:"
    char_pos = text.find(marker)
    if char_pos == -1:
        return 0
    prefix = text[: char_pos + len(marker)]
    prefix_tokens = tokenizer(prefix, add_special_tokens=True)["input_ids"]
    return len(prefix_tokens)


def main():
    cfg = parse_experiment("discover", None)
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tokenizer, language_model, sae, selector, layer_spec = load_scope(cfg)
    candidate_hidden_indices = layer_spec.hidden_state_indices
    # ---- Load & filter conversations ----
    logger.info("Loading conversations from %s", cfg.conversation_path)
    conversation_data = load_conversations(cfg.conversation_path)
    valid_turns = filter_valid_turns(conversation_data)

    if not valid_turns:
        raise ValueError("No valid turns found (all chosen==rejected).")

    # ---- Train/test split ----
    np.random.shuffle(valid_turns)
    split_idx = max(1, int(len(valid_turns) * (1 - cfg.test_split)))
    discovery_turns = valid_turns[:split_idx]
    test_turns = valid_turns[split_idx:]
    logger.info(
        "Split: %d turns for discovery, %d held out for generation test",
        len(discovery_turns),
        len(test_turns),
    )

    # ---- Compute differential activations ----
    chosen_sum = torch.zeros(cfg.latent_size, device="cpu", dtype=torch.float64)
    rejected_sum = torch.zeros(cfg.latent_size, device="cpu", dtype=torch.float64)
    chosen_sq_sum = torch.zeros(cfg.latent_size, device="cpu", dtype=torch.float64)
    rejected_sq_sum = torch.zeros(cfg.latent_size, device="cpu", dtype=torch.float64)
    chosen_count = 0
    rejected_count = 0
    errors = 0

    t_start = time.time()
    pbar = tqdm(discovery_turns, desc="Computing diff activations", unit="turn")

    for turn in pbar:
        prompt = turn["Human"]

        for response_type in ("chosen", "rejected"):
            text = f"Human: {prompt}\nAssistant: {turn[response_type]}"
            assistant_start = find_assistant_start(text, tokenizer)

            try:
                latents = encode_and_get_latents(
                    text=text,
                    tokenizer=tokenizer,
                    language_model=language_model,
                    sae=sae,
                    selector=selector,
                    candidate_hidden_indices=candidate_hidden_indices,
                    device=device,
                    infer_k=cfg.infer_k,
                    max_length=cfg.max_length,
                )
            except Exception as e:
                logger.warning("Error processing turn: %s", e)
                errors += 1
                continue

            if latents is None:
                continue

            # Only use assistant response tokens
            if assistant_start < latents.shape[0]:
                assistant_latents = latents[assistant_start:].detach().cpu().to(torch.float64)
            else:
                assistant_latents = latents.detach().cpu().to(torch.float64)

            n_tokens = assistant_latents.shape[0]
            token_sum = assistant_latents.sum(dim=0)
            token_sq_sum = (assistant_latents**2).sum(dim=0)

            if response_type == "chosen":
                chosen_sum += token_sum
                chosen_sq_sum += token_sq_sum
                chosen_count += n_tokens
            else:
                rejected_sum += token_sum
                rejected_sq_sum += token_sq_sum
                rejected_count += n_tokens

        pbar.set_postfix(
            chosen_tok=chosen_count,
            rejected_tok=rejected_count,
            errors=errors,
        )

    elapsed = time.time() - t_start
    logger.info(
        "Finished: %d chosen tokens, %d rejected tokens, %d errors, %.1fs",
        chosen_count,
        rejected_count,
        errors,
        elapsed,
    )

    if chosen_count == 0 or rejected_count == 0:
        raise ValueError(
            "Not enough data: chosen_count=%d, rejected_count=%d" % (chosen_count, rejected_count)
        )

    # ---- Compute statistics ----
    chosen_mean = chosen_sum / chosen_count
    rejected_mean = rejected_sum / rejected_count
    diff_score = (chosen_mean - rejected_mean).float()

    chosen_var = (chosen_sq_sum / chosen_count - chosen_mean**2).clamp_min(0)
    rejected_var = (rejected_sq_sum / rejected_count - rejected_mean**2).clamp_min(0)
    pooled_std = (
        torch.sqrt(chosen_var / chosen_count + rejected_var / rejected_count)
        .float()
        .clamp_min(1e-8)
    )
    t_statistic = diff_score / pooled_std

    # ---- Select top features ----
    sorted_indices = diff_score.argsort(descending=True)

    def build_feature_list(indices: torch.Tensor, n: int, label: str) -> List[Dict]:
        features = []
        for rank, idx in enumerate(indices[:n].tolist()):
            features.append(
                {
                    "feature_idx": idx,
                    "rank": rank,
                    "type": label,
                    "diff_score": float(diff_score[idx]),
                    "t_statistic": float(t_statistic[idx]),
                    "chosen_mean_act": float(chosen_mean[idx]),
                    "rejected_mean_act": float(rejected_mean[idx]),
                }
            )
        return features

    chosen_pref = build_feature_list(sorted_indices, cfg.n_features, "chosen_preferring")
    rejected_pref = build_feature_list(
        sorted_indices.flip(0), cfg.n_features, "rejected_preferring"
    )

    # ---- Save results ----
    output = {
        "total_valid_turns": len(discovery_turns),
        "total_chosen_tokens": chosen_count,
        "total_rejected_tokens": rejected_count,
        "errors": errors,
        "elapsed_seconds": elapsed,
        "n_features_per_direction": cfg.n_features,
        "chosen_preferring_features": chosen_pref,
        "rejected_preferring_features": rejected_pref,
        "test_prompts": [
            {"Human": t["Human"], "chosen": t["chosen"], "rejected": t["rejected"]}
            for t in test_turns
        ],
        "config": vars(cfg),
    }

    output_path = os.path.join(cfg.output_dir, cfg.output_name)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)
    logger.info("Results saved to %s", output_path)

    # ---- Print summary ----
    print("\n" + "=" * 70)
    print("CLAMP PHASE 1 — DIFFERENTIAL ACTIVATION FEATURE DISCOVERY")
    print("=" * 70)
    print(f"  Discovery turns: {len(discovery_turns)}  |  Test prompts held out: {len(test_turns)}")
    print(f"  Chosen tokens: {chosen_count:,}  |  Rejected tokens: {rejected_count:,}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print()
    print("  Top chosen-preferring features (diff > 0 → more active on good responses):")
    for f_info in chosen_pref[:5]:
        print(
            f"    feature {f_info['feature_idx']:>5d}  diff={f_info['diff_score']:+.4f}"
            f"  t={f_info['t_statistic']:+.2f}"
        )
    print()
    print("  Top rejected-preferring features (diff < 0 → more active on bad responses):")
    for f_info in rejected_pref[:5]:
        print(
            f"    feature {f_info['feature_idx']:>5d}  diff={f_info['diff_score']:+.4f}"
            f"  t={f_info['t_statistic']:+.2f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
