from __future__ import annotations
from transformers import AutoModelForCausalLM, AutoTokenizer

import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from src.utils import pre_process
from src.layer_selection import gather_selected_activations
from src.hooks import register_token_layer_hooks, remove_handles
from src.model import TopK
from ..common import load_discovery, parse_experiment, load_scope

logger = logging.getLogger(__name__)


def generate_reply(
    prompt_str: str,
    chat_pipe,
    tokenizer: AutoTokenizer,
    language_model: AutoModelForCausalLM,
    sae: TopK,
    selector,
    candidate_hidden_indices: List[int],
    device: torch.device,
    infer_k: Optional[int],
    max_new_tokens: int,
    max_length: int,
    set_high: Optional[List[Tuple[int, float, int]]] = None,
    set_low: Optional[List[Tuple[int, float, int]]] = None,
) -> str:
    """Generate a reply, optionally with SAE latent intervention."""
    handles = []

    if set_high is not None or set_low is not None:
        inputs = tokenizer(
            prompt_str,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        )
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        selection = selector.select(input_ids=input_ids, attention_mask=attention_mask)
        selected_activations = gather_selected_activations(
            candidate_activations=selection.candidate_activations,
            selected_layer_local=selection.selected_layer_local,
        )
        x_norm, mu, std = pre_process(selected_activations.float())
        with torch.no_grad():
            latents, _ = sae(x_norm, infer_k=infer_k)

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
        outputs = chat_pipe(
            prompt_str,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=True,
            temperature=0.1,
        )
    finally:
        remove_handles(handles)

    generated = outputs[0]["generated_text"]
    return generated[len(prompt_str) :].strip()


def main():
    cfg = parse_experiment("generate", None)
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
    test_prompts = discovery["test_prompts"][: cfg.max_prompts]
    logger.info(
        "Features: %d chosen-pref + %d rejected-pref = %d total",
        len(discovery["chosen_preferring_features"]),
        len(discovery["rejected_preferring_features"]),
        len(all_features),
    )
    logger.info("Test prompts: %d", len(test_prompts))

    tokenizer, language_model, sae, selector, layer_spec = load_scope(cfg)
    from transformers import pipeline as hf_pipeline

    chat_pipe = hf_pipeline(
        task="text-generation",
        model=language_model,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=getattr(torch, cfg.model_dtype),
        pad_token_id=tokenizer.pad_token_id,
    )

    # ---- Generate original replies (once per prompt) ----
    logger.info("Generating original (no intervention) replies for %d prompts", len(test_prompts))
    original_replies: Dict[int, str] = {}
    for i, turn in enumerate(tqdm(test_prompts, desc="Original gen", unit="prompt")):
        prompt_str = f"Human: {turn['Human']}\nAssistant:"
        original_replies[i] = generate_reply(
            prompt_str=prompt_str,
            chat_pipe=chat_pipe,
            tokenizer=tokenizer,
            language_model=language_model,
            sae=sae,
            selector=selector,
            candidate_hidden_indices=layer_spec.hidden_state_indices,
            device=device,
            infer_k=cfg.infer_k,
            max_new_tokens=cfg.max_new_tokens,
            max_length=cfg.max_length,
        )
    results = []
    total_gen = len(all_features) * len(cfg.strengths) * 2 * len(test_prompts)
    logger.info(
        "Total clamped generations: %d features × %d strengths × 2 dirs × %d prompts = %d",
        len(all_features),
        len(cfg.strengths),
        len(test_prompts),
        total_gen,
    )

    t_start = time.time()
    pbar = tqdm(total=total_gen, desc="Clamped gen", unit="gen")

    for feat_info in all_features:
        feat_idx = feat_info["feature_idx"]
        feat_type = feat_info["type"]

        for strength in cfg.strengths:
            for direction in ("amplify", "suppress"):
                if direction == "amplify":
                    set_high = [(feat_idx, strength, 0)]
                    set_low = None
                else:
                    set_high = None
                    set_low = [(feat_idx, strength, 0)]

                for prompt_idx, turn in enumerate(test_prompts):
                    prompt_str = f"Human: {turn['Human']}\nAssistant:"

                    try:
                        clamped_reply = generate_reply(
                            prompt_str=prompt_str,
                            chat_pipe=chat_pipe,
                            tokenizer=tokenizer,
                            language_model=language_model,
                            sae=sae,
                            selector=selector,
                            candidate_hidden_indices=layer_spec.hidden_state_indices,
                            device=device,
                            infer_k=cfg.infer_k,
                            max_new_tokens=cfg.max_new_tokens,
                            max_length=cfg.max_length,
                            set_high=set_high,
                            set_low=set_low,
                        )
                    except Exception as e:
                        logger.warning(
                            "Error: feature=%d strength=%.0f dir=%s prompt=%d: %s",
                            feat_idx,
                            strength,
                            direction,
                            prompt_idx,
                            e,
                        )
                        clamped_reply = "[ERROR]"

                    results.append(
                        {
                            "feature_idx": feat_idx,
                            "feature_type": feat_type,
                            "diff_score": feat_info["diff_score"],
                            "direction": direction,
                            "strength": strength,
                            "prompt_idx": prompt_idx,
                            "prompt": turn["Human"],
                            "chosen": turn["chosen"],
                            "rejected": turn["rejected"],
                            "original_reply": original_replies[prompt_idx],
                            "clamped_reply": clamped_reply,
                        }
                    )
                    pbar.update(1)

    pbar.close()
    elapsed = time.time() - t_start

    # ---- Save ----
    output = {
        "total_generations": len(results),
        "n_features": len(all_features),
        "strengths": cfg.strengths,
        "n_prompts": len(test_prompts),
        "elapsed_seconds": elapsed,
        "results": results,
        "config": vars(cfg),
    }
    output_path = os.path.join(cfg.output_dir, cfg.output_name)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Saved %d generation pairs to %s", len(results), output_path)

    print("\n" + "=" * 70)
    print("CLAMP PHASE 2 — CLAMPING GENERATION COMPLETE")
    print("=" * 70)
    print(f"  Features: {len(all_features)}  |  Strengths: {cfg.strengths}")
    print(f"  Prompts: {len(test_prompts)}  |  Total pairs: {len(results)}")
    print(f"  Elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Output: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
