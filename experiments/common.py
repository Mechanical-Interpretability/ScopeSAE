"""Shared model, provenance and I/O for optional ScopeSAE experiments."""

import math
import logging
from pathlib import Path
import yaml
from src.config import make_parser, resolve, ROOT
from src.pipeline import prepare_runtime, start_run
from src.scope import ScopeSAEBase


def parse_experiment(name, split="eval", argv=None):
    parser = make_parser(include_metrics=name != "side_effects")
    if name == "side_effects":
        # Use a batch size of eight for side-effect measurements unless explicitly set.
        parser.measurement_batch = 8
        parser.description = (
            "Measure PPL ratio, entropy change, final-layer cosine similarity "
            "and top-1 preservation rate after feature steering."
        )
    if name == "kl_finetune":
        parser.add_argument("--lambda_kl", type=float, default=0.1)
        parser.add_argument("--kl_steps", type=int, default=2441)
        parser.add_argument("--kl_lr", type=float, default=0.00005)
    if name in ("orthogonality", "side_effects"):
        parser.add_argument(
            "--target_tokens", type=int, default=100000 if name == "orthogonality" else 50000
        )
    if name == "discover":
        parser.add_argument(
            "--conversation_path", default=str(ROOT / "datasets" / "hh-rlhf" / "conversation.json")
        )
        parser.add_argument("--n_features", type=int, default=20)
        parser.add_argument("--test_split", type=float, default=0.2)
    if name in ("generate", "side_effects"):
        parser.add_argument("--discovery_path", required=True)
        parser.add_argument("--strengths", nargs="+", type=float, default=[10, 20])
    if name == "generate":
        parser.add_argument("--max_prompts", type=int, default=50)
        parser.add_argument("--max_new_tokens", type=int, default=128)
    cfg = resolve(argv, parser=parser, experiment=True)
    if name == "side_effects":
        cfg.metrics = ["ppl_ratio", "entropy_change", "cosine_similarity", "top1_preservation"]
    if (cfg.model, cfg.selection_mode, cfg.label_source) != ("ScopeSAE", "base", "ground_truth"):
        raise ValueError("These experiments require a ScopeSAE Base ground_truth checkpoint")
    for key, step in [
        ("conversation_path", "download.py --dataset hh-rlhf"),
        ("discovery_path", "experiments.clamp.discover"),
    ]:
        if hasattr(cfg, key) and not Path(getattr(cfg, key)).is_file():
            raise FileNotFoundError(f"Missing {key}. Run {step} first.")
    if name == "kl_finetune":
        cfg.train_steps = cfg.kl_steps
        cfg.learning_rate = cfg.lr = cfg.kl_lr
        if cfg.lr <= 0 or cfg.train_steps < 1:
            raise ValueError("KL steps and learning rate must be positive")
    if hasattr(cfg, "target_tokens"):
        cfg.eval_steps = max(
            1, math.ceil(cfg.target_tokens / (cfg.batch_size * cfg.max_length * 0.7))
        )
    if name == "causal_injection" and cfg.infer_k is None:
        cfg.infer_k = cfg.k
    prepare_runtime(cfg, (split,) if split else ())
    cfg.stage = name
    cfg.save_score_tensors = False
    cfg.SAE_path = cfg.checkpoint_path
    if split:
        cfg.max_steps = getattr(cfg, split + "_steps")
        cfg.data_path = str(Path(cfg.data_root) / split)
    root = start_run(cfg)
    names = {
        "discover": "feature_discovery.json",
        "generate": "generation_results.json",
        "side_effects": "side_effects.json",
    }
    if name in names:
        cfg.output_name = names[name]
        cfg.sae_type = "scope"
    directory = root / ("clamp" if name in names else name)
    directory.mkdir()
    cfg.output_dir = str(directory)
    cfg.results_dir = str(directory / "selection")
    (root / "config.yaml").write_text(yaml.safe_dump(vars(cfg), sort_keys=False))
    logging.basicConfig(level=logging.INFO)
    logging.info("Output directory %s", directory)
    return cfg


def load_scope(cfg):
    base = ScopeSAEBase(cfg)
    base.load_for_inference(cfg.SAE_path)
    return base.tokenizer, base.language_model, base.sae, base.selector, base.layer_spec


def check_source(directory):
    for name in ("causal_injection_results.json", "per_batch_details.csv"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Run experiments.causal_injection first.")


def load_discovery(cfg):
    import json

    discovery = json.loads(Path(cfg.discovery_path).read_text())
    required = ["chosen_preferring_features", "rejected_preferring_features"]
    if cfg.stage == "generate":
        required.append("test_prompts")
    if not all(discovery.get(key) for key in required):
        raise ValueError(
            "Incomplete feature_discovery.json. Run experiments.clamp.discover with enough turns."
        )
    source = discovery.get("config", {})
    for key in ("k", "hidden_size", "latent_size", "language_model"):
        if key in source and source[key] != getattr(cfg, key):
            raise ValueError(f"Discovery {key} differs from checkpoint")
    return discovery
