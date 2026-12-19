"""Run training, evaluation and feature extraction. Each run writes to its own results directory."""

import gc
import time
import json
import logging
import os
from argparse import Namespace
from datetime import datetime
from pathlib import Path
import torch
import yaml
from .config import ROOT, SCOPE_METHODS
from .data import check_data
from .utils import save_json, set_seed
from .train import ScopeTrainer, train_baseline
from .evaluate import ScopeEvaluator, BaselineEvaluator
from .apply import ScopeApplier, BaselineApplier

log = logging.getLogger(__name__)


def model_directory(cfg):
    if cfg.model_path:
        if not Path(cfg.model_path).is_dir():
            raise FileNotFoundError(cfg.model_path)
        return str(Path(cfg.model_path).resolve())
    from huggingface_hub import snapshot_download

    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(cfg.repo_id, local_files_only=True)
    except LocalEntryNotFoundError as exc:
        raise FileNotFoundError(
            f"Cannot find {cfg.repo_id} locally. Run download.py or set --model_path."
        ) from exc


def prepare_runtime(cfg, splits):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    local = bool(cfg.model_path)
    cfg.model_path = model_directory(cfg)
    cfg.model_revision = None if local else Path(cfg.model_path).name
    cfg.model_source = "local" if local else cfg.repo_id
    cfg.implementation_version = "1"
    cfg.torch_version = str(torch.__version__)
    if cfg.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check PyTorch and --device.")
        with torch.cuda.device(cfg.device):
            if cfg.model_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("The selected LLM requires BF16 on this device.")
    cfg.data_root = cfg.data_path or str(ROOT / "datasets" / cfg.dataset)
    check_data(cfg, cfg.data_root, splits)
    manifest = Path(cfg.data_root) / "manifest.json"
    cfg.data_revision = None
    if splits and manifest.is_file():
        meta = json.loads(manifest.read_text())
        cfg.data_revision = meta.get("revision")
        cfg.data_manifest = str(manifest)
    cfg.input_chunks = {split: getattr(cfg, split + "_steps") * cfg.batch_size for split in splits}
    if cfg.checkpoint_path and not Path(cfg.checkpoint_path).is_file():
        raise FileNotFoundError(cfg.checkpoint_path)


def start_run(cfg):
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = (
        cfg.run_name
        or f"{cfg.model}_{cfg.language_model}_{cfg.dataset}_{cfg.selection_mode}_{cfg.label_source}_k{cfg.k}_b{cfg.batch_size}_seed{cfg.seed}_{suffix}"
    )
    root = Path(cfg.output_dir)
    run_dir = root / "results" / name
    for file in [root / "SAE_models" / (name + ".pt"), root / "contexts" / (name + ".json")]:
        if file.exists():
            raise FileExistsError(file)
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg.run_name = name
    cfg.run_dir = str(run_dir)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(vars(cfg), sort_keys=False))
    return run_dir


def stage_config(cfg, stage, checkpoint=None, metric=None):
    c = Namespace(**vars(cfg))
    split = "train" if stage == "train" else "eval"
    c.data_path = str(Path(c.data_root) / split)
    c.max_steps = getattr(c, split + "_steps")
    c.SAE_path = checkpoint
    c.output_dir = str(Path(cfg.output_dir) / "SAE_models")
    c.metric = metric
    c.results_dir = str(Path(cfg.run_dir) / "selection")
    if stage != "train":
        c.save_score_tensors = False
        c.run_name = metric or "apply"
    return c


def train(cfg):
    c = stage_config(cfg, "train")
    Path(c.output_dir).mkdir(parents=True, exist_ok=True)
    if cfg.model in SCOPE_METHODS:
        # ScopeTrainer.run() sets the seed after the SAE weights have been initialized.
        loss, path = ScopeTrainer(c).run()
        summary = Path(c.results_dir) / c.run_name / "summary.json"
        if summary.exists():
            save_json(
                json.loads(summary.read_text()), str(Path(c.run_dir) / "layer_statistics.json")
            )
    else:
        loss, path = train_baseline(c)
    log.info("Checkpoint %s (last loss %g)", path, loss)
    return path


def evaluate(cfg, checkpoint):
    report = {
        "checkpoint": checkpoint,
        "dataset": cfg.dataset,
        "model": cfg.model,
        "language_model": cfg.language_model,
        "infer_k": cfg.infer_k,
        "eval_steps": cfg.eval_steps,
        "metrics": {},
        "data_root": cfg.data_root,
        "data_revision": cfg.data_revision,
        "model_revision": cfg.model_revision,
        "batch_size": cfg.batch_size,
        "selection_mode": cfg.selection_mode,
        "label_source": cfg.label_source,
        "DeltaCE_reference": "reconstructed CE minus original CE, all shifted positions",
        "KLDiv_reduction": "batchmean",
        "FeatureUtil_population": "all latent positions",
    }
    path = Path(cfg.run_dir) / "evaluation.json"
    evaluator = ScopeEvaluator if cfg.model in SCOPE_METHODS else BaselineEvaluator
    started = time.monotonic()
    for metric in cfg.metrics:
        set_seed(cfg.seed)
        c = stage_config(cfg, "evaluate", checkpoint, metric)
        score = float(evaluator(c).run())
        report["metrics"][metric] = score
        log.info("%s = %.8g", metric, score)
        release()
    report["elapsed_seconds"] = time.monotonic() - started
    save_json(report, str(path))
    log.info("Metrics: %s", path)
    return report, str(path)


def apply(cfg, checkpoint):
    set_seed(cfg.seed)
    c = stage_config(cfg, "apply", checkpoint)
    applier = ScopeApplier if cfg.model in SCOPE_METHODS else BaselineApplier
    path = Path(cfg.output_dir) / "contexts" / (cfg.run_name + ".json")
    count, output = applier(c).get_context(
        threshold=c.threshold,
        max_length=c.context_max_length,
        max_per_token=c.context_max_per_token,
        lines=c.context_min_lines,
        output_path=str(path),
    )
    save_json(
        {"checkpoint": checkpoint, "total_latents": count, "contexts": output},
        str(Path(cfg.run_dir) / "apply.json"),
    )
    log.info("Contexts: %s (%s features)", output, count)
    return count, output


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(cfg):
    splits = {
        "all": ("train", "eval"),
        "train": ("train",),
        "evaluate": ("eval",),
        "apply": ("eval",),
    }
    prepare_runtime(cfg, splits[cfg.stage])
    root = start_run(cfg)
    handler = logging.FileHandler(root / "train.log")
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()
    logger.addHandler(handler)
    started = time.monotonic()
    progress = {"completed_stages": [], "checkpoint": cfg.checkpoint_path}

    def record(stage):
        progress["completed_stages"].append(stage)
        progress["elapsed_seconds"] = time.monotonic() - started
        save_json(progress, str(root / "run.json"))

    try:
        log.info("Run %s: %s", root, vars(cfg))
        checkpoint = cfg.checkpoint_path
        if cfg.stage in ("all", "train"):
            checkpoint = train(cfg)
            progress["checkpoint"] = checkpoint
            record("train")
            release()
        if cfg.stage in ("all", "evaluate"):
            evaluate(cfg, checkpoint)
            record("evaluate")
        if cfg.stage in ("all", "apply"):
            apply(cfg, checkpoint)
            record("apply")
        return root
    except Exception:
        log.exception("Run failed. Completed stages %s", progress["completed_stages"])
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
        release()
