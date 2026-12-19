"""Resolve CLI, YAML and checkpoint identity without starting an experiment."""

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List

import yaml

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ScopeSAE", "TopK", "RouteSAE", "ReLU", "Gated", "ActivationPatching")
METRICS = ("NormMSE", "KLDiv", "DeltaCE", "Recovered", "DictCosSim", "FeatureUtil")
PROFILES = {
    "llama1b": ("meta-llama/Llama-3.2-1B-Instruct", 16, 2048, "float32", 16),
    "qwen05b": ("Qwen/Qwen2.5-0.5B-Instruct", 24, 896, "float32", 16),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 28, 3584, "bfloat16", 8),
    "llama8b": ("meta-llama/Llama-3.1-8B-Instruct", 32, 4096, "bfloat16", 8),
}
DATASETS = {
    "openwebtext2": "segyges/OpenWebText2",
    "openwebtext": "Skylion007/openwebtext",
    "fineweb": "HuggingFaceFW/fineweb",
}
SCOPE_METHODS = {"ScopeSAE", "ActivationPatching"}
FIXED = {"TopK", "Gated", "ReLU"}


@dataclass
class LayerSelectionSpec:
    """
    Resolved layer specification for selection/injection.

    `hidden_state_indices` follows HuggingFace `outputs.hidden_states` indexing:
    - 0 is embedding output
    - i in [1, n_layers] corresponds to transformer layer i-1 output
    """

    hidden_state_indices: List[int]
    model_layer_indices: List[int]


def resolve_layer_selection_spec(
    selection_layer_mode="middle", n_layers=16, selection_custom_layers=None
):
    if selection_layer_mode != "middle" or selection_custom_layers or n_layers < 4:
        raise ValueError("Expected the middle candidate range.")
    indices = list(range(n_layers // 4, n_layers * 3 // 4 + 1))
    return LayerSelectionSpec(indices, [i - 1 for i in indices])


def make_parser(download=False, *, include_metrics=True):
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    choices = dict(
        model=METHODS,
        language_model=tuple(PROFILES),
        dataset=tuple(DATASETS) + (("hh-rlhf",) if download else ()),
        selection_mode=("base", "top3lcb"),
        label_source=("ground_truth", "model_argmax"),
        stage=("all", "train", "evaluate", "apply"),
    )
    for name, options in choices.items():
        parser.add_argument("--" + name, choices=options)
    for key in ("model_path", "data_path", "checkpoint_path", "output_dir", "run_name", "device"):
        parser.add_argument("--" + key)
    for key in (
        "batch_size",
        "max_length",
        "train_tokens",
        "eval_tokens",
        "train_steps",
        "eval_steps",
        "seed",
        "k",
        "infer_k",
        "layer",
        "context_max_length",
        "context_max_per_token",
        "context_min_lines",
        "score_tensor_max_batches",
        "workers",
    ):
        parser.add_argument("--" + key, type=int)
    for key in ("learning_rate", "lamda", "threshold"):
        parser.add_argument("--" + key, type=float)
    for key in ("full_dataset", "save_score_tensors"):
        parser.add_argument("--" + key, action=argparse.BooleanOptionalAction)
    parser.add_argument("--theta", type=float, help="Optional baseline inference threshold")
    parser.add_argument("--aggre", choices=("sum", "mean"))
    if include_metrics:
        parser.add_argument("--metrics", nargs="+", choices=METRICS)
    return parser


def read_checkpoint(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a state_dict or ScopeSAE checkpoint")
    return state


def restore_identity(c, explicit):
    state = read_checkpoint(c["checkpoint_path"])
    meta = state.get("config", {})
    if not meta:
        required = {"model", "language_model"}
        if c["model"] in FIXED:
            required.add("layer")
        if c["model"] not in ("Gated", "ReLU"):
            required.add("k")
        if c.get("selection_mode") == "top3lcb":
            raise ValueError("Top3-LCB requires the saved EMA state")
        if not required.issubset(explicit):
            raise ValueError(
                "Bare state_dict: specify the original settings on CLI: "
                + ", ".join(sorted(required))
            )
        return
    meta = dict(meta)
    if meta.get("selection_method") not in (None, "grad_residual", "activation_patching"):
        raise ValueError("Unsupported checkpoint selector")
    if meta.get("selection_method") == "activation_patching":
        if (
            meta.get("patch_baseline") != "skip"
            or meta.get("patch_scope", "all_tokens") != "all_tokens"
        ):
            raise ValueError("Only skip patching checkpoints are supported")
        meta["model"] = "ActivationPatching"
    elif meta.get("selection_method") == "grad_residual":
        meta.setdefault("model", "ScopeSAE")
    if meta.get("selection_mode") == "top3lcb" and not state.get("selector_state"):
        raise ValueError("Top3-LCB requires the saved EMA state")
    if meta.get("model") == "Vanilla":
        meta["model"] = "ReLU"
    if meta.get("model") == "ScopeSAE":
        meta.setdefault(
            "label_source",
            state.get("selection_label_source", meta.get("selection_label_source", "ground_truth")),
        )
    if meta.get("language_model") not in PROFILES:
        for name, (_, layers, width, _, _) in PROFILES.items():
            if (meta.get("n_layers"), meta.get("hidden_size")) == (layers, width):
                meta["language_model"] = name
                break
    if meta.get("language_model") not in PROFILES:
        if "language_model" not in explicit:
            raise ValueError("Checkpoint needs an explicit --language_model")
        meta.pop("language_model", None)
    if not meta.get("model") and "model" not in explicit:
        raise ValueError("Checkpoint needs an explicit --model")
    if meta.get("model") == "RouteSAE" and meta.get("routing", "hard") != "hard":
        raise ValueError("This pipeline uses hard routing for RouteSAE")
    for key in (
        "model",
        "language_model",
        "k",
        "layer",
        "selection_mode",
        "label_source",
        "aggre",
        "lamda",
    ):
        if meta.get(key) is not None:
            if key in explicit and c.get(key) != meta[key]:
                raise ValueError(f"Checkpoint conflicts with --{key}: {meta[key]}")
            c[key] = meta[key]


def resolve(argv=None, *, download=False, parser=None, experiment=False):
    parser = parser or make_parser(download)
    cli = vars(parser.parse_args(argv))
    defaults = yaml.safe_load((ROOT / "config.yaml").read_text())
    user = yaml.safe_load(Path(cli.pop("config")).expanduser().read_text()) or {}
    options = {a.dest: a for a in parser._actions}
    if "metrics" not in options:
        # A shared YAML file can also contain the main evaluation metric list.
        user.pop("metrics", None)
    unknown = user.keys() - options.keys()
    if unknown:
        raise ValueError(f"Unknown YAML options: {sorted(unknown)}")
    c = dict(
        aggre="sum",
        theta=None,
        stage="all",
        run_name=None,
        metrics=list(METRICS),
        layer=None,
        train_steps=None,
        eval_steps=None,
        lamda=2.0,
        save_score_tensors=True,
        score_tensor_max_batches=20,
        workers=4,
    )
    c.update(defaults)
    c.update(user)
    c.update(cli)
    if c["batch_size"] is None and getattr(parser, "measurement_batch", None):
        c["batch_size"] = parser.measurement_batch
    if any(c.get(k) == "" for k in ("model_path", "data_path", "checkpoint_path")):
        raise ValueError("Use null or a valid local path")
    if not c["output_dir"]:
        raise ValueError("output_dir must be a path")
    if not download and (c["stage"] in ("evaluate", "apply") or experiment):
        if not c["checkpoint_path"]:
            raise ValueError("Provide --checkpoint_path")
        c["checkpoint_path"] = str(Path(c["checkpoint_path"]).expanduser().resolve())
        explicit = set(cli) | {k for k, v in user.items() if v != defaults.get(k) and v is not None}
        restore_identity(c, explicit)
    elif not download and c["checkpoint_path"]:
        raise ValueError("Use --stage evaluate or apply with an existing checkpoint")
    for key, value in c.items():
        action = options.get(key)
        if value is None or action is None:
            continue
        if action.choices:
            values = value if key == "metrics" else [value]
            if (
                not isinstance(values, list)
                or not values
                or any(v not in action.choices for v in values)
            ):
                raise ValueError(f"Invalid {key}: {value}")
        if isinstance(action, argparse.BooleanOptionalAction) and not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false")
    m = c["model"]
    if m != "ScopeSAE" and (c["selection_mode"] != "base" or c["label_source"] != "ground_truth"):
        raise ValueError("Selection variants require ScopeSAE")
    if c["theta"] is not None and (m in SCOPE_METHODS or c["infer_k"] is not None):
        raise ValueError("--theta is a baseline inference option incompatible with --infer_k")
    if m != "RouteSAE" and ("aggre" in cli or c["aggre"] != "sum"):
        raise ValueError("--aggre only applies to RouteSAE")
    if "lamda" in cli and m not in ("Gated", "ReLU"):
        raise ValueError("--lamda is for Gated and ReLU")
    lcb = c["selection_mode"] == "top3lcb"
    if lcb and c["label_source"] != "ground_truth":
        raise ValueError("Top3-LCB and model_argmax were separate experiments")
    if c["layer"] is not None and m not in FIXED:
        raise ValueError("--layer only applies to fixed-layer methods")
    repo, n, h, dtype, batch = PROFILES[c["language_model"]]
    if c["batch_size"] is None:
        c["batch_size"] = batch
    if m in FIXED and c["layer"] is None:
        c["layer"] = (11 * n + 8) // 16
    if m in FIXED and not 1 <= c["layer"] < n:
        raise ValueError("Use an intermediate hidden state in [1, n_layers-1]")
    for key in (
        "batch_size",
        "max_length",
        "k",
        "train_tokens",
        "eval_tokens",
        "context_max_per_token",
        "context_max_length",
    ):
        if type(c[key]) != int or c[key] < 1:
            raise ValueError(f"Invalid {key}")
    if (
        c["score_tensor_max_batches"] < 0
        or c["context_min_lines"] < 0
        or c["max_length"] < 2
        or c["workers"] < 0
        or c["learning_rate"] <= 0
        or c["lamda"] < 0
    ):
        raise ValueError("Invalid sequence length, worker count or optimizer setting")
    if c["k"] > 8 * h or (c["infer_k"] is not None and not 1 <= c["infer_k"] <= 8 * h):
        raise ValueError("Invalid k or infer_k")
    for split in ("train", "eval"):
        key = split + "_steps"
        if c[key] is None:
            c[key] = c[split + "_tokens"] // (c["batch_size"] * c["max_length"])
        if type(c[key]) != int or c[key] <= 0:
            raise ValueError(f"{split} budget must cover a full batch")
    if c["run_name"] is not None and (
        not c["run_name"]
        or Path(c["run_name"]).name != c["run_name"]
        or c["run_name"] in (".", "..")
    ):
        raise ValueError("Use a single run name without path separators")
    for key in ("model_path", "data_path", "checkpoint_path", "output_dir"):
        if c[key]:
            c[key] = str(Path(c[key]).expanduser().resolve())
    c.update(
        repo_id=repo,
        n_layers=n,
        hidden_size=h,
        latent_size=8 * h,
        model_dtype=dtype,
        lr=c["learning_rate"],
        betas=(0.9, 0.999),
        steps=10,
        num_epochs=1,
        routing="hard",
        selection_method="activation_patching" if m == "ActivationPatching" else "grad_residual",
        selection_granularity="token",
        selection_layer_mode="middle",
        selection_custom_layers=None,
        selection_norm="zscore",
        selection_target="all",
        selection_topk=3 if lcb else 1,
        selection_stability_method="lcb" if lcb else "none",
        selection_lcb_beta=0.99,
        selection_lcb_lambda=1.0,
        selection_lcb_warmup_steps=100,
        selection_lcb_score_source="aggregated",
    )
    spec = resolve_layer_selection_spec(n_layers=n)
    c["hidden_indices"] = [c["layer"]] if m in FIXED else spec.hidden_state_indices
    c["block_indices"] = [i - 1 for i in c["hidden_indices"]]
    if m == "ActivationPatching":
        c["patch_baseline"] = "skip"
    return argparse.Namespace(**c)
