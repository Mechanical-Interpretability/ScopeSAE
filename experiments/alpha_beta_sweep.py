from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .common import check_source
from .causal_injection import ExactEvalCausalExperiment, eval_style_ce, project_parallel
from src.utils import set_seed

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def parse_float_grid(raw: str) -> List[float]:
    vals = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(float(item))
    if not vals:
        raise ValueError("Grid must contain at least one numeric value.")
    unique_sorted = sorted(set(vals))
    return unique_sorted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Exp3 Hypothesis 1")
    parser.add_argument(
        "--source_results_dir",
        type=str,
        required=True,
        help="Existing exact-exp3 results directory containing causal_injection_results.json and per_batch_details.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for verification outputs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for rerunning alpha/beta sweeps.",
    )
    parser.add_argument(
        "--alpha_grid",
        type=str,
        default="0,0.25,0.5,0.75,1.0",
        help="Comma-separated alpha values for r_parallel sweep.",
    )
    parser.add_argument(
        "--beta_grid",
        type=str,
        default="0,0.25,0.5,0.75,1.0",
        help="Comma-separated beta values for r_perp sweep.",
    )
    parser.add_argument(
        "--bootstrap_samples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples for step 1.",
    )
    parser.add_argument(
        "--stratify_bins",
        type=int,
        default=5,
        help="Number of quantile bins for batch-level stratified analysis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap and reruns.",
    )
    return parser


def load_source_config(source_dir: Path, device: str) -> SimpleNamespace:
    results_path = source_dir / "causal_injection_results.json"
    with results_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    cfg = dict(payload["config"])
    cfg["device"] = device
    cfg["output_dir"] = str(source_dir)
    cfg.setdefault("target_tokens", None)
    return SimpleNamespace(**cfg)


def read_source_batches(source_dir: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    csv_path = source_dir / "per_batch_details.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    key: (int(value) if key in {"batch_idx", "valid_tokens"} else float(value))
                    for key, value in row.items()
                }
            )
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return rows


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int, rng: np.random.Generator
) -> Dict[str, float]:
    n = len(values)
    sample_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[sample_idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "ci95_low": float(np.percentile(boot_means, 2.5)),
        "ci95_high": float(np.percentile(boot_means, 97.5)),
    }


def bootstrap_source_effects(
    source_rows: List[Dict[str, float]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    arr = lambda key: np.asarray([row[key] for row in source_rows], dtype=np.float64)
    harm_perp = arr("ce_recon_plus_r_perp") - arr("ce_sae_recon")
    benefit_par = arr("ce_sae_recon") - arr("ce_recon_plus_r_parallel")
    net_gain = arr("ce_clean") - arr("ce_sae_recon")
    interaction = (
        arr("ce_clean")
        - arr("ce_recon_plus_r_parallel")
        - arr("ce_recon_plus_r_perp")
        + arr("ce_sae_recon")
    )
    harm_minus_benefit = harm_perp - benefit_par

    rng = np.random.default_rng(seed)
    effects = {
        "harm_perp": bootstrap_mean_ci(harm_perp, n_boot, rng),
        "benefit_parallel": bootstrap_mean_ci(benefit_par, n_boot, rng),
        "net_gain": bootstrap_mean_ci(net_gain, n_boot, rng),
        "interaction": bootstrap_mean_ci(interaction, n_boot, rng),
        "harm_minus_benefit": bootstrap_mean_ci(harm_minus_benefit, n_boot, rng),
    }
    effects["batch_count"] = len(source_rows)
    effects["supports_hypothesis_1_by_means"] = bool(
        effects["harm_perp"]["mean"] > 0.0
        and effects["benefit_parallel"]["mean"] > 0.0
        and effects["net_gain"]["mean"] > 0.0
        and effects["harm_minus_benefit"]["mean"] > 0.0
    )
    return effects


class VerifyOneExperiment(ExactEvalCausalExperiment):
    def analyze_batch_grid(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        alpha_grid: Iterable[float],
        beta_grid: Iterable[float],
    ) -> Dict[str, Any]:
        batch_forward = self._sae_forward_on_selected(input_ids, attention_mask)
        z_t, g_t = self._compute_selected_hidden_and_grad(batch_forward)
        z_hat_t = batch_forward.x_hat_raw.detach()

        r_t = z_t - z_hat_t
        r_parallel = project_parallel(r_t, g_t)
        r_perp = r_t - r_parallel

        token_parallel_norm = r_parallel.norm(dim=-1)
        token_perp_norm = r_perp.norm(dim=-1)

        ce_grid: List[Dict[str, float]] = []
        for alpha in alpha_grid:
            for beta in beta_grid:
                replacement = z_hat_t + alpha * r_parallel + beta * r_perp
                logits = self._forward_with_replacement(batch_forward, replacement, is_zero=False)
                ce_val = eval_style_ce(logits, input_ids)
                ce_grid.append({"alpha": float(alpha), "beta": float(beta), "ce": float(ce_val)})

        clean_ce = eval_style_ce(batch_forward.clean_logits, input_ids)

        del batch_forward, z_t, g_t, z_hat_t, r_t, r_parallel, r_perp

        return {
            "grid": ce_grid,
            "valid_tokens": int(attention_mask.sum().item()),
            "clean_ce": float(clean_ce),
            "mean_parallel_norm": float(token_parallel_norm.mean().item()),
            "mean_perp_norm": float(token_perp_norm.mean().item()),
            "median_parallel_norm": float(token_parallel_norm.median().item()),
            "median_perp_norm": float(token_perp_norm.median().item()),
            "max_parallel_norm": float(token_parallel_norm.max().item()),
            "max_perp_norm": float(token_perp_norm.max().item()),
        }


def safe_lookup(grid_by_pair: Dict[tuple[float, float], float], alpha: float, beta: float) -> float:
    key = (round(alpha, 8), round(beta, 8))
    return grid_by_pair[key]


def quantile_bin_indices(values: np.ndarray, n_bins: int) -> np.ndarray:
    if len(values) == 0:
        raise ValueError("Cannot stratify empty value array.")
    n_bins = max(1, min(n_bins, len(values)))
    if n_bins == 1:
        return np.zeros(len(values), dtype=int)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, quantiles)
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-12
    return np.digitize(values, edges[1:-1], right=True)


def summarize_axis_scan(
    grid_rows: List[Dict[str, Any]],
    fixed_key: str,
    fixed_value: float,
    varying_key: str,
    baseline_ce: Dict[int, float],
) -> List[Dict[str, float]]:
    grouped: Dict[float, List[float]] = {}
    for row in grid_rows:
        if abs(row[fixed_key] - fixed_value) > 1e-8:
            continue
        grouped.setdefault(row[varying_key], []).append(row["ce"])

    summary = []
    for varying_value in sorted(grouped):
        ce_vals = np.asarray(grouped[varying_value], dtype=np.float64)
        deltas_vs_recon = []
        for row in grid_rows:
            if (
                abs(row[fixed_key] - fixed_value) <= 1e-8
                and abs(row[varying_key] - varying_value) <= 1e-8
            ):
                deltas_vs_recon.append(row["ce"] - baseline_ce[row["batch_idx"]])
        summary.append(
            {
                varying_key: float(varying_value),
                "mean_ce": float(ce_vals.mean()),
                "std_ce": float(ce_vals.std()),
                "mean_delta_vs_recon": float(np.mean(deltas_vs_recon)),
            }
        )
    return summary


def save_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_axis_scans(
    alpha_rows: List[Dict[str, float]],
    beta_rows: List[Dict[str, float]],
    clean_mean: float,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        [row["alpha"] for row in alpha_rows],
        [row["mean_ce"] for row in alpha_rows],
        marker="o",
        color="#2980b9",
        linewidth=2,
    )
    axes[0].axhline(clean_mean, color="#f39c12", linestyle="--", linewidth=1.2)
    axes[0].set_title("Add Back $r^{\\parallel}$")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("Mean CE")

    axes[1].plot(
        [row["beta"] for row in beta_rows],
        [row["mean_ce"] for row in beta_rows],
        marker="o",
        color="#c0392b",
        linewidth=2,
    )
    axes[1].axhline(clean_mean, color="#f39c12", linestyle="--", linewidth=1.2)
    axes[1].set_title("Add Back $r^{\\perp}$")
    axes[1].set_xlabel("beta")
    axes[1].set_ylabel("Mean CE")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_heatmap(
    alpha_grid: List[float],
    beta_grid: List[float],
    mean_ce_grid: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mean_ce_grid, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(beta_grid)))
    ax.set_xticklabels([f"{b:.2f}" for b in beta_grid])
    ax.set_yticks(range(len(alpha_grid)))
    ax.set_yticklabels([f"{a:.2f}" for a in alpha_grid])
    ax.set_xlabel("beta (scale on $r^{\\perp}$)")
    ax.set_ylabel("alpha (scale on $r^{\\parallel}$)")
    ax.set_title("Mean CE over $\\hat z + \\alpha r^{\\parallel} + \\beta r^{\\perp}$")

    for i in range(len(alpha_grid)):
        for j in range(len(beta_grid)):
            ax.text(
                j,
                i,
                f"{mean_ce_grid[i, j]:.3f}",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_stratified_rows(
    batch_rows: List[Dict[str, Any]],
    source_rows_by_idx: Dict[int, Dict[str, float]],
    n_bins: int,
) -> List[Dict[str, Any]]:
    batch_idx = np.asarray([row["batch_idx"] for row in batch_rows], dtype=np.int64)
    mean_parallel_norm = np.asarray(
        [row["mean_parallel_norm"] for row in batch_rows], dtype=np.float64
    )
    mean_perp_norm = np.asarray([row["mean_perp_norm"] for row in batch_rows], dtype=np.float64)

    harm_perp = np.asarray(
        [
            row["grid_by_pair"][(1.0, 0.0)] * 0.0
            + row["grid_by_pair"][(0.0, 1.0)]
            - row["grid_by_pair"][(0.0, 0.0)]
            for row in batch_rows
        ],
        dtype=np.float64,
    )
    benefit_parallel = np.asarray(
        [row["grid_by_pair"][(0.0, 0.0)] - row["grid_by_pair"][(1.0, 0.0)] for row in batch_rows],
        dtype=np.float64,
    )
    net_gain = np.asarray(
        [
            source_rows_by_idx[int(idx)]["ce_clean"] - source_rows_by_idx[int(idx)]["ce_sae_recon"]
            for idx in batch_idx
        ],
        dtype=np.float64,
    )

    par_bins = quantile_bin_indices(mean_parallel_norm, n_bins)
    perp_bins = quantile_bin_indices(mean_perp_norm, n_bins)

    rows: List[Dict[str, Any]] = []
    for family_name, bin_ids, norm_vals, effect_vals in [
        ("parallel", par_bins, mean_parallel_norm, benefit_parallel),
        ("perp", perp_bins, mean_perp_norm, harm_perp),
    ]:
        for bin_id in sorted(set(bin_ids.tolist())):
            mask = bin_ids == bin_id
            rows.append(
                {
                    "family": family_name,
                    "bin_idx": int(bin_id),
                    "count": int(mask.sum()),
                    "mean_norm": float(norm_vals[mask].mean()),
                    "norm_min": float(norm_vals[mask].min()),
                    "norm_max": float(norm_vals[mask].max()),
                    "mean_effect": float(effect_vals[mask].mean()),
                    "std_effect": float(effect_vals[mask].std()),
                    "mean_net_gain": float(net_gain[mask].mean()),
                }
            )
    return rows


def plot_stratified_rows(rows: List[Dict[str, Any]], output_path: Path) -> None:
    parallel_rows = sorted(
        [row for row in rows if row["family"] == "parallel"], key=lambda x: x["bin_idx"]
    )
    perp_rows = sorted([row for row in rows if row["family"] == "perp"], key=lambda x: x["bin_idx"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(
        [row["bin_idx"] for row in parallel_rows],
        [row["mean_effect"] for row in parallel_rows],
        marker="o",
        color="#2980b9",
        linewidth=2,
    )
    axes[0].set_title("Benefit from adding back $r^{\\parallel}$")
    axes[0].set_xlabel("Batch quantile bin")
    axes[0].set_ylabel("Mean effect on CE")

    axes[1].plot(
        [row["bin_idx"] for row in perp_rows],
        [row["mean_effect"] for row in perp_rows],
        marker="o",
        color="#c0392b",
        linewidth=2,
    )
    axes[1].set_title("Harm from adding back $r^{\\perp}$")
    axes[1].set_xlabel("Batch quantile bin")
    axes[1].set_ylabel("Mean effect on CE")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    source_dir = Path(args.source_results_dir).resolve()
    check_source(source_dir)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else source_dir.parent / "alpha_beta_sweep"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    alpha_grid = parse_float_grid(args.alpha_grid)
    beta_grid = parse_float_grid(args.beta_grid)
    if 0.0 not in alpha_grid or 1.0 not in alpha_grid:
        raise ValueError("alpha_grid must include 0 and 1 to recover recon / recon+r_parallel.")
    if 0.0 not in beta_grid or 1.0 not in beta_grid:
        raise ValueError("beta_grid must include 0 and 1 to recover recon / recon+r_perp.")

    source_rows = read_source_batches(source_dir)
    bootstrap = bootstrap_source_effects(source_rows, args.bootstrap_samples, args.seed)
    with (output_dir / "bootstrap_effects.json").open("w", encoding="utf-8") as f:
        json.dump(bootstrap, f, indent=4, ensure_ascii=False)

    cfg = load_source_config(source_dir, args.device)
    cfg.output_dir = str(output_dir)
    cfg.seed = args.seed

    logger.info("Loaded source config from %s", source_dir)
    logger.info("Alpha grid: %s", alpha_grid)
    logger.info("Beta grid : %s", beta_grid)
    logger.info("Bootstrap summary written to %s", output_dir / "bootstrap_effects.json")

    set_seed(args.seed)
    experiment = VerifyOneExperiment(cfg)

    batch_rows: List[Dict[str, Any]] = []
    t_start = time.time()
    pbar = tqdm(
        enumerate(experiment.dataloader),
        total=min(experiment.cfg.max_steps, len(experiment.dataloader)),
        desc="Exp3-Verify1",
        unit="batch",
    )

    for batch_idx, (input_ids, attention_mask) in pbar:
        if batch_idx >= experiment.cfg.max_steps:
            break

        input_ids = input_ids.to(experiment.device)
        attention_mask = attention_mask.to(experiment.device)
        result = experiment.analyze_batch_grid(input_ids, attention_mask, alpha_grid, beta_grid)

        grid_by_pair = {
            (round(item["alpha"], 8), round(item["beta"], 8)): float(item["ce"])
            for item in result["grid"]
        }
        batch_rows.append(
            {
                "batch_idx": batch_idx,
                "valid_tokens": result["valid_tokens"],
                "clean_ce": result["clean_ce"],
                "mean_parallel_norm": result["mean_parallel_norm"],
                "mean_perp_norm": result["mean_perp_norm"],
                "median_parallel_norm": result["median_parallel_norm"],
                "median_perp_norm": result["median_perp_norm"],
                "max_parallel_norm": result["max_parallel_norm"],
                "max_perp_norm": result["max_perp_norm"],
                "grid_by_pair": grid_by_pair,
            }
        )

        ce_recon = safe_lookup(grid_by_pair, 0.0, 0.0)
        ce_rpar = safe_lookup(grid_by_pair, 1.0, 0.0)
        ce_rperp = safe_lookup(grid_by_pair, 0.0, 1.0)
        pbar.set_postfix(
            recon=f"{ce_recon:.4f}",
            benefit_par=f"{(ce_recon - ce_rpar):+.4f}",
            harm_perp=f"{(ce_rperp - ce_recon):+.4f}",
        )

        if batch_idx % 3 == 0:
            torch.cuda.empty_cache()

    elapsed = time.time() - t_start

    source_rows_by_idx = {int(row["batch_idx"]): row for row in source_rows}
    if len(batch_rows) != len(source_rows_by_idx):
        logger.warning(
            "Grid rerun batches (%d) do not match source batch rows (%d). Summary will use overlap only.",
            len(batch_rows),
            len(source_rows_by_idx),
        )

    grid_detail_rows: List[Dict[str, Any]] = []
    baseline_recon = {}
    for row in batch_rows:
        batch_idx = row["batch_idx"]
        baseline_recon[batch_idx] = safe_lookup(row["grid_by_pair"], 0.0, 0.0)
        for alpha in alpha_grid:
            for beta in beta_grid:
                ce_val = safe_lookup(row["grid_by_pair"], alpha, beta)
                clean_ce = source_rows_by_idx[batch_idx]["ce_clean"]
                grid_detail_rows.append(
                    {
                        "batch_idx": batch_idx,
                        "valid_tokens": row["valid_tokens"],
                        "alpha": alpha,
                        "beta": beta,
                        "ce": ce_val,
                        "delta_vs_recon": ce_val - baseline_recon[batch_idx],
                        "delta_vs_clean": ce_val - clean_ce,
                        "mean_parallel_norm": row["mean_parallel_norm"],
                        "mean_perp_norm": row["mean_perp_norm"],
                    }
                )

    grid_csv = output_dir / "alpha_beta_grid.csv"
    save_csv(
        grid_csv,
        grid_detail_rows,
        [
            "batch_idx",
            "valid_tokens",
            "alpha",
            "beta",
            "ce",
            "delta_vs_recon",
            "delta_vs_clean",
            "mean_parallel_norm",
            "mean_perp_norm",
        ],
    )

    alpha_scan_rows = summarize_axis_scan(grid_detail_rows, "beta", 0.0, "alpha", baseline_recon)
    beta_scan_rows = summarize_axis_scan(grid_detail_rows, "alpha", 0.0, "beta", baseline_recon)
    save_csv(
        output_dir / "alpha_scan.csv",
        alpha_scan_rows,
        ["alpha", "mean_ce", "std_ce", "mean_delta_vs_recon"],
    )
    save_csv(
        output_dir / "beta_scan.csv",
        beta_scan_rows,
        ["beta", "mean_ce", "std_ce", "mean_delta_vs_recon"],
    )

    mean_ce_grid = np.zeros((len(alpha_grid), len(beta_grid)), dtype=np.float64)
    for i, alpha in enumerate(alpha_grid):
        for j, beta in enumerate(beta_grid):
            vals = [
                row["ce"]
                for row in grid_detail_rows
                if abs(row["alpha"] - alpha) <= 1e-8 and abs(row["beta"] - beta) <= 1e-8
            ]
            mean_ce_grid[i, j] = float(np.mean(vals))

    plot_axis_scans(
        alpha_scan_rows,
        beta_scan_rows,
        clean_mean=float(np.mean([row["ce_clean"] for row in source_rows])),
        output_path=output_dir / "alpha_beta_scans.png",
    )
    plot_heatmap(alpha_grid, beta_grid, mean_ce_grid, output_dir / "alpha_beta_heatmap.png")

    stratified_rows = build_stratified_rows(batch_rows, source_rows_by_idx, args.stratify_bins)
    save_csv(
        output_dir / "stratified_effects.csv",
        stratified_rows,
        [
            "family",
            "bin_idx",
            "count",
            "mean_norm",
            "norm_min",
            "norm_max",
            "mean_effect",
            "std_effect",
            "mean_net_gain",
        ],
    )
    plot_stratified_rows(stratified_rows, output_dir / "stratified_effects.png")

    summary = {
        "source_results_dir": str(source_dir),
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "device": args.device,
        "alpha_grid": alpha_grid,
        "beta_grid": beta_grid,
        "bootstrap_samples": args.bootstrap_samples,
        "stratify_bins": args.stratify_bins,
        "bootstrap": bootstrap,
        "grid_mean_ce": {
            f"alpha={alpha:.2f},beta={beta:.2f}": float(mean_ce_grid[i, j])
            for i, alpha in enumerate(alpha_grid)
            for j, beta in enumerate(beta_grid)
        },
        "key_means": {
            "recon": float(mean_ce_grid[alpha_grid.index(0.0), beta_grid.index(0.0)]),
            "recon_plus_r_parallel": float(
                mean_ce_grid[alpha_grid.index(1.0), beta_grid.index(0.0)]
            ),
            "recon_plus_r_perp": float(mean_ce_grid[alpha_grid.index(0.0), beta_grid.index(1.0)]),
            "original_recovered": float(mean_ce_grid[alpha_grid.index(1.0), beta_grid.index(1.0)]),
        },
        "notes": {
            "step1": "bootstrap is computed directly from the existing exact-exp3 per-batch CSV",
            "step2_3_4": "alpha/beta sweep, heatmap, and stratified analysis are rerun on the same checkpoint and eval config",
            "stratification": "batch-level quantile bins by mean residual norm magnitude",
        },
        "hypothesis_1_supported_by_means": bool(bootstrap["supports_hypothesis_1_by_means"]),
    }
    with (output_dir / "verify1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("EXP3 VERIFY1 — HYPOTHESIS 1")
    print("=" * 80)
    print(f"Source results      : {source_dir}")
    print(f"Output dir          : {output_dir}")
    print(f"Elapsed             : {elapsed:.1f}s")
    print(f"Bootstrap batches   : {bootstrap['batch_count']}")
    print(f"Harm_perp mean      : {bootstrap['harm_perp']['mean']:+.6f}")
    print(f"Benefit_par mean    : {bootstrap['benefit_parallel']['mean']:+.6f}")
    print(f"Net_gain mean       : {bootstrap['net_gain']['mean']:+.6f}")
    print(f"Harm-Benefit mean   : {bootstrap['harm_minus_benefit']['mean']:+.6f}")
    print(f"Supports H1 (means) : {bootstrap['supports_hypothesis_1_by_means']}")
    print("=" * 80)
    print("Outputs:")
    print(f"  {output_dir / 'bootstrap_effects.json'}")
    print(f"  {output_dir / 'alpha_scan.csv'}")
    print(f"  {output_dir / 'beta_scan.csv'}")
    print(f"  {output_dir / 'alpha_beta_grid.csv'}")
    print(f"  {output_dir / 'alpha_beta_scans.png'}")
    print(f"  {output_dir / 'alpha_beta_heatmap.png'}")
    print(f"  {output_dir / 'stratified_effects.csv'}")
    print(f"  {output_dir / 'stratified_effects.png'}")
    print(f"  {output_dir / 'verify1_summary.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
