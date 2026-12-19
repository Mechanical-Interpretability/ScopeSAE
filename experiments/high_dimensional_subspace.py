from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .common import check_source
from .causal_injection import ExactEvalCausalExperiment, eval_style_ce
from src.layer_selection import _compute_token_log_probs
from src.utils import set_seed

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def parse_int_grid(raw: str) -> List[int]:
    vals = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(int(item))
    if not vals:
        raise ValueError("k_grid must contain at least one integer.")
    vals = sorted(set(vals))
    if vals[0] < 1:
        raise ValueError("k_grid must contain positive integers only.")
    return vals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Exp3 Hypothesis 2")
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
        help="Device for rerunning the k-dimensional subspace experiment.",
    )
    parser.add_argument(
        "--k_grid",
        type=str,
        default="1,2,4",
        help="Comma-separated subspace dimensions to evaluate.",
    )
    parser.add_argument(
        "--extra_topm",
        type=int,
        default=3,
        help="Number of extra local logit-gradient directions beyond the CE gradient.",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional override for the number of eval batches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser


def load_source_payload(source_dir: Path) -> Dict[str, Any]:
    with (source_dir / "causal_injection_results.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_source_config(
    source_dir: Path, device: str, max_steps_override: int | None
) -> SimpleNamespace:
    payload = load_source_payload(source_dir)
    cfg = dict(payload["config"])
    cfg["device"] = device
    cfg["output_dir"] = str(source_dir)
    cfg.setdefault("target_tokens", None)
    if max_steps_override is not None:
        cfg["max_steps"] = max_steps_override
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


def orthonormalize_ordered(vectors: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Ordered Gram-Schmidt over the direction axis.
    vectors: [B, S, M, H]
    returns: [B, S, M, H]
    """
    basis = []
    for idx in range(vectors.size(2)):
        v = vectors[:, :, idx, :]
        for u in basis:
            coeff = (v * u).sum(dim=-1, keepdim=True)
            v = v - coeff * u
        norm = v.norm(dim=-1, keepdim=True)
        u = torch.where(norm > eps, v / norm.clamp_min(eps), torch.zeros_like(v))
        basis.append(u)
    return torch.stack(basis, dim=2)


def project_onto_subspace(r: torch.Tensor, basis: torch.Tensor, k: int) -> torch.Tensor:
    """
    r: [B, S, H]
    basis: [B, S, M, H] assumed orthonormal along M
    """
    selected = basis[:, :, :k, :]
    coeff = (r.unsqueeze(2) * selected).sum(dim=-1, keepdim=True)
    return (coeff * selected).sum(dim=2)


def save_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class VerifyTwoExperiment(ExactEvalCausalExperiment):
    def _compute_local_prediction_basis(
        self,
        batch_forward,
        extra_topm: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build a token-wise local prediction basis:
        - first direction: cross-entropy gradient at the selected layer
        - extra directions: gradients of top-ranked logits
        """
        outputs = self.language_model(
            input_ids=batch_forward.input_ids,
            attention_mask=batch_forward.attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        hidden_list = [outputs.hidden_states[idx] for idx in batch_forward.candidate_hidden_indices]
        hidden_stack = torch.stack(hidden_list, dim=2)

        bsz, seq_len = batch_forward.input_ids.shape
        hidden_size = hidden_stack.size(-1)
        gather_idx = (
            batch_forward.selected_layer_local.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(bsz, seq_len, 1, hidden_size)
        )
        z_t = torch.gather(hidden_stack, 2, gather_idx).squeeze(2)
        z_hat_t = batch_forward.x_hat_raw.detach()

        token_log_probs = _compute_token_log_probs(outputs.logits, batch_forward.input_ids)
        pred_mask = batch_forward.target_mask[:, :-1].float()
        denom = pred_mask.sum().clamp_min(1.0)

        objective_ce = (token_log_probs * pred_mask).sum() / denom
        ce_grads = torch.autograd.grad(
            objective_ce,
            hidden_list,
            retain_graph=extra_topm > 0,
            create_graph=False,
            allow_unused=False,
        )
        ce_grad_stack = torch.stack(list(ce_grads), dim=2).detach()
        g_ce = torch.gather(ce_grad_stack, 2, gather_idx).squeeze(2)

        basis_candidates = [g_ce.unsqueeze(2)]

        if extra_topm > 0:
            logits_pred = outputs.logits[:, :-1, :]
            top_ids = logits_pred.topk(extra_topm, dim=-1).indices
            for rank in range(extra_topm):
                selected_logits = logits_pred.gather(-1, top_ids[..., rank : rank + 1]).squeeze(-1)
                objective_rank = (selected_logits * pred_mask).sum() / denom
                rank_grads = torch.autograd.grad(
                    objective_rank,
                    hidden_list,
                    retain_graph=rank + 1 < extra_topm,
                    create_graph=False,
                    allow_unused=False,
                )
                rank_grad_stack = torch.stack(list(rank_grads), dim=2).detach()
                g_rank = torch.gather(rank_grad_stack, 2, gather_idx).squeeze(2)
                basis_candidates.append(g_rank.unsqueeze(2))

        basis_candidates_t = torch.cat(basis_candidates, dim=2)
        basis = orthonormalize_ordered(basis_candidates_t).detach()

        del outputs, hidden_list, hidden_stack, gather_idx, ce_grad_stack
        return z_t.detach(), z_hat_t, basis

    def analyze_batch_kgrid(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        k_grid: List[int],
        extra_topm: int,
    ) -> Dict[str, Any]:
        batch_forward = self._sae_forward_on_selected(input_ids, attention_mask)
        z_t, z_hat_t, basis = self._compute_local_prediction_basis(
            batch_forward, extra_topm=extra_topm
        )
        r_t = z_t - z_hat_t

        per_k: Dict[int, Dict[str, float]] = {}
        for k in k_grid:
            r_pred = project_onto_subspace(r_t, basis, k)
            r_rest = r_t - r_pred

            logits_pred = self._forward_with_replacement(
                batch_forward, z_hat_t + r_pred, is_zero=False
            )
            logits_rest = self._forward_with_replacement(
                batch_forward, z_hat_t + r_rest, is_zero=False
            )

            per_k[k] = {
                "ce_recon_plus_r_pred": eval_style_ce(logits_pred, input_ids),
                "ce_recon_plus_r_rest": eval_style_ce(logits_rest, input_ids),
                "mean_pred_norm": float(r_pred.norm(dim=-1).mean().item()),
                "mean_rest_norm": float(r_rest.norm(dim=-1).mean().item()),
                "median_pred_norm": float(r_pred.norm(dim=-1).median().item()),
                "median_rest_norm": float(r_rest.norm(dim=-1).median().item()),
            }

        del batch_forward, z_t, z_hat_t, basis, r_t
        return {
            "valid_tokens": int(attention_mask.sum().item()),
            "per_k": per_k,
        }


def plot_k_scan(
    summary_rows: List[Dict[str, Any]],
    clean_mean: float,
    recon_mean: float,
    original_mean: float,
    output_path: Path,
) -> None:
    ks = [row["k"] for row in summary_rows]
    ce_pred = [row["mean_ce_recon_plus_r_pred"] for row in summary_rows]
    ce_rest = [row["mean_ce_recon_plus_r_rest"] for row in summary_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, ce_pred, marker="o", linewidth=2, color="#2980b9", label="Recon + $r_{pred}^{(k)}$")
    ax.plot(ks, ce_rest, marker="o", linewidth=2, color="#c0392b", label="Recon + $r_{rest}^{(k)}$")
    ax.axhline(recon_mean, color="#2ecc71", linestyle="--", linewidth=1.5, label="SAE Recon")
    ax.axhline(clean_mean, color="#f39c12", linestyle="--", linewidth=1.2, label="Clean")
    ax.axhline(original_mean, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Original hook")
    ax.set_xlabel("Prediction subspace dimension k")
    ax.set_ylabel("Mean CE")
    ax.set_title("Verify2: CE vs prediction subspace dimension")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_norm_scan(summary_rows: List[Dict[str, Any]], output_path: Path) -> None:
    ks = [row["k"] for row in summary_rows]
    pred_norm = [row["mean_pred_norm"] for row in summary_rows]
    rest_norm = [row["mean_rest_norm"] for row in summary_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        ks, pred_norm, marker="o", linewidth=2, color="#2980b9", label="Mean ||$r_{pred}^{(k)}$||"
    )
    ax.plot(
        ks, rest_norm, marker="o", linewidth=2, color="#c0392b", label="Mean ||$r_{rest}^{(k)}$||"
    )
    ax.set_xlabel("Prediction subspace dimension k")
    ax.set_ylabel("Mean norm")
    ax.set_title("Verify2: residual norm redistribution by k")
    ax.legend()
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
        else source_dir.parent / "high_dimensional_subspace"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    k_grid = parse_int_grid(args.k_grid)
    max_k = max(k_grid)
    if max_k > 1 + args.extra_topm:
        raise ValueError(
            f"max(k_grid)={max_k} requires at least extra_topm={max_k - 1}, "
            f"but got extra_topm={args.extra_topm}."
        )

    source_rows = read_source_batches(source_dir)
    cfg = load_source_config(source_dir, args.device, args.max_steps)
    cfg.output_dir = str(output_dir)
    cfg.seed = args.seed

    max_steps = cfg.max_steps
    source_rows = source_rows[:max_steps]
    source_by_idx = {int(row["batch_idx"]): row for row in source_rows}

    logger.info("Loaded source config from %s", source_dir)
    logger.info(
        "Running Verify2 with k_grid=%s extra_topm=%s max_steps=%s",
        k_grid,
        args.extra_topm,
        max_steps,
    )

    set_seed(args.seed)
    experiment = VerifyTwoExperiment(cfg)

    batch_rows: List[Dict[str, Any]] = []
    t_start = time.time()
    pbar = tqdm(
        enumerate(experiment.dataloader),
        total=min(max_steps, len(experiment.dataloader)),
        desc="Exp3-Verify2",
        unit="batch",
    )

    for batch_idx, (input_ids, attention_mask) in pbar:
        if batch_idx >= max_steps:
            break

        input_ids = input_ids.to(experiment.device)
        attention_mask = attention_mask.to(experiment.device)

        result = experiment.analyze_batch_kgrid(
            input_ids=input_ids,
            attention_mask=attention_mask,
            k_grid=k_grid,
            extra_topm=args.extra_topm,
        )

        row = {
            "batch_idx": batch_idx,
            "valid_tokens": result["valid_tokens"],
            "ce_clean": source_by_idx[batch_idx]["ce_clean"],
            "ce_recon": source_by_idx[batch_idx]["ce_sae_recon"],
            "ce_original_hook": source_by_idx[batch_idx]["ce_original_hook"],
        }
        for k in k_grid:
            row[f"ce_recon_plus_r_pred_k{k}"] = result["per_k"][k]["ce_recon_plus_r_pred"]
            row[f"ce_recon_plus_r_rest_k{k}"] = result["per_k"][k]["ce_recon_plus_r_rest"]
            row[f"mean_pred_norm_k{k}"] = result["per_k"][k]["mean_pred_norm"]
            row[f"mean_rest_norm_k{k}"] = result["per_k"][k]["mean_rest_norm"]
            row[f"benefit_pred_vs_recon_k{k}"] = (
                source_by_idx[batch_idx]["ce_sae_recon"]
                - result["per_k"][k]["ce_recon_plus_r_pred"]
            )
            row[f"harm_rest_vs_recon_k{k}"] = (
                result["per_k"][k]["ce_recon_plus_r_rest"]
                - source_by_idx[batch_idx]["ce_sae_recon"]
            )
        batch_rows.append(row)

        first_k = k_grid[0]
        last_k = k_grid[-1]
        pbar.set_postfix(
            pred1=f"{row[f'ce_recon_plus_r_pred_k{first_k}']:.4f}",
            predK=f"{row[f'ce_recon_plus_r_pred_k{last_k}']:.4f}",
            restK=f"{row[f'ce_recon_plus_r_rest_k{last_k}']:.4f}",
        )

        if batch_idx % 3 == 0:
            torch.cuda.empty_cache()

    elapsed = time.time() - t_start

    batch_csv_fields = ["batch_idx", "valid_tokens", "ce_clean", "ce_recon", "ce_original_hook"]
    for k in k_grid:
        batch_csv_fields.extend(
            [
                f"ce_recon_plus_r_pred_k{k}",
                f"ce_recon_plus_r_rest_k{k}",
                f"mean_pred_norm_k{k}",
                f"mean_rest_norm_k{k}",
                f"benefit_pred_vs_recon_k{k}",
                f"harm_rest_vs_recon_k{k}",
            ]
        )
    save_csv(output_dir / "k_scan_per_batch.csv", batch_rows, batch_csv_fields)

    summary_rows: List[Dict[str, Any]] = []
    for k in k_grid:
        ce_pred = np.asarray(
            [row[f"ce_recon_plus_r_pred_k{k}"] for row in batch_rows], dtype=np.float64
        )
        ce_rest = np.asarray(
            [row[f"ce_recon_plus_r_rest_k{k}"] for row in batch_rows], dtype=np.float64
        )
        pred_norm = np.asarray(
            [row[f"mean_pred_norm_k{k}"] for row in batch_rows], dtype=np.float64
        )
        rest_norm = np.asarray(
            [row[f"mean_rest_norm_k{k}"] for row in batch_rows], dtype=np.float64
        )
        benefit_pred = np.asarray(
            [row[f"benefit_pred_vs_recon_k{k}"] for row in batch_rows], dtype=np.float64
        )
        harm_rest = np.asarray(
            [row[f"harm_rest_vs_recon_k{k}"] for row in batch_rows], dtype=np.float64
        )
        summary_rows.append(
            {
                "k": k,
                "mean_ce_recon_plus_r_pred": float(ce_pred.mean()),
                "std_ce_recon_plus_r_pred": float(ce_pred.std()),
                "mean_ce_recon_plus_r_rest": float(ce_rest.mean()),
                "std_ce_recon_plus_r_rest": float(ce_rest.std()),
                "mean_pred_norm": float(pred_norm.mean()),
                "mean_rest_norm": float(rest_norm.mean()),
                "mean_benefit_pred_vs_recon": float(benefit_pred.mean()),
                "mean_harm_rest_vs_recon": float(harm_rest.mean()),
            }
        )

    save_csv(
        output_dir / "k_scan_summary.csv",
        summary_rows,
        [
            "k",
            "mean_ce_recon_plus_r_pred",
            "std_ce_recon_plus_r_pred",
            "mean_ce_recon_plus_r_rest",
            "std_ce_recon_plus_r_rest",
            "mean_pred_norm",
            "mean_rest_norm",
            "mean_benefit_pred_vs_recon",
            "mean_harm_rest_vs_recon",
        ],
    )

    clean_mean = float(np.mean([row["ce_clean"] for row in batch_rows]))
    recon_mean = float(np.mean([row["ce_recon"] for row in batch_rows]))
    original_mean = float(np.mean([row["ce_original_hook"] for row in batch_rows]))

    plot_k_scan(summary_rows, clean_mean, recon_mean, original_mean, output_dir / "k_scan_plot.png")
    plot_norm_scan(summary_rows, output_dir / "k_scan_norm_plot.png")

    pred_means = [row["mean_ce_recon_plus_r_pred"] for row in summary_rows]
    rest_means = [row["mean_ce_recon_plus_r_rest"] for row in summary_rows]
    pred_benefits = [row["mean_benefit_pred_vs_recon"] for row in summary_rows]

    summary = {
        "source_results_dir": str(source_dir),
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "device": args.device,
        "k_grid": k_grid,
        "extra_topm": args.extra_topm,
        "num_batches": len(batch_rows),
        "baselines": {
            "mean_ce_clean": clean_mean,
            "mean_ce_recon": recon_mean,
            "mean_ce_original_hook": original_mean,
        },
        "per_k": summary_rows,
        "interpretation_checks": {
            "pred_ce_decreases_from_smallest_to_largest_k": bool(pred_means[-1] < pred_means[0]),
            "pred_benefit_increases_from_smallest_to_largest_k": bool(
                pred_benefits[-1] > pred_benefits[0]
            ),
            "rest_ce_not_better_at_largest_k_than_smallest_k": bool(
                rest_means[-1] >= rest_means[0]
            ),
            "supports_hypothesis_2_by_means": bool(
                pred_means[-1] < pred_means[0] and pred_benefits[-1] > pred_benefits[0]
            ),
        },
        "notes": {
            "k_equals_1": "Matches the original exp3 style most closely because the first basis vector is the local CE gradient.",
            "extra_directions": "Additional basis directions are token-wise gradients of top-ranked logits at the same local point.",
            "goal": "If larger k recovers more beneficial information in r_pred^(k), the original 1D decomposition was too narrow.",
        },
    }
    with (output_dir / "verify2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("EXP3 VERIFY2 — HIGHER-DIMENSIONAL LOCAL PREDICTION SUBSPACE")
    print("=" * 80)
    print(f"Source results : {source_dir}")
    print(f"Output dir     : {output_dir}")
    print(f"Device         : {args.device}")
    print(f"k grid         : {k_grid}")
    print(f"extra_topm     : {args.extra_topm}")
    print(f"Elapsed        : {elapsed:.1f}s")
    print(f"Batches        : {len(batch_rows)}")
    print()
    print(
        f"Baselines      : clean={clean_mean:.6f} recon={recon_mean:.6f} original={original_mean:.6f}"
    )
    for row in summary_rows:
        print(
            f"  k={row['k']:<2d} "
            f"predCE={row['mean_ce_recon_plus_r_pred']:.6f} "
            f"restCE={row['mean_ce_recon_plus_r_rest']:.6f} "
            f"benefit={row['mean_benefit_pred_vs_recon']:+.6f} "
            f"harm={row['mean_harm_rest_vs_recon']:+.6f}"
        )
    print()
    print(
        f"Supports H2 by means: {summary['interpretation_checks']['supports_hypothesis_2_by_means']}"
    )
    print("=" * 80)
    print("Outputs:")
    print(f"  {output_dir / 'k_scan_per_batch.csv'}")
    print(f"  {output_dir / 'k_scan_summary.csv'}")
    print(f"  {output_dir / 'k_scan_plot.png'}")
    print(f"  {output_dir / 'k_scan_norm_plot.png'}")
    print(f"  {output_dir / 'verify2_summary.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
