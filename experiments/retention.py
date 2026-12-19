from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import statistics
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
#  Core computation: derive projections from cos + norm
# ---------------------------------------------------------------------------


def compute_retention_for_token(row: Dict[str, str], min_par_norm: float) -> Dict[str, Any] | None:
    """Compute R_parallel, R_perp and auxiliary quantities for one token."""
    cos_zg = float(row["cos_original_grad"])
    cos_zhg = float(row["cos_recon_grad"])
    cos_rg = float(row["cos_residual_grad"])
    nz = float(row["norm_original"])
    nzh = float(row["norm_recon"])
    nr = float(row["norm_residual"])

    z_par = abs(cos_zg) * nz
    z_perp = nz * math.sqrt(max(0.0, 1.0 - cos_zg**2))
    zh_par = abs(cos_zhg) * nzh
    zh_perp = nzh * math.sqrt(max(0.0, 1.0 - cos_zhg**2))
    r_par = abs(cos_rg) * nr
    r_perp = nr * math.sqrt(max(0.0, 1.0 - cos_rg**2))

    if z_par < min_par_norm or z_perp < min_par_norm:
        return None

    R_par = zh_par / z_par
    R_perp = zh_perp / z_perp
    overall_ratio = nzh / (nz + 1e-12)

    energy_frac_z = (z_par**2) / (nz**2 + 1e-12)
    energy_frac_zh = (zh_par**2) / (nzh**2 + 1e-12)

    signed_dot_z = cos_zg * nz
    signed_dot_zh = cos_zhg * nzh
    dot_retention = signed_dot_zh / (signed_dot_z + 1e-12) if abs(signed_dot_z) > 1e-8 else None

    return {
        "token_text": row["token_text"],
        "token_id": row["token_id"],
        "seq_pos": row["seq_pos"],
        "selected_layer": row["selected_layer"],
        "z_par_norm": z_par,
        "z_perp_norm": z_perp,
        "zh_par_norm": zh_par,
        "zh_perp_norm": zh_perp,
        "r_par_norm": r_par,
        "r_perp_norm": r_perp,
        "R_parallel": R_par,
        "R_perp": R_perp,
        "overall_norm_ratio": overall_ratio,
        "energy_frac_original": energy_frac_z,
        "energy_frac_recon": energy_frac_zh,
        "dot_retention": dot_retention,
    }


# ---------------------------------------------------------------------------
#  Statistics helpers
# ---------------------------------------------------------------------------


def percentile(data: List[float], p: float) -> float:
    s = sorted(data)
    k = (len(s) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def describe(data: List[float]) -> Dict[str, float]:
    return {
        "count": len(data),
        "mean": statistics.mean(data),
        "std": statistics.stdev(data) if len(data) > 1 else 0.0,
        "median": statistics.median(data),
        "p5": percentile(data, 5),
        "p25": percentile(data, 25),
        "p75": percentile(data, 75),
        "p95": percentile(data, 95),
    }


def winsorize(data: List[float], lo: float = 1.0, hi: float = 99.0) -> List[float]:
    plo = percentile(data, lo)
    phi = percentile(data, hi)
    return [max(plo, min(phi, x)) for x in data]


# ---------------------------------------------------------------------------
#  Visualization
# ---------------------------------------------------------------------------


def plot_boxplot(R_pars: List[float], R_perps: List[float], output_path: str):
    rp_w = winsorize(R_pars, 2, 98)
    ro_w = winsorize(R_perps, 2, 98)

    fig, ax = plt.subplots(figsize=(7, 6))
    bp = ax.boxplot(
        [rp_w, ro_w],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
    )
    bp["boxes"][0].set_facecolor("#2ecc71")
    bp["boxes"][1].set_facecolor("#e74c3c")

    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xticks(
        [1, 2],
        [
            f"R_parallel\nmed={statistics.median(R_pars):.4f}",
            f"R_perp\nmed={statistics.median(R_perps):.4f}",
        ],
    )
    ax.set_ylabel("Retention Rate", fontsize=13)
    ax.set_title("Experiment 2: Selective Retention — R_parallel vs R_perp", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("Boxplot saved to %s", output_path)


def plot_histogram(R_pars: List[float], R_perps: List[float], output_path: str):
    rp_w = winsorize(R_pars, 1, 99)
    ro_w = winsorize(R_perps, 1, 99)

    fig, ax = plt.subplots(figsize=(10, 6))
    lo = min(min(rp_w), min(ro_w)) - 0.05
    hi = max(max(rp_w), max(ro_w)) + 0.05
    bins_arr = [lo + i * (hi - lo) / 100 for i in range(101)]

    ax.hist(
        rp_w,
        bins=bins_arr,
        density=True,
        alpha=0.55,
        color="#2ecc71",
        label=f"R_parallel — med={statistics.median(R_pars):.4f}",
    )
    ax.hist(
        ro_w,
        bins=bins_arr,
        density=True,
        alpha=0.55,
        color="#e74c3c",
        label=f"R_perp — med={statistics.median(R_perps):.4f}",
    )
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1, alpha=0.6, label="R = 1.0")

    ax.set_xlabel("Retention Rate", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("Experiment 2: Distribution of R_parallel vs R_perp", fontsize=13)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("Histogram saved to %s", output_path)


def plot_by_layer(records: List[Dict[str, Any]], output_path: str):
    layer_data: Dict[int, Tuple[List[float], List[float]]] = {}
    for r in records:
        layer = int(r["selected_layer"])
        if layer not in layer_data:
            layer_data[layer] = ([], [])
        layer_data[layer][0].append(r["R_parallel"])
        layer_data[layer][1].append(r["R_perp"])

    layers_sorted = sorted(layer_data.keys())
    med_par = [statistics.median(layer_data[l][0]) for l in layers_sorted]
    med_perp = [statistics.median(layer_data[l][1]) for l in layers_sorted]

    x = range(len(layers_sorted))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - w / 2 for i in x], med_par, w, color="#2ecc71", label="R_parallel (median)")
    ax.bar([i + w / 2 for i in x], med_perp, w, color="#e74c3c", label="R_perp (median)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Layer{l - 1}" for l in layers_sorted], rotation=45)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_ylabel("Median Retention Rate", fontsize=12)
    ax.set_title("Experiment 2: Retention by Selected Layer", fontsize=13)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("By-layer plot saved to %s", output_path)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Experiment 2: Parallel/Orthogonal Retention Rates")
    from pathlib import Path

    p.add_argument("--input_csv", required=True)
    p.add_argument("--output_dir")
    p.add_argument(
        "--min_par_norm",
        type=float,
        default=0.01,
        help="Minimum original parallel and perpendicular norms for a valid ratio.",
    )
    cfg = p.parse_args()
    source = Path(cfg.input_csv).resolve()
    if not source.is_file():
        raise FileNotFoundError("Run experiments.orthogonality first and supply token_details.csv")
    if cfg.min_par_norm <= 0:
        raise ValueError("Expected a positive minimum component norm")
    cfg.output_dir = cfg.output_dir or str(source.parent.parent / "retention")
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=False)
    return cfg


def main():
    cfg = parse_args()
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ---- Read per-token orthogonality measurements ----
    logger.info("Reading %s ...", cfg.input_csv)
    with open(cfg.input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {
            "token_text",
            "token_id",
            "seq_pos",
            "selected_layer",
            "cos_original_grad",
            "cos_recon_grad",
            "cos_residual_grad",
            "norm_original",
            "norm_recon",
            "norm_residual",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected token_details.csv from experiments.orthogonality")
        raw_rows = list(reader)
    logger.info("Loaded %d tokens from CSV.", len(raw_rows))

    # ---- Compute retention per token ----
    records: List[Dict[str, Any]] = []
    skipped = 0
    for row in raw_rows:
        result = compute_retention_for_token(row, cfg.min_par_norm)
        if result is None:
            skipped += 1
        else:
            records.append(result)

    logger.info(
        "Computed retention for %d tokens (skipped %d with small parallel or perpendicular norm).",
        len(records),
        skipped,
    )

    if not records:
        raise ValueError("No valid rows after the minimum component norm check")
    R_pars = [r["R_parallel"] for r in records]
    R_perps = [r["R_perp"] for r in records]

    # ---- Aggregate statistics ----
    R_pars_clipped = [x for x in R_pars if 0 <= x <= 10]
    par_gt_perp = sum(
        1 for i in range(len(records)) if records[i]["R_parallel"] > records[i]["R_perp"]
    )
    diffs = [records[i]["R_parallel"] - records[i]["R_perp"] for i in range(len(records))]
    dot_rets = [r["dot_retention"] for r in records if r["dot_retention"] is not None]

    n = len(records)
    agg: Dict[str, Any] = {
        "num_tokens_total": len(raw_rows),
        "num_tokens_used": n,
        "num_skipped": skipped,
        "plot_inputs": {
            "parallel": "legacy [0,10] for boxplot and histogram",
            "perpendicular": "all valid",
            "layer_medians": "all valid",
        },
        "min_par_norm_threshold": cfg.min_par_norm,
        "input_csv": cfg.input_csv,
        "excluded_reason": "original parallel OR perpendicular norm below min_par_norm",
        "R_parallel_legacy_0_to_10": describe(R_pars_clipped) if R_pars_clipped else None,
        "R_parallel": describe(R_pars),
        "R_perp": describe(R_perps),
        "R_parallel_raw_median": statistics.median(R_pars),
        "comparison": {
            "R_par_gt_R_perp_count": par_gt_perp,
            "R_par_gt_R_perp_fraction": par_gt_perp / n if n else 0,
            "mean_diff_R_par_minus_R_perp": statistics.mean(diffs),
            "median_diff_R_par_minus_R_perp": statistics.median(diffs),
        },
        "dot_retention": describe(dot_rets) if dot_rets else {},
        "overall_norm_ratio": describe([r["overall_norm_ratio"] for r in records]),
        "energy_fraction": {
            "original_parallel_mean": statistics.mean([r["energy_frac_original"] for r in records]),
            "recon_parallel_mean": statistics.mean([r["energy_frac_recon"] for r in records]),
        },
    }

    # Per-layer stats
    layer_stats: Dict[str, Dict[str, float]] = {}
    layer_data: Dict[int, Tuple[List[float], List[float]]] = {}
    for r in records:
        l = int(r["selected_layer"])
        if l not in layer_data:
            layer_data[l] = ([], [])
        layer_data[l][0].append(r["R_parallel"])
        layer_data[l][1].append(r["R_perp"])
    for l in sorted(layer_data.keys()):
        pars_l = [x for x in layer_data[l][0] if 0 <= x <= 10]
        layer_stats[str(l)] = {
            "count": len(layer_data[l][0]),
            "R_parallel_legacy_0_to_10_count": len(pars_l),
            "R_parallel_legacy_0_to_10_median": statistics.median(pars_l) if pars_l else None,
            "R_parallel_median": statistics.median(layer_data[l][0]),
            "R_perp_median": statistics.median(layer_data[l][1]),
        }
    agg["per_layer"] = layer_stats

    # ---- Save retention CSV ----
    csv_path = os.path.join(cfg.output_dir, "retention_details.csv")
    fieldnames = [
        "token_text",
        "token_id",
        "seq_pos",
        "selected_layer",
        "R_parallel",
        "R_perp",
        "overall_norm_ratio",
        "z_par_norm",
        "z_perp_norm",
        "zh_par_norm",
        "zh_perp_norm",
        "r_par_norm",
        "r_perp_norm",
        "energy_frac_original",
        "energy_frac_recon",
        "dot_retention",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    logger.info("Retention CSV saved to %s (%d rows)", csv_path, len(records))

    # ---- Save aggregate JSON ----
    json_path = os.path.join(cfg.output_dir, "retention_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=4, ensure_ascii=False)
    logger.info("Stats saved to %s", json_path)

    # ---- Plots ----
    if R_pars_clipped:
        plot_boxplot(R_pars_clipped, R_perps, os.path.join(cfg.output_dir, "retention_boxplot.png"))
        plot_histogram(
            R_pars_clipped, R_perps, os.path.join(cfg.output_dir, "retention_histogram.png")
        )
    plot_by_layer(records, os.path.join(cfg.output_dir, "retention_by_layer.png"))

    # ---- Print summary ----
    print("\n" + "=" * 70)
    print("EXPERIMENT 2 — PARALLEL/ORTHOGONAL RETENTION RATES — RESULTS")
    print("=" * 70)
    print(f"  Tokens analyzed: {n:,}  (skipped {skipped})")
    print()
    print(f"  R_parallel (all valid):")
    print(f"    median = {agg['R_parallel']['median']:.4f}")
    print(f"    mean   = {agg['R_parallel']['mean']:.4f} ± {agg['R_parallel']['std']:.4f}")
    print(
        f"    [P5={agg['R_parallel']['p5']:.3f}  P25={agg['R_parallel']['p25']:.3f}"
        f"  P75={agg['R_parallel']['p75']:.3f}  P95={agg['R_parallel']['p95']:.3f}]"
    )
    print()
    print(f"  R_perp:")
    print(f"    median = {agg['R_perp']['median']:.4f}")
    print(f"    mean   = {agg['R_perp']['mean']:.4f} ± {agg['R_perp']['std']:.4f}")
    print(
        f"    [P5={agg['R_perp']['p5']:.3f}  P25={agg['R_perp']['p25']:.3f}"
        f"  P75={agg['R_perp']['p75']:.3f}  P95={agg['R_perp']['p95']:.3f}]"
    )
    print()
    c = agg["comparison"]
    print(
        f"  R_parallel > R_perp: {c['R_par_gt_R_perp_count']}/{n}"
        f" = {c['R_par_gt_R_perp_fraction']*100:.1f}%"
    )
    print(f"  Median diff (R_par - R_perp) = {c['median_diff_R_par_minus_R_perp']:+.4f}")
    print()
    if dot_rets:
        print(f"  Signed dot retention (g·zh / g·z):")
        print(f"    median = {agg['dot_retention']['median']:.4f}")
    print()
    print(f"  Overall ||zh||/||z|| median = {agg['overall_norm_ratio']['median']:.4f}")
    print("=" * 70)
    print(f"  Outputs:")
    print(f"    {csv_path}")
    print(f"    {json_path}")
    print(f"    {os.path.join(cfg.output_dir, 'retention_boxplot.png')}")
    print(f"    {os.path.join(cfg.output_dir, 'retention_histogram.png')}")
    print(f"    {os.path.join(cfg.output_dir, 'retention_by_layer.png')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
