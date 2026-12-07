"""Generate Phase 8 publication-quality figures under report/figures/."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def plot_pareto_lambda_sweep(per_run_df: pd.DataFrame, out_path: Path) -> None:
    agg = (
        per_run_df.groupby("policy")
        .agg(
            mean_job_s=("sim_job_time_s", "mean"),
            p95_job_s=("sim_job_time_s", lambda s: float(np.percentile(s, 95))),
            mean_wasted_s=("sim_wasted_task_s", "mean"),
        )
        .reset_index()
    )

    prop = agg[agg["policy"].str.startswith("proposed_lam_")].copy()
    prop["lam"] = prop["policy"].str.replace("proposed_lam_", "", regex=False).astype(float)
    prop = prop.sort_values("lam")

    prop_lgbm = agg[agg["policy"].str.startswith("proposed_lgbm_lam_")].copy()
    if not prop_lgbm.empty:
        prop_lgbm["lam"] = prop_lgbm["policy"].str.replace("proposed_lgbm_lam_", "", regex=False).astype(float)
        prop_lgbm = prop_lgbm.sort_values("lam")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    markers = {
        "no_spec": ("s", "#555555", "No Speculation"),
        "spark_default": ("^", "#d95f02", "Spark Default"),
        "spark_tuned": ("v", "#7570b3", "Spark Tuned"),
        "base_paper": ("D", "#e7298a", "Base Paper (Said 2022)"),
        "cbase_reactive": ("P", "#66a61e", "CBASE-style (Du 2026)"),
    }

    label_offsets = {
        0.25: (6, -10),
        0.80: (6, 4),
        1.50: (-20, 9),
        2.00: (-10, -13),
        2.50: (6, 4),
        3.00: (6, 4),
    }

    for ax, ycol, ylabel in [(axes[0], "mean_job_s", "Mean Job Time (s)"), (axes[1], "p95_job_s", "P95 Job Time (s)")]:
        ax.plot(prop["mean_wasted_s"], prop[ycol], "-o", color="#1b9e77", linewidth=2, markersize=6, label="Proposed Proactive (XGBoost, λ sweep)")
        if not prop_lgbm.empty:
            ax.plot(prop_lgbm["mean_wasted_s"], prop_lgbm[ycol], "--x", color="#386cb0", linewidth=1.6, markersize=5, alpha=0.9, label="Proposed Proactive (LightGBM, λ sweep)")
        for _, r in prop.iterrows():
            lam_val = round(float(r["lam"]), 2)
            if lam_val in label_offsets:
                dx, dy = label_offsets[lam_val]
                ax.annotate(f"λ={lam_val:.2f}", (r["mean_wasted_s"], r[ycol]), textcoords="offset points", xytext=(dx, dy), fontsize=8)
        for key, (mk, col, lbl) in markers.items():
            row = agg[agg["policy"] == key]
            if not row.empty:
                ax.scatter(row["mean_wasted_s"], row[ycol], marker=mk, color=col, s=85, zorder=5, label=lbl)
        ax.set_xlabel("Mean Wasted Task-Seconds per Run (s)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Cost-Aware Proactive Cloning vs. Reactive Baselines (27 Held-Out Runs)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_pr(tasks_df: pd.DataFrame, out_path: Path) -> None:
    nk = tasks_df[(tasks_df["killed"] == 0) & (tasks_df["failed"] == 0)]
    y = nk["is_straggler"].to_numpy()
    curves = [
        ("baseline_prob_cpu_busy", "CPU Busy Threshold", "#888888", "--"),
        ("baseline_prob_non_spark", "Non-Spark CPU Threshold", "#d95f02", "-."),
        ("pred_prob_straggler", "XGBoost (Full Pre-Launch)", "#1b9e77", "-"),
    ]
    if "pred_prob_lgbm" in nk.columns:
        curves.append(("pred_prob_lgbm", "LightGBM (Full Pre-Launch)", "#386cb0", "-"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for col, lbl, color, ls in curves:
        scores = nk[col].to_numpy()
        fpr, tpr, _ = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        axes[0].plot(fpr, tpr, linestyle=ls, color=color, linewidth=2, label=f"{lbl} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        axes[1].plot(rec, prec, linestyle=ls, color=color, linewidth=2, label=f"{lbl} (PR-AUC={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve (Held-Out Phase 8 Runs)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].axhline(y.mean(), color="k", linestyle=":", alpha=0.5, label=f"Positive Rate ({y.mean():.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve (Held-Out Phase 8 Runs)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_workload_breakdown(by_setting_df: pd.DataFrame, out_path: Path) -> None:
    keep = ["no_spec", "spark_default", "cbase_reactive", "proposed_lam_2.00", "proposed_lam_0.80"]
    sub = by_setting_df[by_setting_df["policy"].isin(keep)].copy()

    workloads = ["wordcount", "sort", "groupby"]
    interfs = ["none", "cpu_heavy", "cpu_contend"]
    colors = {
        "no_spec": "#666666",
        "spark_default": "#d95f02",
        "cbase_reactive": "#66a61e",
        "proposed_lam_2.00": "#1b9e77",
        "proposed_lam_0.80": "#386cb0",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), sharex=True)
    x = np.arange(len(interfs))
    width = 0.16

    for col_idx, wl in enumerate(workloads):
        wsub = sub[sub["workload"] == wl]
        for row_idx, (metric, std_col, ylabel) in enumerate([
            ("mean_job_s", "std_job_s", "Job Time (s)"),
            ("mean_wasted_s", "std_wasted_s", "Wasted Task-Seconds (s)"),
        ]):
            ax = axes[row_idx, col_idx]
            for pi, pol in enumerate(keep):
                vals, errs = [], []
                for inf in interfs:
                    r = wsub[(wsub["interference"] == inf) & (wsub["policy"] == pol)]
                    vals.append(float(r[metric].iloc[0]) if not r.empty else 0.0)
                    errs.append(float(r[std_col].fillna(0).iloc[0]) if not r.empty else 0.0)
                offset = (pi - (len(keep) - 1) / 2) * width
                ax.bar(x + offset, vals, width, yerr=errs, capsize=2, label=pol, color=colors[pol], alpha=0.9)
            if row_idx == 0:
                ax.set_title(wl.upper(), fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            ax.set_xticklabels(interfs)
            if row_idx == 1:
                ax.set_ylim(bottom=0)
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    axes[0, 2].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Per-Workload Mean ± Std Job Time and Wasted Compute (3 Repetitions / Setting)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_replay_validation(val_csv: Path, out_path: Path) -> None:
    v = pd.read_csv(val_csv)
    x = np.arange(len(v))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(x - w / 2, v["real_default_stage_sum_s"], w, label="Real Spark (default)", color="#d95f02")
    axes[0].bar(x + w / 2, v["sim_spark_default_s"], w, label="Replay Sim (spark_default)", color="#1b9e77")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(v["workload"])
    axes[0].set_ylabel("Stage-Sum Job Time (s)")
    axes[0].set_title("Job Time: Real vs. Replay Simulator")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(x - w / 2, v["real_default_wasted_s"], w, label="Real Spark (default)", color="#d95f02")
    axes[1].bar(x + w / 2, v["sim_default_wasted_s"], w, label="Replay Sim (spark_default)", color="#1b9e77")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(v["workload"])
    axes[1].set_ylabel("Wasted Task-Seconds (s)")
    axes[1].set_title("Wasted Compute: Real vs. Replay Simulator")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 8 figures.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    fig_dir = repo_dir / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_run_df = pd.read_csv(repo_dir / "data" / "phase8" / "phase8_per_run.csv")
    by_setting_df = pd.read_csv(repo_dir / "data" / "phase8" / "phase8_by_setting.csv")
    tasks_df = pd.read_parquet(repo_dir / "data" / "phase8" / "phase8_tasks.parquet")
    val_csv = repo_dir / "data" / "policy" / "replay_validation.csv"

    plot_pareto_lambda_sweep(per_run_df, fig_dir / "pareto_lambda_sweep.png")
    plot_roc_pr(tasks_df, fig_dir / "predictor_roc_pr.png")
    plot_workload_breakdown(by_setting_df, fig_dir / "workload_breakdown.png")
    plot_replay_validation(val_csv, fig_dir / "replay_validation.png")
    print("Generated 4 figures in", fig_dir)


if __name__ == "__main__":
    main()
