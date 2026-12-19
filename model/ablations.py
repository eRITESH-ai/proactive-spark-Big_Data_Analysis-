"""Ablation studies, calibration reliability curves, collector overhead, and policy comparison summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.features import build_feature_matrix  # noqa: E402
from policy.replay_sim import simulate_run  # noqa: E402


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "no_evlog_active_tasks": (
        "evlog_active_tasks_node_at_t0",
        "evlog_active_tasks_other_at_t0",
    ),
    "no_all_active_tasks": (
        "evlog_active_tasks_node_at_t0",
        "evlog_active_tasks_other_at_t0",
        "w15_spark_active_tasks_mean",
        "w15_spark_active_tasks_last",
        "w15_w5_spark_active_tasks_mean",
    ),
    "no_cpu_os": (
        "w15_cpu_busy_mean",
        "w15_cpu_busy_max",
        "w15_cpu_busy_last",
        "w15_w5_cpu_busy_mean",
        "w15_cpu_user_mean",
        "w15_cpu_system_mean",
        "w15_cpu_iowait_mean",
        "w15_cpu_steal_mean",
        "w15_cpu_max_core_mean",
        "w15_load_1m_last",
        "w15_procs_running_mean",
        "w15_procs_blocked_mean",
        "w15_non_spark_cpu_proxy",
    ),
    "no_memory": (
        "w15_mem_used_pct_last",
        "w15_mem_avail_mb_last",
        "w15_swap_used_mb_last",
        "w15_spark_proc_rss_mb_last",
        "w15_spark_exec_mem_used_mb_last",
    ),
    "no_disk_net": (
        "w15_disk_read_mb_s_mean",
        "w15_disk_write_mb_s_mean",
        "w15_disk_iops_mean",
        "w15_disk_busy_ms_s_mean",
        "w15_net_rx_mb_s_mean",
        "w15_net_tx_mb_s_mean",
        "w15_net_drop_s_mean",
    ),
    "no_spark_proc_gc": (
        "w15_spark_proc_cpu_mean",
        "w15_spark_proc_cpu_last",
        "w15_w5_spark_proc_cpu_mean",
        "w15_spark_ctx_vol_mean",
        "w15_spark_ctx_invol_mean",
        "w15_spark_gc_ms_s_mean",
        "w15_spark_gc_ms_s_max",
        "w15_w5_spark_gc_ms_s_mean",
    ),
    "no_task_static": (
        "stage_tasks_finished_before_t0",
        "stage_progress_at_t0",
        "stage_idx",
        "stage_num_tasks",
        "is_shuffle_stage",
        "partition_id",
        "bytes_total",
        "input_bytes",
        "shuffle_read_bytes",
    ),
}

WINDOW_5S_PREFIXES = ("w15_w5_", "_last", "evlog_", "stage_", "is_shuffle", "partition_id", "bytes_", "input_", "shuffle_", "workload_", "locality_")


def _eval_cls(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    pred = (y_prob >= thr).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }


def _tune_thr(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 3)


def compute_reliability_diagram(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute binned calibration curve and Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins.append({"bin_low": round(float(lo), 2), "bin_high": round(float(hi), 2), "count": cnt, "mean_pred": round(conf, 4), "emp_pos": round(acc, 4)})
    return {"ece": round(float(ece), 4), "bins": bins}


def measure_collector_overhead(repo_dir: Path, duration_s: int = 8) -> dict[str, Any]:
    """Benchmark telemetry/collector.py CPU% and RSS memory at 1 Hz sampling."""
    import psutil

    out_dir = repo_dir / "data" / "telemetry" / "_overhead_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(repo_dir / "telemetry" / "collector.py"),
        "--node-id",
        "n1",
        "--run-tag",
        "overhead_bench",
        "--interval",
        "1.0",
        "--duration",
        str(duration_s),
        "--output-dir",
        str(out_dir),
        "--cluster-env",
        str(repo_dir / "cluster" / "cluster.env"),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ps_proc = psutil.Process(proc.pid)
    rss_samples = []
    t_start = time.perf_counter()
    cpu_time_last = 0.0
    while proc.poll() is None:
        try:
            mem = ps_proc.memory_info().rss / (1024 * 1024)
            ct = ps_proc.cpu_times()
            cpu_time_last = ct.user + ct.system
            rss_samples.append(mem)
        except psutil.Error:
            break
        time.sleep(0.5)
    proc.wait(timeout=15)
    wall_s = max(time.perf_counter() - t_start, 0.1)
    cpu_pct = (cpu_time_last / wall_s) * 100.0
    for f in out_dir.rglob("*"):
        if f.is_file():
            f.unlink()
    return {
        "wall_s": round(wall_s, 2),
        "cpu_time_s": round(cpu_time_last, 3),
        "avg_single_core_cpu_pct": round(cpu_pct, 2),
        "peak_rss_mb": round(max(rss_samples) if rss_samples else 0.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature ablations, calibration diagrams, and collector overhead.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--skip-collector-bench", action="store_true")
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    ds = pd.read_parquet(repo_dir / "data" / "dataset" / "tasks_dataset.parquet")
    p8 = pd.read_parquet(repo_dir / "data" / "phase8" / "phase8_tasks.parquet")

    nk_ds = ds[(ds["killed"] == 0) & (ds["failed"] == 0)].reset_index(drop=True)
    tr = nk_ds[nk_ds["split"] == "train"].reset_index(drop=True)
    va = nk_ds[nk_ds["split"] == "val"].reset_index(drop=True)
    te = nk_ds[nk_ds["split"] == "test"].reset_index(drop=True)
    nk_p8 = p8[(p8["killed"] == 0) & (p8["failed"] == 0)].reset_index(drop=True)

    X_tr_full, full_cols = build_feature_matrix(tr, include_task_features=True)
    X_va_full, _ = build_feature_matrix(va, include_task_features=True, fit_columns=full_cols)
    X_te_full, _ = build_feature_matrix(te, include_task_features=True, fit_columns=full_cols)
    X_p8_full, _ = build_feature_matrix(nk_p8, include_task_features=True, fit_columns=full_cols)

    y_tr = tr["is_straggler"].to_numpy()
    y_va = va["is_straggler"].to_numpy()
    y_te = te["is_straggler"].to_numpy()
    y_p8 = nk_p8["is_straggler"].to_numpy()

    ablation_configs: dict[str, list[str]] = {"full_53_w15": list(full_cols)}
    for gname, drop_cols in FEATURE_GROUPS.items():
        if gname == "no_task_static":
            kept = [c for c in full_cols if c not in drop_cols and not c.startswith(("workload_", "locality_"))]
        else:
            kept = [c for c in full_cols if c not in drop_cols]
        ablation_configs[gname] = kept

    w5_cols = [c for c in full_cols if any(p in c or c.startswith(p) for p in WINDOW_5S_PREFIXES)]
    ablation_configs["window_5s_plus_last"] = w5_cols

    feature_ablations: dict[str, Any] = {}
    for name, cols in ablation_configs.items():
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            min_child_weight=5,
            eval_metric="logloss",
            early_stopping_rounds=25,
            random_state=42,
            n_jobs=2,
        )
        clf.fit(X_tr_full[cols], y_tr, eval_set=[(X_va_full[cols], y_va)], verbose=False)
        thr = _tune_thr(y_va, clf.predict_proba(X_va_full[cols])[:, 1])
        feature_ablations[name] = {
            "num_features": len(cols),
            "test": _eval_cls(y_te, clf.predict_proba(X_te_full[cols])[:, 1], thr),
            "phase8": _eval_cls(y_p8, clf.predict_proba(X_p8_full[cols])[:, 1], thr),
        }

    # Reliability curves for frozen XGBoost and LightGBM on Phase 8
    calibration = {
        "xgb_full_phase8": compute_reliability_diagram(y_p8, nk_p8["pred_prob_straggler"].to_numpy()),
    }
    if "pred_prob_lgbm" in nk_p8.columns:
        calibration["lgbm_full_phase8"] = compute_reliability_diagram(y_p8, nk_p8["pred_prob_lgbm"].to_numpy())

    # Placement avoidance vs cloning ablation on Phase 8 runs
    place_rows = []
    clone_rows = []
    for rt, run_df in p8.groupby("run_tag"):
        r_place = simulate_run(run_df, policy="placement_avoidance", wrangler_thr=0.50)
        r_clone = simulate_run(run_df, policy="proposed_proactive", lam=1.50, proactive_priority="after_pending")
        place_rows.append({"run_tag": rt, "interference": run_df.iloc[0]["interference"], **r_place})
        clone_rows.append({"run_tag": rt, "interference": run_df.iloc[0]["interference"], **r_clone})
    pl_df = pd.DataFrame(place_rows)
    cl_df = pd.DataFrame(clone_rows)
    placement_vs_cloning = {
        "placement_avoidance": {
            "mean_job_s": round(float(pl_df["sim_job_time_s"].mean()), 3),
            "p95_job_s": round(float(np.percentile(pl_df["sim_job_time_s"], 95)), 3),
            "total_wasted_s": round(float(pl_df["sim_wasted_task_s"].sum()), 3),
            "interfered_mean_job_s": round(float(pl_df[pl_df["interference"] != "none"]["sim_job_time_s"].mean()), 3),
        },
        "proactive_cloning_lam_1.50": {
            "mean_job_s": round(float(cl_df["sim_job_time_s"].mean()), 3),
            "p95_job_s": round(float(np.percentile(cl_df["sim_job_time_s"], 95)), 3),
            "total_wasted_s": round(float(cl_df["sim_wasted_task_s"].sum()), 3),
            "interfered_mean_job_s": round(float(cl_df[cl_df["interference"] != "none"]["sim_job_time_s"].mean()), 3),
        },
    }

    collector_overhead = None if args.skip_collector_bench else measure_collector_overhead(repo_dir, duration_s=8)

    report = {
        "feature_ablations": feature_ablations,
        "calibration": calibration,
        "placement_vs_cloning_phase8": placement_vs_cloning,
        "collector_overhead": collector_overhead,
        "window_30s_note": "Existing collected runs used PRE_LAUNCH_S=15 (max w15_sample_count=15); W=30s requires rerunning collection with PRE_LAUNCH_S=30.",
    }
    out_path = repo_dir / "data" / "models" / "ablations_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
