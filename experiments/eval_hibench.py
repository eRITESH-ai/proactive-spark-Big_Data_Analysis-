"""Evaluate frozen Phase 5/6 models out-of-domain on HiBench-suite Spark 3.5.5 workloads."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.build_dataset import (  # noqa: E402
    _load_webui_map,
    join_prelaunch_telemetry,
    load_telemetry_df,
    parse_event_log,
)
from model.features import build_feature_matrix  # noqa: E402
from policy.duration_model import make_other_node_df  # noqa: E402
from policy.replay_sim import simulate_run  # noqa: E402
from telemetry.config import load_cluster_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-domain evaluation on HiBench workloads.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    cluster_env = repo_dir / "cluster" / "cluster.env"
    cfg = load_cluster_config(cluster_env)
    webui_map = _load_webui_map(cluster_env)
    host_map = {n.host: nid for nid, n in cfg.nodes.items()}

    telem_df = load_telemetry_df("local", repo_dir, cluster_env)
    run_files = sorted((repo_dir / "data" / "hibench" / "runs").glob("*.json"))
    all_tasks: list[dict[str, Any]] = []
    run_meta_rows: list[dict[str, Any]] = []

    for rf in run_files:
        meta = json.loads(rf.read_text(encoding="utf-8"))
        if int(meta.get("exit_code", 1)) != 0:
            continue
        run_meta_rows.append(meta)
        all_tasks.extend(parse_event_log(meta, webui_map, host_map))

    if not all_tasks:
        raise RuntimeError("No completed HiBench runs found in data/hibench/runs.")

    tasks_df = pd.DataFrame(all_tasks)
    joined_df = join_prelaunch_telemetry(
        tasks_df,
        telem_df,
        window_s=15,
        short_window_s=5,
        node_ids=tuple(cfg.nodes.keys())[:2],  # type: ignore[arg-type]
    )
    joined_df = joined_df[joined_df["w15_sample_count"] > 0].reset_index(drop=True)

    # Calibrate stage baselines strictly from each HiBench workload's clean (none) run
    clean_nk = joined_df[(joined_df["interference"] == "none") & (joined_df["killed"] == 0) & (joined_df["failed"] == 0)]
    baselines: dict[str, dict[str, float]] = {}
    for (wl, sz, sidx), grp in clean_nk.groupby(["workload", "size", "stage_idx"]):
        key = f"{wl}|{sz}|stage_{int(sidx)}"
        baselines[key] = {
            "clean_baseline_ms": max(float(grp["duration_ms"].median()), 1.0),
            "clean_median_bytes": float(grp["bytes_total"].median()),
        }

    norm_durs, ratios, labels, base_durs, nfs = [], [], [], [], []
    for row in joined_df.to_dict(orient="records"):
        key = f"{row['workload']}|{row['size']}|stage_{int(row['stage_idx'])}"
        binfo = baselines.get(key)
        if binfo is None:
            cand = [v for k, v in baselines.items() if k.startswith(f"{row['workload']}|{row['size']}|")]
            binfo = cand[0] if cand else {"clean_baseline_ms": max(float(row["duration_ms"]), 1.0), "clean_median_bytes": float(row["bytes_total"])}
        base_ms = binfo["clean_baseline_ms"]
        base_bytes = binfo["clean_median_bytes"]
        nf = (float(row["bytes_total"]) / base_bytes) if (base_bytes > 0 and float(row["bytes_total"]) > 0) else 1.0
        nd = float(row["duration_ms"]) / nf
        ratio = nd / base_ms
        base_durs.append(round(base_ms, 2))
        nfs.append(round(nf, 4))
        norm_durs.append(round(nd, 2))
        ratios.append(round(ratio, 4))
        labels.append(1 if ratio > 1.5 else 0)

    df = joined_df.copy()
    df["clean_baseline_ms"] = base_durs
    df["norm_factor"] = nfs
    df["norm_duration_ms"] = norm_durs
    df["slowdown_ratio"] = ratios
    df["is_straggler"] = labels

    models_dir = repo_dir / "data" / "models"
    xgb_bundle = joblib.load(models_dir / "best_predictor.joblib")
    lgbm_bundle = joblib.load(models_dir / "lgbm_predictor.joblib")
    dur_bundle = joblib.load(models_dir / "duration_models.joblib")

    feat_cols: list[str] = xgb_bundle["feature_columns"]
    lgb_cols: list[str] = lgbm_bundle["feature_columns"]
    dur_cols: list[str] = dur_bundle.get("feature_columns", feat_cols)
    other_df = make_other_node_df(df)

    X_xgb, _ = build_feature_matrix(df, include_task_features=True, fit_columns=feat_cols)
    X_xgb_other, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=feat_cols)
    X_lgb, _ = build_feature_matrix(df, include_task_features=True, fit_columns=lgb_cols)
    X_lgb_other, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=lgb_cols)
    X_dur, _ = build_feature_matrix(df, include_task_features=True, fit_columns=dur_cols)
    X_dur_other, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=dur_cols)

    df["pred_prob_straggler"] = np.clip(xgb_bundle["model"].predict_proba(X_xgb)[:, 1], 0.0, 1.0)
    df["pred_prob_other"] = np.clip(xgb_bundle["model"].predict_proba(X_xgb_other)[:, 1], 0.0, 1.0)
    df["pred_prob_lgbm"] = np.clip(lgbm_bundle["model"].predict_proba(X_lgb)[:, 1], 0.0, 1.0)
    df["pred_prob_lgbm_other"] = np.clip(lgbm_bundle["model"].predict_proba(X_lgb_other)[:, 1], 0.0, 1.0)

    gen_reg = dur_bundle["general_reg"]
    strag_reg = dur_bundle["straggler_reg"]
    base_all = df["clean_baseline_ms"].to_numpy() * df["norm_factor"].to_numpy()
    est_self_ratio = np.clip(np.exp(gen_reg.predict(X_dur)), 0.25, 25.0)
    est_other_ratio = np.clip(np.exp(gen_reg.predict(X_dur_other)), 0.25, 25.0)
    est_strag_self_ratio = np.maximum(1.5, np.clip(np.exp(strag_reg.predict(X_dur)), 1.5, 25.0))
    est_strag_other_ratio = np.maximum(1.5, np.clip(np.exp(strag_reg.predict(X_dur_other)), 1.5, 25.0))

    d_self_s = (est_self_ratio * base_all) / 1000.0
    d_other_s = (est_other_ratio * base_all) / 1000.0
    d_strag_self_s = (np.maximum(est_strag_self_ratio, est_self_ratio) * base_all) / 1000.0
    d_strag_other_s = (np.maximum(est_strag_other_ratio, est_other_ratio) * base_all) / 1000.0

    df["pred_ratio_self"] = est_self_ratio
    df["est_d_self_ms"] = np.round(d_self_s * 1000.0, 1)
    df["est_d_other_ms"] = np.round(d_other_s * 1000.0, 1)
    df["est_d_straggler_ms"] = np.round(d_strag_self_s * 1000.0, 1)
    df["est_d_straggler_other_ms"] = np.round(d_strag_other_s * 1000.0, 1)
    df["est_saving_s"] = np.round(df["pred_prob_straggler"].to_numpy() * np.maximum(0.0, d_strag_self_s - d_other_s), 4)
    df["est_cost_s"] = np.round(np.minimum(d_strag_self_s, d_other_s), 4)
    df["est_saving_if_other_s"] = np.round(df["pred_prob_other"].to_numpy() * np.maximum(0.0, d_strag_other_s - d_self_s), 4)
    df["est_cost_if_other_s"] = np.round(np.minimum(d_strag_other_s, d_self_s), 4)
    df["lgbm_est_saving_s"] = np.round(df["pred_prob_lgbm"].to_numpy() * np.maximum(0.0, d_strag_self_s - d_other_s), 4)
    df["lgbm_est_saving_if_other_s"] = np.round(df["pred_prob_lgbm_other"].to_numpy() * np.maximum(0.0, d_strag_other_s - d_self_s), 4)

    out_dir = repo_dir / "data" / "hibench"
    df.to_parquet(out_dir / "hibench_tasks.parquet", index=False)

    nk = df[(df["killed"] == 0) & (df["failed"] == 0)]
    y_true = nk["is_straggler"].to_numpy()
    p_xgb = nk["pred_prob_straggler"].to_numpy()
    p_lgb = nk["pred_prob_lgbm"].to_numpy()
    p_cpu = np.clip(nk["w15_cpu_busy_mean"].to_numpy() / 100.0, 0.0, 1.0)

    def cls_metrics(y: np.ndarray, prob: np.ndarray, thr: float) -> dict[str, float]:
        pred = (prob >= thr).astype(int)
        return {
            "roc_auc": round(float(roc_auc_score(y, prob)), 4),
            "pr_auc": round(float(average_precision_score(y, prob)), 4),
            "brier": round(float(brier_score_loss(y, prob)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        }

    off_df = df[df["speculation"] == "off"].copy()
    policies = [
        ("no_spec", 0.0, "after_pending", False, "no_spec"),
        ("spark_default", 0.0, "after_pending", False, "spark_default"),
        ("base_paper", 0.0, "after_pending", False, "base_paper"),
        ("cbase_reactive", 0.2, "after_pending", False, "cbase_reactive"),
        ("proposed_proactive", 1.50, "after_pending", False, "proposed_xgb_lam_1.50"),
        ("proposed_proactive", 2.00, "after_pending", False, "proposed_xgb_lam_2.00"),
        ("proposed_proactive", 1.50, "after_pending", True, "proposed_lgbm_lam_1.50"),
        ("proposed_proactive", 2.00, "after_pending", True, "proposed_lgbm_lam_2.00"),
    ]
    replay_rows = []
    for pol, lam, mode, use_lgb, label in policies:
        for rt, rdf in off_df.groupby("run_tag"):
            r_in = rdf.copy()
            if use_lgb:
                r_in["est_saving_s"] = r_in["lgbm_est_saving_s"]
                r_in["est_saving_if_other_s"] = r_in["lgbm_est_saving_if_other_s"]
            meta = r_in.iloc[0]
            res = simulate_run(r_in, policy=pol, lam=lam, proactive_priority=mode)
            replay_rows.append({
                "policy": label,
                "workload": meta["workload"],
                "interference": meta["interference"],
                **res,
            })
    rep_df = pd.DataFrame(replay_rows)
    rep_sum = (
        rep_df.groupby("policy")
        .agg(
            runs=("workload", "count"),
            mean_job_s=("sim_job_time_s", "mean"),
            total_wasted_s=("sim_wasted_task_s", "sum"),
            total_clones=("sim_clones", "sum"),
        )
        .round(3)
        .reset_index()
        .to_dict(orient="records")
    )

    summary = {
        "total_runs": len(run_meta_rows),
        "live_runs": [
            {
                "run_tag": m["run_tag"],
                "workload": m["workload"],
                "interference": m["interference"],
                "speculation": m["speculation"],
                "wall_time_s": m["wall_time_s"],
                "workload_elapsed_s": m["workload_elapsed_s"],
            }
            for m in run_meta_rows
        ],
        "non_killed_tasks": int(len(nk)),
        "stragglers": int(y_true.sum()),
        "straggler_rate": round(float(y_true.mean()), 4),
        "frozen_predictor_eval": {
            "baseline_cpu_busy_thr": cls_metrics(y_true, p_cpu, 0.75),
            "xgb_full": cls_metrics(y_true, p_xgb, float(xgb_bundle["threshold"])),
            "lgbm_full": cls_metrics(y_true, p_lgb, float(lgbm_bundle["threshold"])),
        },
        "frozen_duration_eval": {
            "ratio_mae": round(float(mean_absolute_error(nk["slowdown_ratio"], nk["pred_ratio_self"])), 4),
            "duration_mae_ms": round(float(mean_absolute_error(nk["duration_ms"], nk["est_d_self_ms"])), 1),
            "duration_r2": round(float(r2_score(nk["duration_ms"], nk["est_d_self_ms"])), 4),
        },
        "replay_summary": rep_sum,
    }
    (out_dir / "hibench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
