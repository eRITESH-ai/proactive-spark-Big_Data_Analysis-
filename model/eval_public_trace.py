"""Evaluate pre-launch straggler prediction on public cluster traces (Alibaba v2018 or Google Borg 2019)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from xgboost import XGBClassifier


def prepare_alibaba_v2018(
    machine_usage_csv: Path,
    batch_instance_csv: Path,
    window_s: int = 300,
    max_instances: int = 50000,
) -> pd.DataFrame:
    """Join Alibaba cluster-trace-v2018 batch_instance with trailing pre-launch machine_usage."""
    mu_cols = ["machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent", "mem_gps", "mkpi", "net_in", "net_out", "disk_io_percent"]
    mu = pd.read_csv(machine_usage_csv, names=mu_cols, header=None)
    mu = mu.dropna(subset=["machine_id", "time_stamp"]).sort_values(["machine_id", "time_stamp"])

    bi_cols = [
        "instance_name", "task_name", "job_name", "task_type", "status",
        "start_time", "end_time", "machine_id", "seq_no", "total_seq_no",
        "cpu_avg", "cpu_max", "mem_avg", "mem_max",
    ]
    bi = pd.read_csv(batch_instance_csv, names=bi_cols, header=None, nrows=max_instances)
    bi = bi[(bi["status"] == "Terminated") & (bi["end_time"] > bi["start_time"]) & (bi["start_time"] > 0)].copy()
    bi["duration_s"] = (bi["end_time"] - bi["start_time"]).astype(float)

    # Label stragglers per (job_name, task_name) task group (> 1.5x task-group median)
    meds = bi.groupby(["job_name", "task_name"])["duration_s"].transform("median")
    cnts = bi.groupby(["job_name", "task_name"])["duration_s"].transform("count")
    bi = bi[cnts >= 10].copy()
    bi["slowdown_ratio"] = bi["duration_s"] / np.maximum(meds.loc[bi.index], 1.0)
    bi["is_straggler"] = (bi["slowdown_ratio"] > 1.5).astype(int)

    # Strict pre-launch join: only machine_usage rows with t0 - window_s <= ts <= t0
    mu_by_m = {mid: grp for mid, grp in mu.groupby("machine_id")}
    rows: list[dict[str, Any]] = []
    for r in bi.to_dict(orient="records"):
        mgrp = mu_by_m.get(r["machine_id"])
        if mgrp is None:
            continue
        t0 = float(r["start_time"])
        ts_arr = mgrp["time_stamp"].to_numpy()
        hi = int(np.searchsorted(ts_arr, t0, side="right"))
        lo = int(np.searchsorted(ts_arr, t0 - window_s, side="left"))
        if hi <= lo:
            continue
        win = mgrp.iloc[lo:hi]
        rows.append({
            "job_name": r["job_name"],
            "is_straggler": int(r["is_straggler"]),
            "pre_cpu_mean": float(win["cpu_util_percent"].mean()),
            "pre_cpu_max": float(win["cpu_util_percent"].max()),
            "pre_cpu_last": float(win["cpu_util_percent"].iloc[-1]),
            "pre_mem_mean": float(win["mem_util_percent"].mean()),
            "pre_net_in_mean": float(win["net_in"].mean()),
            "pre_net_out_mean": float(win["net_out"].mean()),
            "pre_disk_io_mean": float(win["disk_io_percent"].mean()),
            "seq_no": float(r["seq_no"]),
        })
    return pd.DataFrame(rows)


def prepare_borg_2019(borg_csv: Path, max_rows: int = 100000) -> pd.DataFrame:
    """Prepare Google Borg 2019 CSV export (with pre-launch request/constraint/machine features)."""
    df = pd.read_csv(borg_csv, nrows=max_rows)
    if "start_time" in df.columns and "end_time" in df.columns:
        df["duration"] = (pd.to_numeric(df["end_time"], errors="coerce") - pd.to_numeric(df["start_time"], errors="coerce"))
    elif "duration" not in df.columns:
        raise ValueError("Borg CSV must contain start_time/end_time or duration.")
    df = df[df["duration"] > 0].copy()
    group_col = "collection_id" if "collection_id" in df.columns else df.columns[0]
    meds = df.groupby(group_col)["duration"].transform("median")
    cnts = df.groupby(group_col)["duration"].transform("count")
    df = df[cnts >= 10].copy()
    df["is_straggler"] = ((df["duration"] / np.maximum(meds.loc[df.index], 1.0)) > 1.5).astype(int)
    df["job_name"] = df[group_col].astype(str)
    return df


def eval_job_split(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Train/test split strictly by job_name and report ROC-AUC, PR-AUC, Brier, F1."""
    jobs = sorted(df["job_name"].astype(str).unique().tolist())
    rng = np.random.default_rng(42)
    rng.shuffle(jobs)
    n_tr = max(1, int(0.7 * len(jobs)))
    tr_jobs = set(jobs[:n_tr])
    tr_df = df[df["job_name"].isin(tr_jobs)].reset_index(drop=True)
    te_df = df[~df["job_name"].isin(tr_jobs)].reset_index(drop=True)

    X_tr = tr_df[feature_cols].fillna(0.0).astype(float)
    y_tr = tr_df["is_straggler"].to_numpy()
    X_te = te_df[feature_cols].fillna(0.0).astype(float)
    y_te = te_df["is_straggler"].to_numpy()

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]
    return {
        "train_jobs": len(tr_jobs),
        "test_jobs": len(jobs) - len(tr_jobs),
        "test_rows": int(len(te_df)),
        "pos_rate": round(float(y_te.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "pr_auc": round(float(average_precision_score(y_te, prob)), 4),
        "brier": round(float(brier_score_loss(y_te, prob)), 4),
        "f1_at_05": round(float(f1_score(y_te, (prob >= 0.5).astype(int), zero_division=0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate pre-launch straggler prediction on public cluster traces.")
    parser.add_argument("--trace-type", required=True, choices=["alibaba2018", "borg2019"])
    parser.add_argument("--machine-usage", type=Path, help="Path to Alibaba machine_usage.csv")
    parser.add_argument("--batch-instance", type=Path, help="Path to Alibaba batch_instance.csv")
    parser.add_argument("--borg-csv", type=Path, help="Path to Google Borg 2019 CSV export")
    parser.add_argument("--window-s", type=int, default=300)
    args = parser.parse_args()

    if args.trace_type == "alibaba2018":
        if not args.machine_usage or not args.batch_instance:
            raise ValueError("--machine-usage and --batch-instance are required for alibaba2018.")
        df = prepare_alibaba_v2018(args.machine_usage, args.batch_instance, window_s=args.window_s)
        fcols = [c for c in df.columns if c.startswith("pre_") or c == "seq_no"]
    else:
        if not args.borg_csv:
            raise ValueError("--borg-csv is required for borg2019.")
        df = prepare_borg_2019(args.borg_csv)
        exclude = {"job_name", "is_straggler", "duration", "start_time", "end_time", "collection_id"}
        fcols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

    res = eval_job_split(df, fcols)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
