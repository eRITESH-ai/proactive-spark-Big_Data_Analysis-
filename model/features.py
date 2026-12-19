"""Strict pre-launch feature allow-list and leakage guard for Phase 5/6."""

import pandas as pd

TELEMETRY_FEATURES: list[str] = [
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
    "w15_mem_used_pct_last",
    "w15_mem_avail_mb_last",
    "w15_swap_used_mb_last",
    "w15_disk_read_mb_s_mean",
    "w15_disk_write_mb_s_mean",
    "w15_disk_iops_mean",
    "w15_disk_busy_ms_s_mean",
    "w15_net_rx_mb_s_mean",
    "w15_net_tx_mb_s_mean",
    "w15_net_drop_s_mean",
    "w15_spark_proc_cpu_mean",
    "w15_spark_proc_cpu_last",
    "w15_w5_spark_proc_cpu_mean",
    "w15_spark_proc_rss_mb_last",
    "w15_spark_ctx_vol_mean",
    "w15_spark_ctx_invol_mean",
    "w15_spark_active_tasks_mean",
    "w15_spark_active_tasks_last",
    "w15_w5_spark_active_tasks_mean",
    "w15_spark_gc_ms_s_mean",
    "w15_spark_gc_ms_s_max",
    "w15_w5_spark_gc_ms_s_mean",
    "w15_spark_exec_mem_used_mb_last",
    "w15_non_spark_cpu_proxy",
]

TASK_NUMERIC_FEATURES: list[str] = [
    "evlog_active_tasks_node_at_t0",
    "evlog_active_tasks_other_at_t0",
    "stage_tasks_finished_before_t0",
    "stage_progress_at_t0",
    "stage_idx",
    "stage_num_tasks",
    "is_shuffle_stage",
    "partition_id",
    "bytes_total",
    "input_bytes",
    "shuffle_read_bytes",
]

TASK_CATEGORICAL_FEATURES: list[str] = [
    "workload",
    "locality",
]

FORBIDDEN_LEAKAGE_COLS: set[str] = {
    "node_id",
    "other_node_id",
    "interference",
    "target_node",
    "speculation",
    "run_id",
    "run_tag",
    "app_id",
    "duration_ms",
    "norm_duration_ms",
    "slowdown_ratio",
    "is_straggler",
    "finish_time_ms",
    "killed",
    "failed",
    "speculative",
    "end_reason",
    "clean_baseline_ms",
}


def build_feature_matrix(
    df: pd.DataFrame,
    include_task_features: bool = True,
    fit_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct leakage-free pre-launch feature matrix with consistent one-hot columns."""
    num_cols = list(TELEMETRY_FEATURES)
    if include_task_features:
        num_cols.extend(TASK_NUMERIC_FEATURES)

    assert not (set(num_cols) & FORBIDDEN_LEAKAGE_COLS), "Leakage column in numeric allow-list!"
    X = df[num_cols].copy().astype(float)

    if include_task_features:
        cat_df = pd.get_dummies(
            df[TASK_CATEGORICAL_FEATURES].astype(str),
            prefix=TASK_CATEGORICAL_FEATURES,
            dtype=float,
        )
        X = pd.concat([X, cat_df], axis=1)

    if fit_columns is not None:
        X = X.reindex(columns=fit_columns, fill_value=0.0)
        return X, fit_columns

    cols = list(X.columns)
    return X, cols


STAGE_TYPE_BUCKETS: tuple[str, ...] = (
    "parquet_scan",
    "map_partitions",
    "collect_agg",
    "shuffle_reduce",
    "sort_range",
    "other",
)


def _classify_stage_name(name: str) -> str:
    low = str(name).lower()
    if "parquet" in low:
        return "parquet_scan"
    if "mappartitions" in low or "rdd at" in low or "takesample" in low or "first at" in low:
        return "map_partitions"
    if "collect" in low or "sum at" in low or "count" in low:
        return "collect_agg"
    if "sort" in low or "repartition" in low or "takeordered" in low:
        return "sort_range"
    if "reduce" in low or "join" in low or "aggregate" in low or "exchange" in low:
        return "shuffle_reduce"
    return "other"


def extract_stage_iter_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-launch stage-type and iteration features for duration estimation."""
    import numpy as np

    workloads = df["workload"].astype(str).str.lower() if "workload" in df.columns else pd.Series("", index=df.index)
    is_iter = (workloads.str.contains("kmeans") | workloads.str.contains("pagerank")).astype(float)
    stage_idx = pd.to_numeric(df.get("stage_idx", 0), errors="coerce").fillna(0.0).astype(float)
    bytes_total = pd.to_numeric(df.get("bytes_total", 0), errors="coerce").fillna(0.0).astype(float)
    shuf_bytes = pd.to_numeric(df.get("shuffle_read_bytes", 0), errors="coerce").fillna(0.0).astype(float)
    stage_names = df["stage_name"].astype(str) if "stage_name" in df.columns else pd.Series("", index=df.index)

    out = pd.DataFrame(index=df.index)
    out["is_iterative_workload"] = is_iter
    out["stage_idx_log"] = np.log1p(np.maximum(0.0, stage_idx))
    out["est_iter_step"] = np.where(is_iter > 0, np.floor(stage_idx / 2.0), 0.0)
    out["log_bytes_total"] = np.log1p(np.maximum(0.0, bytes_total))
    out["shuffle_fraction"] = shuf_bytes / np.maximum(1.0, bytes_total)

    buckets = stage_names.map(_classify_stage_name)
    for b in STAGE_TYPE_BUCKETS:
        out[f"stage_type_{b}"] = (buckets == b).astype(float)
    return out


def build_duration_feature_matrix(
    df: pd.DataFrame,
    fit_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct pre-launch feature matrix augmented with stage-type and iteration features."""
    X_base, _ = build_feature_matrix(df, include_task_features=True, fit_columns=None)
    X_iter = extract_stage_iter_features(df)
    X = pd.concat([X_base, X_iter], axis=1)
    if fit_columns is not None:
        X = X.reindex(columns=fit_columns, fill_value=0.0)
        return X, fit_columns
    return X, list(X.columns)
