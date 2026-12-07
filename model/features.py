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
