"""Build Phase 4 task-level dataset by joining HDFS Spark event logs with pre-launch telemetry."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from telemetry.config import load_cluster_config  # noqa: E402


def _load_webui_map(cluster_env: Path) -> dict[str, str]:
    cfg = load_cluster_config(cluster_env)
    return {f"{n.host}:{n.worker_webui_port}": nid for nid, n in cfg.nodes.items()}


def _resolve_node_id(exec_info: dict[str, Any], webui_map: dict[str, str], host_map: dict[str, str]) -> str:
    for url in (exec_info.get("Log Urls") or {}).values():
        m = re.search(r"https?://([^/]+)", str(url))
        if m and m.group(1) in webui_map:
            return webui_map[m.group(1)]
    host = str(exec_info.get("Host", ""))
    return host_map.get(host, host or "unknown")


def _read_hdfs_lines(hdfs_path: str) -> list[str]:
    proc = subprocess.run(
        ["hdfs", "dfs", "-cat", hdfs_path],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.splitlines()


def parse_event_log(meta: dict[str, Any], webui_map: dict[str, str], host_map: dict[str, str]) -> list[dict[str, Any]]:
    """Parse one run's HDFS Spark event log into pre-launch-annotated task records."""
    lines = _read_hdfs_lines(meta["event_log_hdfs"])
    warmup_stages: set[int] = set()
    exec_to_node: dict[str, str] = {}
    stage_meta: dict[int, dict[str, Any]] = {}
    raw_tasks: list[dict[str, Any]] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        etype = ev.get("Event")
        if etype == "SparkListenerJobStart":
            desc = (ev.get("Properties") or {}).get("spark.job.description", "")
            if desc == "warmup":
                for sid in ev.get("Stage IDs", []):
                    warmup_stages.add(int(sid))
        elif etype == "SparkListenerExecutorAdded":
            eid = str(ev.get("Executor ID"))
            exec_to_node[eid] = _resolve_node_id(ev.get("Executor Info") or {}, webui_map, host_map)
        elif etype == "SparkListenerStageSubmitted":
            si = ev.get("Stage Info") or {}
            sid = int(si["Stage ID"])
            stage_meta[sid] = {
                "stage_name": str(si.get("Stage Name", "")),
                "stage_num_tasks": int(si.get("Number of Tasks", 0)),
                "parent_ids": si.get("Parent IDs") or [],
            }
        elif etype == "SparkListenerTaskEnd":
            sid = int(ev.get("Stage ID", -1))
            if sid in warmup_stages:
                continue
            ti = ev.get("Task Info") or {}
            tm = ev.get("Task Metrics") or {}
            eid = str(ti.get("Executor ID", ""))
            node_id = exec_to_node.get(eid)
            if not node_id:
                host = str(ti.get("Host", ""))
                node_id = host_map.get(host, host or "unknown")

            launch_ms = int(ti.get("Launch Time", 0))
            finish_ms = int(ti.get("Finish Time", 0))
            dur_ms = max(0, finish_ms - launch_ms)
            spec = bool(ti.get("Speculative", False))
            end_reason = str((ev.get("Task End Reason") or {}).get("Reason", ""))
            killed = bool(ti.get("Killed", False)) or (end_reason == "TaskKilled")
            failed = bool(ti.get("Failed", False)) or (end_reason not in ("Success", "TaskKilled", ""))

            in_bytes = int((tm.get("Input Metrics") or {}).get("Bytes Read", 0) or 0)
            shuf = tm.get("Shuffle Read Metrics") or {}
            shuf_read_bytes = int(shuf.get("Remote Bytes Read", 0) or 0) + int(shuf.get("Local Bytes Read", 0) or 0)

            sinfo = stage_meta.get(sid, {})
            raw_tasks.append({
                "run_tag": meta["run_tag"],
                "run_id": meta["run_id"],
                "app_id": meta["app_id"],
                "workload": meta["workload"],
                "size": meta["size"],
                "interference": meta["interference"],
                "target_node": meta["target_node"],
                "speculation": meta["speculation"],
                "stage_id": sid,
                "stage_attempt_id": int(ev.get("Stage Attempt ID", 0)),
                "stage_name": sinfo.get("stage_name", ""),
                "stage_num_tasks": int(sinfo.get("stage_num_tasks", 0)),
                "is_shuffle_stage": int(len(sinfo.get("parent_ids", [])) > 0),
                "task_id": int(ti.get("Task ID", -1)),
                "partition_id": int(ti.get("Index", -1)),
                "attempt_number": int(ti.get("Attempt", 0)),
                "executor_id": eid,
                "node_id": node_id,
                "locality": str(ti.get("Locality", "ANY")),
                "launch_time_ms": launch_ms,
                "finish_time_ms": finish_ms,
                "duration_ms": dur_ms,
                "speculative": int(spec),
                "killed": int(killed),
                "failed": int(failed),
                "end_reason": end_reason,
                "input_bytes": in_bytes,
                "shuffle_read_bytes": shuf_read_bytes,
            })

    if not raw_tasks:
        return []

    # Map Spark stage_id -> deterministic stage_idx_in_workload (0, 1, 2, ...)
    unique_sids = sorted({r["stage_id"] for r in raw_tasks})
    sid_to_idx = {sid: idx for idx, sid in enumerate(unique_sids)}

    # Impute killed-attempt bytes using stage median from non-killed tasks (prevents partial-read leakage)
    stage_bytes: dict[int, list[int]] = defaultdict(list)
    for r in raw_tasks:
        if not r["killed"] and not r["failed"]:
            stage_bytes[r["stage_id"]].append(r["input_bytes"] + r["shuffle_read_bytes"])
    stage_med_bytes = {
        sid: int(np.median(vals)) if vals else 0
        for sid, vals in stage_bytes.items()
    }

    # Compute exact pre-launch scheduler state at each task's launch_time_ms (t0)
    # Only tasks with launch < t0 or finish <= t0 are visible at t0.
    by_stage: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in raw_tasks:
        if not r["killed"] and not r["failed"]:
            by_stage[(r["stage_id"], r["stage_attempt_id"])].append(r["finish_time_ms"])
    for key in by_stage:
        by_stage[key].sort()

    for r in raw_tasks:
        t0 = r["launch_time_ms"]
        sid = r["stage_id"]
        r["stage_idx"] = sid_to_idx[sid]

        if r["killed"]:
            b_total = stage_med_bytes.get(sid, 0)
        else:
            b_total = r["input_bytes"] + r["shuffle_read_bytes"]
        r["bytes_total"] = b_total

        fin_times = by_stage.get((sid, r["stage_attempt_id"]), [])
        finished_before = int(np.searchsorted(fin_times, t0, side="right"))
        r["stage_tasks_finished_before_t0"] = finished_before
        r["stage_progress_at_t0"] = round(finished_before / max(r["stage_num_tasks"], 1), 4)

        same_active = 0
        other_active = 0
        for other in raw_tasks:
            if other["launch_time_ms"] < t0 < other["finish_time_ms"]:
                if other["node_id"] == r["node_id"]:
                    same_active += 1
                else:
                    other_active += 1
        r["evlog_active_tasks_node_at_t0"] = same_active
        r["evlog_active_tasks_other_at_t0"] = other_active

    return raw_tasks


def load_telemetry_df(source: str, repo_dir: Path, cluster_env: Path) -> pd.DataFrame:
    if source == "hdfs":
        cfg = load_cluster_config(cluster_env)
        parquet_uri = f"{cfg.hdfs_default_fs}{cfg.telemetry_parquet_dir}"
        # PyArrow reads directly from local/HDFS? Use Spark or hdfs dfs -get to temp local dir so PyArrow works cleanly
        tmp_dir = repo_dir / "data" / "telemetry" / "_parquet_cache"
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=False)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["hdfs", "dfs", "-get", cfg.telemetry_parquet_dir, str(tmp_dir)], check=True)
        df = pd.read_parquet(tmp_dir / Path(cfg.telemetry_parquet_dir).name)
        return df

    raw_files = sorted((repo_dir / "data" / "telemetry" / "raw").glob("dt=*/hour=*/node=*/*.jsonl"))
    rows: list[dict[str, Any]] = []
    for f in raw_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["node_id", "ts_ms", "run_tag"])


def _agg_window(win_df: pd.DataFrame, short_df: pd.DataFrame, prefix: str) -> dict[str, Any]:
    if win_df.empty:
        return {
            f"{prefix}sample_count": 0,
            f"{prefix}max_telem_ts_ms": -1,
        }
    win_sorted = win_df.sort_values("ts_ms")
    last = win_sorted.iloc[-1]

    cpu_busy_mean = float(win_sorted["cpu_busy_pct"].mean())
    spark_cpu_mean = float(win_sorted["spark_proc_cpu_pct"].mean())
    out: dict[str, Any] = {
        f"{prefix}sample_count": int(len(win_sorted)),
        f"{prefix}max_telem_ts_ms": int(last["ts_ms"]),
        f"{prefix}cpu_busy_mean": round(cpu_busy_mean, 3),
        f"{prefix}cpu_busy_max": round(float(win_sorted["cpu_busy_pct"].max()), 3),
        f"{prefix}cpu_busy_last": round(float(last["cpu_busy_pct"]), 3),
        f"{prefix}cpu_user_mean": round(float(win_sorted["cpu_user_pct"].mean()), 3),
        f"{prefix}cpu_system_mean": round(float(win_sorted["cpu_system_pct"].mean()), 3),
        f"{prefix}cpu_iowait_mean": round(float(win_sorted["cpu_iowait_pct"].mean()), 3),
        f"{prefix}cpu_steal_mean": round(float(win_sorted["cpu_steal_pct"].mean()), 3),
        f"{prefix}cpu_max_core_mean": round(float(win_sorted["cpu_max_core_busy_pct"].mean()), 3),
        f"{prefix}load_1m_last": round(float(last["load_1m"]), 3),
        f"{prefix}procs_running_mean": round(float(win_sorted["procs_running"].mean()), 3),
        f"{prefix}procs_blocked_mean": round(float(win_sorted["procs_blocked"].mean()), 3),
        f"{prefix}mem_used_pct_last": round(float(last["mem_used_pct"]), 3),
        f"{prefix}mem_avail_mb_last": round(float(last["mem_avail_mb"]), 1),
        f"{prefix}swap_used_mb_last": round(float(last["swap_used_mb"]), 1),
        f"{prefix}disk_read_mb_s_mean": round(float(win_sorted["disk_read_mb_s"].mean()), 4),
        f"{prefix}disk_write_mb_s_mean": round(float(win_sorted["disk_write_mb_s"].mean()), 4),
        f"{prefix}disk_iops_mean": round(float(win_sorted["disk_iops_s"].mean()), 3),
        f"{prefix}disk_busy_ms_s_mean": round(float(win_sorted["disk_busy_ms_s"].mean()), 3),
        f"{prefix}net_rx_mb_s_mean": round(float(win_sorted["net_rx_mb_s"].mean()), 4),
        f"{prefix}net_tx_mb_s_mean": round(float(win_sorted["net_tx_mb_s"].mean()), 4),
        f"{prefix}net_drop_s_mean": round(float(win_sorted["net_drop_s"].mean()), 4),
        f"{prefix}spark_proc_cpu_mean": round(spark_cpu_mean, 3),
        f"{prefix}spark_proc_cpu_last": round(float(last["spark_proc_cpu_pct"]), 3),
        f"{prefix}spark_proc_rss_mb_last": round(float(last["spark_proc_rss_mb"]), 2),
        f"{prefix}spark_ctx_vol_mean": round(float(win_sorted["spark_ctx_voluntary_s"].mean()), 3),
        f"{prefix}spark_ctx_invol_mean": round(float(win_sorted["spark_ctx_involuntary_s"].mean()), 3),
        f"{prefix}spark_active_tasks_mean": round(float(win_sorted["spark_active_tasks"].mean()), 3),
        f"{prefix}spark_active_tasks_last": int(last["spark_active_tasks"]),
        f"{prefix}spark_gc_ms_s_mean": round(float(win_sorted["spark_gc_time_ms_s"].mean()), 3),
        f"{prefix}spark_gc_ms_s_max": round(float(win_sorted["spark_gc_time_ms_s"].max()), 3),
        f"{prefix}spark_exec_mem_used_mb_last": round(float(last["spark_exec_mem_used_mb"]), 2),
        f"{prefix}non_spark_cpu_proxy": round(cpu_busy_mean - (spark_cpu_mean / 4.0), 3),
    }
    if not short_df.empty:
        out[f"{prefix}w5_cpu_busy_mean"] = round(float(short_df["cpu_busy_pct"].mean()), 3)
        out[f"{prefix}w5_spark_proc_cpu_mean"] = round(float(short_df["spark_proc_cpu_pct"].mean()), 3)
        out[f"{prefix}w5_spark_active_tasks_mean"] = round(float(short_df["spark_active_tasks"].mean()), 3)
        out[f"{prefix}w5_spark_gc_ms_s_mean"] = round(float(short_df["spark_gc_time_ms_s"].mean()), 3)
    else:
        out[f"{prefix}w5_cpu_busy_mean"] = out[f"{prefix}cpu_busy_last"]
        out[f"{prefix}w5_spark_proc_cpu_mean"] = out[f"{prefix}spark_proc_cpu_last"]
        out[f"{prefix}w5_spark_active_tasks_mean"] = float(out[f"{prefix}spark_active_tasks_last"])
        out[f"{prefix}w5_spark_gc_ms_s_mean"] = out[f"{prefix}spark_gc_ms_s_mean"]
    return out


def join_prelaunch_telemetry(
    tasks_df: pd.DataFrame,
    telem_df: pd.DataFrame,
    window_s: int = 15,
    short_window_s: int = 5,
    node_ids: tuple[str, str] = ("n1", "n2"),
) -> pd.DataFrame:
    """Strictly join [t0 - W, t0] telemetry prior to launch_time_ms (zero post-launch leakage)."""
    w_ms = window_s * 1000
    ws_ms = short_window_s * 1000

    # Index telemetry by (run_tag, node_id) sorted by ts_ms for fast slicing
    telem_groups: dict[tuple[str, str], pd.DataFrame] = {
        (str(rt), str(nid)): grp.sort_values("ts_ms").reset_index(drop=True)
        for (rt, nid), grp in telem_df.groupby(["run_tag", "node_id"])
    }

    joined_rows: list[dict[str, Any]] = []
    for row in tasks_df.to_dict(orient="records"):
        rt = str(row["run_tag"])
        nid = str(row["node_id"])
        other_nid = node_ids[1] if nid == node_ids[0] else node_ids[0]
        t0 = int(row["launch_time_ms"])

        # Target node window: strictly ts_ms <= t0
        g_self = telem_groups.get((rt, nid))
        if g_self is not None:
            ts_arr = g_self["ts_ms"].to_numpy()
            lo = int(np.searchsorted(ts_arr, t0 - w_ms, side="left"))
            hi = int(np.searchsorted(ts_arr, t0, side="right"))
            lo_s = int(np.searchsorted(ts_arr, t0 - ws_ms, side="left"))
            win_self = g_self.iloc[lo:hi]
            short_self = g_self.iloc[lo_s:hi]
        else:
            win_self = pd.DataFrame()
            short_self = pd.DataFrame()

        self_feats = _agg_window(win_self, short_self, prefix="w15_")
        if self_feats["w15_sample_count"] > 0:
            assert self_feats["w15_max_telem_ts_ms"] <= t0, "Telemetry leakage detected!"
        row.update(self_feats)

        # Other node window (for Phase 6 clone duration estimation): strictly ts_ms <= t0
        g_other = telem_groups.get((rt, other_nid))
        if g_other is not None:
            ts_o = g_other["ts_ms"].to_numpy()
            lo_o = int(np.searchsorted(ts_o, t0 - w_ms, side="left"))
            hi_o = int(np.searchsorted(ts_o, t0, side="right"))
            lo_os = int(np.searchsorted(ts_o, t0 - ws_ms, side="left"))
            win_other = g_other.iloc[lo_o:hi_o]
            short_other = g_other.iloc[lo_os:hi_o]
        else:
            win_other = pd.DataFrame()
            short_other = pd.DataFrame()

        other_feats = _agg_window(win_other, short_other, prefix="other_w15_")
        if other_feats["other_w15_sample_count"] > 0:
            assert other_feats["other_w15_max_telem_ts_ms"] <= t0, "Other-node telemetry leakage detected!"
        row["other_node_id"] = other_nid
        row.update(other_feats)

        joined_rows.append(row)

    return pd.DataFrame(joined_rows)


def assign_run_splits(tasks_df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic train/val/test splits strictly BY RUN (run_tag), stratified by workload+condition."""
    runs = (
        tasks_df[["run_tag", "workload", "size", "interference", "target_node", "speculation", "run_id"]]
        .drop_duplicates()
        .sort_values(["workload", "interference", "target_node", "speculation", "run_tag"])
        .reset_index(drop=True)
    )

    split_map: dict[str, str] = {}
    # Assign clean runs per workload first so train/val/test each get clean runs in ~60/20/20 proportion
    clean_extra_pattern = ["train", "train", "val", "train", "test"]
    for wl, grp in runs[runs["interference"] == "none"].groupby("workload"):
        tags = list(grp["run_tag"])
        if len(tags) >= 3:
            order = ["train", "val", "test"]
            for i, tag in enumerate(tags):
                split_map[tag] = order[i] if i < 3 else clean_extra_pattern[(i - 3) % len(clean_extra_pattern)]
        elif len(tags) == 2:
            split_map[tags[0]] = "train"
            split_map[tags[1]] = "test"
        elif len(tags) == 1:
            split_map[tags[0]] = "train"

    # Assign non-clean spec-off runs stratified across workloads/intensities (60% train / 20% val / 20% test)
    interfered = runs[(runs["interference"] != "none") & (runs["speculation"] == "off")].reset_index(drop=True)
    pattern = ["train", "train", "val", "train", "test"]
    for i, row in interfered.iterrows():
        split_map[row["run_tag"]] = pattern[i % len(pattern)]

    # Speculation=default/tuned runs go to 'test' (held out for Phase 6 replay validation)
    for row in runs[runs["speculation"] != "off"].to_dict(orient="records"):
        split_map[row["run_tag"]] = "test"

    df = tasks_df.copy()
    df["split"] = df["run_tag"].map(split_map)

    # Hard assertion: zero run_tag overlap across splits
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        ra = set(df.loc[df["split"] == a, "run_tag"])
        rb = set(df.loc[df["split"] == b, "run_tag"])
        assert len(ra & rb) == 0, f"Run overlap between {a} and {b}: {ra & rb}"
    return df


def compute_straggler_labels(df: pd.DataFrame, alpha: float = 1.5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label stragglers via input-size-normalized duration > alpha * clean-run stage baseline (computed on train)."""
    clean_train = df[
        (df["split"] == "train")
        & (df["interference"] == "none")
        & (df["speculation"] == "off")
        & (df["killed"] == 0)
        & (df["failed"] == 0)
    ]

    baselines: dict[tuple[str, str, int], tuple[float, float]] = {}
    for key, grp in clean_train.groupby(["workload", "size", "stage_idx"]):
        med_dur = float(grp["duration_ms"].median())
        med_bytes = float(grp["bytes_total"].median())
        baselines[(str(key[0]), str(key[1]), int(key[2]))] = (max(med_dur, 1.0), med_bytes)

    # Fallback only if a stage_idx did not appear in clean train (logged transparently)
    clean_any = df[(df["interference"] == "none") & (df["killed"] == 0) & (df["failed"] == 0)]
    for key, grp in clean_any.groupby(["workload", "size", "stage_idx"]):
        k = (str(key[0]), str(key[1]), int(key[2]))
        if k not in baselines:
            print(f"[WARN] Baseline fallback to non-train clean run for {k}", file=sys.stderr)
            baselines[k] = (max(float(grp["duration_ms"].median()), 1.0), float(grp["bytes_total"].median()))

    norm_durs = []
    ratios = []
    labels = []
    base_durs = []

    for row in df.to_dict(orient="records"):
        k = (str(row["workload"]), str(row["size"]), int(row["stage_idx"]))
        base_ms, base_bytes = baselines[k]
        bt = float(row["bytes_total"])
        norm_factor = (bt / base_bytes) if (base_bytes > 0 and bt > 0) else 1.0
        norm_dur = float(row["duration_ms"]) / norm_factor
        ratio = norm_dur / base_ms
        norm_durs.append(round(norm_dur, 2))
        ratios.append(round(ratio, 4))
        base_durs.append(round(base_ms, 2))
        labels.append(1 if ratio > alpha else 0)

    out = df.copy()
    out["clean_baseline_ms"] = base_durs
    out["norm_duration_ms"] = norm_durs
    out["slowdown_ratio"] = ratios
    out["is_straggler"] = labels

    base_json = {
        f"{k[0]}|{k[1]}|stage_{k[2]}": {"clean_baseline_ms": v[0], "clean_median_bytes": v[1]}
        for k, v in sorted(baselines.items())
    }
    return out, base_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 4 task+prelaunch-telemetry dataset.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--telemetry-source", default="hdfs", choices=["hdfs", "local"])
    parser.add_argument("--window-s", type=int, default=15)
    parser.add_argument("--short-window-s", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--exclude-suffix", default="_p8", help="Exclude held-out eval runs ending with this suffix.")
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    cluster_env = repo_dir / "cluster" / "cluster.env"
    cfg = load_cluster_config(cluster_env)
    webui_map = _load_webui_map(cluster_env)
    host_map = {n.host: nid for nid, n in cfg.nodes.items()}

    telem_df = load_telemetry_df(args.telemetry_source, repo_dir, cluster_env)
    if telem_df.empty:
        raise RuntimeError("No telemetry records found.")
    available_telem_runs = set(telem_df["run_tag"].astype(str).unique())

    run_files = sorted((repo_dir / "data" / "runs").glob("*.json"))
    all_tasks: list[dict[str, Any]] = []
    included_runs: list[str] = []
    for rf in run_files:
        meta = json.loads(rf.read_text(encoding="utf-8"))
        if int(meta.get("exit_code", 1)) != 0:
            continue
        if args.exclude_suffix and str(meta["run_tag"]).endswith(args.exclude_suffix):
            continue
        if meta["run_tag"] not in available_telem_runs:
            continue
        parsed = parse_event_log(meta, webui_map, host_map)
        all_tasks.extend(parsed)
        included_runs.append(meta["run_tag"])

    if not all_tasks:
        raise RuntimeError("No runs matched between data/runs/*.json and telemetry.")

    tasks_df = pd.DataFrame(all_tasks)
    joined_df = join_prelaunch_telemetry(
        tasks_df,
        telem_df,
        window_s=args.window_s,
        short_window_s=args.short_window_s,
        node_ids=tuple(cfg.nodes.keys())[:2],  # type: ignore[arg-type]
    )

    # Filter out tasks missing pre-launch telemetry (if any) and report count
    missing_telem = int((joined_df["w15_sample_count"] == 0).sum())
    joined_df = joined_df[joined_df["w15_sample_count"] > 0].reset_index(drop=True)

    split_df = assign_run_splits(joined_df)
    final_df, base_json = compute_straggler_labels(split_df, alpha=args.alpha)

    out_dir = repo_dir / "data" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(out_dir / "tasks_dataset.parquet", index=False)
    final_df.to_csv(out_dir / "tasks_dataset.csv", index=False)
    (out_dir / "clean_baselines.json").write_text(json.dumps(base_json, indent=2), encoding="utf-8")

    summary = {
        "total_runs": len(included_runs),
        "total_tasks": int(len(final_df)),
        "dropped_missing_telemetry": missing_telem,
        "straggler_rate_overall": round(float(final_df["is_straggler"].mean()), 4),
        "splits": {},
    }
    for sp, grp in final_df.groupby("split"):
        summary["splits"][str(sp)] = {
            "runs": int(grp["run_tag"].nunique()),
            "tasks": int(len(grp)),
            "stragglers": int(grp["is_straggler"].sum()),
            "straggler_rate": round(float(grp["is_straggler"].mean()), 4),
            "run_tags": sorted(grp["run_tag"].unique().tolist()),
        }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
