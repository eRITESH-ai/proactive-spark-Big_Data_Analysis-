"""Inspect Spark event logs in HDFS for per-executor task duration stats and speculative attempts."""

import argparse
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path


def load_node_webui_map(cluster_env_path: Path) -> dict[str, str]:
    env_vals: dict[str, str] = {}
    if cluster_env_path.exists():
        for line in cluster_env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_vals[k.strip()] = v.strip().strip('"').strip("'")
    mapping: dict[str, str] = {}
    for idx in ("1", "2"):
        nid = env_vals.get(f"NODE{idx}_ID")
        host = env_vals.get(f"NODE{idx}_HOST")
        port = env_vals.get(f"NODE{idx}_WORKER_WEBUI_PORT")
        if nid and host and port:
            mapping[f"{host}:{port}"] = nid
    return mapping


def resolve_node_id(exec_info: dict, webui_map: dict[str, str]) -> str:
    log_urls = exec_info.get("Log Urls", {})
    for url in log_urls.values():
        m = re.search(r"https?://([^/]+)", str(url))
        if m and m.group(1) in webui_map:
            return webui_map[m.group(1)]
    return str(exec_info.get("Host", "unknown"))


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo)


def read_hdfs_event_log(hdfs_path: str) -> list[dict]:
    proc = subprocess.run(
        ["hdfs", "dfs", "-cat", hdfs_path],
        check=True,
        capture_output=True,
        text=True,
    )
    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def summarize_event_log(events: list[dict], webui_map: dict[str, str] | None = None) -> dict:
    webui_map = webui_map or {}
    executors: dict[str, dict] = {}
    app_start = None
    app_end = None
    tasks_by_exec: dict[str, list[float]] = defaultdict(list)
    killed_wasted_ms = 0.0
    speculative_total = 0
    speculative_killed = 0
    stage_tasks: dict[int, list[float]] = defaultdict(list)

    warmup_job_stages: set[int] = set()
    for ev in events:
        if ev.get("Event") == "SparkListenerJobStart":
            props = ev.get("Properties", {})
            if props.get("spark.job.description") == "warmup":
                for sid in ev.get("Stage IDs", []):
                    warmup_job_stages.add(int(sid))

    for ev in events:
        etype = ev.get("Event")
        if etype == "SparkListenerApplicationStart":
            app_start = ev.get("Timestamp")
        elif etype == "SparkListenerApplicationEnd":
            app_end = ev.get("Timestamp")
        elif etype == "SparkListenerExecutorAdded":
            eid = str(ev.get("Executor ID"))
            info = ev.get("Executor Info", {})
            executors[eid] = {
                "node_id": resolve_node_id(info, webui_map),
                "host": info.get("Host"),
                "cores": info.get("Total Cores"),
            }
        elif etype == "SparkListenerTaskEnd":
            sid = int(ev.get("Stage ID", -1))
            if sid in warmup_job_stages:
                continue
            ti = ev.get("Task Info", {})
            eid = str(ti.get("Executor ID"))
            launch = ti.get("Launch Time", 0)
            finish = ti.get("Finish Time", 0)
            dur_ms = max(0, finish - launch)
            spec = bool(ti.get("Speculative", False))
            killed = bool(ti.get("Killed", False)) or ev.get("Task End Reason", {}).get("Reason") == "TaskKilled"
            if spec:
                speculative_total += 1
            if killed:
                killed_wasted_ms += dur_ms
                if spec:
                    speculative_killed += 1
            else:
                tasks_by_exec[eid].append(float(dur_ms))
                stage_tasks[int(ev.get("Stage ID", -1))].append(float(dur_ms))

    summary = {
        "app_duration_s": round((app_end - app_start) / 1000.0, 3) if (app_start and app_end) else None,
        "speculative_tasks": speculative_total,
        "speculative_killed": speculative_killed,
        "wasted_task_seconds": round(killed_wasted_ms / 1000.0, 3),
        "executors": {},
        "stages": {},
    }

    for eid, durs in sorted(tasks_by_exec.items()):
        s = sorted(durs)
        summary["executors"][eid] = {
            "info": executors.get(eid, {}),
            "count": len(s),
            "min_ms": round(s[0], 1),
            "median_ms": round(percentile(s, 0.50), 1),
            "mean_ms": round(sum(s) / len(s), 1),
            "p95_ms": round(percentile(s, 0.95), 1),
            "max_ms": round(s[-1], 1),
        }

    for sid, durs in sorted(stage_tasks.items()):
        s = sorted(durs)
        summary["stages"][sid] = {
            "count": len(s),
            "median_ms": round(percentile(s, 0.50), 1),
            "p95_ms": round(percentile(s, 0.95), 1),
            "max_ms": round(s[-1], 1),
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a Spark HDFS event log.")
    parser.add_argument("hdfs_event_log", help="e.g. hdfs://localhost:9000/spark-logs/app-...")
    parser.add_argument(
        "--cluster-env",
        default=str(Path(__file__).resolve().parent.parent / "cluster" / "cluster.env"),
    )
    args = parser.parse_args()

    webui_map = load_node_webui_map(Path(args.cluster_env))
    events = read_hdfs_event_log(args.hdfs_event_log)
    print(json.dumps(summarize_event_log(events, webui_map), indent=2))


if __name__ == "__main__":
    main()
