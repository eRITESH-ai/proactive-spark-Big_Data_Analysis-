"""Generate separate publication-quality figures for the physical two-laptop cluster."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from model.build_dataset import _load_webui_map, parse_event_log  # noqa: E402
from telemetry.config import load_cluster_config  # noqa: E402


RUN_ORDER = [
    ("r01_2n", "Clean\n(none)"),
    ("r02_2n", "CPU\nContend"),
    ("r03_2n", "Disk\nContend"),
    ("r04_netem_2n", "NetEm\n(50ms/2%)"),
    ("dnkill_2n", "DataNode\nKill"),
]


def _read_hdfs_jsonl(hdfs_glob: str) -> pd.DataFrame:
    proc = subprocess.run(
        ["hdfs", "dfs", "-cat", hdfs_glob],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return pd.DataFrame()
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["node_id", "ts_ms", "run_tag"]).sort_values("ts_ms")


def collect_two_node_data() -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    cfg = load_cluster_config(REPO_DIR / "cluster" / "cluster.env")
    webui_map = _load_webui_map(REPO_DIR / "cluster" / "cluster.env")
    host_map = {n.host: nid for nid, n in cfg.nodes.items()}

    runs_dir = REPO_DIR / "data" / "runs"
    run_summaries: list[dict[str, Any]] = []
    all_tasks: list[dict[str, Any]] = []
    all_telem: list[pd.DataFrame] = []

    for run_id, label in RUN_ORDER:
        matches = sorted(runs_dir.glob(f"*__{run_id}.json"))
        if not matches:
            continue
        meta = json.loads(matches[0].read_text(encoding="utf-8"))
        tasks = parse_event_log(meta, webui_map, host_map)
        for t in tasks:
            t["label"] = label
            t["run_id"] = run_id
        all_tasks.extend(tasks)

        t_df = pd.DataFrame(tasks)
        # Re-index stages relative to sorted stage_id (Map=1, Shuffle=2, Output=3 after stage 0)
        stage_ids = sorted(t_df["stage_id"].unique())
        s_map = {sid: idx for idx, sid in enumerate(stage_ids)}
        t_df["rel_stage"] = t_df["stage_id"].map(s_map)

        n1_d = t_df[t_df["node_id"] == "n1"]["duration_ms"]
        n2_d = t_df[t_df["node_id"] == "n2"]["duration_ms"]
        s1_d = t_df[t_df["rel_stage"] == 1]["duration_ms"]
        s2_d = t_df[t_df["rel_stage"] == 2]["duration_ms"]
        s3_d = t_df[t_df["rel_stage"] == 3]["duration_ms"]

        run_summaries.append({
            "run_id": run_id,
            "run_tag": meta["run_tag"],
            "label": label.replace("\n", " "),
            "interference": meta["interference"],
            "app_id": meta["app_id"],
            "wall_time_s": float(meta["wall_time_s"]),
            "workload_elapsed_s": float(meta["workload_elapsed_s"]),
            "n1_count": int(len(n1_d)),
            "n1_median_ms": round(float(n1_d.median()), 1) if len(n1_d) else 0.0,
            "n1_max_ms": round(float(n1_d.max()), 1) if len(n1_d) else 0.0,
            "n2_count": int(len(n2_d)),
            "n2_median_ms": round(float(n2_d.median()), 1) if len(n2_d) else 0.0,
            "n2_max_ms": round(float(n2_d.max()), 1) if len(n2_d) else 0.0,
            "map_median_ms": round(float(s1_d.median()), 1) if len(s1_d) else 0.0,
            "map_max_ms": round(float(s1_d.max()), 1) if len(s1_d) else 0.0,
            "shuffle_median_ms": round(float(s2_d.median()), 1) if len(s2_d) else 0.0,
            "shuffle_max_ms": round(float(s2_d.max()), 1) if len(s2_d) else 0.0,
            "output_median_ms": round(float(s3_d.median()), 1) if len(s3_d) else 0.0,
            "output_max_ms": round(float(s3_d.max()), 1) if len(s3_d) else 0.0,
        })

        run_tag = meta["run_tag"]
        for nid in ("n1", "n2"):
            df_t = _read_hdfs_jsonl(f"{cfg.hdfs_default_fs}{cfg.telemetry_raw_dir}/dt=*/hour=*/node={nid}/{run_tag}.jsonl")
            if not df_t.empty:
                df_t["run_id"] = run_id
                df_t["label"] = label
                # Keep the most recent run window (last ~90s) in case earlier test writes shared the tag
                max_ts = int(df_t["ts_ms"].max())
                df_t = df_t[df_t["ts_ms"] >= max_ts - 90_000].copy()
                all_telem.append(df_t)

    telem_all = pd.concat(all_telem, ignore_index=True) if all_telem else pd.DataFrame()
    tasks_all = pd.DataFrame(all_tasks)
    return run_summaries, tasks_all, telem_all


def plot_task_and_stage_profile(summaries: list[dict[str, Any]], out_path: Path) -> None:
    df = pd.DataFrame(summaries)
    x = np.arange(len(df))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left: Per-node median & max task durations + task share annotation
    ax = axes[0]
    b1 = ax.bar(x - w / 2, df["n1_median_ms"], width=w, color="#1b9e77", label="n1 Main (172.16.71.18) Median")
    b2 = ax.bar(x + w / 2, df["n2_median_ms"], width=w, color="#d95f02", label="n2 Worker (172.16.71.100) Median")
    ax.scatter(x - w / 2, df["n1_max_ms"], marker="^", color="#0d5c46", s=55, zorder=5, label="n1 Max Task")
    ax.scatter(x + w / 2, df["n2_max_ms"], marker="^", color="#8c3900", s=55, zorder=5, label="n2 Max Task")

    for i, r in df.iterrows():
        for xoff, val, cnt, col in [
            (-w / 2, r["n1_median_ms"], int(r["n1_count"]), "#0d5c46"),
            (w / 2, r["n2_median_ms"], int(r["n2_count"]), "#8c3900"),
        ]:
            if val >= 900:
                ax.text(x[i] + xoff, val * 0.5, f"{cnt}t", ha="center", va="center", fontsize=8.5, color="#ffffff", fontweight="bold")
            else:
                ax.annotate(f"{cnt}t", (x[i] + xoff, val), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8, color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in RUN_ORDER], fontsize=9)
    ax.set_ylabel("Task Duration (ms)")
    ax.set_ylim(0, max(df["n2_max_ms"].max(), df["n1_max_ms"].max()) * 1.15)
    ax.set_title("Per-Node Task Latency & Task Share (n1 vs. n2)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")

    # Right: Stage medians (Map, Shuffle, Output) + workload_s overlay
    ax2 = axes[1]
    sw = 0.25
    ax2.bar(x - sw, df["map_median_ms"], width=sw, color="#386cb0", label="Map Stage Median (ms)")
    ax2.bar(x, df["shuffle_median_ms"], width=sw, color="#7570b3", label="Shuffle Stage Median (ms)")
    ax2.bar(x + sw, df["output_median_ms"], width=sw, color="#e7298a", label="Output Shuffle Stage Median (ms)")

    for i, r in df.iterrows():
        ax2.annotate(
            f"job={r['workload_elapsed_s']:.1f}s",
            (x[i], max(r["map_median_ms"], r["shuffle_median_ms"], r["output_median_ms"])),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#222222",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in RUN_ORDER], fontsize=9)
    ax2.set_ylabel("Stage Median Task Duration (ms)")
    ax2.set_ylim(0, max(df["map_median_ms"].max(), df["shuffle_median_ms"].max()) * 1.25)
    ax2.set_title("Stage Medians & Total Workload Time Across Faults", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("Physical Two-Laptop Cluster (172.16.71.18 + 172.16.71.100, dfs.replication=2): Task & Stage Profile", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_telemetry_signals(telem_df: pd.DataFrame, out_path: Path) -> list[dict[str, Any]]:
    telem_runs = [r for r in RUN_ORDER if r[0] != "dnkill_2n"]
    rows: list[dict[str, Any]] = []
    for rid, lbl in telem_runs:
        sub = telem_df[telem_df["run_id"] == rid]
        for nid in ("n1", "n2"):
            nd = sub[sub["node_id"] == nid]
            if nd.empty:
                continue
            rows.append({
                "run_id": rid,
                "label": lbl,
                "node_id": nid,
                "samples": int(len(nd)),
                "cpu_busy_mean": round(float(nd["cpu_busy_pct"].mean()), 2),
                "spark_cpu_mean": round(float(nd["spark_proc_cpu_pct"].mean()), 2),
                "disk_busy_ms_s_mean": round(float(nd["disk_busy_ms_s"].mean()), 2),
                "disk_write_mb_s_mean": round(float(nd["disk_write_mb_s"].mean()), 3),
                "net_total_mb_s_mean": round(float((nd["net_rx_mb_s"] + nd["net_tx_mb_s"]).mean()), 3),
                "net_drop_s_mean": round(float(nd["net_drop_s"].mean()), 3),
            })
    agg = pd.DataFrame(rows)

    x = np.arange(len(telem_runs))
    w = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))

    panels = [
        (axes[0], "cpu_busy_mean", "CPU Busy (%)", "Node CPU Utilization (n1 vs. n2)"),
        (axes[1], "disk_busy_ms_s_mean", "Disk Busy Time (ms/s)", "Disk Contention Telemetry (stress-ng --hdd)"),
        (axes[2], "net_total_mb_s_mean", "Network Throughput (RX+TX MB/s)", "Network I/O Across Conditions"),
    ]
    for ax, col, ylabel, title in panels:
        n1_vals = [float(agg[(agg["run_id"] == rid) & (agg["node_id"] == "n1")][col].iloc[0]) for rid, _ in telem_runs]
        n2_vals = [float(agg[(agg["run_id"] == rid) & (agg["node_id"] == "n2")][col].iloc[0]) for rid, _ in telem_runs]
        ax.bar(x - w / 2, n1_vals, width=w, color="#1b9e77", label="n1 Main (172.16.71.18)")
        ax.bar(x + w / 2, n2_vals, width=w, color="#d95f02", label="n2 Worker (172.16.71.100)")
        for i, (v1, v2) in enumerate(zip(n1_vals, n2_vals)):
            fmt = "{:.1f}" if col != "net_total_mb_s_mean" else "{:.2f}"
            ax.annotate(fmt.format(v1), (x[i] - w / 2, v1), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
            ax.annotate(fmt.format(v2), (x[i] + w / 2, v2), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in telem_runs], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(max(n1_vals), max(n2_vals), 1e-3) * 1.22)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Physical Two-Laptop 1.0 Hz HDFS Telemetry Signals Across Fault Conditions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate two-node cluster figures.")
    parser.add_argument("--from-summary", action="store_true", help="Re-plot from data/runs/two_node_summary.json without HDFS reads.")
    args = parser.parse_args()

    fig_dir = REPO_DIR / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig1 = fig_dir / "two_node_task_and_stage_profile.png"
    fig2 = fig_dir / "two_node_telemetry_signals.png"
    summary_path = REPO_DIR / "data" / "runs" / "two_node_summary.json"

    if args.from_summary and summary_path.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        plot_task_and_stage_profile(cached["runs"], fig1)
        print("Re-plotted from cached summary:", fig1)
        return

    summaries, _, telem_df = collect_two_node_data()
    plot_task_and_stage_profile(summaries, fig1)
    telem_summary = plot_telemetry_signals(telem_df, fig2)

    out_json = {
        "runs": summaries,
        "telemetry_summary": telem_summary,
        "figures": [str(fig1), str(fig2)],
    }
    summary_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
