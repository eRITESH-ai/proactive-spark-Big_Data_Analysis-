"""Phase 7 live telemetry-driven pre-launch predictor & Spark speculation/placement controller."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.build_dataset import _agg_window  # noqa: E402
from model.features import build_feature_matrix  # noqa: E402
from telemetry.config import load_cluster_config  # noqa: E402


STAGE_PROBE_DEFAULTS = {
    "wordcount": {"stage_idx": 1, "stage_num_tasks": 24, "is_shuffle_stage": 0, "partition_id": 2},
    "sort": {"stage_idx": 1, "stage_num_tasks": 24, "is_shuffle_stage": 0, "partition_id": 2},
    "groupby": {"stage_idx": 1, "stage_num_tasks": 24, "is_shuffle_stage": 0, "partition_id": 2},
}


def load_recent_node_samples(
    telem_dir: Path,
    run_tag: str | None = None,
    window_s: int = 15,
) -> dict[str, pd.DataFrame]:
    """Read the latest trailing telemetry samples per node from JSONL files."""
    files = sorted(telem_dir.glob("dt=*/hour=*/node=*/*.jsonl"))
    if run_tag:
        cand_files = [f for f in files if run_tag in f.name]
    else:
        # When polling live without a run_tag, read only the most recently modified files per node
        by_node_files: dict[str, list[Path]] = {"n1": [], "n2": []}
        for f in files:
            parent_name = f.parent.name
            if parent_name == "node=n1":
                by_node_files["n1"].append(f)
            elif parent_name == "node=n2":
                by_node_files["n2"].append(f)
        cand_files = []
        for nid in ("n1", "n2"):
            recent = sorted(by_node_files[nid], key=lambda p: p.stat().st_mtime, reverse=True)[:2]
            cand_files.extend(recent)

    by_node: dict[str, list[dict[str, Any]]] = {"n1": [], "n2": []}
    for f in cand_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            nid = str(row.get("node_id", ""))
            if nid in by_node:
                if run_tag and str(row.get("run_tag", "")) != run_tag:
                    continue
                by_node[nid].append(row)

    out: dict[str, pd.DataFrame] = {}
    now_ms = int(time.time() * 1000)
    for nid, rows in by_node.items():
        if not rows:
            out[nid] = pd.DataFrame()
            continue
        df = pd.DataFrame(rows).drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms")
        anchor = int(df["ts_ms"].max()) if run_tag else min(now_ms, int(df["ts_ms"].max()))
        df = df[df["ts_ms"] >= anchor - window_s * 1000].reset_index(drop=True)
        out[nid] = df
    return out


def fetch_spark_master_state(master_host: str, webui_port: int) -> dict[str, Any]:
    """Fetch live worker status from Spark Master JSON API if reachable."""
    url = f"http://{master_host}:{webui_port}/json/"
    try:
        resp = requests.get(url, timeout=1.5)
        resp.raise_for_status()
        data = resp.json()
        return {
            "status": data.get("status", "UNKNOWN"),
            "alive_workers": [
                {
                    "id": w.get("id"),
                    "host": w.get("host"),
                    "cores": w.get("cores"),
                    "coresused": w.get("coresused"),
                    "state": w.get("state"),
                }
                for w in (data.get("workers") or [])
            ],
        }
    except Exception as exc:  # pragma: no cover - live cluster optional
        return {"status": f"UNREACHABLE: {exc}", "alive_workers": []}


def evaluate_live_nodes(
    repo_dir: Path,
    workload: str,
    size: str = "small",
    run_tag: str | None = None,
    lam: float = 1.50,
    window_s: int = 15,
    short_window_s: int = 5,
    model_type: str = "xgb",
) -> dict[str, Any]:
    """Score both cluster nodes using live trailing telemetry + frozen Phase 5/6 models."""
    cfg = load_cluster_config(repo_dir / "cluster" / "cluster.env")
    telem_dir = repo_dir / "data" / "telemetry" / "raw"
    node_dfs = load_recent_node_samples(telem_dir, run_tag=run_tag, window_s=window_s)

    models_dir = repo_dir / "data" / "models"
    xgb_art = joblib.load(models_dir / "best_predictor.joblib")
    lgb_art = joblib.load(models_dir / "lgbm_predictor.joblib")
    dur_art = joblib.load(models_dir / "duration_models.joblib")
    baselines = json.loads((repo_dir / "data" / "dataset" / "clean_baselines.json").read_text(encoding="utf-8"))

    probe = STAGE_PROBE_DEFAULTS[workload]
    bkey = f"{workload}|{size}|stage_{probe['stage_idx']}"
    binfo = baselines[bkey]
    base_ms = float(binfo["clean_baseline_ms"])
    med_bytes = float(binfo["clean_median_bytes"])

    node_scores: dict[str, dict[str, Any]] = {}
    node_ids = ("n1", "n2")
    for nid in node_ids:
        other_nid = "n2" if nid == "n1" else "n1"
        df_self = node_dfs[nid]
        df_other = node_dfs[other_nid]
        if df_self.empty:
            node_scores[nid] = {"ready": False, "reason": "no_telemetry"}
            continue

        t0 = int(df_self["ts_ms"].max())
        short_self = df_self[df_self["ts_ms"] >= t0 - short_window_s * 1000]
        self_feats = _agg_window(df_self, short_self, prefix="w15_")

        if not df_other.empty:
            t_o = int(df_other["ts_ms"].max())
            short_other = df_other[df_other["ts_ms"] >= t_o - short_window_s * 1000]
            other_feats = _agg_window(df_other, short_other, prefix="other_w15_")
        else:
            other_feats = _agg_window(pd.DataFrame(), pd.DataFrame(), prefix="other_w15_")

        active_self = int(self_feats.get("w15_spark_active_tasks_last", 0))
        active_other = int(other_feats.get("other_w15_spark_active_tasks_last", 0))
        row: dict[str, Any] = {
            **self_feats,
            **other_feats,
            "workload": workload,
            "size": size,
            "locality": "NODE_LOCAL",
            "evlog_active_tasks_node_at_t0": active_self,
            "evlog_active_tasks_other_at_t0": active_other,
            "stage_tasks_finished_before_t0": int(probe["stage_num_tasks"] // 2),
            "stage_progress_at_t0": 0.5,
            "stage_idx": probe["stage_idx"],
            "stage_num_tasks": probe["stage_num_tasks"],
            "is_shuffle_stage": probe["is_shuffle_stage"],
            "partition_id": probe["partition_id"],
            "bytes_total": med_bytes,
            "input_bytes": med_bytes if probe["stage_idx"] <= 2 else 0.0,
            "shuffle_read_bytes": med_bytes if probe["stage_idx"] > 2 else 0.0,
        }
        cand_df = pd.DataFrame([row])

        X_xgb, _ = build_feature_matrix(cand_df, include_task_features=True, fit_columns=xgb_art["feature_columns"])
        X_lgb, _ = build_feature_matrix(cand_df, include_task_features=True, fit_columns=lgb_art["feature_columns"])
        dur_cols = dur_art.get("feature_columns", xgb_art["feature_columns"])
        X_dur, _ = build_feature_matrix(cand_df, include_task_features=True, fit_columns=dur_cols)

        p_xgb = float(np.clip(xgb_art["model"].predict_proba(X_xgb)[:, 1][0], 0.0, 1.0))
        p_lgb = float(np.clip(lgb_art["model"].predict_proba(X_lgb)[:, 1][0], 0.0, 1.0))
        p_used = p_lgb if model_type == "lgbm" else p_xgb

        r_self = float(np.clip(np.exp(dur_art["general_reg"].predict(X_dur)[0]), 0.25, 25.0))
        r_strag = max(1.5, float(np.clip(np.exp(dur_art["straggler_reg"].predict(X_dur)[0]), 1.5, 25.0)))
        d_self_s = (r_self * base_ms) / 1000.0
        d_strag_s = (max(r_strag, r_self) * base_ms) / 1000.0

        node_scores[nid] = {
            "ready": True,
            "samples": int(self_feats["w15_sample_count"]),
            "cpu_busy_mean": float(self_feats["w15_cpu_busy_mean"]),
            "non_spark_cpu_proxy": float(self_feats["w15_non_spark_cpu_proxy"]),
            "p_xgb": round(p_xgb, 4),
            "p_lgbm": round(p_lgb, 4),
            "p_used": round(p_used, 4),
            "est_d_self_s": round(d_self_s, 3),
            "est_d_strag_s": round(d_strag_s, 3),
        }

    # Compute pair-wise clone saving vs cost between n1 and n2
    decisions: dict[str, dict[str, Any]] = {}
    flagged_nodes: list[str] = []
    for nid in node_ids:
        other_nid = "n2" if nid == "n1" else "n1"
        s_self = node_scores.get(nid, {})
        s_other = node_scores.get(other_nid, {})
        if not s_self.get("ready") or not s_other.get("ready"):
            decisions[nid] = {"trigger": False, "reason": "insufficient_telemetry"}
            continue
        p = float(s_self["p_used"])
        d_strag = float(s_self["est_d_strag_s"])
        d_clone = float(s_other["est_d_self_s"])
        saving = p * max(0.0, d_strag - d_clone)
        cost = min(d_strag, d_clone)
        trig = saving > lam * max(cost, 1e-6)
        if trig:
            flagged_nodes.append(nid)
        decisions[nid] = {
            "trigger": bool(trig),
            "saving_s": round(saving, 4),
            "cost_s": round(cost, 4),
            "ratio_s_over_c": round(saving / max(cost, 1e-6), 4),
        }

    # Select live Spark action
    healthy_nodes = [n for n in node_ids if n not in flagged_nodes]
    action = "no_spec"
    recommended_confs = ["--conf", "spark.speculation=false"]
    exclude_worker = ""

    if len(flagged_nodes) == 1:
        action = "proactive_tuned_speculation"
        recommended_confs = [
            "--conf", "spark.speculation=true",
            "--conf", "spark.speculation.interval=100ms",
            "--conf", "spark.speculation.quantile=0.5",
            "--conf", "spark.speculation.multiplier=1.25",
            "--conf", "spark.speculation.minTaskRuntime=300ms",
        ]
        if float(node_scores[flagged_nodes[0]]["p_used"]) >= 0.70:
            exclude_worker = flagged_nodes[0]

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workload": workload,
        "lambda": lam,
        "model_type": model_type,
        "spark_master": fetch_spark_master_state(cfg.spark_master_host, cfg.spark_master_webui_port),
        "node_scores": node_scores,
        "cost_decisions": decisions,
        "flagged_nodes": flagged_nodes,
        "healthy_nodes": healthy_nodes,
        "recommended_action": action,
        "recommended_spark_confs": recommended_confs,
        "avoid_worker_if_placement": exclude_worker,
    }


def predict_whatif(
    repo_dir: Path,
    workload: str = "wordcount",
    lam: float = 1.50,
    self_cpu_busy_pct: float = 92.0,
    self_non_spark_cpu_proxy: float = 72.0,
    self_active_tasks: int = 4,
    self_gc_ms_s: float = 450.0,
    other_cpu_busy_pct: float = 22.0,
    other_non_spark_cpu_proxy: float = 1.5,
    other_active_tasks: int = 2,
    other_gc_ms_s: float = 120.0,
) -> dict[str, Any]:
    """Shared what-if predictor helper for both FastAPI and Streamlit dashboards."""
    models_dir = repo_dir / "data" / "models"
    xgb_art = joblib.load(models_dir / "best_predictor.joblib")
    lgb_art = joblib.load(models_dir / "lgbm_predictor.joblib")
    dur_art = joblib.load(models_dir / "duration_models.joblib")
    baselines = json.loads((repo_dir / "data" / "dataset" / "clean_baselines.json").read_text(encoding="utf-8"))

    probe = STAGE_PROBE_DEFAULTS[workload]
    binfo = baselines[f"{workload}|small|stage_{probe['stage_idx']}"]
    base_ms = float(binfo["clean_baseline_ms"])
    med_bytes = float(binfo["clean_median_bytes"])

    def build_cand(s_cpu: float, s_ns: float, s_act: int, s_gc: float, o_cpu: float, o_ns: float, o_act: int, o_gc: float) -> pd.DataFrame:
        spark_cpu_s = max(0.0, (s_cpu - max(s_ns, 0.0)) * 4.0)
        spark_cpu_o = max(0.0, (o_cpu - max(o_ns, 0.0)) * 4.0)
        row: dict[str, Any] = {col: 0.0 for col in xgb_art["feature_columns"]}
        row.update({
            "w15_cpu_busy_mean": s_cpu,
            "w15_cpu_busy_max": min(100.0, s_cpu + 4.0),
            "w15_cpu_busy_last": s_cpu,
            "w15_w5_cpu_busy_mean": s_cpu,
            "w15_cpu_user_mean": s_cpu * 0.85,
            "w15_cpu_system_mean": s_cpu * 0.12,
            "w15_cpu_max_core_mean": min(100.0, s_cpu + 3.0),
            "w15_load_1m_last": max(1.0, (s_ns / 12.0) + (s_act * 0.6)),
            "w15_procs_running_mean": max(1.0, (s_ns / 10.0) + s_act),
            "w15_non_spark_cpu_proxy": s_ns,
            "w15_spark_proc_cpu_mean": spark_cpu_s,
            "w15_spark_proc_cpu_last": spark_cpu_s,
            "w15_w5_spark_proc_cpu_mean": spark_cpu_s,
            "w15_spark_proc_rss_mb_last": 650.0,
            "w15_spark_ctx_vol_mean": 120.0 + s_act * 30.0,
            "w15_spark_ctx_invol_mean": 25.0 + max(0.0, s_ns) * 3.0,
            "w15_spark_active_tasks_mean": float(s_act),
            "w15_spark_active_tasks_last": int(s_act),
            "w15_w5_spark_active_tasks_mean": float(s_act),
            "w15_spark_gc_ms_s_mean": s_gc,
            "w15_spark_gc_ms_s_max": s_gc * 1.3,
            "w15_w5_spark_gc_ms_s_mean": s_gc,
            "w15_mem_used_pct_last": 45.0,
            "w15_mem_avail_mb_last": 5600.0,
            "other_w15_cpu_busy_mean": o_cpu,
            "other_w15_cpu_busy_max": min(100.0, o_cpu + 4.0),
            "other_w15_cpu_busy_last": o_cpu,
            "other_w15_w5_cpu_busy_mean": o_cpu,
            "other_w15_non_spark_cpu_proxy": o_ns,
            "other_w15_spark_proc_cpu_mean": spark_cpu_o,
            "other_w15_spark_active_tasks_mean": float(o_act),
            "other_w15_spark_active_tasks_last": int(o_act),
            "other_w15_spark_gc_ms_s_mean": o_gc,
            "evlog_active_tasks_node_at_t0": int(s_act),
            "evlog_active_tasks_other_at_t0": int(o_act),
            "stage_tasks_finished_before_t0": 12,
            "stage_progress_at_t0": 0.5,
            "stage_idx": probe["stage_idx"],
            "stage_num_tasks": probe["stage_num_tasks"],
            "is_shuffle_stage": probe["is_shuffle_stage"],
            "partition_id": probe["partition_id"],
            "bytes_total": med_bytes,
            "input_bytes": med_bytes if probe["is_shuffle_stage"] == 0 else 0.0,
            "shuffle_read_bytes": 0.0 if probe["is_shuffle_stage"] == 0 else med_bytes,
            "workload": workload,
            "locality": "NODE_LOCAL",
        })
        return pd.DataFrame([row])

    self_df = build_cand(
        self_cpu_busy_pct, self_non_spark_cpu_proxy, self_active_tasks, self_gc_ms_s,
        other_cpu_busy_pct, other_non_spark_cpu_proxy, other_active_tasks, other_gc_ms_s,
    )
    other_df = build_cand(
        other_cpu_busy_pct, other_non_spark_cpu_proxy, other_active_tasks, other_gc_ms_s,
        self_cpu_busy_pct, self_non_spark_cpu_proxy, self_active_tasks, self_gc_ms_s,
    )

    X_self_x, _ = build_feature_matrix(self_df, True, xgb_art["feature_columns"])
    X_self_l, _ = build_feature_matrix(self_df, True, lgb_art["feature_columns"])
    dur_cols = dur_art.get("feature_columns", xgb_art["feature_columns"])
    X_self_d, _ = build_feature_matrix(self_df, True, dur_cols)
    X_other_d, _ = build_feature_matrix(other_df, True, dur_cols)

    p_xgb = float(np.clip(xgb_art["model"].predict_proba(X_self_x)[:, 1][0], 0.0, 1.0))
    p_lgb = float(np.clip(lgb_art["model"].predict_proba(X_self_l)[:, 1][0], 0.0, 1.0))
    r_self = float(np.clip(np.exp(dur_art["general_reg"].predict(X_self_d)[0]), 0.25, 25.0))
    r_other = float(np.clip(np.exp(dur_art["general_reg"].predict(X_other_d)[0]), 0.25, 25.0))
    r_strag = max(1.5, float(np.clip(np.exp(dur_art["straggler_reg"].predict(X_self_d)[0]), 1.5, 25.0)))

    d_self_s = (r_self * base_ms) / 1000.0
    d_other_s = (r_other * base_ms) / 1000.0
    d_strag_s = (max(r_strag, r_self) * base_ms) / 1000.0
    cost_s = min(d_strag_s, d_other_s)
    saving_xgb = p_xgb * max(0.0, d_strag_s - d_other_s)
    saving_lgb = p_lgb * max(0.0, d_strag_s - d_other_s)

    return {
        "p_xgb": round(p_xgb, 4),
        "p_lgbm": round(p_lgb, 4),
        "e_d_self_s": round(d_self_s, 3),
        "e_d_straggler_s": round(d_strag_s, 3),
        "e_d_clone_other_s": round(d_other_s, 3),
        "expected_cost_c_s": round(cost_s, 3),
        "expected_saving_xgb_s": round(saving_xgb, 3),
        "expected_saving_lgbm_s": round(saving_lgb, 3),
        "clone_xgb": bool(saving_xgb > lam * max(cost_s, 1e-6)),
        "clone_lgbm": bool(saving_lgb > lam * max(cost_s, 1e-6)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 live proactive controller.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--workload", default="wordcount", choices=list(STAGE_PROBE_DEFAULTS.keys()))
    parser.add_argument("--size", default="small")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--lam", type=float, default=1.50)
    parser.add_argument("--model", default="xgb", choices=["xgb", "lgbm"])
    parser.add_argument("--emit-shell", action="store_true", help="Print shell-eval friendly exports.")
    args = parser.parse_args()

    res = evaluate_live_nodes(
        repo_dir=Path(args.repo_dir).resolve(),
        workload=args.workload,
        size=args.size,
        run_tag=args.run_tag,
        lam=args.lam,
        model_type=args.model,
    )
    if args.emit_shell:
        confs = " ".join(res["recommended_spark_confs"])
        print(f'LIVE_ACTION="{res["recommended_action"]}"')
        print(f'LIVE_SPARK_CONFS="{confs}"')
        print(f'LIVE_FLAGGED_WORKER="{res["avoid_worker_if_placement"]}"')
        print(f'LIVE_P_N1="{res["node_scores"].get("n1", {}).get("p_used", 0.0)}"')
        print(f'LIVE_P_N2="{res["node_scores"].get("n2", {}).get("p_used", 0.0)}"')
    else:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
