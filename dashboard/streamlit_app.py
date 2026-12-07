"""Streamlit interactive analytics & simulator UI for Proactive Spark BD-07."""

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from policy.live_controller import evaluate_live_nodes, predict_whatif  # noqa: E402


st.set_page_config(page_title="Proactive Spark BD-07 Dashboard", layout="wide")
st.title("Proactive Spark: Straggler Prediction & Cost-Aware Task Cloning")


def read_json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


ds_sum = read_json(REPO_DIR / "data" / "dataset" / "dataset_summary.json") or {}
pred_rep = read_json(REPO_DIR / "data" / "models" / "predictor_report.json") or {}
dur_rep = read_json(REPO_DIR / "data" / "models" / "duration_report.json") or {}
p8_sum = read_json(REPO_DIR / "data" / "phase8" / "phase8_summary.json") or {}
hb_sum = read_json(REPO_DIR / "data" / "hibench" / "hibench_summary.json")
p7_sum = read_json(REPO_DIR / "data" / "phase7" / "phase7_live_summary.json")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dev Dataset", f"{ds_sum.get('total_runs', '-')} runs", f"{ds_sum.get('total_tasks', '-')} tasks")
lg_p8 = (p8_sum.get("frozen_predictor_eval") or {}).get("lgbm_full", {})
c2.metric("Phase 8 Best ROC-AUC", f"{lg_p8.get('roc_auc', '-')}", f"PR-AUC {lg_p8.get('pr_auc', '-')}")
xgb_t = ((pred_rep.get("models") or {}).get("xgb_full") or {}).get("test", {})
c3.metric("Phase 5 XGBoost Test AUC", f"{xgb_t.get('roc_auc', '-')}", f"PR-AUC {xgb_t.get('pr_auc', '-')}")
dur_p8 = p8_sum.get("frozen_duration_eval") or {}
c4.metric("Frozen Duration R2", f"{dur_p8.get('duration_r2', '-')}", f"MAE {dur_p8.get('duration_mae_ms', '-')} ms")

tabs = st.tabs(["Phase 5 & 8 Predictors", "Pareto Replay & Significance", "What-If Simulator", "HiBench & Phase 7 Live"])

with tabs[0]:
    st.subheader("Phase 8 Frozen Classifier Metrics (27 Untouched Held-Out Runs)")
    eval_dict = p8_sum.get("frozen_predictor_eval") or {}
    if eval_dict:
        st.dataframe(pd.DataFrame.from_dict(eval_dict, orient="index"), use_container_width=True)
    roc_img = REPO_DIR / "report" / "figures" / "predictor_roc_pr.png"
    if roc_img.exists():
        st.image(str(roc_img), caption="ROC & Precision-Recall Curves (Phase 8 Held-Out Runs)")

with tabs[1]:
    st.subheader("Cost-Aware Proactive Cloning vs. Reactive Baselines (27 Phase 8 Runs)")
    pol_rows = p8_sum.get("policy_all_runs") or []
    if pol_rows:
        st.dataframe(pd.DataFrame(pol_rows), use_container_width=True)
    pareto_img = REPO_DIR / "report" / "figures" / "pareto_lambda_sweep.png"
    if pareto_img.exists():
        st.image(str(pareto_img), caption="Pareto Frontier Across Cost Threshold Lambda")

with tabs[2]:
    st.subheader("Pre-Launch Predictor & Cost-Aware Decision Playground")
    col1, col2 = st.columns(2)
    wl = col1.selectbox("Workload", ["wordcount", "sort", "groupby"])
    lam = col1.slider("Cost-benefit threshold (lambda)", 0.1, 3.0, 1.50, 0.05)
    cpu = col1.slider("Target Node CPU Busy (%)", 5.0, 100.0, 92.0, 1.0)
    ns = col1.slider("Target Non-Spark CPU Proxy (%)", 0.0, 98.0, 72.0, 1.0)
    act = col2.slider("Target Active Spark Tasks", 0, 6, 4, 1)
    ocpu = col2.slider("Sibling Node CPU Busy (%)", 5.0, 100.0, 22.0, 1.0)

    pred = predict_whatif(
        repo_dir=REPO_DIR,
        workload=wl,
        lam=lam,
        self_cpu_busy_pct=cpu,
        self_non_spark_cpu_proxy=ns,
        self_active_tasks=act,
        other_cpu_busy_pct=ocpu,
        other_non_spark_cpu_proxy=max(0.0, ocpu - 20.0),
    )
    st.json(pred)

with tabs[3]:
    st.subheader("Out-of-Domain HiBench Evaluation & Phase 7 Live Cluster Controller")
    if hb_sum:
        st.write("**HiBench Predictor Metrics (`TeraSort`, `SQL Join`, `KMeans ML`, `PageRank`)**")
        st.dataframe(pd.DataFrame.from_dict(hb_sum["frozen_predictor_eval"], orient="index"), use_container_width=True)
        st.dataframe(pd.DataFrame(hb_sum["replay_summary"]), use_container_width=True)
    if p7_sum:
        st.write("**Phase 7 Live Cluster Controller Runs**")
        st.dataframe(pd.DataFrame(p7_sum["runs"]), use_container_width=True)
    st.write("**Latest Local Telemetry Live Probe (`live_controller`)**")
    try:
        st.json(evaluate_live_nodes(REPO_DIR, workload="wordcount", lam=1.50))
    except Exception as exc:
        st.warning(f"Live probe unavailable: {exc}")
