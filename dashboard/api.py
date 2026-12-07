"""FastAPI backend + lightweight interactive web UI for Proactive Spark straggler prediction & replay."""

import json
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from policy.live_controller import STAGE_PROBE_DEFAULTS, evaluate_live_nodes, predict_whatif  # noqa: E402


app = FastAPI(
    title="Proactive Spark BD-07 Dashboard API",
    description="Telemetry-driven straggler prediction (XGBoost + LightGBM), cost-aware cloning rule, and Phase 5–8 evaluation API.",
    version="1.0.0",
)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


class PredictRequest(BaseModel):
    workload: str = Field("wordcount", pattern="^(wordcount|sort|groupby)$")
    lam: float = Field(1.50, ge=0.0, le=10.0)
    self_cpu_busy_pct: float = Field(92.0, ge=0.0, le=100.0)
    self_non_spark_cpu_proxy: float = Field(72.0, ge=-50.0, le=100.0)
    self_active_tasks: int = Field(4, ge=0, le=16)
    self_gc_ms_s: float = Field(450.0, ge=0.0, le=20000.0)
    other_cpu_busy_pct: float = Field(22.0, ge=0.0, le=100.0)
    other_non_spark_cpu_proxy: float = Field(1.5, ge=-50.0, le=100.0)
    other_active_tasks: int = Field(2, ge=0, le=16)
    other_gc_ms_s: float = Field(120.0, ge=0.0, le=20000.0)


@app.get("/health")
def health() -> dict[str, Any]:
    models_ok = (
        (REPO_DIR / "data" / "models" / "best_predictor.joblib").exists()
        and (REPO_DIR / "data" / "models" / "lgbm_predictor.joblib").exists()
        and (REPO_DIR / "data" / "models" / "duration_models.joblib").exists()
    )
    return {"status": "ok", "models_loaded": models_ok, "repo_dir": str(REPO_DIR)}


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    return {
        "dataset": _read_json_if_exists(REPO_DIR / "data" / "dataset" / "dataset_summary.json"),
        "predictor": _read_json_if_exists(REPO_DIR / "data" / "models" / "predictor_report.json"),
        "duration": _read_json_if_exists(REPO_DIR / "data" / "models" / "duration_report.json"),
        "phase8": _read_json_if_exists(REPO_DIR / "data" / "phase8" / "phase8_summary.json"),
        "hibench": _read_json_if_exists(REPO_DIR / "data" / "hibench" / "hibench_summary.json"),
        "phase7_live": _read_json_if_exists(REPO_DIR / "data" / "phase7" / "phase7_live_summary.json"),
    }


@app.get("/api/live")
def api_live(workload: str = "wordcount", lam: float = 1.50, model: str = "xgb") -> dict[str, Any]:
    if workload not in STAGE_PROBE_DEFAULTS:
        raise HTTPException(status_code=400, detail=f"Unsupported workload: {workload}")
    if model not in ("xgb", "lgbm"):
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model}")
    return evaluate_live_nodes(REPO_DIR, workload=workload, lam=lam, model_type=model)


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict[str, Any]:
    return predict_whatif(
        repo_dir=REPO_DIR,
        workload=req.workload,
        lam=req.lam,
        self_cpu_busy_pct=req.self_cpu_busy_pct,
        self_non_spark_cpu_proxy=req.self_non_spark_cpu_proxy,
        self_active_tasks=req.self_active_tasks,
        self_gc_ms_s=req.self_gc_ms_s,
        other_cpu_busy_pct=req.other_cpu_busy_pct,
        other_non_spark_cpu_proxy=req.other_non_spark_cpu_proxy,
        other_active_tasks=req.other_active_tasks,
        other_gc_ms_s=req.other_gc_ms_s,
    )


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    allowed = {
        "pareto_lambda_sweep.png",
        "predictor_roc_pr.png",
        "workload_breakdown.png",
        "replay_validation.png",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Unknown figure")
    path = REPO_DIR / "report" / "figures" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Figure not generated yet")
    return FileResponse(path)


@app.get("/", response_class=HTMLResponse)
def dashboard_home() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Proactive Spark BD-07 Dashboard</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#10b981; --blue:#38bdf8; --warn:#f59e0b; --border:#334155; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }
    header { padding:20px 28px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { font-size:1.35rem; margin:0; }
    .sub { color:var(--muted); font-size:0.9rem; }
    main { max-width:1280px; margin:0 auto; padding:24px; display:grid; gap:20px; }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }
    .kpi-label { color:var(--muted); font-size:0.8rem; text-transform:uppercase; letter-spacing:.05em; }
    .kpi-val { font-size:1.6rem; font-weight:700; margin-top:4px; color:var(--accent); }
    .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:18px; }
    label { display:block; font-size:0.85rem; color:var(--muted); margin:10px 0 4px; }
    input[type=range], select { width:100%; }
    table { width:100%; border-collapse:collapse; font-size:0.88rem; }
    th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-weight:600; font-size:0.82rem; }
    .yes { background:rgba(16,185,129,.18); color:#34d399; border:1px solid #059669; }
    .no { background:rgba(148,163,184,.15); color:#cbd5e1; border:1px solid #475569; }
    img { width:100%; border-radius:8px; background:#fff; padding:6px; }
    button { background:var(--blue); color:#0f172a; font-weight:700; border:none; padding:8px 14px; border-radius:8px; cursor:pointer; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Proactive Spark BD-07 — Straggler Prediction & Cost-Aware Cloning</h1>
      <div class="sub">125-Run Development Dataset + 27-Run Frozen Phase 8 Evaluation + Live Pre-Launch Simulator</div>
    </div>
    <button onclick="loadOverview()">Refresh Metrics</button>
  </header>
  <main>
    <section class="kpis" id="kpis"></section>

    <section class="grid2">
      <div class="card">
        <h3>Interactive Pre-Launch What-If Cloning Simulator</h3>
        <div class="sub">Runs frozen XGBoost, LightGBM, and Duration Estimators in real time via <code>POST /api/predict</code></div>
        <label>Workload</label>
        <select id="wl" onchange="runPredict()">
          <option value="wordcount">wordcount</option>
          <option value="sort">sort</option>
          <option value="groupby">groupby</option>
        </select>
        <label>Cost-Benefit Threshold &lambda;: <b id="v_lam">1.50</b></label>
        <input type="range" id="lam" min="0.1" max="3.0" step="0.05" value="1.50" oninput="runPredict()" />
        <label>Target Node CPU Busy (%): <b id="v_cpu">92</b>%</label>
        <input type="range" id="cpu" min="5" max="100" step="1" value="92" oninput="runPredict()" />
        <label>Target Non-Spark CPU Contention Proxy (%): <b id="v_ns">72</b>%</label>
        <input type="range" id="ns" min="0" max="98" step="1" value="72" oninput="runPredict()" />
        <label>Target Active Spark Tasks: <b id="v_act">4</b></label>
        <input type="range" id="act" min="0" max="6" step="1" value="4" oninput="runPredict()" />
        <label>Sibling Healthy Node CPU Busy (%): <b id="v_ocpu">22</b>%</label>
        <input type="range" id="ocpu" min="5" max="100" step="1" value="22" oninput="runPredict()" />
        <div id="pred_out" style="margin-top:16px;"></div>
      </div>

      <div class="card">
        <h3>Phase 8 Frozen Classifier Comparison (27 Held-Out Runs)</h3>
        <table id="clf_tbl"><thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Precision</th><th>Recall</th><th>F1</th><th>Brier</th></tr></thead><tbody></tbody></table>
        <h3 style="margin-top:18px;">Phase 8 Replay Policies (27 Runs)</h3>
        <table id="pol_tbl"><thead><tr><th>Policy</th><th>Mean Job (s)</th><th>Interfered (s)</th><th>Total Waste (s)</th><th>Clean Waste (s)</th></tr></thead><tbody></tbody></table>
      </div>
    </section>

    <section class="card" id="extra_section">
      <h3>Phase 7 Live Demo &amp; HiBench Out-of-Domain Generalization</h3>
      <div id="extra_body" class="sub">Loading...</div>
    </section>

    <section class="grid2">
      <div class="card"><h3>ROC &amp; Precision-Recall</h3><img src="/api/figures/predictor_roc_pr.png" alt="ROC PR" /></div>
      <div class="card"><h3>Pareto Cost-Aware &lambda; Sweep</h3><img src="/api/figures/pareto_lambda_sweep.png" alt="Pareto Sweep" /></div>
    </section>
  </main>

  <script>
    async function loadOverview() {
      const r = await fetch('/api/overview');
      const d = await r.json();
      const ds = d.dataset || {};
      const p8 = d.phase8 || {};
      const pr = d.predictor || {};
      const lg = (p8.frozen_predictor_eval || {}).lgbm_full || {};
      const dur = p8.frozen_duration_eval || {};
      document.getElementById('kpis').innerHTML = `
        <div class="card"><div class="kpi-label">Dev Dataset</div><div class="kpi-val">${ds.total_runs || '-'} runs</div><div class="sub">${ds.total_tasks || '-'} tasks</div></div>
        <div class="card"><div class="kpi-label">Phase 8 Best ROC-AUC</div><div class="kpi-val">${lg.roc_auc || '-'}</div><div class="sub">LightGBM (PR-AUC ${lg.pr_auc || '-'})</div></div>
        <div class="card"><div class="kpi-label">Phase 5 XGBoost Test</div><div class="kpi-val">${((pr.models||{}).xgb_full||{}).test?.roc_auc || '-'}</div><div class="sub">PR-AUC ${((pr.models||{}).xgb_full||{}).test?.pr_auc || '-'}</div></div>
        <div class="card"><div class="kpi-label">Frozen Duration R&sup2;</div><div class="kpi-val">${dur.duration_r2 || '-'}</div><div class="sub">MAE ${dur.duration_mae_ms || '-'} ms</div></div>
      `;

      const clfBody = document.querySelector('#clf_tbl tbody');
      clfBody.innerHTML = '';
      for (const [name, m] of Object.entries(p8.frozen_predictor_eval || {})) {
        clfBody.innerHTML += `<tr><td><code>${name}</code></td><td>${m.roc_auc}</td><td>${m.pr_auc}</td><td>${m.precision}</td><td>${m.recall}</td><td>${m.f1}</td><td>${m.brier}</td></tr>`;
      }

      const polBody = document.querySelector('#pol_tbl tbody');
      polBody.innerHTML = '';
      const cleanMap = Object.fromEntries((p8.policy_clean_runs || []).map(x => [x.policy, x.total_wasted_s]));
      const interfMap = Object.fromEntries((p8.policy_interfered_runs || []).map(x => [x.policy, x.mean_job_s]));
      const showPol = ['no_spec','spark_default','spark_tuned','base_paper','cbase_reactive','proposed_lam_1.50','proposed_lgbm_lam_2.00','proposed_lam_3.00'];
      for (const p of (p8.policy_all_runs || []).filter(x => showPol.includes(x.policy))) {
        polBody.innerHTML += `<tr><td><code>${p.policy}</code></td><td>${p.mean_job_s} &plusmn; ${p.std_job_s}</td><td>${interfMap[p.policy] ?? '-'}</td><td>${p.total_wasted_s}</td><td>${cleanMap[p.policy] ?? '-'}</td></tr>`;
      }

      let extraHtml = '';
      if (d.hibench) {
        const hm = d.hibench.frozen_predictor_eval || {};
        extraHtml += `<p><b>HiBench Out-of-Domain (${d.hibench.total_runs} runs / ${d.hibench.non_killed_tasks} tasks across TeraSort, SQL Join, KMeans ML, PageRank):</b> XGBoost ROC-AUC <code>${hm.xgb_full?.roc_auc}</code> (PR-AUC <code>${hm.xgb_full?.pr_auc}</code>) | LightGBM ROC-AUC <code>${hm.lgbm_full?.roc_auc}</code> (PR-AUC <code>${hm.lgbm_full?.pr_auc}</code>)</p>`;
      }
      if (d.phase7_live) {
        extraHtml += `<p><b>Phase 7 Live Spark Runs:</b> ${d.phase7_live.runs.map(r => `<code>${r.mode} (${r.interference})</code>: ${r.workload_elapsed_s}s, ${r.clones_launched} clones, ${r.wasted_task_s}s waste`).join(' &bull; ')}</p>`;
      }
      document.getElementById('extra_body').innerHTML = extraHtml || 'HiBench / Phase 7 live summaries will appear once runs finish.';
    }

    async function runPredict() {
      const wl = document.getElementById('wl').value;
      const lam = parseFloat(document.getElementById('lam').value);
      const cpu = parseFloat(document.getElementById('cpu').value);
      const ns = parseFloat(document.getElementById('ns').value);
      const act = parseInt(document.getElementById('act').value);
      const ocpu = parseFloat(document.getElementById('ocpu').value);
      document.getElementById('v_lam').innerText = lam.toFixed(2);
      document.getElementById('v_cpu').innerText = cpu;
      document.getElementById('v_ns').innerText = ns;
      document.getElementById('v_act').innerText = act;
      document.getElementById('v_ocpu').innerText = ocpu;

      const r = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
          workload: wl, lam,
          self_cpu_busy_pct: cpu, self_non_spark_cpu_proxy: ns, self_active_tasks: act,
          other_cpu_busy_pct: ocpu, other_non_spark_cpu_proxy: Math.max(0, ocpu - 20)
        })
      });
      const out = await r.json();
      document.getElementById('pred_out').innerHTML = `
        <table>
          <tr><td><b>P(straggler)</b> XGBoost / LightGBM</td><td><b>${out.p_xgb}</b> / <b>${out.p_lgbm}</b></td></tr>
          <tr><td><b>Est. Durations</b> (Self / Straggler / Clone)</td><td>${out.e_d_self_s}s / ${out.e_d_straggler_s}s / ${out.e_d_clone_other_s}s</td></tr>
          <tr><td><b>Expected Saving S vs &lambda;&middot;C</b></td><td>XGB: ${out.expected_saving_xgb_s}s | LGBM: ${out.expected_saving_lgbm_s}s vs ${(lam*out.expected_cost_c_s).toFixed(3)}s</td></tr>
          <tr><td><b>Decision</b></td><td>
            <span class="badge ${out.clone_xgb ? 'yes' : 'no'}">XGB: ${out.clone_xgb ? 'CLONE ON SIBLING' : 'NO CLONE'}</span>
            <span class="badge ${out.clone_lgbm ? 'yes' : 'no'}">LGBM: ${out.clone_lgbm ? 'CLONE ON SIBLING' : 'NO CLONE'}</span>
          </td></tr>
        </table>`;
    }

    loadOverview();
    runPredict();
  </script>
</body>
</html>"""
