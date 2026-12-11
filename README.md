# Proactive Spark: Telemetry-Driven Straggler Prediction and Cost-Aware Task Cloning

> **22AIE312 – Big Data Analysis · Capstone Problem BD-07 (Spark Performance & Optimization)**
> Amrita Vishwa Vidyapeetham

A Spark stage finishes only when its slowest task finishes, so one slow task (a *straggler*) can stall an entire job. Spark's built-in speculative execution is **reactive**: by default it waits until `75%` of a stage completes and flags tasks running slower than `1.5×` the stage median, often launching backup copies too late and wasting cluster resources.

This project predicts stragglers **before a task is launched** using node-level telemetry (CPU utilization, I/O wait, context switches, disk/network I/O, JVM GC time, and active task count), and clones a task **only when the expected time saved outweighs the extra compute cost**.

---

## Base Paper & Novelty

- **Base paper:** Said, S. A., Habashy, S. M., Salem, S. A., & Saad, E. M. (2022). *An optimized straggler mitigation framework for large-scale distributed computing systems.* IEEE Access, 10, 97075–97088. https://doi.org/10.1109/ACCESS.2022.3205723
- **Limitation addressed:** Reactive detection waits until part of the delay has already occurred and does not evaluate pre-launch node health.

### Novelty
1. **Pre-launch straggler prediction:** Estimate $p(t, n) = P(\text{straggler} \mid x_n[t_0 - W, t_0], f_t)$ before task launch ($W = 15\text{ s}$) from node telemetry and pre-launch scheduler/task features (including active task counts to separate external contention from Spark's own load).
2. **Cost-aware cloning rule:** Using learned duration models $E[D(t, n)]$ and $E[D_{\text{straggler}}(t, n)]$, compute expected saving vs. extra task-seconds:

   $$S(t, n) = p(t, n) \cdot \max\!\left(0,\; E[D_{\text{straggler}}(t, n)] - E[D_{\text{clone}}(t, n_{\text{other}})]\right)$$
   $$C(t) = \min\!\left(E[D_{\text{straggler}}(t, n)],\; E[D_{\text{clone}}(t, n_{\text{other}})]\right)$$

   Clone onto $n_{\text{other}}$ only if $S(t, n) > \lambda \cdot C(t)$, sweeping $\lambda$ to trace the Pareto frontier between job latency and wasted task-seconds.

---

## System Overview

```text
 ┌──────────────┐   1.0 Hz   ┌─────────────────────┐    Batch ETL     ┌──────────────────┐
 │ Node n1 / n2 │ ─────────► │ HDFS /telemetry/raw │ ───────────────► │ HDFS Parquet     │
 │ collector.py │   JSONL    │ dt=.../hour=...     │  to_parquet.py   │ /telemetry/      │
 └──────────────┘            └─────────────────────┘                  └────────┬─────────┘
                                                                               │
 ┌──────────────┐  Event Log                                                   ▼
 │ Spark Jobs   │ ──────────────────────────────────────────────►  build_dataset.py
 │ (PySpark /   │                                                  (strict ts <= t0 join,
 │  HiBench)    │                                                   run-level splits)
 └──────────────┘                                                              │
       ▲                                                                       ▼
       │  LIVE_SPARK_CONFS / placement                   ┌───────────────────────────────┐
       │                                                 │ XGBoost / LightGBM Predictor  │
 ┌─────┴──────────────┐    S(t,n) > λ·C(t)               │ + Duration Estimators         │
 │ live_controller.py │ ◄─────────────────────────────── └──────────────┬────────────────┘
 └────────────────────┘                                                 │
                                                                        ▼
                                                         Trace-driven replay (replay_sim.py)
                                                         & Phase 8 evaluation (eval_phase8.py)
```

- **Straggler label:** Input-size-normalized task duration $> 1.5\times$ the clean-run stage baseline (computed strictly on clean `train` runs).
- **Leakage controls:** `53` strictly pre-launch features (`model/features.py`), strict `ts_ms <= launch_time_ms` telemetry joins, and strict splitting by `run_tag` (`train` / `val` / `test`, zero shared runs).

---

## Cluster Setup & Tech Stack

### Current Testbed (Phases 1–8)
- **Two pseudo-nodes on WSL2 Ubuntu:** Two isolated Spark `3.5.5` Standalone workers (`n1` on `127.0.0.1:7078`, CPUs `0–3`; `n2` on `127.0.0.2:7079`, CPUs `4–7`) + Hadoop `3.3.6` HDFS (`replication=1`, `64 MB` blocks) + Master/Driver/collectors pinned to system cores (`8–15`).
- **Two-laptop migration:** All host/port/core settings live in `cluster/cluster.env`. See `docs/two_node_migration_and_runbook.md` for migrating to two physical laptops (`CLUSTER_MODE="two_node"`, `dfs.replication=2`, `chrony` clock sync, disk/network interference, and the DataNode-kill fault-tolerance demo).

| Area | Tools & Implementation |
|---|---|
| **Storage & Compute** | Apache Hadoop `3.3.6` (HDFS), Apache Spark `3.5.5` (Standalone, event log enabled), PySpark |
| **Telemetry** | `telemetry/collector.py` (`psutil`, `/proc`, Spark Worker/Driver REST APIs), `telemetry/to_parquet.py` |
| **ML & Duration Models** | `scikit-learn`, `XGBoost`, `LightGBM`, `joblib` |
| **Workloads** | Uniform PySpark jobs (`wordcount`, `sort`, `groupby`) + Spark-3.5.5-native HiBench equivalents (`terasort`, `sql_join`, `ml_kmeans`, `pagerank`) |
| **Interference** | `stress-ng` (CPU contention profiles; disk/network `tc netem` in two-laptop mode) |
| **Policy & Replay** | Discrete-event 4-slot/node simulator (`policy/replay_sim.py`), live controller (`policy/live_controller.py`) |
| **Dashboards** | FastAPI (`dashboard/api.py`, port `8501`) + Streamlit (`dashboard/streamlit_app.py`, port `8502`) |

---

## Key Results Summary

Full methodology, significance tests, and figures are in `report/final_report.md`:

- **Dataset (`125` dev runs + `27` untouched `_p8` held-out runs):** `9,113` dev tasks (`74` train / `24` val / `27` test runs) + `1,971` non-killed Phase 8 evaluation tasks across `none`, `cpu_heavy`, and `cpu_contend`.
- **Frozen Predictor (27 unseen Phase 8 runs):**
  - `lgbm_full`: **ROC-AUC `0.9297`**, **PR-AUC `0.8729`**, `F1 = 0.7884` (`3.15 µs/task` batch, `1.664 ms` single-task in Phase 5).
  - `xgb_full`: **ROC-AUC `0.9180`**, **PR-AUC `0.8703`**, **`F1 = 0.7974`**, `Brier = 0.0631`.
  - Frozen duration estimator: **`R² = 0.9559`**, `MAE = 148.7 ms`.
- **Cost-Aware Replay (27 Phase 8 runs, baselines vs. work-conserving `proposed_tail`):**
  - `no_spec`: `8.548 s` mean job time (`0.000 s` waste).
  - `spark_default` / `spark_tuned` / `base_paper` (Said 2022) / `cbase_reactive` (Du 2026): `7.812–7.818 s` mean job time, `261.9–264.8 s` total waste (`1.30–1.47 s` false waste on clean runs).
  - **`proposed_lam_1.50` & `proposed_lam_2.00`:** **`7.714 s`** mean job time (**`0.000 s`** clean waste, `249.9–252.6 s` total waste), statistically significantly outperforming all reactive baselines on both job time (Wilcoxon $p \le 0.0099$) and interfered-run waste ($p \le 0.0237$).
- **Live Cluster Controller (`Phase 7`) & HiBench (`4` workloads, `10` runs):**
  - `live_auto_spec` cut live wasted task-seconds by **`69.9%`** vs. `spark_default` (`24.461 s → 7.362 s`), while `live_placement` avoided contended `n2` with `0.000 s` waste.
  - Zero-shot frozen `lgbm_full` reached **ROC-AUC `0.8999`** / **PR-AUC `0.7351`** on unseen `terasort`, `sql_join`, `ml_kmeans`, and `pagerank` runs.

---

## Repository Structure

```text
.
├── cluster/          # cluster.env, Hadoop/Spark setup & daemon scripts, smoke_test.py
├── telemetry/        # 1 Hz node collector, config loader, HDFS JSONL -> Parquet ETL, clock check
├── experiments/      # Uniform workloads, HiBench suite, interference.sh, run_experiment.sh, live demo
├── model/            # Pre-launch feature allow-list, dataset builder, predictor training & ablation
├── policy/           # Duration estimators, replay simulator, live controller, Phase 8 evaluation
├── dashboard/        # FastAPI REST API + HTML UI (8501) and Streamlit app (8502)
├── report/           # final_report.md, figure generator (make_figures.py), PNG figures
├── docs/             # plan.md, phase_log.md, two_node_migration_and_runbook.md
├── requirements.txt  # Python 3.11 dependencies
└── AGENTS.md         # Engineering constraints and workflow rules
```

---

## Quick Start

1. **Install Python dependencies (Python 3.11 venv recommended):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start cluster & run a single experiment (pseudo-node WSL2):**
   ```bash
   ./cluster/hdfs.sh start
   ./cluster/spark.sh start
   ./experiments/run_experiment.sh wordcount small cpu_contend off r01 n2
   ```
3. **Run ETL, training, replay, and figure generation:**
   ```bash
   spark-submit telemetry/to_parquet.py
   python model/build_dataset.py --telemetry-source hdfs --exclude-suffix _p8
   python model/train_predictor.py
   python policy/duration_model.py
   python policy/replay_sim.py
   python policy/eval_phase8.py
   python report/make_figures.py
   ```
4. **Launch interactive dashboards:**
   ```bash
   ./dashboard/run_dashboards.sh 8501 8502
   ```

---

## Roadmap

- [x] Literature survey (26 papers, 2008–2026)
- [x] Two-pseudo-node HDFS + Spark cluster, verified with `fsck` and uniform workloads
- [x] `1.0 Hz` telemetry collector (`psutil`, `/proc`, Spark REST) and HDFS JSONL → Parquet ETL
- [x] Task-level dataset from Spark event logs with strict pre-launch joins & run-level splits
- [x] Interference experiments (`125` dev runs + `27` Phase 8 runs + `10` HiBench runs)
- [x] Straggler predictors (`XGBoost`, `LightGBM`, `HistGBDT`, `LogReg`, threshold baselines) & duration estimators
- [x] Cost-aware cloning policy + validated discrete-event replay simulator + $\lambda$ Pareto sweep
- [x] Baseline comparisons (`spark_default`, `spark_tuned`, `base_paper`, `cbase_reactive`), significance tests, figures & report
- [x] Live placement/speculation approximation (`live_controller.py`) and FastAPI/Streamlit dashboards
- [ ] Physical two-laptop deployment (`CLUSTER_MODE="two_node"`, `dfs.replication=2`, disk/network interference, DataNode-kill fault-tolerance demo)
