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

- **Primary Evaluation Testbed (Phases 1–8):** Two isolated Spark `3.5.5` Standalone workers (`n1` on `127.0.0.1:7078`, CPUs `0–3`; `n2` on `127.0.0.2:7079`, CPUs `4–7`) + Hadoop `3.3.6` HDFS (`replication=1`, `64 MB` blocks) + Master/Driver/collectors pinned to system cores (`8–15`).
- **Physical Two-Laptop Cluster (`CLUSTER_MODE="two_node"`):** Configured and live-verified across two physical laptops (`Main/n1`: `172.16.71.18`, NameNode + DataNode 1 + Master + Worker 1 + Driver; `Worker/n2`: `172.16.71.100`, DataNode 2 + Worker 2 + SSH-dispatched telemetry & interference), with `dfs.replication=2`, role overrides in gitignored `cluster/local.env`, and `cluster/common.sh`. See [`docs/two_node_migration_and_runbook.md`](docs/two_node_migration_and_runbook.md).

| Area | Tools & Implementation |
|---|---|
| **Storage & Compute** | Apache Hadoop `3.3.6` (HDFS), Apache Spark `3.5.5` (Standalone, event log enabled), PySpark |
| **Telemetry** | `telemetry/collector.py` (`psutil`, `/proc`, Spark Worker/Driver REST APIs), `telemetry/to_parquet.py` |
| **ML & Duration Models** | `scikit-learn`, `XGBoost`, `LightGBM`, `joblib` |
| **Workloads** | Uniform PySpark jobs (`wordcount`, `sort`, `groupby`) + Spark-3.5.5-native HiBench equivalents (`terasort`, `sql_join`, `ml_kmeans`, `pagerank`) |
| **Interference** | `stress-ng` (CPU contention profiles + `disk_contend` in two-laptop mode; `tc netem` documented for network delay/loss) |
| **Policy & Replay** | Discrete-event 4-slot/node simulator (`policy/replay_sim.py`), live controller (`policy/live_controller.py`) |
| **Dashboards** | FastAPI (`dashboard/api.py`, port `8501`) + Streamlit (`dashboard/streamlit_app.py`, port `8502`) |

---

## Key Results Summary

Full methodology, significance tests, and figures are in [`report/final_report.md`](report/final_report.md):

- **Dataset (`125` dev runs + `27` untouched `_p8` held-out runs):** `9,113` dev tasks (`74` train / `24` val / `27` test runs) + `1,971` non-killed Phase 8 evaluation tasks across `none`, `cpu_heavy`, and `cpu_contend`.

### Frozen Predictor & Duration Estimator (`27` Unseen Phase 8 Runs)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_cpu_busy_thr` | `0.5962` | `0.4783` | `0.2647` | `1.0000` | `0.2043` | `0.3393` |
| `baseline_non_spark_cpu_thr` | `0.5983` | `0.4618` | `0.1691` | `1.0000` | `0.2043` | `0.3393` |
| **`xgb_full` (frozen)** | `0.9180` | `0.8703` | **`0.0631`** | **`0.8938`** | `0.7197` | **`0.7974`** |
| **`lgbm_full` (frozen)** | **`0.9297`** | **`0.8729`** | `0.0640` | `0.7680` | **`0.8100`** | `0.7884` |

- `lgbm_full` runs at `3.15 µs/task` batch (`1.664 ms` single-task in Phase 5, `4.5×` faster than `xgb_full`).
- Frozen duration estimator: **`R² = 0.9559`**, `MAE = 148.7 ms`.

![ROC and Precision-Recall Curves](report/figures/predictor_roc_pr.png)

### Cost-Aware Replay (`27` Phase 8 Runs: `9` Clean, `18` Interfered)

| Policy | Mean ± Std Job Time | Total Wasted (`9` Clean) | Interfered Mean Job Time |
|---|---:|---:|---:|
| `no_spec` | `8.548 ± 1.859 s` | `0.000 s` (`0.000 s`) | `9.112 ± 1.705 s` |
| `spark_default` | `7.815 ± 1.325 s` | `262.741 s` (`1.297 s`) | `8.025 ± 1.120 s` |
| `spark_tuned` | `7.812 ± 1.309 s` | `264.815 s` (`1.368 s`) | `8.026 ± 1.101 s` |
| `base_paper` (Said 2022) | `7.818 ± 1.323 s` | `262.041 s` (`1.397 s`) | `8.030 ± 1.114 s` |
| `cbase_reactive` (Du 2026) | `7.815 ± 1.325 s` | `261.912 s` (`1.468 s`) | `8.025 ± 1.120 s` |
| **`proposed_lam_1.50` (`xgb` / `lgbm`)** | **`7.714 ± 1.341 s`** | **`252.589 s` (`0.000 s`)** | **`7.860 ± 1.145 s`** |
| **`proposed_lam_2.00` (`xgb` / `lgbm`)** | **`7.714 ± 1.341 s`** | **`249.873 s` (`0.000 s`)** | **`7.860 ± 1.145 s`** |

- At $\lambda = 1.50\text{–}2.00$, `proposed_tail` statistically significantly outperforms all reactive baselines on both job time (Wilcoxon $p \le 0.0099$) and interfered-run waste ($p \le 0.0237$), with **`0.000 s`** false waste on clean runs.

![Pareto Lambda Sweep](report/figures/pareto_lambda_sweep.png)

### Live Cluster Controller (`Phase 7`) & HiBench (`4` Workloads, `10` Runs)
- `live_auto_spec` cut live wasted task-seconds by **`69.9%`** vs. `spark_default` (`24.461 s → 7.362 s`), while `live_placement` avoided contended `n2` with `0.000 s` waste.
- Zero-shot frozen `lgbm_full` reached **ROC-AUC `0.8999`** / **PR-AUC `0.7351`** on unseen `terasort`, `sql_join`, `ml_kmeans`, and `pagerank` runs.

### Physical Two-Laptop Verification (`CLUSTER_MODE="two_node"`)
- **Cluster check:** `hdfs.sh status` confirmed **`Live datanodes (2)`** (`dfs.replication=2`, `fsck` `HEALTHY`), `spark.sh status` confirmed **`2` ALIVE workers** (`8` cores / `6,144 MB`), and `cluster/smoke_test.py` completed **`16/16` tasks** in `4.69 s` across both laptops (`12` on `n1` `172.16.71.18`, `4` on `n2` `172.16.71.100`).
- **Live two-node `wordcount small` (`spec=off`) runs across clean, CPU, disk, `tc netem`, and DataNode kill (`n2` = `172.16.71.100`):**

| Run | Condition on `n2` | `wall_s` | `workload_s` | `n1` tasks / med / max | `n2` tasks / med / max | Key Signal / Outcome |
|---|---|---:|---:|---|---|---|
| `r01_2n` | `none` | `43.264 s` | `13.880 s` | `64` / `377.5 ms` / `1,778 ms` | `9` / `3,811.0 ms` / `4,814 ms` | Clean baseline (`n2` ~`10×` slower hardware) |
| `r02_2n` | `cpu_contend` | `43.340 s` | `6.902 s` | `69` / `152.0 ms` / `1,351 ms` | `4` / `4,464.5 ms` / `4,567 ms` | `n2` `cpu_busy=99.98%`; `n1` absorbed `69/73` |
| `r03_2n` | `disk_contend` | `35.965 s` | `9.734 s` | `50` / `341.0 ms` / `1,622 ms` | `23` / `928.0 ms` / `4,504 ms` | `n2` `disk_busy=1,002.2 ms/s`, `18.4 MB/s` write |
| `r04_netem_2n` | `tc netem` (`50ms±15ms`, `2%` loss) | `47.576 s` | `10.349 s` | `47` / `451.0 ms` / `1,608 ms` | `26` / `1,000.5 ms` / `3,035 ms` | Output shuffle median **`3.7×–8.1×`** (`306.5 ms`) |
| `dnkill_2n` | `datanode_kill` (stopped at `05:46:34Z`) | `42.274 s` | `5.869 s` | `69` / `145.0 ms` / `1,506 ms` | `4` / `3,163.0 ms` / `3,178 ms` | **`0` failed tasks**; read from `n1` replica (`rep=2`) |

![Two-Node Task and Stage Profile](report/figures/two_node_task_and_stage_profile.png)

![Two-Node Telemetry Signals](report/figures/two_node_telemetry_signals.png)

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
2. **Start cluster & run a single experiment (uses `start-all` in `two_node` mode, or `start` in `pseudo` mode):**
   ```bash
   ./cluster/hdfs.sh start-all
   ./cluster/spark.sh start-all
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

## Documentation

- **Full Technical Report:** [`report/final_report.md`](report/final_report.md)
- **Two-Laptop Migration & Prediction Runbook:** [`docs/two_node_migration_and_runbook.md`](docs/two_node_migration_and_runbook.md)
- **Project Plan:** [`docs/plan.md`](docs/plan.md)
- **Milestone & Experiment Log:** [`docs/phase_log.md`](docs/phase_log.md)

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
- [x] Physical two-laptop deployment (`CLUSTER_MODE="two_node"`, `dfs.replication=2`, `Live datanodes (2)`, `2` Spark workers, `smoke_test.py` `16/16` tasks, remote SSH telemetry, `cpu_contend` / `disk_contend` / `tc netem` interference, and live DataNode-kill fault-tolerance demo)
