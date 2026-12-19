# Proactive Spark: Telemetry-Driven Straggler Prediction and Cost-Aware Task Cloning

> **Course:** 22AIE312 – Big Data Analysis · Capstone Problem BD-07 (Spark Performance & Optimization)  
> **Base paper:** Said, S. A., Habashy, S. M., Salem, S. A., & Saad, E. M. (2022). *An optimized straggler mitigation framework for large-scale distributed computing systems.* IEEE Access, 10, 97075–97088.

---

## 1. Problem Statement & Novelty

Spark's speculative execution is **reactive**: by default, it checks tasks only after `75%` of a stage completes and flags tasks running slower than `1.5×` the stage median. On small clusters where one degraded node holds half the compute slots, waiting for reactive detection allows stragglers to stall stages while wasting significant task-seconds before backups launch.

We implement a **telemetry-driven proactive straggler predictor and cost-aware task cloning framework**:
1. **Pre-launch straggler probability:** Before a task launches at $t_0$, predict $p(t, n) = P(\text{straggler} \mid x_n[t_0 - W, t_0], f_t)$ from node telemetry ($W = 15\text{ s}$) and pre-launch scheduler/task features (including active running tasks on node $n$ to separate external contention from Spark's own load).
2. **Cost-aware cloning rule:** Using an explicit duration estimator $E[D(t, n)]$ and conditional straggler duration $E[D_{\text{straggler}}(t, n)]$, compute expected time saved vs. expected wasted compute:
   $$S(t, n) = p(t, n) \cdot \max\!\left(0,\; E[D_{\text{straggler}}(t, n)] - E[D_{\text{clone}}(t, n_{\text{other}})]\right)$$
   $$C(t) = \min\!\left(E[D_{\text{straggler}}(t, n)],\; E[D_{\text{clone}}(t, n_{\text{other}})]\right)$$
   Clone onto $n_{\text{other}}$ only when $S(t, n) > \lambda \cdot C(t)$, sweeping $\lambda$ to trade off job latency against wasted task-seconds.

---

## 2. Experimental Testbed & Pipeline

- **Hardware / OS:** AMD Ryzen 7 7735HS (8 physical cores / 16 logical CPUs), Windows 11 + WSL2 Ubuntu 26.04.1 LTS (`11 GB` WSL2 RAM cap), NVMe SSD.
- **Software:** Apache Hadoop `3.3.6` (HDFS, replication `1`, `64 MB` block size), Apache Spark `3.5.5` Standalone, Java `11.0.33.1`, Python `3.11.18`.
- **Two-pseudo-node isolation (`cluster/cluster.env`):**
  - `n1` (`127.0.0.1:7078`, UI `8081`): `taskset -c 0-3` (physical cores `0–1`, `4` cores, `3g` worker, `2500m` executor).
  - `n2` (`127.0.0.2:7079`, UI `8082`): `taskset -c 4-7` (physical cores `2–3`, `4` cores, `3g` worker, `2500m` executor).
  - System / HDFS / Master / Driver / Collectors: `taskset -c 8-15` (physical cores `4–7`).
  - Distinct loopback IPs (`127.0.0.1` vs `127.0.0.2`) ensure Spark speculation respects cross-host placement, and `spark.scheduler.minRegisteredResourcesRatio=1.0` ensures both executors register before scheduling begins.
- **Workloads (`experiments/workloads.py`, AQE disabled):** Uniformly partitioned Parquet inputs (`wordcount`, `sort`, `groupby`) with `16 MB` `maxPartitionBytes`/`openCostInBytes` (1 file = 1 map task) and a cached `_warmup_16k` Parquet+SQL warmup so clean runs remain tight.
- **Telemetry pipeline (`telemetry/collector.py` → `telemetry/to_parquet.py`):** Per-node `1.0 Hz` collector sampling pinned-core CPU (`user`, `system`, `iowait`, `steal`, `busy`, `max_core_busy`), load/memory/disk/network deltas, Worker/Executor/Python process subtree metrics (including `/proc/<pid>/task/*/status` context switches), and Spark Driver/Worker REST API (`activeTasks`, `gc_time_ms_s`, `memoryUsed`, shuffle rates), stored in HDFS partitioned Parquet (`hdfs:///telemetry/parquet`).

---

## 3. Dataset, Leakage Controls & Run-Level Splits

- **Training / validation / development set (`model/build_dataset.py`):** `125` runs (`25` initial + `100` expanded via `experiments/collect_expanded_runs.sh`, excluding `*_p8`) across `wordcount`, `sort`, `groupby` targeting **both `n1` and `n2`** under `none`, `cpu_light`, `cpu_medium`, `cpu_heavy`, and `cpu_contend` (`9,113` tasks; `24,413` HDFS Parquet telemetry rows across all collected runs; `0` dropped).
  - Strict pre-launch join verified: $\max(t_{\text{telem}} - t_0) = 0\text{ ms}$ (self) and $0\text{ ms}$ (other node); `min w15_sample_count = 14`, `median = 15.0`.
  - Strict run-level split (`0` shared runs): `train` (`74` runs / `5,378` tasks / `1,293` stragglers), `val` (`24` runs / `1,752` tasks / `452` stragglers), `test` (`27` runs / `1,983` total tasks / `1,971` non-killed tasks / `469` non-killed stragglers; `1,752` `test_spec_off` tasks).
  - Labels: input-size-normalized duration $> 1.5\times$ clean-run stage baseline computed solely on clean `train` runs.
  - Strict feature allow-list (`model/features.py`): `53` pre-launch features; excludes `node_id`, run identifiers, and all post-launch/outcome fields.
- **Phase 8 frozen held-out evaluation grid (`experiments/collect_eval_grid.sh`):** `27` fresh runs (`3` workloads × `3` settings [`none`, `cpu_heavy` on `n2`, `cpu_contend` on `n2`] × `3` repetitions `r01_p8..r03_p8`, `1,971` non-killed tasks, `421` stragglers vs. updated clean `train` baselines, `21.36%` positive rate) evaluated with **frozen** Phase 5–6 models and clean baselines.

---

## 4. Predictor & Duration Estimator Results (27 Unseen Phase 8 Runs)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `baseline_cpu_busy_thr` | `0.5962` | `0.4783` | `0.2647` | `1.0000` | `0.2043` | `0.3393` |
| `baseline_non_spark_cpu_thr` | `0.5983` | `0.4618` | `0.1691` | `1.0000` | `0.2043` | `0.3393` |
| **`xgb_full` (frozen)** | `0.9180` | `0.8703` | **`0.0631`** | **`0.8938`** | `0.7197` | **`0.7974`** |
| **`lgbm_full` (frozen)** | **`0.9297`** | **`0.8729`** | `0.0640` | `0.7680` | **`0.8100`** | `0.7884` |

- **Phase 5 (`val` / `test`) vs. Phase 8 comparison (`125`-run dev dataset):** Expanding the dev pool from `25` to `125` runs lifted Phase 5 held-out `test` accuracy sharply: `xgb_full` (`max_depth=5`, `best_iteration=84`) jumped from `0.8445` → **`0.9501` ROC-AUC** and `0.6386` → **`0.9025` PR-AUC** (`F1 = 0.8166`, `Brier = 0.0626`), and `lgbm_full` (`max_depth=3`, `num_leaves=7`, `best_iteration=145`) jumped from `0.8247` → **`0.9436` ROC-AUC** and `0.6204` → **`0.8967` PR-AUC** (`F1 at 0.5 = 0.8160`, `Brier = 0.0652`). On the untouched `27` Phase 8 runs, `lgbm_full` leads ranking (`ROC-AUC 0.9297`, `PR-AUC 0.8729`) while `xgb_full` leads precision (`0.8938`), F1 (`0.7974`), and Brier error (`0.0631`).
- **Top `XGBoost` features & inference latency:** Top features are `evlog_active_tasks_node_at_t0` (`0.2957`), `stage_tasks_finished_before_t0` (`0.0717`), `w15_cpu_max_core_mean` (`0.0482`), `w15_cpu_busy_mean` (`0.0478`), `w15_cpu_system_mean` (`0.0372`), and `w15_non_spark_cpu_proxy` (`0.0340`), confirming active-task confound control alongside non-Spark contention telemetry. In Phase 5 latency benchmarks on the larger test set, `lgbm_full` is **`4.5×` faster single-task** (`3.15 µs/task` batch, `1.664 ms` single-task) than `xgb_full` (`4.89 µs/task` batch, `7.459 ms` single-task).
- **Frozen duration estimator (`policy/duration_model.py`):** `ratio_mae = 0.2740`, `duration_mae = 148.7 ms`, **`R² = 0.9559`** across the `27` unseen Phase 8 runs (`val MAE = 162.4 ms / R² = 0.9289`; `test MAE = 154.7 ms / R² = 0.9296`).

![ROC and Precision-Recall Curves](figures/predictor_roc_pr.png)

---

## 5. Replay Simulator Validation & Policy Comparison

### 5.1 Validation Against Real Spark Speculation (`cpu_contend` on `n2`)
The discrete-event 4-slot/node simulator uses **only empirical trace durations** (never the ML duration model) for counterfactual task runtimes. Comparing `sim_spark_default` (replayed on `spec=off` traces) against live `spec=default` runs (`r01_val`):

| Workload | Real `default` stage sum | Sim `spark_default` | Real vs Sim clones | Real vs Sim wasted task-s |
|---|---|---|---|---|
| `wordcount` | `8.840 s` | `9.969 s` | `4` vs `4` | `26.199 s` vs `33.367 s` |
| `sort` | `9.901 s` | `9.168 s` | `4` vs `7` | `21.655 s` vs `21.453 s` |
| `groupby` | `10.637 s` | `7.663 s` | `4` vs `4` | `32.812 s` vs `26.458 s` |

![Replay Validation](figures/replay_validation.png)

### 5.2 Overall Comparison Across 27 Held-Out Runs (`9` clean, `18` interfered)

| Policy | Mean ± Std Job Time (`27` runs) | P95 / P99 Job Time | Mean ± Std Wasted (`27` runs) | Total Wasted (`9` clean) | Interfered Mean Job Time (`18` runs) |
|---|---|---|---|---|---|
| `no_spec` | `8.548 ± 1.859 s` | `11.353 / 11.520 s` | `0.000 ± 0.000 s` | `0.000 s` (`0.000 s`) | `9.112 ± 1.705 s` |
| `spark_default` | `7.815 ± 1.325 s` | `10.127 / 10.984 s` | `9.731 ± 12.748 s` | `262.741 s` (`1.297 s`) | `8.025 ± 1.120 s` |
| `spark_tuned` | `7.812 ± 1.309 s` | `10.097 / 10.929 s` | `9.808 ± 12.838 s` | `264.815 s` (`1.368 s`) | `8.026 ± 1.101 s` |
| `base_paper` (Said 2022) | `7.818 ± 1.323 s` | `10.127 / 10.984 s` | `9.705 ± 12.659 s` | `262.041 s` (`1.397 s`) | `8.030 ± 1.114 s` |
| `cbase_reactive` (Du 2026) | `7.815 ± 1.325 s` | `10.127 / 10.984 s` | `9.700 ± 12.619 s` | `261.912 s` (`1.468 s`) | `8.025 ± 1.120 s` |
| `proposed_lam_0.80` (`xgb`/`lgbm`) | `7.716 ± 1.311 s` | `10.263 / 10.866 s` | `10.563 ± 13.173 s` | `285.193 s` (`0.000 s`) | `7.863 ± 1.091 s` |
| **`proposed_lam_1.50` (`xgb` / `lgbm`)** | **`7.714 ± 1.341 s`** | `10.263 / 11.060 s` | **`9.355 ± 12.204 s`** | **`252.589 s` (`0.000 s`)** | **`7.860 ± 1.145 s`** |
| **`proposed_lam_2.00` (`xgb` / `lgbm`)** | **`7.714 ± 1.341 s`** | `10.263 / 11.060 s` | **`9.255 ± 12.270 s`** | **`249.873 s` (`0.000 s`)** | **`7.860 ± 1.145 s`** |
| `proposed_lam_2.50` (`xgb` / `lgbm`) | `7.937 ± 1.549 s` | `10.870 / 11.256 s` | **`7.577 ± 11.673 s`** | **`204.589 s` (`0.000 s`)** | `8.195 ± 1.445 s` |
| `proposed_lam_3.00` (`xgb`) | `8.310 ± 1.736 s` | `11.115 / 11.276 s` | **`4.192 ± 8.318 s`** | **`113.186 s` (`0.000 s`)** | `8.754 ± 1.617 s` |
| `proposed_lgbm_lam_3.00` | `8.349 ± 1.722 s` | `11.115 / 11.276 s` | **`4.163 ± 8.330 s`** | **`112.388 s` (`0.000 s`)** | `8.813 ± 1.576 s` |

### 5.3 Paired Statistical Significance Tests (`27` runs / `18` interfered runs)

| Comparison | All Runs Job Time $\Delta$ (Wilcoxon $p$) | Interfered Job Time $\Delta$ (Wilcoxon $p$) | Interfered Wasted $\Delta$ |
|---|---|---|---|
| `proposed_lam_1.50` (`xgb`/`lgbm`) vs `no_spec` | `-0.834 s` ($p = 0.000438$) | `-1.251 s` ($p = 0.000438$) | `+14.033 s` |
| `proposed_lam_1.50` (`xgb`/`lgbm`) vs `spark_default` | `-0.101 s` ($p = 0.004847$) | `-0.164 s` ($p = 0.000775$) | **`-0.492 s` ($p_{\text{wilcox}} = 0.003365$)** |
| `proposed_lam_1.50` (`xgb`/`lgbm`) vs `spark_tuned` | `-0.098 s` ($p = 0.009872$) | `-0.165 s` ($p = 0.001915$) | **`-0.603 s` ($p_{\text{wilcox}} = 0.003365$)** |
| `proposed_lam_1.50` (`xgb`/`lgbm`) vs `base_paper` | `-0.104 s` ($p = 0.004847$) | `-0.170 s` ($p = 0.000775$) | **`-0.448 s` ($p_{\text{wilcox}} = 0.003365$)** |
| `proposed_lam_1.50` (`xgb`/`lgbm`) vs `cbase_reactive` | `-0.101 s` ($p = 0.004847$) | `-0.164 s` ($p = 0.000775$) | **`-0.436 s` ($p_{\text{wilcox}} = 0.003365$)** |
| `proposed_lam_2.00` (`xgb`/`lgbm`) vs `spark_default` | `-0.101 s` ($p = 0.004847$) | `-0.164 s` ($p = 0.000775$) | **`-0.643 s` ($p_{\text{wilcox}} = 0.020813$)** |
| `proposed_lam_2.00` (`xgb`/`lgbm`) vs `base_paper` | `-0.104 s` ($p = 0.004847$) | `-0.170 s` ($p = 0.000775$) | **`-0.598 s` ($p_{\text{wilcox}} = 0.018234$)** |

![Pareto Lambda Sweep](figures/pareto_lambda_sweep.png)

![Per-Workload Breakdown](figures/workload_breakdown.png)

### 5.4 Phase 7: Live Placement & Speculation Approximation (`policy/live_controller.py`, `experiments/run_live_demo.sh`)

We implemented a real-time pre-launch telemetry scorer reading trailing `15 s` node JSONL samples and live Spark Master JSON (`:8080/json/`), then ran **5 live Spark 3.5.5 experiments** (`wordcount small`) under real cluster execution:

| Live Mode (`interference`) | Controller Action | Workload Time | Wall Time | Clones | Wasted Task-s | Tasks (`n1` / `n2`) |
|---|---|---:|---:|---:|---:|---:|
| `live_auto_spec` (`none`) | `no_spec` | `7.800 s` | `44.524 s` | `0` | `0.000 s` | `37` / `36` |
| `off` (`cpu_contend` on `n2`) | `static_off` | `12.483 s` | `89.229 s` | `0` | `0.000 s` | `68` / `5` |
| `default` (`cpu_contend` on `n2`) | `static_default` | `8.283 s` | `82.047 s` | `4` | `24.461 s` | `73` / `0` |
| **`live_auto_spec` (`cpu_contend` on `n2`)** | `proactive_tuned_speculation` | `8.696 s` | `62.499 s` | `3` | **`7.362 s`** (`-69.9%` vs `default`) | `73` / `0` |
| **`live_placement` (`cpu_contend` on `n2`)** | `live_placement` (`n1` only) | **`8.244 s`** | **`43.273 s`** | **`0`** | **`0.000 s`** | `73` / `0` |

- On healthy telemetry, the live controller kept speculation disabled (`0` clones, `0.000 s` waste); under `cpu_contend` (`p_xgb = 0.9255–0.9363`, `p_lgbm = 0.9349–0.9421` on `n2`), `live_auto_spec` cut live wasted compute by `69.9%` vs. `spark_default` (`24.461 s → 7.362 s`) while cutting wall time by `19.5 s`, and `live_placement` avoided degraded `n2` completely (`43.273 s` wall time, `0.000 s` waste).

### 5.5 Out-of-Domain Generalization on HiBench-Suite Workloads (`experiments/hibench_suite.py`)

Because upstream `Intel-bigdata/HiBench` targets Scala 2.11 / legacy Spark and requires Maven (not installed on the host), we implemented Spark-3.5.5-native HiBench equivalents (`terasort`, `sql_join`, `ml_kmeans`, `pagerank`) across `10` live cluster runs (`none` vs. `cpu_contend`, `spec=off`/`default`, `2,031` unseen tasks, `415` stragglers):
- **Zero-shot frozen classifier generalization:** **`lgbm_full`** reached **ROC-AUC `0.8999`**, **PR-AUC `0.7351`**, **`F1 = 0.7219`** (`Recall = 0.7880`), and **`xgb_full`** reached **ROC-AUC `0.8939`**, **PR-AUC `0.6906`**, **`F1 = 0.5947`** (`Precision = 0.7114`), outperforming `baseline_cpu_busy_thr` (`ROC-AUC 0.6162`, `PR-AUC 0.4028`, `F1 0.3016`). (Caveat: the frozen duration regressor achieved zero-shot `duration_r2 = -0.0965` / `MAE = 248.8 ms` on unseen iterative `KMeans`/`PageRank` stages, since its scale ratios were trained only on `wordcount`/`sort`/`groupby`.)
- **End-to-end replay across the `8` HiBench `spec=off` runs:** Proposed proactive cloning ($\lambda = 1.50\text{–}2.00$, both XGBoost & LightGBM) achieved **`12.738 s`** mean job time (`150.396 s` waste) vs. `spark_default` (`12.980 s` / `144.647 s`), `base_paper` (`13.691 s`), `cbase_reactive` (`13.780 s`), and `no_spec` (`15.925 s`).

### 5.6 Interactive FastAPI & Streamlit Dashboard (`dashboard/`)

- Built `dashboard/api.py` (FastAPI REST API + interactive web UI on port `8501`: `/health`, `/api/overview`, `/api/live`, `POST /api/predict`, `/api/figures/*`), `dashboard/streamlit_app.py` (multi-tab analytics & what-if playground on port `8502`), and `dashboard/run_dashboards.sh`. Verified live HTTP `200 OK` responses across all endpoints (`p_xgb = 0.9514` contended → `CLONE`; `0.0452` clean → `NO CLONE`).

### 5.7 Physical Two-Laptop Cluster Deployment & Verification (`CLUSTER_MODE="two_node"`)

To validate the single-config abstraction beyond single-laptop pseudo-nodes, we deployed and verified the cluster across **two physical WSL2 Ubuntu laptops** over a shared `172.16.71.0/24` LAN (`dfs.replication=2`):
- **Topology & Role Abstraction (`cluster/cluster.env`, `cluster/local.env`, `cluster/common.sh`):**
  - **Main (`n1`, `172.16.71.18:7078`, user `vilasith`):** HDFS NameNode + DataNode 1, Spark Master (`:7077`), Worker `n1` (`4` cores, `3g`), Driver, and local `1.0 Hz` telemetry collector.
  - **Worker (`n2`, `172.16.71.100:7079`, user `e_ritesh`):** HDFS DataNode 2, Spark Worker `n2` (`4` cores, `3g`), and SSH-dispatched `collector.py` / `stress-ng` interference (`cpu_contend`, `disk_contend`).
- **Multi-Host Bring-Up Fixes Resolved:**
  1. *Network isolation & DNS stalls:* Bypassed campus Wi-Fi (`11.12.0.0/19`) client isolation via a non-isolated `172.16.71.0/24` hotspot with inbound Windows Firewall allow rules and Cloudflare WARP disabled; added `/etc/hosts` mappings on both laptops to eliminate `20–40 s` Hadoop reverse-DNS RPC stalls (`150 s` safe-mode delay).
  2. *Multi-user PySpark executor path (`cluster/setup_spark.sh`):* Hardcoding `PYSPARK_PYTHON="/home/vilasith/bigdata/venv/bin/python"` broke executors on `e_ritesh`; updated `spark-env.sh` to prepend each node's `${VENV_DIR}/bin` to `PATH` and set `PYSPARK_PYTHON="python3.11"`.
  3. *Multi-user HDFS permissions & SSH backgrounding:* Enabled `dfs.permissions.enabled=false` (`setup_hdfs.sh`) and `hdfs dfs -chmod -R 777 /telemetry /spark-logs` so `e_ritesh` can write `n2` telemetry to HDFS; fixed `&& ... &` bash precedence in `run_experiment.sh`/`run_hibench.sh`/`run_live_demo.sh` using `; setsid ...` so SSH channels return immediately; updated `telemetry/collector.py` (`upload_to_hdfs`) to run `hdfs dfs -put -f` from `local_path.parent` using the basename so spaces in OneDrive paths do not break FsShell.
- **Verified Two-Laptop Results:**
  - **Cluster smoke test (`cluster/smoke_test.py`):** `hdfs.sh status` showed `Live datanodes (2)` (`hdfs fsck /datasets/wordcount_small` reported `HEALTHY`, `0` missing/corrupt blocks), `spark.sh status` showed `aliveworkers: 2` (`8` cores, `6,144 MB`), and `smoke_test.py` completed `16/16` tasks in `4.69 s` across both laptops (`12` tasks on `172.16.71.18`, `4` tasks on `172.16.71.100`).
  - **Five live `wordcount small` (`spec=off`) runs across clean, CPU, disk, network `tc netem`, and mid-job DataNode kill (`n2` = `172.16.71.100`):**

| Run | Condition on `n2` | `wall_s` | `workload_s` | `n1` (`172.16.71.18`) tasks / med / max | `n2` (`172.16.71.100`) tasks / med / max | `app_id` |
|---|---|---:|---:|---|---|---|
| `r01_2n` | `none` (clean) | `43.264 s` | `13.880 s` | `64` / `377.5 ms` / `1,778 ms` | `9` / `3,811.0 ms` / `4,814 ms` | `app-20261219051752-0001` |
| `r02_2n` | `cpu_contend` (`stress-ng --cpu 16`) | `43.340 s` | `6.902 s` | `69` / `152.0 ms` / `1,351 ms` | `4` / `4,464.5 ms` / `4,567 ms` | `app-20261219051915-0002` |
| `r03_2n` | `disk_contend` (`stress-ng --hdd 4`) | `35.965 s` | `9.734 s` | `50` / `341.0 ms` / `1,622 ms` | `23` / `928.0 ms` / `4,504 ms` | `app-20261219052037-0003` |
| `r04_netem_2n` | `tc netem` (`50ms±15ms`, `2%` loss on `eth0`) | `47.576 s` | `10.349 s` | `47` / `451.0 ms` / `1,608 ms` | `26` / `1,000.5 ms` / `3,035 ms` | `app-20261219055025-0005` |
| `dnkill_2n` | `datanode_kill` (stopped at `05:46:34Z`) | `42.274 s` | `5.869 s` | `69` / `145.0 ms` / `1,506 ms` | `4` / `3,163.0 ms` / `3,178 ms` | `app-20261219054627-0004` |

  - **`1.0 Hz` HDFS telemetry signal separation (`n1` vs. `n2`) & fault-tolerance observations:**
    - *CPU contention (`r02_2n`):* `n2` `cpu_busy_pct` averaged **`99.98%`** (vs. `20.84%` on `n1`), while `n1` absorbed `69/73` tasks (`6.902 s` workload).
    - *Disk contention (`r03_2n`):* `n2` `disk_busy_ms_s` averaged **`1,002.16 ms/s`** (`18.363 MB/s` write vs. `4.79 ms/s` / `0.037 MB/s` on `n1`).
    - *Network delay/loss (`r04_netem_2n`):* `tc netem` (`50 ms ± 15 ms`, `2%` loss on `eth0`) reduced `n2` network throughput (`0.539 → 0.331 MB/s`) and `n1` throughput (`1.091 → 0.613 MB/s`), pushed `wall_time_s` to **`47.576 s`** (highest across all 5 runs), and increased Output Shuffle Stage (`Stage 6`) median latency **`3.7×–8.1×`** (`83.0 ms` clean / `38.0 ms` CPU → **`306.5 ms`** median, `1,221.0 ms` max).
    - *DataNode-kill fault tolerance (`dnkill_2n`):* `DataNode 2` on `172.16.71.100` was stopped mid-job at `05:46:34Z` (`15 s` after launch, prior to `wordcount` HDFS Parquet reads at `05:46:43Z–05:47:01Z`). With `dfs.replication=2`, Spark read all replicated blocks cleanly from `DataNode 1` (`172.16.71.18`) and completed with **`exit_code = 0`** and **`0` failed tasks**; restarting `DataNode 2` restored `NumLiveDataNodes: 2`.
    - *Natural hardware heterogeneity:* Even in `r01_2n` (`none`), `n2` ran ~`10×` slower per task (`3,811.0 ms` median vs. `377.5 ms` on `n1`), explaining why `n1`-heavy runs (`r02_2n`, `dnkill_2n`) achieved shorter total `workload_s` when `n2` processed only `4` tasks.

![Two-Node Task and Stage Profile](figures/two_node_task_and_stage_profile.png)

![Two-Node Telemetry Signals](figures/two_node_telemetry_signals.png)

---

## 6. Key Findings, Limitations & Honest Caveats

1. **Work-conserving tail scheduling matters:** Cloning onto healthy nodes *before* pending unstarted tasks drain (and/or gating the slower node) hurt job times on moderate interference (`cpu_medium`/`cpu_heavy`) by starving healthy slots of normal work. Work-conserving proactive cloning (`proposed_tail`) lets healthy nodes drain pending work first and triggers proactive clones immediately when pending empties—avoiding Spark's `75%` + `1.5×` reactive wait and eliminating clean-run false clones (`0.000 s` clean waste for $\lambda \ge 0.80$ vs `1.30–1.47 s` across reactive baselines).
2. **Magnitude of gain over reactive Spark:** On `24`-partition stages across `2` pseudo-nodes, the healthy node (`n1`) already processes ~`83%` of tasks while `n2` handles `4` tasks, so reactive `spark_default` already captures most of the raw makespan reduction (`8.548 s → 7.815 s`). The proactive policy yields a statistically significant additional speedup (`7.815 s → 7.714 s`, Wilcoxon $p = 0.0048$) **while simultaneously cutting wasted task-seconds** at $\lambda = 1.50\text{–}2.00$ (`262.7 s → 249.9–252.6 s`, interfered Wilcoxon $p \le 0.021$) and offering an explicit $\lambda$ knob down to `112.4–113.2 s` waste (`-57%`).
3. **Pseudo-node vs. two-laptop scope:** The full `125`-run training/evaluation grid and `27`-run Phase 8 benchmark ran on the controlled two-pseudo-node testbed (identical hardware per node). Section 5.7 verified physical two-laptop HDFS (`replication=2`), Spark execution, remote SSH telemetry, `cpu_contend`, `disk_contend`, `tc netem` network delay/loss, and the live mid-job DataNode-kill fault-tolerance demo, exposing real cross-laptop hardware heterogeneity (`n2` slower than `n1` even when idle).
4. **External tooling scope:** Upstream `Intel-bigdata/HiBench` Scala 2.11 assembly requires Maven and was substituted cleanly with Spark-3.5.5-native HiBench equivalents (`experiments/hibench_suite.py`). Chrome DevTools remote debugging was not active for live visual browser inspection, so the FastAPI & Streamlit dashboards were verified via `TestClient` and live HTTP `200 OK` checks.
