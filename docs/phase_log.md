# Phase-by-Phase Engineering Log (Decisions, Failures, Fixes & Results)

This log tracks every step taken across phases — including failures, root causes, fixes, reasoning, and verified checkpoints. Updated after every phase/milestone.

---

## Phase 0 — Environment & Workspace Decisions (2026-12-05)

### Steps Taken & Reasoning

1. **Cloned repository and imported handoff specifications (`AGENTS.md`, `docs/plan.md`)**
   - **Action:** Cloned `eRITESH-ai/proactive-spark-Big_Data_Analysis-` and placed `AGENTS.md` at the repo root and `plan.md` under `docs/`.
   - **Reasoning:** Keeps fixed design decisions (run-level split, pre-launch telemetry window, cost-aware rule, baselines) and repo structure consistent across sessions.
   - **Outcome:** **Success.**

2. **Moved active project directory out of OneDrive to `C:\Capstone-Project`**
   - **Action:** Copied the workspace from `OneDrive\...\Capstone-Project` to `C:\Capstone-Project\proactive-spark-Big_Data_Analysis-`, while keeping Hadoop/Spark binaries, Python venv, and HDFS data under `~/bigdata/` on WSL2 ext4.
   - **Reasoning:** OneDrive sync causes file-locking and Windows 9P (`/mnt/c`) is slow for HDFS block storage and Spark shuffle/local I/O. Keeping code on `C:\Capstone-Project` and runtime storage on WSL2 ext4 avoids both issues.
   - **Outcome:** **Success.**

3. **Raised WSL2 RAM limit from `7 GiB` to `11 GB`**
   - **Problem found:** Host has `15.31 GB` RAM, so WSL2 defaulted to 50% (`7 GiB`, `6 GiB` available), which would OOM/swap when running two Spark Workers, NameNode, DataNode, Spark Driver, and OS together.
   - **Action & Reasoning:** Created `C:\Users\18SS0\.wslconfig` with `memory=11GB` and ran `wsl --shutdown`. Leaves ~4.3 GB for Windows while giving Spark + HDFS enough headroom.
   - **Outcome:** **Success.** `free -g` in Ubuntu confirmed `10` GiB RAM + `3` GiB swap.

4. **Audited physical CPU topology (`lscpu -e`) for pseudo-node core pinning**
   - **Action & Reasoning:** Inspected `lscpu -e` on Ryzen 7 7735HS (8 physical cores / 16 logical threads). Confirmed consecutive pairs `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)` are SMT siblings sharing physical cores `0..3`. Assigned `0-3` (physical cores `0–1`) to pseudo-node `n1`, `4-7` (physical cores `2–3`) to pseudo-node `n2`, and `8-15` (physical cores `4–7`) to OS/HDFS/Spark Master/Driver/collector in `cluster/cluster.env`.
   - **Why:** If `n1` and `n2` shared SMT siblings on the same physical core, `stress-ng` on `n2` would steal execution pipelines from `n1`. Leaving `8-15` free prevents interference on `n2` from starving HDFS or the Driver.
   - **Outcome:** **Success.**

5. **Aligned Java 11 and Python 3.11 without breaking Ubuntu 26.04**
   - **Problem found:** WSL2 Ubuntu 26.04 had OpenJDK `17.0.21.1` and system Python `3.14.4` (and Ubuntu 26.04 apt repos do not carry `python3.11` / `python3.10`). PySpark 3.5.x is not safe on Python 3.14, and removing `/usr/bin/python3` breaks Ubuntu's `apt`.
   - **Action & Reasoning:** User installed `openjdk-11-jdk` (`11.0.33.1`) and purged `openjdk-17-*`. Installed `uv 0.13.13` in user space (`~/.local/bin`) and standalone `Python 3.11.18` (`~/bigdata/venv`) for Spark/ML without touching system Python.
   - **Outcome:** **Success.**

---

## Phase 1 — HDFS & Spark 3.5.5 Two-Pseudo-Node Cluster (2026-12-05)

### Steps Taken, Failures & Fixes

1. **Detected bytecode mismatch in pre-existing Hadoop `3.5.0`**
   - **Failure/Risk caught:** Found an older `/usr/local/hadoop` (`3.5.0`) installation with `~/.bashrc` and `hadoop-env.sh` pointing `JAVA_HOME` to removed Java 17. Inspecting `hadoop-common-3.5.0.jar` with `javap` showed `major version: 61` (Java 17 bytecode), which cannot run under Java 11 (`UnsupportedClassVersionError`).
   - **Action & Reasoning:** Installed **Hadoop 3.3.6** in `~/bigdata/hadoop-3.3.6` (matches `AGENTS.md` and Spark 3.5's bundled Hadoop 3.3 client jars), removed user-owned `~/hadoopdata` and `~/downloads/hadoop-3.5.0.tar.gz`, and updated `~/.bashrc`. (`/usr/local/hadoop` is root-owned and left for `sudo rm -rf /usr/local/hadoop`.)
   - **Outcome:** **Success.**

2. **Configured and verified HDFS (`cluster/cluster.env`, `cluster/setup_hdfs.sh`, `cluster/hdfs.sh`)**
   - **Action & Reasoning:** Single-sourced all paths/ports/cores in `cluster/cluster.env`; configured `fs.defaultFS=hdfs://localhost:9000`, `dfs.replication=1`, `dfs.blocksize=67108864` (64 MB), formatted NameNode in `~/bigdata/hdfs/`, and pinned `NameNode` + `DataNode` to `8-15`.
   - **Outcome (Checkpoint 1):** **Success.** `jps` showed `NameNode` + `DataNode`, `hdfs dfsadmin -report` showed 1 live DataNode, `/spark-logs` created, and `hdfs fsck / -files -blocks -locations` reported `Status: HEALTHY`.

3. **Failure — Spark smoke test failed with HDFS `Connection refused` (`task-116`)**
   - **What happened:** After installing `spark-3.5.5-bin-hadoop3` and `pyspark==3.5.5` (`cluster/setup_spark.sh`, `cluster/spark.sh`, `cluster/smoke_test.py`), Spark Master and both Workers (`localhost:7078` and `localhost:7079`) started cleanly, but `smoke_test.py` failed on `EventLogFileWriter` with `Connection refused` to `localhost:9000`.
   - **Root cause:** WSL2 automatically suspends/stops background daemons when no interactive WSL terminal remains open between runs, so HDFS `NameNode`/`DataNode` from Checkpoint 1 had stopped. Spark also logged a warning resolving hostname `VilasithPC` (`127.0.1.1`) to `10.255.255.254`.
   - **Fix & Reasoning:** Added `SPARK_LOCAL_IP="127.0.0.1"` in `cluster.env`/`spark-env.sh` and made scripts check `jps` and start HDFS (`hdfs.sh start` + `safemode wait`) before starting Spark jobs.
   - **Outcome (Checkpoint 2, `task-121`):** **Success.** `smoke_test.py` (`app-20261205072727-0001`) ran 16 tasks — **8 tasks on `cpus=0-3` (`n1`)** and **8 tasks on `cpus=4-7` (`n2`)** verified via `/proc/<pid>/status` (`Cpus_allowed_list`) — and wrote `/spark-logs/app-20261205072727-0001` (`152,236` bytes) to HDFS.

---

## Phase 2 — Uniform Workloads, Runner, Interference & Go/No-Go (2026-12-05)

### Steps Taken, Failures & Fixes

1. **Built Phase 2 pipeline & installed `stress-ng 0.20.01`**
   - **Files:** `.gitignore`, `experiments/generate_data.py` (uniform Parquet inputs for `wordcount`, `sort`, `groupby`), `experiments/workloads.py` (AQE disabled via `spark.sql.adaptive.enabled=false` to keep partition/stage counts deterministic), `experiments/interference.sh` (`stress-ng` pinned to target node CPUs), `experiments/run_experiment.sh`, and `experiments/inspect_run.py`.
   - **Reasoning:** Uniform inputs prevent data skew from masquerading as node stragglers; disabling AQE ensures clean apples-to-apples stage comparison and valid replay traces later.

2. **Failure 1 (`task-155`): `SparkSession.range(..., numSlices=...)` `TypeError`**
   - **Root cause:** Passed `numSlices` (the `sc.parallelize` keyword) instead of `numPartitions` to `spark.range(...)` in `generate_data.py` (and fixed `F.cast` -> `F.col(...).cast(...)`).
   - **Fix:** Updated to `numPartitions=num_parts`.

3. **Failure 2 (`task-160`, `r01–r03`): Default speculation launched `0` backup tasks & map coalescing**
   - **What happened:** Under `cpu_heavy` on `n2`, Spark logged `Marking task ... (on localhost) as speculatable`, yet launched **0 speculative tasks** (`workload_s`: `53.76s` off vs `54.18s` default). Also, Stage 1 had only 4–8 map tasks instead of 24.
   - **Root causes:**
     1. Spark refuses to schedule a speculative attempt on the **same host** (`localhost`) as a running attempt; both pseudo-node workers were bound to `--host localhost`.
     2. Default `spark.sql.files.maxPartitionBytes` (128 MB) coalesced the 24 uniform `~895 KB` Parquet files into 4–8 map splits.
   - **Fix & Reasoning:**
     - Assigned distinct loopback IPs in `cluster/cluster.env`: `NODE1_HOST="127.0.0.1"` (`n1`) and `NODE2_HOST="127.0.0.2"` (`n2`, verified via `ping` on `lo`).
     - Updated `experiments/inspect_run.py` to map Executor IDs to `node_id` via `Log Urls` (`:8081` vs `:8082`), because Spark assigns Executor ID `0`/`1` dynamically by registration order.
   - **Outcome:** With `127.0.0.1` vs `127.0.0.2`, Spark default speculation immediately launched 4 speculative tasks onto `n1`, cutting `wordcount` runtime from `45.811 s` (`off`) to `24.290 s` (`default`).

4. **Failure 3 (`task-178`, `r01_v2–r03_v2`): Artificial skew from `maxPartitionBytes=512 KB`**
   - **What happened:** Clean run `r01_v2` had `48` Stage 1 tasks instead of `24`, with `8` tasks taking `9–17 s` and the rest `< 1 s`.
   - **Root cause:** Each Parquet part file is `~895 KB` with a single row group. Setting `maxPartitionBytes=524288` (`512 KB`) split every file into two partitions: one full partition (`0–512 KB`, reading all 25,000 rows) and one empty partition (`512–895 KB`, reading 0 rows).
   - **Fix & Reasoning:** Set both `spark.sql.files.maxPartitionBytes` and `spark.sql.files.openCostInBytes` to `16777216` (`16 MB`) in `experiments/workloads.py`. Since each file is `< 16 MB` and `file_size + openCost > 16 MB`, Spark creates **exactly 1 task per Parquet file** with zero splitting and zero coalescing.

5. **Failure 4 (`task-188` & `task-209`, `v3/r01`): Clean-run JVM/Janino cold-start tail (`9.78 s` / `16.89 s`)**
   - **What happened:** Even with 24 uniform files, the first wave of 4 tasks on each fresh executor JVM paid ~8–15s for Parquet vectorized decoding + Janino Catalyst codegen warmup (`r01_v3` Stage 1 `median=1,049 ms`, `max=9,784 ms`; `groupby` `r01` `median=2,839 ms`, `max=16,887 ms`). Left unfixed, `> 1.5x` clean baseline would mislabel JIT warmup tasks as stragglers.
   - **Fix & Reasoning:** Added `warmup_executors` in `experiments/workloads.py` (reads a cached 8-partition `/datasets/_warmup` Parquet table with `sha2` + `groupBy` tagged `warmup`, excluded from `inspect_run.py` stats).
   - **Outcome:** Clean-run task durations tightened sharply:
     - `wordcount small` (`r01_v6`): `7.816 s` total; `n2` max `1,918 ms` (36 tasks), `n1` max `2,026 ms` (37 tasks); Stage 4 `median=1,367 ms`, `max=2,026 ms` (`1.48x` median).
     - `groupby small` (`r01_v5`): `12.741 s` total; `n2` max `3,955 ms` (26 tasks), `n1` max `3,740 ms` (23 tasks).

6. **Failure 5 (`task-237` & `task-242`, `v6`): Interference strength & `minRegisteredResourcesRatio=0.0`**
   - **What happened:**
     - Under `cpu_heavy` (`stress-ng --cpu 8`), `wordcount small` took `7.978 s` (`off`) vs `7.627 s` (`default`), because `n2`'s 4 tasks finished in `4.59 s` before `n1` finished its 20 tasks (~`7 s`).
     - Switching to `cpu_contend` (`stress-ng --cpu 16 --cpu-method matrixprod`) slowed `n2`'s JVM startup enough that Spark started and finished the entire job on `n1` alone (`73` tasks on `n1`, **`0` on `n2`**) because `spark.scheduler.minRegisteredResourcesRatio` defaults to `0.0`.
   - **Fix & Reasoning:** Added `spark.scheduler.minRegisteredResourcesRatio 1.0` and `spark.scheduler.maxRegisteredResourcesWaitingTime 60s` to `cluster/setup_spark.sh` (`spark-defaults.conf`) so the Driver waits for both `n1` and `n2` executors before scheduling Stage 0.

7. **Success — Final Phase 2 Go/No-Go Checkpoint Passed (`task-256`, `v7`)**
   - **`wordcount small` (`none`, `spec=off`, `r01_v7`):** `7.168 s` workload (`n1`: 33 tasks, max `2,320 ms`; `n2`: 40 tasks, max `2,369 ms`).
   - **`wordcount small` (`cpu_contend` on `n2`, `spec=off`, `r02_v7`):** `10.713 s` workload (+49.5%); `n2` ran 4 tasks taking `7,834–7,891 ms` (vs Stage 4 median `730.5 ms`, `n1` max `1,578 ms`) — clear straggler tail.
   - **`wordcount small` (`cpu_contend` on `n2`, `spec=default`, `r03_v7`):** `7.119 s` workload (-33.5% vs `off`); Spark launched `4` speculative clones onto `n1` (`max 1,621 ms`), killing the 4 slow attempts on `n2` (`19.698 s` wasted task-seconds).
   - Also verified `sort small` (`40.800 s`, exit `0`) and `groupby small` (`12.741 s`, exit `0`).

---

## Phase 3 — Per-Node Telemetry Collector & HDFS/Parquet Pipeline (2026-12-05)

### Steps Taken, Failures & Fixes

1. **Installed telemetry dependencies & verified clock synchronization**
   - **Action & Reasoning:** Added `requirements.txt` and installed `psutil 7.2.2` and `requests 2.34.2` into `~/bigdata/venv` via `uv`. Verified clock status via `telemetry/check_clock.sh` (`chronyc tracking`: Stratum 1 PHC0, `0.000000480 s` offset on single-node WSL2).
   - **Outcome:** **Success.**

2. **Built config-driven collector & Parquet ETL (`telemetry/config.py`, `telemetry/collector.py`, `telemetry/to_parquet.py`)**
   - **Design & Reasoning:**
     - `telemetry/config.py` loads `node_id` -> `(host, cpus, worker_port, worker_webui_port)` from `cluster/cluster.env` so nothing is hard-coded for pseudo-node vs two-laptop mode.
     - `telemetry/collector.py` samples every `1.0 s`: per-core CPU (`user`, `system`, `iowait`, `steal`, `idle`, `busy`, `max_core_busy`) restricted to that node's assigned CPUs; system load/memory/disk/network deltas; subtree process metrics (Worker JVM + Executor JVM + Python child tasks); and Spark Worker/Driver REST API metrics (`spark_active_tasks`, `spark_completed_tasks_s`, `spark_gc_time_ms_s`, `spark_exec_mem_used_mb`, `spark_shuffle_read_mb_s`, `spark_shuffle_write_mb_s`).
     - Integrated collectors into `experiments/run_experiment.sh` (pinned to `SYSTEM_CPUS` `8-15`, starting `PRE_LAUNCH_S=15` seconds before `spark-submit` so `W = 15-30 s` pre-launch windows exist for every task).
     - `telemetry/to_parquet.py` loads raw HDFS JSONL (`hdfs:///telemetry/raw/dt=*/hour=*/node=*/*.jsonl`), deduplicates on `(node_id, ts_ms, run_tag)`, and writes partitioned Parquet to `hdfs:///telemetry/parquet/` partitioned by `(dt, hour, node_id)`.

3. **Failure 1 (`task-297`, `r02_t1`): `1.0 s` sampling loop stalled `23 s` & missed entire Spark job**
   - **What happened:** In `r02_t1` (`wall_s=78.421 s`, `workload_s=8.633 s`), the collector only wrote `19` samples and recorded `spark_active_tasks = 0` across all 19 samples, with a `23 s` timestamp gap (`09:48:41` -> `09:49:04`) right over the job.
   - **Root cause:** `upload_every_s = 15.0` ran `hdfs dfs -put -f ...` synchronously inside the sampling loop, spawning a Hadoop CLI JVM every `15 s` that blocked sampling for `15–23 s`.
   - **Fix & Reasoning:** Changed `--upload-every` default to `0.0` (upload to HDFS cleanly on exit) so the `1.0 s` loop does zero JVM spawns mid-run.

4. **Failure 2 (`task-297`, `r01_t1` & `r02_t1`): `spark_ctx_involuntary_s` reported `0.0`**
   - **Root cause:** `psutil.Process.num_ctx_switches()` on Linux reads `/proc/<pid>/status` only for the main thread (the JVM launcher thread sitting idle in `pthread_join`), missing all JVM worker/GC threads under `/proc/<pid>/task/*/status`.
   - **Fix & Reasoning:** Replaced `num_ctx_switches()` with `_read_proc_ctx_switches()` reading `voluntary_ctxt_switches` and `nonvoluntary_ctxt_switches` across `/proc/<pid>/task/*/status`.

5. **Success — Phase 3 Checkpoint Verified (`task-339`, `r01_t2`, `r02_t2` + Parquet ETL)**
   - **`r01_t2` (`none`, `spec=off`, `workload_s=6.581 s`):** Captured `54` samples over `53.0 s` on `n1` and `62` samples over `61.0 s` on `n2` (exact `1.00 Hz`), `max_active_tasks = 5` on both, `avg_cpu_busy = 29.0% / 24.7%`, `avg_spark_cpu = 112.5% / 95.7%`, `avg_invol_ctx_s = 80.6 / 66.3`, `max_gc_ms_s = 354.9 / 423.8`.
   - **`r02_t2` (`cpu_contend` on `n2`, `spec=off`, `workload_s=11.580 s`):** Captured `115` samples over `114.0 s` on `n1` and `125` samples over `124.0 s` on `n2` (exact `1.00 Hz`). Pre-launch (`has_active_tasks=false`): `n2` showed `100.0%` `cpu_busy` vs `19.4%` `spark_proc_cpu` (`40.3/s` involuntary ctx switches), while `n1` showed `9.2%` `cpu_busy`. In-job (`has_active_tasks=true`): `n1` got `263.1%` `spark_proc_cpu` vs `64.5%` on `n2`, and `n2` hit `max_gc_ms_s = 2,119.5` vs `443.9` on `n1`.
   - **Parquet ETL:** `telemetry/to_parquet.py` wrote `356` deduplicated rows into `hdfs:///telemetry/parquet/dt=2026-12-05/hour=10/node_id={n1,n2}/`.

---

## Phase 4 — Task Dataset Construction, Pre-Launch Join & Run-Level Split (2026-12-05)

### Steps Taken, Failures & Fixes

1. **Built `model/build_dataset.py` and installed ML data dependencies**
   - **Action & Reasoning:** Installed `pandas 3.1.2`, `pyarrow 26.0.1`, and `scikit-learn 1.9.1` into `~/bigdata/venv` (`requirements.txt`). Implemented `model/build_dataset.py` to:
     1. Parse HDFS Spark event logs excluding `warmup` stages and mapping `Executor ID` -> `node_id` via `Log Urls` + `cluster.env`.
     2. Order stages deterministically by `stage_idx` within each workload (since `Stage ID` shifts depending on whether `_warmup` was created).
     3. Compute pre-launch scheduler state at `t0 = launch_time_ms` (`stage_progress_at_t0`, `evlog_active_tasks_node_at_t0`, `evlog_active_tasks_other_at_t0`) strictly using `launch < t0` / `finish <= t0`.
     4. Impute `bytes_total` on killed speculative attempts with the stage's non-killed median (prevents partial-read byte leakage).
     5. Join strictly pre-launch telemetry `[t0 - 15s, t0]` (and short `[t0 - 5s, t0]`) for both the target node (`w15_*`) and the sibling node (`other_w15_*`, needed for Phase 6 clone duration estimation).
     6. Split strictly by `run_tag` (`train` / `val` / `test`) with assertions verifying zero run overlap, then compute clean-run normalized straggler labels (`slowdown_ratio > 1.5`) using **only clean `train` runs** for `clean_baseline_ms` and `clean_median_bytes`.

2. **Dry-run catch (`task-374`): short `0.9 s` clean tasks caused Wave-1 JIT false stragglers**
   - **What happened:** On the 2-run dry-run (`146` tasks, `0` dropped), `r01_t2` clean Stage 1 had 8/24 tasks at `~1.9–2.1 s` vs median `0.90 s` (`2.1–2.3x > 1.5x`) due to Wave-1 Parquet/split/explode overhead on very short tasks. Also `_warmup` (`160k` rows) took ~80 s under `cpu_contend`.
   - **Fix & Reasoning:** Increased steady compute in `experiments/workloads.py` (4 `sha2` rounds in `wordcount`, 3 in `groupby`) and shrank cached `_warmup_16k` to `16,000` rows. Verified clean `wordcount` (`r00_cal`) balanced across `n1` (`max 2,445 ms`, `38` tasks) and `n2` (`max 2,814 ms`, `35` tasks).

3. **Multi-run dataset grid (`experiments/collect_dataset_runs.sh`) & restart recovery**
   - **Design & Reasoning:** Defined a 25-run balanced grid across all 3 workloads (`wordcount`, `sort`, `groupby`), targeting **both `n1` and `n2`** (so the model cannot cheat by memorizing `node_id == n2`), across `none`, `cpu_light`, `cpu_medium`, `cpu_heavy`, and `cpu_contend`, plus 3 `spec=default` runs held out in `test` for Phase 6 replay validation.
   - **Interruption & Fix:** A server restart after 24/25 runs stopped `task-389`. Updated `collect_dataset_runs.sh` to skip runs whose `data/runs/<tag>.json` already had `exit_code: 0`, cleaned partial telemetry for the 25th run, and finished run 25 + `telemetry/to_parquet.py` + `model/build_dataset.py` (`task-404`).

4. **Success — Phase 4 Dataset & Leakage Audit Verified**
   - **Telemetry Parquet:** `4,259` rows written to `hdfs://localhost:9000/telemetry/parquet`.
   - **Task Dataset (`data/dataset/tasks_dataset.parquet`):** `1,837` tasks × `116` columns across `25` runs (`0` dropped for missing telemetry; `min w15_sample_count = 14`, `median = 15.0`).
   - **Zero-leakage & split checks:**
     - `max(w15_max_telem_ts_ms - launch_time_ms) = -2 ms`
     - `max(other_w15_max_telem_ts_ms - launch_time_ms) = -1 ms`
     - Run overlap across `train` / `val` / `test`: `0`
   - **Run-level splits:**
     - `train`: `11` runs, `779` tasks, `141` stragglers (`18.10%`)
     - `val`: `6` runs, `438` tasks, `103` stragglers (`23.52%`)
     - `test`: `8` runs, `620` tasks, `86` stragglers (`13.87%`)
   - **Signal separation (non-killed tasks):** Target node under `cpu_contend` had `96.6%` stragglers (`6.72x` median slowdown, `w15_non_spark_cpu_proxy = 83.64%`), `cpu_heavy` `95.8%` (`4.46x`, `73.28%`), `cpu_medium` `75.3%` (`1.97x`, `57.62%`), `cpu_light` `91.7%` (`2.03x`, `54.64%`), vs non-target nodes `5.9%–17.5%` (`0.56–0.99x`, `0.53–1.94%`).

---

## Phase 5 — Straggler Predictor (Baselines, Ablation & XGBoost) (2026-12-06)

### Steps Taken, Failures & Fixes

1. **Installed GBDT dependencies (`xgboost 3.2.0`, `lightgbm 4.7.0`, `joblib`) & resolved `libgomp.so.1` dependency**
   - **What happened (`task-425`):** `xgboost` imported cleanly, while `lightgbm` initially raised `OSError: libgomp.so.1: cannot open shared object file` because Ubuntu 26.04 minimal WSL2 lacks `libgomp1`.
   - **Action & Reasoning (2026-12-06 → 2026-12-07):** Initially kept `HistGradientBoostingClassifier` + `XGBoost` active while making `LightGBM` cleanly loadable once `libgomp1` is installed; on 2026-12-07, after `sudo apt-get update && sudo apt-get install -y libgomp1` was run in WSL2 Ubuntu, upgraded `model/train_predictor.py`, `policy/eval_phase8.py`, and `report/make_figures.py` to tune, save (`data/models/lgbm_predictor.joblib`), and map `lgbm_full` across Phases 5 and 8.

2. **Enforced strict pre-launch feature allow-list (`model/features.py`)**
   - **Design & Reasoning:** Used an explicit allow-list (`36` pre-launch node telemetry metrics + `11` pre-launch scheduler/task numerics + one-hot `workload` and `locality`). Explicitly excluded `node_id` (so the model cannot memorize `n1` vs `n2`), `interference`, `target_node`, `speculation`, `run_id`, and all post-launch outcome columns (`duration_ms`, `killed`, `failed`, `end_reason`, `clean_baseline_ms`).
   - Trained/evaluated on completed attempts (`killed == 0`, `failed == 0`): `train=779` (`141` stragglers), `val=438` (`103` stragglers), `test=608` (`74` stragglers; `test_spec_off=389` / `68` stragglers).

3. **Trained baselines, ablation (`telemetry-only` vs `full`), and tuned `xgb_full` strictly on `val`**
   - **Held-out `test` results (all non-killed `test` / `test_spec_off`):**
     - `baseline_cpu_busy_thr`: ROC-AUC `0.5236` (`0.5043`), PR-AUC `0.3208` (`0.3402`), F1 `0.2391` (`0.2143`), Brier `0.3002` — fails because clean Spark load also pushes CPU busy high.
     - `baseline_non_spark_cpu_thr`: ROC-AUC `0.5755` (`0.7000`), PR-AUC `0.3558` (`0.5194`), F1 `0.2588` (`0.2338`, Recall `0.1486`) — catches external CPU contention but misses Spark-load/GC/Wave-1 stragglers.
     - `logreg_full`: ROC-AUC `0.7067` (`0.6791`), PR-AUC `0.5567` (`0.5567`), F1 `0.5354` (`0.5133`), Brier `0.0765`.
     - `xgb_telemetry_only`: ROC-AUC `0.8483` (`0.7852`), PR-AUC `0.6124` (`0.6105`), F1 `0.6000` (`0.6000`), Brier `0.0724`.
     - `hist_gbdt_full`: ROC-AUC `0.8431` (`0.8404`), PR-AUC `0.6687` (`0.7157`), F1 `0.5379` (`0.5667`), Brier `0.0797`.
     - `xgb_full` (`max_depth=3`, `min_child_weight=3`, `reg_lambda=1.0`, `best_iteration=63`): **ROC-AUC `0.8445` (`0.8469`), PR-AUC `0.6386` (`0.6942`), F1 `0.6000` (`0.6047` at `0.5`), Brier `0.0719` (`0.0953`)**, batch inference **`13.18 µs/task`** (`5.237 ms` single-task).
     - `lgbm_full` (`max_depth=4`, `num_leaves=15`, `min_child_samples=15`, `reg_lambda=1.0`, `best_iteration=64`): **`val` ROC-AUC `0.9488`, PR-AUC `0.9084`, F1 `0.8586`** (slightly ahead of `xgb_full` `0.9461` / `0.9056` / `0.8515`); on held-out `test` (`test_spec_off`), **ROC-AUC `0.8247` (`0.8376`), PR-AUC `0.6204` (`0.6657`), Precision `0.7647` (`0.8049`), Recall `0.5270` (`0.4853`), F1 `0.6240` (`0.6055`), Brier `0.0750` (`0.0975`)**, with **~`3.2×–3.6×` faster inference** (**`4.11 µs/task` batch**, **`1.456 ms` single-task**). Saved `data/models/lgbm_predictor.joblib` and added `pred_prob_lgbm` to `data/models/predictions.parquet`.
   - **Top features & error analysis (`task-441`):**
     - Top two features were `w15_non_spark_cpu_proxy` (`0.1544`) and `evlog_active_tasks_node_at_t0` (`0.1285`), directly confirming active-task confound control.
     - On held-out `test` runs, `xgb_full` achieved **`11/11` (`100%`) recall** on degraded `cpu_contend` target-node tasks (`mean_prob = 0.861`, `med_prob = 0.936`), `12/17` on non-target stragglers during interference, and `16/46` on clean-run slow tasks. Saved `data/models/best_predictor.joblib` and `data/models/predictions.parquet`.

---

## Phase 6 — Duration Estimator, Cost-Aware Rule, Replay Simulator & λ Sweep (2026-12-06)

### Steps Taken, Failures & Fixes

1. **Built `policy/duration_model.py`**
   - **Design & Reasoning:** Trained two `XGBRegressor` models strictly on `train` (tuned on `val`):
     - `general_reg` predicting $\log(\text{slowdown\_ratio})$ across all completed attempts so scale-invariant slowdown multiplies cleanly by `clean_baseline_ms * norm_factor`.
     - `strag_reg` trained on `train` stragglers (`slowdown_ratio` floored at `1.5x`) to estimate $E[D_{\text{straggler}}(t, n)]$.
     - Evaluated sibling-node clone duration $E[D_{\text{clone}}(t, n_{\text{other}})]$ using `other_w15_*` telemetry and `evlog_active_tasks_other_at_t0` (strictly `<= t0`).
   - **Observed Accuracy:**
     - `val`: `ratio_mae = 0.2364`, `duration_mae = 139.4 ms`, **`R² = 0.9611`**.
     - `test`: `ratio_mae = 0.3201`, `duration_mae = 204.1 ms`, **`R² = 0.8972`**.

2. **Built trace-driven replay simulator (`policy/replay_sim.py`) & caught 2 simulator bugs**
   - **Counterfactual design:** To avoid circular "model grading itself" bias, simulator ground-truth task execution times come **only** from observed trace durations (recorded `duration_ms` on original node, empirical stage median `norm_duration_ms * norm_factor` on `other_node`), never from `duration_model`.
   - **Failure 1 (`task-465`): Node-mismatch & kill-requeue thrashing in `immediate` mode**
     - *What happened:* `proposed_proactive` ran slower (`13.025 s` vs `10.635 s` `no_spec` on interfered runs) and spawned `72` clones across 5 runs.
     - *Root causes:* (a) `proactive_approved` used `orig_node`'s telemetry even when `n2` counterfactually pulled a task originally recorded on `n1`; (b) killing `n2`'s slow tasks immediately freed `n2` slots to pull *more* `pending` tasks, which `n1` then cloned again in a loop.
   - **Failure 2 (`task-476`): Double-node gating deadlock (`inf` makespan at $\lambda = 0.05, 0.15$)**
     - *Root cause:* In `immediate_gate`, both `n1` and `n2` were added to `gated_nodes` at low $\lambda$, stranding `pending` tasks.
   - **Fix & Architectural Insight (`task-489`):**
     - Precomputed `est_saving` / `est_cost` independently for both `orig_node` and `other_node` (`est_saving_if_other_s`).
     - Enforced `len(gated_nodes) == 0` guard on `immediate_gate` and compared `immediate_gate` against **work-conserving `after_pending` (`proposed_tail`)**:
       - `immediate_gate` still degraded latency (`8.866–11.082 s`) because disabling the slower node hurt throughput on moderate interference (`cpu_medium`) and light shuffle stages.
       - **`proposed_tail` (work-conserving):** normal `pending` tasks always run first on healthy slots; as soon as `pending` empties, proactive clones launch immediately onto free `other_node` slots (skipping Spark's `75%` + `1.5x` reactive wait) whenever $S(t,n) > \lambda C(t)$.

3. **Success — Replay Validation & Policy Comparisons (`task-489`)**
   - **Validation against real `spec=default` (`r01_val` under `cpu_contend` on `n2`):**
     - `wordcount`: real `8.840 s` (`4` clones, `26.199 s` wasted) vs sim `10.025 s` (`4` clones, `33.367 s` wasted).
     - `sort`: real `9.901 s` (`4` clones, `21.655 s` wasted) vs sim `9.272 s` (`7` clones, `21.453 s` wasted).
     - `groupby`: real `10.637 s` (`4` clones, `32.812 s` wasted) vs sim `7.803 s` (`6` clones, `26.509 s` wasted).
   - **Held-out (`11` `val+test` `spec=off` runs) comparison & $\lambda$ sweep:**
     - `no_spec`: `mean = 8.825 s` (`P95 = 11.955 s`), `wasted = 0.000 s`
     - Reactive baselines (`spark_default`, `spark_tuned`, `base_paper`, `cbase_reactive`): all `mean = 8.584 s` (`P95 = 10.708 s`), `total_wasted = 41.362 s` / `50.353 s` / `48.846 s` / `49.357 s`
     - **`proposed_tail` ($\lambda = 2.00$):** **`mean = 8.513 s`** (`P95 = 10.694 s`), **`total_wasted = 40.057 s`** (`0.000 s` on all 6 clean runs) — **strictly beats all 4 reactive baselines on both job time and wasted task-seconds**
     - **`proposed_tail` ($\lambda = 0.25$):** **`mean = 8.427 s`** (`P95 = 10.553 s`), `total_wasted = 64.073 s` (`9.807 s` mean on interfered runs vs `10.103 s` reactive / `10.635 s` `no_spec`)
     - **`proposed_tail` ($\lambda = 3.00$):** `mean = 8.766 s`, **`total_wasted = 2.513 s`** (94% waste reduction vs `spark_default` while still faster than `no_spec`)

---

## Phase 8 — Frozen Multi-Repetition Grid, Significance Tests, Figures & Report (2026-12-06)

### Steps Taken & Results

1. **Collected 27-run frozen held-out evaluation grid (`experiments/collect_eval_grid.sh`)**
   - **Design & Reasoning:** To evaluate mean ± spread and paired statistical significance without touching training or validation data, froze `best_predictor.joblib`, `duration_models.joblib`, and `clean_baselines.json`, then collected `27` fresh `spec=off` runs (`wordcount`, `sort`, `groupby` × `{none, cpu_heavy, cpu_contend}` on `n2` × `3` repetitions `r01_p8..r03_p8`, `1,971` non-killed tasks, `284` stragglers, `14.41%` straggler rate).
   - **Outcome:** All `27/27` runs completed with `exit_code = 0`, zero overlap with `train`/`val`, zero missing telemetry, and `max(telem_ts - t0) <= 0` verified by `policy/eval_phase8.py`.

2. **Frozen predictor & duration estimator verification (`policy/eval_phase8.py`)**
   - **Classifier on 27 unseen runs:**
     - `baseline_cpu_busy_thr`: ROC-AUC `0.6375`, PR-AUC `0.4863`, F1 `0.4541`, Brier `0.2647`.
     - `baseline_non_spark_cpu_thr`: ROC-AUC `0.6349`, PR-AUC `0.4719`, F1 `0.4541`, Brier `0.1024`.
     - `xgb_full` (frozen): **ROC-AUC `0.9015`**, **PR-AUC `0.7694`**, F1 `0.6932`, **Brier `0.0630`** (`Precision = 0.7500`, `Recall = 0.6444`).
     - `lgbm_full` (frozen): ROC-AUC `0.8810`, PR-AUC `0.7383`, **F1 `0.7025`**, Brier `0.0677` (`Precision = 0.7722`, `Recall = 0.6444`).
   - **Duration estimator on 27 unseen runs:** `ratio_mae = 0.2522`, `duration_mae = 165.8 ms`, **`R² = 0.9536`**.

3. **Multi-repetition replay & paired significance tests (`policy/eval_phase8.py`)**
   - **All `27` runs (`9` clean + `18` interfered):**
     - `no_spec`: `8.646 ± 1.905 s` (`P95 = 11.556 s`), `0.000 s` wasted.
     - Reactive baselines: `spark_default` (`7.911 ± 1.353 s`, `265.340 s` total waste), `spark_tuned` (`7.909 ± 1.337 s`, `264.815 s`), `base_paper` (`7.915 ± 1.350 s`, `260.738 s`), `cbase_reactive` (`7.912 ± 1.353 s`, `261.509 s`).
     - `proposed_lam_1.50` (`xgb`): **`7.805 ± 1.351 s`** (`7.975 ± 1.144 s` on `18` interfered runs), **`245.029 s` total waste** (`0.000 s` on clean runs). Paired Wilcoxon job-time tests: `p = 0.000438` vs `no_spec`, `0.004853` vs `spark_default` & `cbase_reactive`, `0.004184` vs `base_paper`, `0.011322` vs `spark_tuned` (on interfered runs `p <= 0.0016` vs all 5 baselines).
     - `proposed_lgbm_lam_1.50`: **`7.805 ± 1.351 s`** (`7.975 ± 1.144 s` on `18` interfered runs), `245.478 s` total waste (`0.000 s` on clean runs); identical paired job-time Wilcoxon $p$-values (`0.004853` vs `spark_default`, `0.000935` on interfered runs).
     - `proposed_lam_2.00` (`xgb` and `lgbm`): `7.849 ± 1.375 s` (`p <= 0.0352` vs all baselines except `spark_tuned` `0.0615`; `p <= 0.0151` on interfered runs vs all 5), **`226.677 s` total waste** (`-14.6%` vs `spark_default`).
     - `proposed_lam_3.00` (`xgb` / `lgbm`): `8.579 ± 1.867 s` (`33.631 s` total waste, `-87.3%`) / `8.491 ± 1.778 s` (`56.494 s` total waste, `-78.7%`).

4. **Generated figures & final report (`report/make_figures.py`, `report/final_report.md`)**
   - Installed `matplotlib 3.11.2`, generated 4 charts in `report/figures/` (`pareto_lambda_sweep.png`, `predictor_roc_pr.png`, `workload_breakdown.png`, `replay_validation.png`), visually inspected them, adjusted Pareto annotation offsets + zero-clamped waste y-axis to eliminate label overlap, and added `LightGBM (Full Pre-Launch)` curves to both `predictor_roc_pr.png` and `pareto_lambda_sweep.png`.
   - Wrote and updated final technical report in `report/final_report.md`.

---

## Dataset Expansion (+100 Dev Runs) & Full Pipeline Retraining (2026-12-07)

### Steps Taken, Checks & Results

1. **Leakage-free Phase 8 isolation & balanced split update (`model/build_dataset.py`, `experiments/collect_expanded_runs.sh`)**
   - **Design & Reasoning:** To add `+100` fresh `spec=off` runs (`25 -> 125` dev runs) without leaking the untouched `27` Phase 8 runs (`*_p8`) from HDFS into training/validation/test:
     - Added `--exclude-suffix _p8` (default `"_p8"`) to `model/build_dataset.py`.
     - Updated `assign_run_splits()` so clean runs beyond 3/workload also follow the `["train", "train", "val", "train", "test"]` (~60/20/20) pattern rather than skipping `test`.
     - Built resumable `experiments/collect_expanded_runs.sh` with `100` new `spec=off` runs (`21` clean + `79` CPU-interfered across `cpu_light`, `cpu_medium`, `cpu_heavy`, `cpu_contend` targeting both `n1` and `n2` across `wordcount`, `sort`, `groupby`).
   - **Collection (`task-703`):** All `100/100` new runs finished (`exit_code = 0`), followed by `telemetry/to_parquet.py` writing `24,413` telemetry rows to `hdfs://localhost:9000/telemetry/parquet`.
   - **System-suspend audit (`sort__small__cpu_contend__n1__spec-off__r03_ds`):** Run #65 had `wall_time_s = 3135.046 s` due to host sleep; verified in rebuilt `tasks_dataset.parquet` that all `97` tasks in run #65 captured the full pre-launch telemetry window (`min w15_sample_count = 15`, `min other_w15_sample_count = 15`, `max dur = 8,088 ms`).

2. **Rebuilt 125-run dataset & verified zero leakage (`task-745`)**
   - **Dataset (`data/dataset/tasks_dataset.parquet`):** `125` runs, `9,113` tasks × `116` columns (`0` dropped for missing telemetry, `0` `_p8` runs included, `min w15_sample_count = 14`, `max(w15_max_telem_ts_ms - launch_time_ms) = 0 ms`).
   - **Run-level splits (`0` shared runs):**
     - `train`: `74` runs, `5,378` tasks, `1,293` stragglers (`24.04%`)
     - `val`: `24` runs, `1,752` tasks, `452` stragglers (`25.80%`)
     - `test`: `27` runs, `1,983` total tasks (`1,971` non-killed, `469` stragglers; `1,752` `test_spec_off`)

3. **Retrained Phase 5 predictor & Phase 6 duration/replay (`task-762`)**
   - **Phase 5 held-out `test` (`1,971` non-killed tasks, vs. previous 25-run dataset):**
     - `baseline_cpu_busy_thr`: ROC-AUC `0.6507`, PR-AUC `0.5521`, F1 `0.5778`, Brier `0.2764`
     - `baseline_non_spark_cpu_thr`: ROC-AUC `0.7017`, PR-AUC `0.5808`, F1 `0.5683`, Brier `0.1546`
     - `logreg_full`: ROC-AUC `0.9258`, PR-AUC `0.8624`, F1 `0.7685`, Brier `0.0787`
     - `xgb_telemetry_only`: ROC-AUC `0.8939`, PR-AUC `0.8073`, F1 `0.7425`, Brier `0.0898`
     - `hist_gbdt_full`: ROC-AUC `0.9491`, PR-AUC `0.9037`, F1 `0.8198`, Brier `0.0629`
     - `xgb_full` (`max_depth=5`, `min_child_weight=5`, `best_iteration=84`): **ROC-AUC `0.9501`** (`+0.1056`), **PR-AUC `0.9025`** (`+0.2639`), **F1 `0.8166` (`0.8193` at `0.5`)**, **Brier `0.0626`**, latency `4.89 µs/task` batch (`7.459 ms` single-task).
     - `lgbm_full` (`max_depth=3`, `num_leaves=7`, `reg_lambda=3.0`, `best_iteration=145`): **ROC-AUC `0.9436`** (`+0.1189`), **PR-AUC `0.8967`** (`+0.2763`), **F1 at `0.5` = `0.8160`**, **Brier `0.0652`**, **`4.5×` faster single-task inference** (`3.15 µs/task` batch, `1.664 ms` single-task).
   - **Phase 6 duration estimator & `48`-run `val+test` `spec=off` replay:**
     - Duration estimator: `val MAE = 162.4 ms` (`R² = 0.9289`), `test MAE = 154.7 ms` (`R² = 0.9296`, improved from `204.1 ms` / `0.8972`).
     - Replay across `48` held-out runs (`36` interfered + `12` clean): `proposed_tail` at $\lambda=1.50$ (`8.102 s`, `379.638 s` waste, `0.000 s` clean) and $\lambda=2.00$ (`8.231 s`, `311.528 s` waste) strictly beat all reactive baselines (`spark_default`: `8.235 s` / `396.866 s`; `base_paper` & `cbase_reactive`: `8.240 s` / `394.7–397.6 s`) and `no_spec` (`8.797 s`).

4. **Re-evaluated frozen 125-run models on untouched 27 Phase 8 runs & regenerated figures/report (`task-768`, `task-791`)**
   - **Frozen Phase 8 classifier (`1,971` non-killed tasks, `421` stragglers against clean `train` baselines):**
     - `lgbm_full`: **ROC-AUC `0.9297`**, **PR-AUC `0.8729`**, F1 `0.7884` (`Precision 0.7680`, `Recall 0.8100`), Brier `0.0640`.
     - `xgb_full`: ROC-AUC `0.9180`, PR-AUC `0.8703`, **F1 `0.7974`** (`Precision 0.8938`, `Recall 0.7197`), **Brier `0.0631`**.
     - Frozen duration estimator: `duration_mae = 148.7 ms`, **`R² = 0.9559`**.
   - **Phase 8 replay & significance:** Both `proposed_lam_1.50`/`2.00` (`xgb`) and `proposed_lgbm_lam_1.50`/`2.00` achieved `7.714 ± 1.341 s` mean job time (`252.589 s` / `249.873 s` total waste, `0.000 s` clean) vs. `spark_default` (`7.815 s` / `262.741 s`), achieving statistically significant reductions in **both** job time (Wilcoxon $p \le 0.0099$ all runs, $p \le 0.0019$ interfered runs across all baselines) and interfered-run wasted compute ($p = 0.003365$ at $\lambda = 1.50$; $p \le 0.0237$ at $\lambda = 2.00$).
   - Regenerated all 4 charts in `report/figures/` (with clean non-overlapping Pareto labels) and updated `report/final_report.md` and `docs/plan.md`.

---

## Deferred Optional Scope Completed — HiBench Suite, Phase 7 Live Controller & Dashboard (2026-12-07)

### Steps Taken, Findings & Results

1. **HiBench-Suite Workloads & Out-of-Domain Evaluation (`experiments/hibench_suite.py`, `experiments/collect_hibench.sh`, `experiments/eval_hibench.py`)**
   - **Tooling constraint:** Checked upstream `Intel-bigdata/HiBench` (`pom.xml` targets `scala.version 2.11.8` / legacy Spark; `mvn` is not installed). Implemented Spark-3.5.5-native HiBench equivalents (`terasort`, `sql_join`, `ml_kmeans`, `pagerank`) on uniform HDFS Parquet partitions (`data/hibench/`).
   - **Live execution (`task-868`, `10` runs / `2,031` non-killed tasks / `415` stragglers):**
     - `lgbm_full` (frozen): **ROC-AUC `0.8999`**, **PR-AUC `0.7351`**, **`F1 = 0.7219`** (`Recall = 0.7880`)
     - `xgb_full` (frozen): **ROC-AUC `0.8939`**, **PR-AUC `0.6906`**, `F1 = 0.5947` (`Precision = 0.7114`), vs. `baseline_cpu_busy_thr` (`ROC-AUC 0.6162`, `PR-AUC 0.4028`, `F1 0.3016`).
     - Frozen duration regressor zero-shot `duration_r2 = -0.0965` (`MAE = 248.8 ms`) due to unseen iterative `KMeans`/`PageRank` stage structure.
     - Replay across `8` `spec=off` runs (`4` clean + `4` `cpu_contend`): Proposed ($\lambda = 1.50\text{–}2.00$) reached **`12.738 s`** mean job time (`150.396 s` waste) vs. `spark_default` (`12.980 s` / `144.647 s`), `base_paper` (`13.691 s`), `cbase_reactive` (`13.780 s`), and `no_spec` (`15.925 s`).

2. **Phase 7 Live Placement & Speculation Controller (`policy/live_controller.py`, `experiments/run_live_demo.sh`)**
   - **Design & Fix:** Scores live `15 s` trailing JSONL telemetry + Spark Master JSON (`:8080/json/`) via frozen `xgb_full`, `lgbm_full`, and `duration_models.joblib`. Updated `STAGE_PROBE_DEFAULTS` from `stage_idx=4` to `stage_idx=1` after `TestClient` caught a `KeyError` against `clean_baselines.json`, and optimized `load_recent_node_samples()` to scan only the latest 2 JSONL files per node (eliminating a multi-second DrvFs scan timeout on `/api/live`).
   - **5 Live Spark 3.5.5 Runs (`task-927`, `task-934`, `wordcount small`):**
     - `live_auto_spec` (`none`): controller chose `no_spec` (`7.800 s` workload, `44.524 s` wall, **`0` clones, `0.000 s` waste**).
     - `off` (`cpu_contend` on `n2`): `12.483 s` workload, `89.229 s` wall.
     - `default` (`cpu_contend` on `n2`): `8.283 s` workload, `82.047 s` wall, `4` clones, **`24.461 s` waste**.
     - `live_auto_spec` (`cpu_contend` on `n2`): controller set `proactive_tuned_speculation` -> `8.696 s` workload, `62.499 s` wall (`-19.5 s` vs. `default`), `3` clones, **`7.362 s` waste (`-69.9%`)**.
     - `live_placement` (`cpu_contend` on `n2`): controller isolated degraded `n2` -> **`8.244 s` workload, `43.273 s` wall, `0` clones, `0.000 s` waste**.

3. **FastAPI + Streamlit Dashboard (`dashboard/api.py`, `dashboard/streamlit_app.py`, `dashboard/run_dashboards.sh`)**
   - Installed `fastapi 0.165.2`, `uvicorn 0.55.0`, `streamlit 1.68.0`, and `httpx 0.29.0` into `~/bigdata/venv`; extracted shared `predict_whatif()` helper in `policy/live_controller.py` used by both UIs.
   - Verified `/health`, `/`, `/api/overview`, `/api/live`, `POST /api/predict` (`0.9514` contended → `CLONE`; `0.0452` clean → `NO CLONE`), `/api/figures/*` on FastAPI (`8501`), and `/_stcore/health` + HTML `200 OK` on Streamlit (`8502`). Chrome DevTools remote debugging was not active on host (`DevToolsActivePort` missing), so live visual browser clicking was not performed.

4. **Two-Laptop Migration & Prediction Runbook (`docs/two_node_migration_and_runbook.md`)**
   - Authored end-to-end requirements and step-by-step migration guide from single-laptop pseudo-nodes (`127.0.0.1` / `127.0.0.2`) to two physical laptops (`cluster.env` IP/replication updates, `chrony` clock sync, passwordless SSH, multi-node HDFS with `dfs.replication=2`, Spark Standalone worker startup, remote collectors/interference via SSH, DataNode-kill fault-tolerance demo, and live/batch prediction + retraining commands for the current XGBoost + LightGBM models).

---

## Two-Node Cluster Refactoring (Main Laptop + Worker Laptop, 2026-12-18)

### Steps Taken & Reasoning

1. **Switched cluster configuration to `two_node` with this laptop (`VilasithPC`) as Main (`n1`)**
   - **Files:** `cluster/cluster.env`, `cluster/local.env` (gitignored via `.gitignore`), `cluster/local.env.example`, `cluster/common.sh`, `.gitattributes`, `telemetry/config.py`.
   - **Reasoning:** Replaced `127.0.0.1` / `127.0.0.2` / `localhost` defaults with `CLUSTER_MODE="two_node"`, `MAIN_HOST="11.12.2.172"` (Main laptop Wi-Fi IP), `HDFS_REPLICATION="2"`, and `NODE2_HOST="WORKER_LAPTOP_IP"` / `NODE2_SSH_USER="WORKER_SSH_USER"` placeholders. Kept `cluster.env` strictly `KEY="VALUE"` so `telemetry/config.py` and `cluster/common.sh` both parse `cluster.env` + `local.env` identically, with `common.sh` resolving `NODE_ROLE` (`main` vs `worker`), `SPARK_LOCAL_IP`, and CPU range clamping per host. Enforced LF line endings for `*.sh`, `*.env`, and `*.conf` in `.gitattributes`.

2. **Made HDFS, Spark, Interference, Experiment, and Dashboard scripts role- and SSH-aware**
   - **Files:** `cluster/setup_hdfs.sh`, `cluster/hdfs.sh`, `cluster/setup_spark.sh`, `cluster/spark.sh`, `cluster/spark-defaults.conf`, `experiments/interference.sh`, `experiments/run_experiment.sh`, `experiments/run_hibench.sh`, `experiments/run_live_demo.sh`, `dashboard/run_dashboards.sh`.
   - **Reasoning:**
     - `setup_hdfs.sh` / `hdfs.sh`: bind NameNode and DataNode RPC/HTTP on `0.0.0.0`, disable reverse-DNS IP-hostname check, skip NameNode formatting on `worker`, and support `start-all` / `stop-all` via SSH.
     - `setup_spark.sh` / `spark.sh`: set `SPARK_LOCAL_IP` and `SPARK_PUBLIC_DNS` per role, set `spark.driver.host` + `spark.driver.bindAddress=0.0.0.0` so remote Worker `n2` can reach Driver on Main, fix `< 1` local worker count check in `two_node` mode, and support `start-all` / `stop-all`.
     - `interference.sh`, `run_experiment.sh`, `run_hibench.sh`, `run_live_demo.sh`: dispatch `n2` `stress-ng` interference (including `disk_contend`), remote `telemetry/collector.py`, live telemetry sync, and `live_placement` Worker stop/start over `ssh_node2`, and removed hardcoded `/mnt/c/Capstone-Project/...` path in `run_live_demo.sh`.
     - `docs/two_node_migration_and_runbook.md`: updated manual setup instructions to match the new role-aware scripts and local environment (`11.12.2.172`, mirrored WSL2, Cloudflare WARP / AP isolation notes).

3. **Live Two-Laptop Bring-Up & Bug Fixes (`172.16.71.18` Main + `172.16.71.100` Worker, 2026-12-19)**
   - **Network & Firewall:** Switched from campus Wi-Fi (`11.12.0.0/19`, which had AP client isolation) to a shared hotspot (`172.16.71.18` Main / `172.16.71.100` Worker `e_ritesh`), paused Cloudflare WARP (`172.16.0.2`), added inbound Windows Firewall rules, and enabled passwordless SSH from `vilasith` to `e_ritesh`.
   - **Reverse-DNS Stall Fix (`/etc/hosts`):** Without `/etc/hosts` entries, Hadoop NameNode RPCs stalled `20–40 s` per lookup (`150 s` safe mode exit). Added `172.16.71.18 VilasithPC` and `172.16.71.100 Ritesh` to `/etc/hosts` on both machines.
   - **Multi-User `PYSPARK_PYTHON` Fix (`cluster/setup_spark.sh`):** Hardcoding `PYSPARK_PYTHON="${VENV_DIR}/bin/python"` caused Worker `n2` (`e_ritesh`) to fail with `No such file or directory` for `/home/vilasith/bigdata/venv/bin/python`. Updated `setup_spark.sh` to prepend `${VENV_DIR}/bin` to `PATH` and set `PYSPARK_PYTHON="python3.11"` so each laptop resolves its own `~/bigdata/venv/bin/python3.11`.
   - **Verified Checkpoint:** `hdfs.sh status` showed `Live datanodes (2)`, `spark.sh status` showed `aliveworkers: 2` (`8` cores, `6144` MB), and `spark-submit cluster/smoke_test.py` completed `16/16` tasks across both `172.16.71.18` (`12` tasks) and `172.16.71.100` (`4` tasks).

4. **Two-Laptop Experiment Suite, Network `tc netem`, DataNode-Kill Demo & Separate Figures (2026-12-19)**
   - **Fixed two remaining two-node pipeline bugs:**
     - Fixed `&& ... &` bash precedence in `run_experiment.sh`, `run_hibench.sh`, and `run_live_demo.sh` (`; setsid ...` so SSH returns immediately instead of holding stdout/stderr open).
     - Enabled `dfs.permissions.enabled=false` in `setup_hdfs.sh` (`two_node` mode) + `hdfs dfs -chmod -R 777 /telemetry /spark-logs` so `e_ritesh` can write `n2` telemetry to HDFS.
     - Fixed `telemetry/collector.py` (`upload_to_hdfs` runs `hdfs dfs -put -f` from `local_path.parent` using basename) for spaces in OneDrive paths, and updated `experiments/inspect_run.py` to use `load_cluster_config()`.
   - **Five live two-laptop runs (`wordcount small`, `spec=off`, `n2 = 172.16.71.100`):**
     - `r01_2n` (`none`): `wall_s=43.264`, `workload_s=13.880` (`n1`: `64` tasks, med `377.5 ms`; `n2`: `9` tasks, med `3,811.0 ms`).
     - `r02_2n` (`cpu_contend`): `wall_s=43.340`, `workload_s=6.902` (`n2` `cpu_busy=99.98%`; `n1`: `69` tasks, `n2`: `4` tasks).
     - `r03_2n` (`disk_contend`): `wall_s=35.965`, `workload_s=9.734` (`n2` `disk_busy=1,002.16 ms/s`, `18.363 MB/s` write).
     - `r04_netem_2n` (`tc netem delay 50ms 15ms loss 2%` on `eth0`): `wall_s=47.576`, `workload_s=10.349` (`n2` net throughput `0.539 -> 0.331 MB/s`, Output Shuffle Stage median jumped to `306.5 ms` / max `1,221 ms`).
     - `dnkill_2n` (`DataNode 2` stopped at `05:46:34Z`, prior to `05:46:43Z–05:47:01Z` HDFS reads): `wall_s=42.274`, `workload_s=5.869`, `exit_code=0`, `0` failed tasks; restarted `DataNode 2` (`NumLiveDataNodes: 2`).
   - **Generated separate two-node figures & updated docs:** Added `report/make_two_node_figures.py` generating `report/figures/two_node_task_and_stage_profile.png` and `report/figures/two_node_telemetry_signals.png`, and updated `report/final_report.md` and `README.md`.






