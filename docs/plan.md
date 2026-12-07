# Project plan: Telemetry-Driven Proactive Straggler Prediction and Cost-Aware Task Cloning in Spark

Course: 22AIE312 Big Data Analysis | Problem: BD-07 | Team: two students
Base paper: Said, Habashy, Salem & Saad (2022), "An Optimized Straggler Mitigation Framework for Large-Scale
Distributed Computing Systems", IEEE Access 10, 97075-97088. DOI 10.1109/ACCESS.2022.3205723

## 1. Problem statement
Spark's speculative execution is reactive. It waits until a task is already slow, then launches a duplicate,
wasting time and resources on copies that often do not help. On small clusters one degraded node holds a large
share of capacity. Node health signals (CPU steal, iowait, disk queue, GC time, network) that warn of slowness
before a task launches are not used by the scheduler.

We build a telemetry pipeline, train a lightweight model to predict P(straggle) per task-node pair before launch,
and apply a cost-aware cloning rule: clone only if expected time saved exceeds extra task-seconds spent.
Evaluated under injected CPU/disk/network interference against no speculation, default speculation, tuned
speculation and a CBASE-style reactive cost-benefit baseline.

Novelty (precise wording): a per-task cloning decision made BEFORE launch from a predicted straggler probability
(from node telemetry) against an explicit expected-benefit-vs-cost test. Do NOT claim "no work is proactive,
cost-aware and on Spark" (Dolly is proactive with a budget cap; Wrangler is partly cost-aware; CBASE is cost-aware
but reactive).

## 2. Formulation
- Nodes N = {n1, n2}. Telemetry vector x_n(t) every 1-2 s.
- Label: task t in stage s is a straggler if d_t > alpha * baseline, alpha = 1.5, baseline = stage median
  normalised by input size and calibrated on clean runs (plain stage median fails when a slow node runs ~half the tasks).
- Prediction: p(t,n) = P(straggler | x_n[t0-W, t0], f_t), W = 10-30 s, f_t = stage type, input bytes, locality,
  shuffle read size, running-task count on node.
- Cloning rule: S(t,n) = p(t,n) * (E[D_straggler] - E[D_clone on other node]); C(t) = E[extra task-seconds of clone].
  Clone only if S > lambda * C. E[D] needs an explicit duration model (e.g. stage median x learned slowdown, or
  quantile regression) conditioned on the TARGET node's telemetry.
- Objective: minimise mean/P95/P99 job time and wasted task-seconds (run time of killed attempts).

## 3. Phases and checkpoints
Phase 0 Setup decisions. Check OS (Linux/WSL2), pin versions, create repo, split ownership.
Phase 1 Cluster: HDFS + Spark with two pseudo-nodes. Checkpoint: both executors run tasks, event log in HDFS.
Phase 2 Workloads + runner + interference. Checkpoint (GO/NO-GO): under CPU interference on pseudo-node 2 a
        clear task-duration tail appears and speculation on/off changes job time. If not, strengthen interference.
Phase 3 Telemetry collector (per-core CPU of the worker's cores, steal, iowait, GC and active tasks from Spark
        REST API, per-process stats), JSON lines to HDFS, Parquet. Sync clocks. node_id from config.
Phase 4 Dataset: parse event logs to a task table, join with pre-launch telemetry window, label, run_id split.
Phase 5 Predictor: trivial baseline then XGBoost/LightGBM. Must beat the baseline on held-out runs.
Phase 6 Duration estimator, cost rule, replay simulator (validate against default speculation first), lambda sweep.
Phase 7 Live approximation, DataNode-kill demo (two laptops only), optional dashboard.
Phase 8 Freeze code, rerun full grid with repetitions, write report.

## 4. Single-node setup reference (pseudo-nodes)
HDFS (replication 1, block size 64 MB, fs.defaultFS hdfs://localhost:9000).
spark-defaults.conf:
  spark.eventLog.enabled true
  spark.eventLog.dir hdfs://localhost:9000/spark-logs
  spark.history.fs.logDirectory hdfs://localhost:9000/spark-logs
  spark.executor.cores 4        (= cores per worker, gives one executor per worker)
  spark.executor.memory 3g
  spark.cores.max 8
  spark.speculation false
Workers pinned with taskset, started via spark-daemon.sh with different instance numbers and ports:
  taskset -c 0-3 $SPARK_HOME/sbin/spark-daemon.sh start org.apache.spark.deploy.worker.Worker 1 --webui-port 8081 --port 7078 -c 4 -m 4g spark://localhost:7077
  taskset -c 4-7 $SPARK_HOME/sbin/spark-daemon.sh start org.apache.spark.deploy.worker.Worker 2 --webui-port 8082 --port 7079 -c 4 -m 4g spark://localhost:7077
Core ranges and memory above assume 8 logical cores / ~8 GB for Spark. Adjust to the real machine (fill in below).
CPU interference: stress-ng pinned (taskset) to pseudo-node 2's cores only.

## 5. Migration to two physical laptops (later)
Hostnames/static IPs, passwordless SSH both ways, same Java/Hadoop/Spark versions, second DataNode,
dfs.replication=2, telemetry collector on each laptop, chrony/NTP clock sync, firewall/ports, add disk (stress-ng
--hdd) and network (tc netem) interference. Because hosts live in cluster.env and code uses node_id, this should
be mostly config changes. Replication 2 means a clone can read its input locally on the other node.

## 6. Pitfalls to guard against
- Data skew: speculation does not fix it. Use uniform partitions, check clean-run durations are tight.
- Self-induced load: telemetry rises because of the job itself. Include running-task count.
- Leakage: only pre-launch telemetry. Split by run, not by task.
- Class imbalance: stragglers are rare. Report PR-AUC.
- Node-level features are shared by all tasks launched in the same window, so the model is largely per node/time.
  Add task features that vary (input bytes, locality, shuffle read).
- Report honestly if the gain over default/tuned speculation is small. Use wasted task-seconds to show the cost side.
- Repeat every setting several times; report mean and spread.

## 7. Open items from the literature survey review
1. Wu et al. (2025, FGCS) is Ms-Stream (hierarchical scheduling for elastic stream computing). The survey text
   describes Lever (Spark Streaming pre-scheduling, IEEE TPDS 2018, DOI 10.1109/TPDS.2018.2866581). Fix the citation.
2. Rewrite the "Reading the table" sentence and the novelty claim (see section 1). Dolly is proactive and budget-capped.
3. CBASE (Du et al. 2026) already has an execution-time model, cost-benefit test and a Spark 3.4.2 implementation.
   Use it as a named baseline.
4. Add related work: Hopper (speculation-aware scheduling), GRASS; mention Spark's efficiency-based speculation
   settings and industry reports that default speculation is wasteful for short tasks (supports tuned-speculation baseline).
5. Could not verify Verma et al. (2026). Check the DOI. Also unchecked: Lu 2025, Li 2024, Lu 2024, Ishak, Ravikumar.
6. P2 wording: a clone uses one task slot, not "half the capacity". Quantify in slots.
7. Reference cleanup: use USENIX links instead of Semantic Scholar/OpenAlex, fix broken Mantri URL, list Panda 2019
   and Yadwadkar 2016 in sections 3/4, add the missing "Open:" line for Li & Wen.

## 8. Machine details (fill in)
OS: Windows 11 Home Single Language (10.0.26300) + WSL2 Ubuntu 26.04.1 LTS (6.6.87.2-microsoft-standard-WSL2)
Logical cores (nproc): 16 (AMD Ryzen 7 7735HS, 8 physical cores x 2 SMT threads; physical pairs 0-1, 2-3, 4-5, 6-7, 8-9, 10-11, 12-13, 14-15)
RAM (free -g): 10 GiB in WSL2 (`memory=11GB` in .wslconfig; 15.31 GB host RAM; 3 GiB WSL2 swap)
Disk type: NVMe SSD (KINGSTON OM8SEP4512Q-AA)

## 9. Status log (update after every working session)
- [x] Phase 1 HDFS running
- [x] Phase 1 two pseudo-node workers running, event log written
- [x] Phase 2 workloads + runner
- [x] Phase 2 interference tail confirmed (go/no-go)
- [x] Phase 3 telemetry collector + HDFS JSONL + Parquet ETL
- [x] Phase 4 dataset built + run_id split
- [x] Phase 5 predictor trained & beats baseline on held-out runs
- [x] Phase 6 duration estimator, cost rule, replay simulator + lambda sweep
- [x] Phase 7 live placement/speculation approximation, HiBench benchmarks & FastAPI/Streamlit dashboard (DataNode kill awaits two physical laptops)
- [x] Phase 8 frozen multi-repetition evaluation, significance tests, figures & report
Notes:
- Phase 1 complete (2026-12-05): Hadoop 3.3.6 + Spark 3.5.5 + Python 3.11 venv under ~/bigdata. Worker n1 (127.0.0.1, CPUs 0-3), Worker n2 (127.0.0.2, CPUs 4-7), HDFS/Master/Driver (CPUs 8-15).
- Phase 2 complete (2026-12-05): Uniform data generator + wordcount/sort/groupby workloads + stress-ng interference controller + reproducible runner + event-log inspector. Key fixes verified: distinct loopback IPs (127.0.0.1 vs 127.0.0.2) so Spark speculation schedules backups across pseudo-nodes; maxPartitionBytes/openCostInBytes=16MB to avoid empty Parquet splits; minRegisteredResourcesRatio=1.0 so both executors register before launch; cached Parquet warmup for tight clean durations. Go/No-Go (wordcount small): clean 7.168s (n1/n2 max ~2.3s), cpu_contend+off 10.713s (n2 4 tasks at 7.83-7.89s vs n1 max 1.58s), cpu_contend+default 7.119s (4 speculative clones on n1, 19.698 wasted task-s).
- Phase 3 complete (2026-12-05): Config-driven collector (telemetry/collector.py) sampling CPU, mem, disk, net, subtree Spark proc stats + /proc/<pid>/task/*/status ctx switches, and Spark Worker/Driver REST API; integrated into run_experiment.sh with 15s pre-launch window; telemetry/to_parquet.py converts HDFS JSONL -> partitioned Parquet (/telemetry/parquet). Verified 356 rows at exact 1.00 Hz across r01_t2 (none) and r02_t2 (cpu_contend).
- Phase 4 complete (2026-12-05, expanded 2026-12-07): Built model/build_dataset.py (with --exclude-suffix _p8) + experiments/collect_expanded_runs.sh. Collected 125 dev runs (25 initial + 100 new spec=off runs across wordcount/sort/groupby targeting both n1 and n2; 24,413 HDFS Parquet telemetry rows; 9,113 tasks x 116 cols in data/dataset/tasks_dataset.parquet; 0 dropped, max (telem_ts - t0) = 0ms; train=74 runs/5,378 tasks, val=24 runs/1,752 tasks, test=27 runs/1,983 tasks; 0 Phase 8 runs leaked).
- Phase 5 complete (2026-12-06, retrained 2026-12-07 on 125-run pool): On held-out test (1,971 non-killed tasks / 469 stragglers), xgb_full jumped from 0.8445 -> 0.9501 ROC-AUC and 0.6386 -> 0.9025 PR-AUC (F1 0.8166, Brier 0.0626, batch latency 4.89 us/task, single-task 7.459 ms), and lgbm_full jumped from 0.8247 -> 0.9436 ROC-AUC and 0.6204 -> 0.8967 PR-AUC (F1 at 0.5 = 0.8160, Brier 0.0652, 3.15 us/task batch / 1.664 ms single-task, 4.5x faster single-task), beating cpu_busy_thr (ROC-AUC 0.6507, PR-AUC 0.5521), non_spark_cpu_thr (0.7017 / 0.5808), and LogisticRegression (0.9258 / 0.8624).
- Phase 6 complete (2026-12-06, retrained 2026-12-07 on 125-run pool): Duration estimator achieved val R2=0.9289 / MAE=162.4ms and test R2=0.9296 / MAE=154.7ms. Across 48 held-out val+test spec=off runs (36 interfered + 12 clean), proposed_tail at lambda=1.50 achieved mean_job_s=8.102s (total_wasted=379.638s, 0.000s on clean runs) and lambda=2.00 achieved mean_job_s=8.231s (total_wasted=311.528s), strictly beating spark_default (8.235s / 396.866s), spark_tuned (8.235s / 407.265s), base_paper (8.240s / 394.715s), cbase_reactive (8.240s / 397.623s), and no_spec (8.797s / 0s).
- Phase 8 complete (2026-12-06, re-evaluated 2026-12-07 with 125-run models on untouched 27 Phase 8 runs): Frozen lgbm_full led ranking (ROC-AUC 0.9297, PR-AUC 0.8729, Brier 0.0640, F1 0.7884) alongside xgb_full (ROC-AUC 0.9180, PR-AUC 0.8703, Brier 0.0631, F1 0.7974); frozen duration R2=0.9559 (MAE=148.7ms). Both xgb and lgbm proposed_tail at lambda=1.50 and lambda=2.00 achieved mean_job_s=7.714 +/- 1.341s (total_wasted=252.589s and 249.873s, 0.000s clean), statistically significantly beating all baselines on both job time (Wilcoxon p <= 0.0099 all runs; p <= 0.0019 interfered) and interfered-run wasted compute (p <= 0.0034 at lambda=1.50; p <= 0.0237 at lambda=2.00).
