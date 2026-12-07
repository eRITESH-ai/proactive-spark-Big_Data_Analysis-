# Project: Proactive Straggler Prediction + Cost-Aware Task Cloning in Spark

Capstone for 22AIE312 Big Data Analysis, problem BD-07 (Spark Performance & Optimization).
Base paper: Said, Habashy, Salem & Saad (2022), IEEE Access 10, 97075-97088.
Full plan, formulation and checkpoints: see `docs/plan.md`. Read it before starting any new step.

## What we are building
Spark's speculative execution is reactive: it copies a task only after it is already slow
(default: task running > 1.5x stage median, checked only after 75% of the stage's tasks finish).
We predict, BEFORE a task launches, the probability it will straggle on a given node, using node
telemetry (CPU steal/utilisation, iowait, disk queue, network, GC time, running-task count).
We then clone a task only if expected time saved > lambda x extra task-seconds of the clone.

## Current phase
Single laptop with TWO PSEUDO-NODES: two Spark Standalone workers on one machine, each pinned to its
own CPU cores (taskset), one executor per worker. HDFS single DataNode, replication 1.
Later: move to two physical laptops (replication 2, real disk/network interference, DataNode-kill demo).
Single-node limit: only CPU/GC interference can target one pseudo-node. Disk/network wait for two laptops.

## Fixed decisions (do not change without asking)
- Spark 3.5.x, Hadoop 3.3.x, Java 11, Python 3.10+, Spark Standalone (not YARN).
- Event log on (`spark.eventLog.enabled=true`, dir in HDFS). Speculation OFF unless an experiment says otherwise.
- `node_id` is an abstraction (pseudo-node now, real host later). Hosts, ports, core ranges live in ONE
  config file (`cluster.env`). Never hard-code them in scripts.
- Straggler label: duration > 1.5 x stage median, with duration normalised by input size and compared against
  a clean-run baseline for the same stage type (plain stage median breaks when one node runs ~half the tasks).
- Prediction: P(straggler | node telemetry window [t0-W, t0] with W = 10-30 s, task features). Use ONLY data
  from before launch. Include running-task count per node (the job's own load confounds telemetry).
- Model: trivial threshold baseline first, then XGBoost/LightGBM. Report AUC, PR-AUC, precision, recall.
- Train/test split BY RUN (run_id), never by random task.
- Cloning rule: S(t,n) = p * (E[D_straggler] - E[D_clone on the other node]); clone if S > lambda * C.
  Sweep lambda to plot job time vs wasted task-seconds.
- Spark cannot clone a task on demand. Main evaluation = trace-driven replay simulator (validated against
  Spark's own speculation on the same recorded runs). Live demo = approximation via speculation settings / placement.
- Baselines: no speculation, default speculation, tuned speculation, CBASE-style (Du et al. 2026), base paper's criterion.
- Metrics: mean/P95/P99 job time, wasted task-seconds (run time of killed attempts), AUC/PR-AUC.
- Workloads: own PySpark jobs with EVENLY SIZED partitions first (WordCount-style, sort, groupBy). HiBench later.
  Data skew is not fixed by speculation, so keep input uniform and verify clean-run task durations are tight.

## How to work with me
- Plain, grounded language. No formal academic tone, no filler.
- Be rigorous: point out flaws, leakage, weak assumptions and untested claims. Do not validate by default.
- Never invent results, numbers or citations. If a result is not measured, say so.
- Work in small steps. Each step ends with a checkpoint I can verify. Do not jump ahead.
- Before installing system packages or changing global config, tell me what and why.
- Explain what a command or script does the first time it appears.
- Keep scripts reproducible: runner takes (workload, size, interference, speculation, run_id) and names logs clearly.
- Keep `docs/phase_log.md` updated after every phase/milestone with all steps taken (failures + successes) and the reasoning behind each change.
- If a phase slips, cut in this order: dashboard, live approximation, streaming ingestion. Never cut baselines,
  the split by run, or the replay.

## Repo layout
cluster/      setup scripts, spark-defaults.conf, cluster.env
telemetry/    per-node collector, HDFS/Parquet loading
experiments/  workloads, interference scripts, runner
data/         parsed task tables, telemetry parquet (gitignored if large)
model/        features, labels, training, evaluation
policy/       duration estimator, cost rule, replay simulator
report/       survey, results, figures
docs/         plan.md, phase_log.md, and status log
