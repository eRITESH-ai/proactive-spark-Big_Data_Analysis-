# Proactive Spark: Telemetry-Driven Straggler Prediction and Cost-Aware Task Cloning

> **22AIE312 – Big Data Analysis · Capstone Problem BD-07 (Spark Performance & Optimization)**
> Amrita Vishwa Vidyapeetham

A Spark stage finishes only when its slowest task finishes, so one slow task (a *straggler*) can hold up a whole job. Spark's built-in speculative execution is **reactive**: it waits until a task is already slow and then launches a copy, often wasting resources on copies that finish after the original.

This project predicts stragglers **before a task is launched**, using node-level telemetry (CPU steal, I/O wait, disk queue length, network throughput, JVM GC time), and clones a task **only when the expected time saved is greater than the extra resources the clone will use**.

---

## Base paper

Said, S. A., Habashy, S. M., Salem, S. A., & Saad, E. M. (2022). *An optimized straggler mitigation framework for large-scale distributed computing systems.* IEEE Access, 10, 97075–97088. https://doi.org/10.1109/ACCESS.2022.3205723

**Limitation addressed:** the base framework detects stragglers while tasks are running and only then launches speculative copies, so part of the delay has already happened, and every copy costs resources whether or not it helps.

## Novelty

1. **Proactive prediction:** straggler probability is estimated from node telemetry *before* task launch.
2. **Cost-aware cloning:** a task is cloned only if

   ```
   P(straggle) × (E[straggler duration] − E[clone duration])  >  λ × E[extra task-seconds of the clone]
   ```

   where λ is a trade-off knob. Sweeping λ gives a curve of job time versus wasted resources.

---

## System overview

```
 ┌──────────────┐   1–2 s   ┌─────────────────────┐   Structured    ┌──────────────────┐
 │ Node 1 / 2   │ ────────► │ HDFS /telemetry/    │ ──Streaming──►  │ Parquet tables   │
 │ telemetry    │  JSON     │ dt=.../hour=...     │                 │ (telemetry+tasks)│
 │ collector    │           └─────────────────────┘                 └────────┬─────────┘
 └──────────────┘                                                            │
 ┌──────────────┐  event log                                                 ▼
 │ Spark jobs   │ ─────────────────────────────────────────►  ETL: join telemetry window
 │ (HiBench)    │                                              (pre-launch only) + labels
 └──────────────┘                                                            │
                                                                             ▼
                                    ┌───────────────────┐        ┌──────────────────────┐
                                    │ Cost-aware clone  │ ◄───── │ Straggler predictor  │
                                    │ policy (λ sweep)  │        │ (XGBoost / LightGBM) │
                                    └─────────┬─────────┘        └──────────────────────┘
                                              ▼
                              Trace-driven replay + live demo → evaluation
```

| Stage | What happens |
|---|---|
| **Extract** | Per-node collector (`psutil` / `/proc`) + Spark event logs |
| **Transform** | Join each task with its node's telemetry from the 10–30 s *before* launch; label stragglers |
| **Load** | Partitioned Parquet in HDFS for training and analysis |

**Straggler label:** task duration > 1.5 × median duration of its stage (stage median, not the node's own percentile, so a node that is always slow is still caught).

---

## Cluster setup

| Node | Roles |
|---|---|
| Node 1 | HDFS NameNode, Spark Master, Spark Worker 1 |
| Node 2 | HDFS DataNode, Spark Worker 2 |

- HDFS replication factor 2, verified with `hdfs fsck / -files -blocks -locations`
- Spark 3.5 Standalone, event log enabled (`spark.eventLog.enabled=true`)

## Tech stack

| Area | Tools |
|---|---|
| Storage & compute | Apache Hadoop HDFS, Apache Spark 3.5 (Standalone), PySpark, Spark Structured Streaming |
| Telemetry | Python, `psutil`, `/proc`, Spark metrics / JMX (GC time) |
| ML | scikit-learn, XGBoost / LightGBM |
| Workloads | HiBench: WordCount, TeraSort, PageRank |
| Interference | `stress-ng` (CPU, disk), `tc netem` (latency, bandwidth) |
| Dashboard (optional) | FastAPI + Streamlit |

---

## Experiments

**Interference scenarios:** none · CPU · disk · network, varying the affected node and duration.

**Compared setups:**
1. No speculation
2. Spark default speculation
3. Base paper's reactive dynamic criterion (reproduction)
4. **Proposed:** proactive prediction + cost-aware cloning

**Metrics:**
- Job time: mean, P95, P99
- Wasted task-seconds (run time of copies that did not finish first)
- Predictor quality: AUC, precision, recall, inference latency

**Evaluation rules:** train/test split **by run** (not by task); only pre-launch telemetry is used; every setting repeated several times and reported with mean ± spread and significance tests.

**Fault tolerance demo:** stop the DataNode on Node 2 mid-job, show `fsck` reports under-replicated blocks, reads continue from Node 1, and the job completes.

---

## Planned repository structure

```
.
├── cluster/          # Hadoop & Spark configs, setup scripts
├── telemetry/        # per-node collector + HDFS ingestion
├── pipeline/         # Spark Structured Streaming + ETL / labelling jobs
├── workloads/        # HiBench configs and run scripts
├── interference/     # stress-ng and tc netem scenarios
├── model/            # feature engineering, training, evaluation
├── policy/           # cost-aware cloning rule + trace-driven replay simulator
├── experiments/      # experiment runners, one CSV per experiment
├── dashboard/        # optional FastAPI + Streamlit
├── docs/             # literature survey, reports, figures
└── README.md
```

## Roadmap

- [x] Literature survey (26 papers, 2008–2026)
- [ ] Two-node HDFS + Spark cluster, verified with `fsck` and a WordCount run
- [ ] Telemetry collector and HDFS ingestion
- [ ] Task-level data from Spark event logs; straggler labelling
- [ ] Interference experiments to generate training data
- [ ] Straggler predictor (AUC, precision, recall, latency)
- [ ] Cost-aware cloning policy + trace-driven replay
- [ ] Baseline comparison, ablation and significance tests
- [ ] Live approximation demo, fault-tolerance demo, dashboard
