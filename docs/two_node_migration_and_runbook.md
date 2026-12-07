# Two-Node (Two-Laptop) Migration & Straggler Prediction Runbook

This guide details all hardware/software requirements, exact configuration changes to migrate from **single-laptop two pseudo-nodes** (`127.0.0.1` / `127.0.0.2`) to **two physical laptops** (`n1` + `n2`), and the step-by-step commands to **collect telemetry, predict stragglers live, run the trained XGBoost + LightGBM models, and launch the dashboard**.

---

## 1. Requirements & Prerequisites

### 1.1 Hardware & Network
- **Two machines (`Laptop 1` = Master + Worker `n1`; `Laptop 2` = Worker `n2`)** connected via Ethernet or a shared low-latency 5 GHz LAN with static or DHCP-reserved IPs (`<LAPTOP1_IP>`, `<LAPTOP2_IP>`).
- **Networking on Windows/WSL2 (if not native Ubuntu):** Set `.wslconfig` `networkingMode=mirrored` (Windows 11 22H2+) or run native Ubuntu Linux on both laptops so Spark/HDFS RPC and WebUI sockets bind directly to LAN IPs instead of NATed virtual switches.
- **Open LAN firewall ports between both laptops:**
  - HDFS: `9000` (NameNode RPC), `9870` (NameNode UI), `9864`/`9866`/`9867` (DataNode HTTP/transfer/IPC)
  - Spark Standalone: `7077` (Master), `7078`/`7079` (Worker RPC), `8080` (Master UI), `8081`/`8082` (Worker UIs), `4040–4043` (Driver UI), random/ephemeral block-manager ports (allow all TCP between `<LAPTOP1_IP>` and `<LAPTOP2_IP>` on the local subnet)
  - SSH & NTP: `22` (`ssh`), `123/udp` (`chrony`)
  - Optional Dashboard: `8501` (FastAPI), `8502` (Streamlit)

### 1.2 Software Stack (Exact Identical Versions on Both Laptops)
Check versions match `cluster/cluster.env`:
- **OS:** Ubuntu 22.04 / 24.04 / 26.04 LTS
- **Java:** OpenJDK 11 (`JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64`)
- **Hadoop:** Apache Hadoop `3.3.6` (`$BIGDATA_ROOT/hadoop-3.3.6`)
- **Spark:** Apache Spark `3.5.5` with Hadoop 3 (`$BIGDATA_ROOT/spark-3.5.5-bin-hadoop3`)
- **Python & ML libs:** Python `3.11` venv at `~/bigdata/venv` (`$BIGDATA_ROOT/venv`) + `libgomp1` (`sudo apt-get install -y libgomp1` for `LightGBM`)
- **System tools (both laptops):**
  ```bash
  sudo apt-get update
  sudo apt-get install -y openjdk-11-jdk openssh-server chrony stress-ng iproute2 curl libgomp1
  ```

### 1.3 Passwordless SSH & Clock Synchronization
1. **Passwordless SSH (from Laptop 1 -> Laptop 2, and self-SSH on Laptop 1):**
   ```bash
   ssh-keygen -t ed25519 -N ""
   ssh-copy-id <USER>@<LAPTOP1_IP>
   ssh-copy-id <USER>@<LAPTOP2_IP>
   ssh <USER>@<LAPTOP2_IP> hostname   # must succeed without password prompt
   ```
2. **Clock Sync (`chrony`, critical for zero-leakage `[t0 - 15s, t0]` joins):**
   - Configure both laptops to sync against the same NTP server (or configure Laptop 1 as local `chrony` stratum server and point Laptop 2 to `<LAPTOP1_IP>` in `/etc/chrony/chrony.conf`, then `sudo systemctl restart chrony`).
   - Verify clock offset on **both** laptops via the repo helper:
     ```bash
     ./telemetry/check_clock.sh
     ```
     Ensure `System time` / `Last offset` is well below `50 ms`.

---

## 2. Step-by-Step Setup: Pseudo-Nodes -> Two Laptops

### Step 1: Clone the Repo & Install Venv on Both Laptops
Place the repository at the **exact same filesystem path** on both machines (so Spark/collector scripts resolve identical paths), and install Python dependencies (`requirements.txt`):
```bash
git clone <YOUR_REPO_URL> ~/Capstone-Project/proactive-spark-Big_Data_Analysis-
cd ~/Capstone-Project/proactive-spark-Big_Data_Analysis-

# Install uv if needed, create Python 3.11 venv at ~/bigdata/venv, install packages
uv venv --python 3.11 ~/bigdata/venv
uv pip install --python ~/bigdata/venv/bin/python -r requirements.txt
```
*(If transferring the pre-trained models without re-running Phase 4, copy `data/models/*.joblib` and `data/dataset/clean_baselines.json` onto Laptop 1.)*

### Step 2: Update Single Source of Truth (`cluster/cluster.env`)
Right now `cluster/cluster.env` uses `127.0.0.1` (`n1`), `127.0.0.2` (`n2`), and `localhost` (`Master` / `HDFS`). Update both laptops' `cluster/cluster.env` as follows:

| Variable | Pseudo-Node Value (Current) | Two-Laptop Value |
|---|---|---|
| `CLUSTER_MODE` | `"pseudo"` | `"two_node"` |
| `HDFS_DEFAULT_FS` | `"hdfs://localhost:9000"` | `"hdfs://<LAPTOP1_IP>:9000"` |
| `HDFS_REPLICATION` | `"1"` | **`"2"`** *(enables local-read clones & DataNode kill)* |
| `SPARK_MASTER_HOST` | `"localhost"` | `"<LAPTOP1_IP>"` |
| `SPARK_LOCAL_IP` | `"127.0.0.1"` | `"<LAPTOP1_IP>"` on Laptop 1; `"<LAPTOP2_IP>"` on Laptop 2 |
| `NODE1_HOST` | `"127.0.0.1"` | `"<LAPTOP1_IP>"` |
| `NODE2_HOST` | `"127.0.0.2"` | `"<LAPTOP2_IP>"` |
| `NODE1_CPUS` | `"0-3"` | Core range assigned to Worker 1 on Laptop 1 (e.g., `"0-3"`) |
| `NODE2_CPUS` | `"4-7"` | Core range assigned to Worker 2 on Laptop 2 (e.g., `"0-3"`) |
| `SYSTEM_CPUS` | `"8-15"` | Remaining cores on each laptop for OS/HDFS/Master/Collector (e.g., `"4-7"` or `"8-15"`) |

> **Important:** `cluster.env` is sourced by **every** script (`setup_hdfs.sh`, `setup_spark.sh`, `telemetry/config.py`, `telemetry/collector.py`, `model/build_dataset.py`, `policy/live_controller.py`, `policy/eval_phase8.py`), so nothing in Python code needs hard-coded IPs.

### Step 3: Set Up & Start Multi-Node HDFS (`replication = 2`)
1. **On Laptop 1 (NameNode + DataNode 1):**
   ```bash
   ./cluster/setup_hdfs.sh
   echo -e "<LAPTOP1_IP>\n<LAPTOP2_IP>" > "$HOME/bigdata/hadoop-3.3.6/etc/hadoop/workers"
   ```
   Ensure `$HADOOP_CONF_DIR/hdfs-site.xml` binds NameNode RPC cleanly on all interfaces (add `dfs.namenode.rpc-bind-host` = `0.0.0.0` if needed), then start NameNode + DataNode 1:
   ```bash
   ./cluster/hdfs.sh start
   hdfs dfsadmin -safemode wait
   hdfs dfs -mkdir -p /spark-logs /datasets /telemetry/raw /telemetry/parquet
   ```
2. **On Laptop 2 (DataNode 2 only):**
   Run `./cluster/setup_hdfs.sh` to install Hadoop and write `core-site.xml` / `hdfs-site.xml`, **wipe any local namenode state** (so Laptop 2 does not act as a separate NameNode), and start **only** DataNode:
   ```bash
   ./cluster/setup_hdfs.sh
   rm -rf ~/bigdata/hdfs/namenode/*
   source cluster/cluster.env
   export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR
   taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start datanode
   ```
3. **Verify 2 Live DataNodes from Laptop 1:**
   ```bash
   ~/bigdata/hadoop-3.3.6/bin/hdfs dfsadmin -report
   ```
   Confirm **`Live datanodes (2)`** (`<LAPTOP1_IP>` and `<LAPTOP2_IP>`).

### Step 4: Set Up & Start Two-Laptop Spark Standalone
1. Run on **both laptops**:
   ```bash
   ./cluster/setup_spark.sh
   ```
   *(Double-check `SPARK_LOCAL_IP` on Laptop 2 points to `<LAPTOP2_IP>` in `spark-env.sh`!)*
2. Configure `$SPARK_HOME/conf/workers` on **Laptop 1**:
   ```bash
   echo -e "<LAPTOP1_IP>\n<LAPTOP2_IP>" > "$HOME/bigdata/spark-3.5.5-bin-hadoop3/conf/workers"
   ```
3. **Start Master + Worker `n1` on Laptop 1, and Worker `n2` on Laptop 2:**
   - **On Laptop 1:**
     ```bash
     source cluster/cluster.env
     export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
     taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/sbin/start-master.sh"
     taskset -c "$NODE1_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
       org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" \
       --host "$NODE1_HOST" --webui-port "$NODE1_WORKER_WEBUI_PORT" --port "$NODE1_WORKER_PORT" \
       -c "$NODE1_CORES" -m "$NODE1_WORKER_MEMORY" "$SPARK_MASTER_URL"
     ```
   - **On Laptop 2 (directly or via `ssh <USER>@<LAPTOP2_IP>`):**
     ```bash
     source cluster/cluster.env
     export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
     taskset -c "$NODE2_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
       org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" \
       --host "$NODE2_HOST" --webui-port "$NODE2_WORKER_WEBUI_PORT" --port "$NODE2_WORKER_PORT" \
       -c "$NODE2_CORES" -m "$NODE2_WORKER_MEMORY" "$SPARK_MASTER_URL"
     ```
4. **Verify Two-Laptop Smoke Test from Laptop 1:**
   ```bash
   curl -s "http://${SPARK_MASTER_HOST}:8080/json/" | python3 -m json.tool | head -n 30
   taskset -c "$SYSTEM_CPUS" ~/bigdata/spark-3.5.5-bin-hadoop3/bin/spark-submit cluster/smoke_test.py
   ```
   Confirm `Workers: 2 ALIVE` in Spark Master UI (`http://<LAPTOP1_IP>:8080`) and both executors register under `<LAPTOP1_IP>` and `<LAPTOP2_IP>`.

---

## 3. Running Telemetry & Interference Across Two Laptops

Because `cluster/spark.sh` and `experiments/run_experiment.sh` currently spawn both `collector.py` instances and `interference.sh` locally on one host, for two physical laptops start per-node collectors/interference on the target machine via SSH:

1. **Start Per-Node Telemetry Collectors (`1.0 Hz` uploading directly to shared HDFS):**
   - On **Laptop 1 (`n1`):**
     ```bash
     source cluster/cluster.env
     export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR
     taskset -c "$SYSTEM_CPUS" ~/bigdata/venv/bin/python telemetry/collector.py \
       --node-id n1 --run-tag "<RUN_TAG>" --interval 1.0 \
       --output-dir data/telemetry/raw --cluster-env cluster/cluster.env --upload-hdfs &
     ```
   - On **Laptop 2 (`n2`) via SSH from Laptop 1:**
     ```bash
     ssh <USER>@<LAPTOP2_IP> "cd ~/Capstone-Project/proactive-spark-Big_Data_Analysis- && \
       source cluster/cluster.env && export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR && \
       taskset -c \$SYSTEM_CPUS ~/bigdata/venv/bin/python telemetry/collector.py \
       --node-id n2 --run-tag '<RUN_TAG>' --interval 1.0 \
       --output-dir data/telemetry/raw --cluster-env cluster/cluster.env --upload-hdfs" &
     ```
   Wait **`15 s`** (`PRE_LAUNCH_S=15`) before calling `spark-submit` so every task has a full `[t0 - 15s, t0]` pre-launch window.

2. **Optional Real Multi-Node Interference Profiles (On Laptop 2 via SSH):**
   - **CPU contention (same as single-laptop):**
     `ssh <USER>@<LAPTOP2_IP> "cd ~/Capstone-Project/proactive-spark-Big_Data_Analysis- && ./experiments/interference.sh start n2 cpu_contend"`
   - **Disk I/O contention (two-laptop only):**
     `ssh <USER>@<LAPTOP2_IP> "stress-ng --hdd 4 --hdd-bytes 1G --timeout 120s &"`
   - **Network delay/packet-loss contention (two-laptop only):**
     `ssh <USER>@<LAPTOP2_IP> "sudo tc qdisc add dev <ETH_OR_WLAN_IF> root netem delay 50ms 15ms loss 2%"`
     *(Remove afterward with `sudo tc qdisc del dev <IF> root`.)*
   - **DataNode-Kill Fault-Tolerance Demo (`dfs.replication=2` required):**
     During a running Spark job on Laptop 1, stop DataNode 2 (`ssh <USER>@<LAPTOP2_IP> "~/bigdata/hadoop-3.3.6/bin/hdfs --daemon stop datanode"`). Spark reads replicated blocks cleanly from Laptop 1 without job failure.

---

## 4. How to Predict Stragglers & Run the Current Models

All pre-trained models live under `data/models/`:
- `data/models/best_predictor.joblib` — Frozen **XGBoost** classifier (`xgb_full`, `53` features)
- `data/models/lgbm_predictor.joblib` — Frozen **LightGBM** classifier (`lgbm_full`, `53` features, `3.15 µs/task` batch / `1.664 ms` single-task)
- `data/models/duration_models.joblib` — Frozen **Duration Estimators** (`general_reg` + `straggler_reg`)
- `data/dataset/clean_baselines.json` — Stage-level clean-run median baselines

### 4.1 Option A: Real-Time Pre-Launch Prediction & Live Spark Control (`Phase 7`)
Once collectors have streamed >= `15 s` of telemetry (`telemetry/collector.py`), run `policy/live_controller.py` on **Laptop 1** before submitting any Spark job:

```bash
# Score both n1 and n2 using XGBoost (or pass --model lgbm) and print JSON decision:
~/bigdata/venv/bin/python policy/live_controller.py \
  --workload wordcount --size small --lam 1.50 --model xgb

# Or emit shell flags to launch spark-submit dynamically with proactive speculation:
eval "$(~/bigdata/venv/bin/python policy/live_controller.py \
  --workload wordcount --size small --lam 1.50 --model lgbm --emit-shell)"

taskset -c "$SYSTEM_CPUS" ~/bigdata/spark-3.5.5-bin-hadoop3/bin/spark-submit \
  $LIVE_SPARK_CONFS experiments/workloads.py --workload wordcount --size small \
  --hdfs-base "${HDFS_DEFAULT_FS}/datasets"
```
**What happens:**
- If **no node** triggers $S(t, n) > \lambda \cdot C(t)$ (`clean`), `LIVE_SPARK_CONFS` sets `spark.speculation=false` (`0` wasted clones).
- If **`n2` (or `n1`)** triggers $S(t, n) > \lambda \cdot C(t)$, `LIVE_SPARK_CONFS` enables proactive tuned speculation (`interval=100ms`, `quantile=0.5`, `multiplier=1.25`, `minTaskRuntime=300ms`), and `LIVE_FLAGGED_WORKER` identifies the degraded worker if using healthy-node placement avoidance.

*(Note: when running `policy/live_controller.py --run-tag <TAG>` on two separate laptops without copying `n2`'s JSONL over SSH, use `telemetry/to_parquet.py` or fetch `/telemetry/raw` from HDFS so Laptop 1 sees both `n1` and `n2` rows.)*

### 4.2 Option B: Batch Prediction & Replay on Recorded Two-Laptop Runs
1. **Generate uniform HDFS datasets once (on Laptop 1):**
   ```bash
   for wl in wordcount sort groupby; do
     spark-submit experiments/generate_data.py --workload "$wl" --size small --hdfs-base "${HDFS_DEFAULT_FS}/datasets"
   done
   ```
2. **Convert HDFS JSONL telemetry from both laptops to Parquet:**
   ```bash
   spark-submit telemetry/to_parquet.py
   ```
3. **Evaluate frozen models zero-shot on new two-laptop runs (`_2n` suffix) OR rebuild & retrain:**
   - **Zero-shot evaluation using current frozen models (`XGBoost` + `LightGBM` + `DurationEstimator`):**
     Run `policy/eval_phase8.py --run-suffix _2n --telemetry-source hdfs` *(after saving run metadata in `data/runs/*_2n.json`)*.
   - **Recommended full adaptation for physical LAN + disk/network interference:**
     Collect clean + interfered two-laptop runs across `none`, `cpu_contend`, `disk`, and `network`, then run the full Phase 4–6 pipeline to recalibrate `clean_baselines.json` and retrain `XGBoost` + `LightGBM` on real LAN/disk telemetry signals (`w15_cpu_iowait_mean`, `w15_disk_busy_ms_s_mean`, `w15_net_rx_mb_s_mean`):
     ```bash
     python model/build_dataset.py --telemetry-source hdfs --exclude-suffix _p8
     python model/train_predictor.py
     python policy/duration_model.py
     python policy/replay_sim.py
     ```

### 4.3 Option C: Interactive Prediction & Monitoring Dashboard
Start both the **FastAPI Web UI / REST API** (`:8501`) and **Streamlit Analytics UI** (`:8502`) on Laptop 1:
```bash
./dashboard/run_dashboards.sh 8501 8502
```
- **FastAPI Dashboard & REST API:** `http://<LAPTOP1_IP>:8501`
  - `GET /api/live?workload=wordcount&lam=1.50&model=lgbm` — live two-node pre-launch risk check
  - `POST /api/predict` — real-time XGBoost + LightGBM + $S > \lambda C$ inference for custom cluster metrics
  - `GET /api/overview` — summary of dataset, Phase 5, Phase 7, Phase 8, and HiBench metrics
- **Streamlit UI:** `http://<LAPTOP1_IP>:8502`
