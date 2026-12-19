#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <terasort|sql_join|ml_kmeans|pagerank> <none|cpu_contend|cpu_heavy|disk_contend> <off|default|tuned> <run_id> [target_node]" >&2
  exit 1
fi

WORKLOAD="$1"
INTERFERENCE="$2"
SPECULATION="$3"
RUN_ID="$4"
TARGET_NODE="${5:-n2}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/common.sh"
require_two_node_configured

export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
export PATH="$BIGDATA_ROOT/venv/bin:$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

case "$SPECULATION" in
  off) SPEC_CONFS=(--conf spark.speculation=false) ;;
  default) SPEC_CONFS=(--conf spark.speculation=true) ;;
  tuned)
    SPEC_CONFS=(
      --conf spark.speculation=true
      --conf spark.speculation.interval=100ms
      --conf spark.speculation.quantile=0.5
      --conf spark.speculation.multiplier=1.3
      --conf spark.speculation.minTaskRuntime=500ms
    )
    ;;
  *) echo "Unknown speculation mode: $SPECULATION" >&2; exit 1 ;;
esac

RUN_TAG="hibench_${WORKLOAD}__small__${INTERFERENCE}__${TARGET_NODE}__spec-${SPECULATION}__${RUN_ID}"
LOG_DIR="$REPO_DIR/data/hibench/logs"
META_DIR="$REPO_DIR/data/hibench/runs"
TELEM_DIR="$REPO_DIR/data/telemetry/raw"
mkdir -p "$LOG_DIR" "$META_DIR" "$TELEM_DIR"

LOG_FILE="$LOG_DIR/${RUN_TAG}.log"
META_FILE="$META_DIR/${RUN_TAG}.json"
PRE_LAUNCH_S="${PRE_LAUNCH_S:-15}"

if ! jps | grep -q NameNode; then
  "$REPO_DIR/cluster/hdfs.sh" start-all
  hdfs dfsadmin -safemode wait
fi
if ! jps | grep -q Master; then
  "$REPO_DIR/cluster/spark.sh" start-all
fi

# Ensure HiBench HDFS inputs exist cleanly before interference starts
if ! hdfs dfs -test -e "/datasets/hibench_pagerank/_SUCCESS" 2>/dev/null; then
  echo "Generating HiBench datasets in HDFS..."
  taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" \
    "$REPO_DIR/experiments/hibench_suite.py" --workload datagen_only --hdfs-base "${HDFS_DEFAULT_FS}/datasets"
fi

TELEM_PIDS=()
REMOTE_TELEM_STARTED=0
stop_collectors() {
  for pid in "${TELEM_PIDS[@]:-}"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  TELEM_PIDS=()
  if [ "$REMOTE_TELEM_STARTED" -eq 1 ]; then
    ssh_node2 "if [ -f '/tmp/telem_${RUN_TAG}_${NODE2_ID}.pid' ]; then \
      rpid=\$(cat '/tmp/telem_${RUN_TAG}_${NODE2_ID}.pid'); \
      kill -TERM \"\$rpid\" 2>/dev/null || true; \
      while kill -0 \"\$rpid\" 2>/dev/null; do sleep 0.5; done; \
      rm -f '/tmp/telem_${RUN_TAG}_${NODE2_ID}.pid'; \
    fi" || true
    REMOTE_TELEM_STARTED=0
  fi
}

cleanup() {
  stop_collectors
  "$REPO_DIR/experiments/interference.sh" stop "$TARGET_NODE" >/dev/null 2>&1 || true
}
trap cleanup EXIT

"$REPO_DIR/experiments/interference.sh" start "$TARGET_NODE" "$INTERFERENCE"

if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
  taskset -c "$SYSTEM_CPUS" "$BIGDATA_ROOT/venv/bin/python" \
    "$REPO_DIR/telemetry/collector.py" \
    --node-id "$NODE1_ID" \
    --run-tag "$RUN_TAG" \
    --interval "$TELEMETRY_INTERVAL_S" \
    --output-dir "$TELEM_DIR" \
    --cluster-env "$REPO_DIR/cluster/cluster.env" \
    --upload-hdfs > "$LOG_DIR/${RUN_TAG}__telem_${NODE1_ID}.log" 2>&1 &
  TELEM_PIDS+=("$!")

  ssh_node2 "cd '${NODE2_REPO_DIR}' && source cluster/common.sh && \
    export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR && \
    export PATH=\"\$BIGDATA_ROOT/venv/bin:\$JAVA_HOME/bin:\$HADOOP_HOME/bin:\$PATH\" && \
    mkdir -p data/hibench/logs data/telemetry/raw; \
    setsid taskset -c \"\$SYSTEM_CPUS\" \"\$BIGDATA_ROOT/venv/bin/python\" telemetry/collector.py \
      --node-id '${NODE2_ID}' \
      --run-tag '${RUN_TAG}' \
      --interval '${TELEMETRY_INTERVAL_S}' \
      --output-dir data/telemetry/raw \
      --cluster-env cluster/cluster.env \
      --upload-hdfs > 'data/hibench/logs/${RUN_TAG}__telem_${NODE2_ID}.log' 2>&1 < /dev/null & \
    echo \$! > '/tmp/telem_${RUN_TAG}_${NODE2_ID}.pid'"
  REMOTE_TELEM_STARTED=1
else
  for nid in "$NODE1_ID" "$NODE2_ID"; do
    taskset -c "$SYSTEM_CPUS" "$BIGDATA_ROOT/venv/bin/python" \
      "$REPO_DIR/telemetry/collector.py" \
      --node-id "$nid" \
      --run-tag "$RUN_TAG" \
      --interval "$TELEMETRY_INTERVAL_S" \
      --output-dir "$TELEM_DIR" \
      --cluster-env "$REPO_DIR/cluster/cluster.env" \
      --upload-hdfs > "$LOG_DIR/${RUN_TAG}__telem_${nid}.log" 2>&1 &
    TELEM_PIDS+=("$!")
  done
fi
sleep "$PRE_LAUNCH_S"

START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
T0_MS="$(date +%s%3N)"
set +e
taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" \
  --name "$RUN_TAG" \
  "${SPEC_CONFS[@]}" \
  "$REPO_DIR/experiments/hibench_suite.py" \
  --workload "$WORKLOAD" \
  --hdfs-base "${HDFS_DEFAULT_FS}/datasets" > "$LOG_FILE" 2>&1
RC=$?
set -e
T1_MS="$(date +%s%3N)"
WALL_S="$(python3 -c "print(round(($T1_MS - $T0_MS) / 1000.0, 3))")"

stop_collectors

APP_ID="$(grep -oE 'app-[0-9]{14}-[0-9]{4}' "$LOG_FILE" | head -n 1 || true)"
WORKLOAD_ELAPSED_S="$(grep -oE 'elapsed_s=[0-9]+\.[0-9]+' "$LOG_FILE" | head -n 1 | cut -d= -f2 || true)"

cat > "$META_FILE" <<EOF
{
  "run_tag": "${RUN_TAG}",
  "workload": "hibench_${WORKLOAD}",
  "size": "small",
  "interference": "${INTERFERENCE}",
  "target_node": "${TARGET_NODE}",
  "speculation": "${SPECULATION}",
  "run_id": "${RUN_ID}",
  "app_id": "${APP_ID}",
  "event_log_hdfs": "${HDFS_DEFAULT_FS}${SPARK_LOG_DIR}/${APP_ID}",
  "wall_time_s": ${WALL_S},
  "workload_elapsed_s": ${WORKLOAD_ELAPSED_S:-null},
  "exit_code": ${RC},
  "timestamp_utc": "${START_UTC}",
  "log_file": "${LOG_FILE}"
}
EOF
echo "HiBench finished: tag=${RUN_TAG} rc=${RC} app_id=${APP_ID} wall_s=${WALL_S} workload_s=${WORKLOAD_ELAPSED_S:-NA}"
exit "$RC"
