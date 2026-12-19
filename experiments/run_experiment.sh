#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: $0 <workload> <size> <interference> <speculation> <run_id> [target_node]" >&2
  echo "  workload:     wordcount | sort | groupby" >&2
  echo "  size:         small | medium | large" >&2
  echo "  interference: none | cpu_light | cpu_medium | cpu_heavy | cpu_contend | disk_contend" >&2
  echo "  speculation:  off | default | tuned" >&2
  echo "  run_id:       e.g. r01" >&2
  exit 1
fi

WORKLOAD="$1"
SIZE="$2"
INTERFERENCE="$3"
SPECULATION="$4"
RUN_ID="$5"
TARGET_NODE="${6:-n2}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/common.sh"
require_two_node_configured

export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
export PATH="$BIGDATA_ROOT/venv/bin:$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

case "$SPECULATION" in
  off)
    SPEC_CONFS=(--conf spark.speculation=false)
    ;;
  default)
    SPEC_CONFS=(--conf spark.speculation=true)
    ;;
  tuned)
    SPEC_CONFS=(
      --conf spark.speculation=true
      --conf spark.speculation.interval=100ms
      --conf spark.speculation.quantile=0.5
      --conf spark.speculation.multiplier=1.3
      --conf spark.speculation.minTaskRuntime=500ms
    )
    ;;
  *)
    echo "Unknown speculation mode: $SPECULATION" >&2
    exit 1
    ;;
esac

RUN_TAG="${WORKLOAD}__${SIZE}__${INTERFERENCE}__${TARGET_NODE}__spec-${SPECULATION}__${RUN_ID}"
LOG_DIR="$REPO_DIR/data/logs"
META_DIR="$REPO_DIR/data/runs"
TELEM_DIR="$REPO_DIR/data/telemetry/raw"
mkdir -p "$LOG_DIR" "$META_DIR" "$TELEM_DIR"

LOG_FILE="$LOG_DIR/${RUN_TAG}.log"
META_FILE="$META_DIR/${RUN_TAG}.json"
WITH_TELEMETRY="${WITH_TELEMETRY:-1}"
PRE_LAUNCH_S="${PRE_LAUNCH_S:-15}"

# Ensure HDFS and Spark are running
if ! jps | grep -q NameNode; then
  "$REPO_DIR/cluster/hdfs.sh" start-all
  hdfs dfsadmin -safemode wait
fi
if ! jps | grep -q Master; then
  "$REPO_DIR/cluster/spark.sh" start-all
fi

# Generate uniform HDFS dataset if not yet present
DATASET_PATH="/datasets/${WORKLOAD}_${SIZE}"
if ! hdfs dfs -test -e "${DATASET_PATH}/_SUCCESS" 2>/dev/null; then
  echo "Dataset ${DATASET_PATH} not found in HDFS; generating..."
  taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" \
    "$REPO_DIR/experiments/generate_data.py" \
    --workload "$WORKLOAD" \
    --size "$SIZE" \
    --hdfs-base "${HDFS_DEFAULT_FS}/datasets"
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

if [ "$WITH_TELEMETRY" = "1" ]; then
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
      mkdir -p data/logs data/telemetry/raw; \
      setsid taskset -c \"\$SYSTEM_CPUS\" \"\$BIGDATA_ROOT/venv/bin/python\" telemetry/collector.py \
        --node-id '${NODE2_ID}' \
        --run-tag '${RUN_TAG}' \
        --interval '${TELEMETRY_INTERVAL_S}' \
        --output-dir data/telemetry/raw \
        --cluster-env cluster/cluster.env \
        --upload-hdfs > 'data/logs/${RUN_TAG}__telem_${NODE2_ID}.log' 2>&1 < /dev/null & \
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
  echo "Collecting ${PRE_LAUNCH_S}s pre-launch telemetry window..."
  sleep "$PRE_LAUNCH_S"
fi

START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
T0_MS="$(date +%s%3N)"

set +e
taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" \
  --name "$RUN_TAG" \
  "${SPEC_CONFS[@]}" \
  "$REPO_DIR/experiments/workloads.py" \
  --workload "$WORKLOAD" \
  --size "$SIZE" \
  --hdfs-base "${HDFS_DEFAULT_FS}/datasets" > "$LOG_FILE" 2>&1
RC=$?
set -e

T1_MS="$(date +%s%3N)"
WALL_S="$(python3 -c "print(round(($T1_MS - $T0_MS) / 1000.0, 3))")"

# Stop collectors before writing metadata so final HDFS upload completes cleanly
stop_collectors

APP_ID="$(grep -oE 'app-[0-9]{14}-[0-9]{4}' "$LOG_FILE" | head -n 1 || true)"
WORKLOAD_ELAPSED_S="$(grep -oE 'elapsed_s=[0-9]+\.[0-9]+' "$LOG_FILE" | head -n 1 | cut -d= -f2 || true)"

cat > "$META_FILE" <<EOF
{
  "run_tag": "${RUN_TAG}",
  "workload": "${WORKLOAD}",
  "size": "${SIZE}",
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

echo "Run finished: tag=${RUN_TAG} rc=${RC} app_id=${APP_ID} wall_s=${WALL_S} workload_s=${WORKLOAD_ELAPSED_S:-NA}"
exit "$RC"
