#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/cluster.env"

export JAVA_HOME
export HADOOP_HOME
export HADOOP_CONF_DIR
export SPARK_HOME
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

cmd="${1:-status}"

case "$cmd" in
  start)
    mkdir -p "$SPARK_WORK_DIR/worker-$NODE1_WORKER_INSTANCE" "$SPARK_WORK_DIR/worker-$NODE2_WORKER_INSTANCE"

    if ! jps | grep -q Master; then
      echo "Starting Spark Master on $SPARK_MASTER_URL (pinned to system cores $SYSTEM_CPUS)..."
      taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/sbin/start-master.sh"
    fi

    if [ "$(jps | grep -c Worker || true)" -lt 2 ]; then
      echo "Starting Worker $NODE1_ID (instance $NODE1_WORKER_INSTANCE) pinned to CPUs $NODE1_CPUS..."
      taskset -c "$NODE1_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
        org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" \
        --host "$NODE1_HOST" \
        --webui-port "$NODE1_WORKER_WEBUI_PORT" \
        --port "$NODE1_WORKER_PORT" \
        -c "$NODE1_CORES" -m "$NODE1_WORKER_MEMORY" \
        --work-dir "$SPARK_WORK_DIR/worker-$NODE1_WORKER_INSTANCE" \
        "$SPARK_MASTER_URL" || true

      echo "Starting Worker $NODE2_ID (instance $NODE2_WORKER_INSTANCE) pinned to CPUs $NODE2_CPUS..."
      taskset -c "$NODE2_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
        org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" \
        --host "$NODE2_HOST" \
        --webui-port "$NODE2_WORKER_WEBUI_PORT" \
        --port "$NODE2_WORKER_PORT" \
        -c "$NODE2_CORES" -m "$NODE2_WORKER_MEMORY" \
        --work-dir "$SPARK_WORK_DIR/worker-$NODE2_WORKER_INSTANCE" \
        "$SPARK_MASTER_URL" || true
    fi

    sleep 3
    jps
    ;;
  stop)
    echo "Stopping Spark Workers and Master..."
    "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" || true
    "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" || true
    "$SPARK_HOME/sbin/stop-master.sh" || true
    jps
    ;;
  status)
    jps
    curl -sf "http://${SPARK_MASTER_HOST}:${SPARK_MASTER_WEBUI_PORT}/json/" | python3 -m json.tool | head -n 45 || true
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac
