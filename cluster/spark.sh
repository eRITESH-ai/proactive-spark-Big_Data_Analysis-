#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

export JAVA_HOME
export HADOOP_HOME
export HADOOP_CONF_DIR
export SPARK_HOME
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

cmd="${1:-status}"

start_worker_1() {
  mkdir -p "$SPARK_WORK_DIR/worker-$NODE1_WORKER_INSTANCE"
  echo "Starting Worker $NODE1_ID (instance $NODE1_WORKER_INSTANCE, host $NODE1_HOST) pinned to CPUs $NODE1_CPUS..."
  taskset -c "$NODE1_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
    org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" \
    --host "$NODE1_HOST" \
    --webui-port "$NODE1_WORKER_WEBUI_PORT" \
    --port "$NODE1_WORKER_PORT" \
    -c "$NODE1_CORES" -m "$NODE1_WORKER_MEMORY" \
    --work-dir "$SPARK_WORK_DIR/worker-$NODE1_WORKER_INSTANCE" \
    "$SPARK_MASTER_URL" || true
}

start_worker_2() {
  mkdir -p "$SPARK_WORK_DIR/worker-$NODE2_WORKER_INSTANCE"
  echo "Starting Worker $NODE2_ID (instance $NODE2_WORKER_INSTANCE, host $NODE2_HOST) pinned to CPUs $NODE2_CPUS..."
  taskset -c "$NODE2_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
    org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" \
    --host "$NODE2_HOST" \
    --webui-port "$NODE2_WORKER_WEBUI_PORT" \
    --port "$NODE2_WORKER_PORT" \
    -c "$NODE2_CORES" -m "$NODE2_WORKER_MEMORY" \
    --work-dir "$SPARK_WORK_DIR/worker-$NODE2_WORKER_INSTANCE" \
    "$SPARK_MASTER_URL" || true
}

start_local() {
  if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
    if [ "$NODE_ROLE" = "worker" ]; then
      if [ "$(jps | grep -c Worker || true)" -lt 1 ]; then
        start_worker_2
      fi
    else
      if ! jps | grep -q Master; then
        echo "Starting Spark Master on $SPARK_MASTER_URL (pinned to system cores $SYSTEM_CPUS)..."
        taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start \
          org.apache.spark.deploy.master.Master 1 \
          --host "$SPARK_MASTER_HOST" --port "$SPARK_MASTER_PORT" --webui-port "$SPARK_MASTER_WEBUI_PORT"
      fi
      if [ "$(jps | grep -c Worker || true)" -lt 1 ]; then
        start_worker_1
      fi
    fi
  else
    if ! jps | grep -q Master; then
      echo "Starting Spark Master on $SPARK_MASTER_URL (pinned to system cores $SYSTEM_CPUS)..."
      taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/sbin/start-master.sh"
    fi
    if [ "$(jps | grep -c Worker || true)" -lt 2 ]; then
      start_worker_1
      start_worker_2
    fi
  fi

  sleep 3
  jps
}

stop_local() {
  echo "Stopping local Spark daemons (mode=${CLUSTER_MODE}, role=${NODE_ROLE})..."
  if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
    if [ "$NODE_ROLE" = "worker" ]; then
      "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" || true
    else
      "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" || true
      "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.master.Master 1 || "$SPARK_HOME/sbin/stop-master.sh" || true
    fi
  else
    "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" || true
    "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE1_WORKER_INSTANCE" || true
    "$SPARK_HOME/sbin/stop-master.sh" || true
  fi
  jps
}

case "$cmd" in
  start)
    start_local
    ;;
  stop)
    stop_local
    ;;
  start-all)
    start_local
    if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "$NODE_ROLE" = "main" ]; then
      echo "Starting Worker $NODE2_ID on worker laptop ($NODE2_HOST)..."
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/spark.sh start"
    fi
    ;;
  stop-all)
    if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "$NODE_ROLE" = "main" ]; then
      echo "Stopping Worker $NODE2_ID on worker laptop ($NODE2_HOST)..."
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/spark.sh stop" || true
    fi
    stop_local
    ;;
  status)
    jps
    curl -sf "http://${SPARK_MASTER_HOST}:${SPARK_MASTER_WEBUI_PORT}/json/" | python3 -m json.tool | head -n 45 || true
    ;;
  *)
    echo "Usage: $0 {start|stop|start-all|stop-all|status}"
    exit 1
    ;;
esac
