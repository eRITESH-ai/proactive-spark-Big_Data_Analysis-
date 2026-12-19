#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

export JAVA_HOME
export HADOOP_HOME
export HADOOP_CONF_DIR
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$PATH"

cmd="${1:-status}"

start_local() {
  if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "$NODE_ROLE" = "worker" ]; then
    echo "Starting HDFS DataNode on worker (pinned to system cores $SYSTEM_CPUS)..."
    jps | grep -q DataNode || taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start datanode
  else
    echo "Starting HDFS NameNode and DataNode (pinned to system cores $SYSTEM_CPUS)..."
    jps | grep -q NameNode || taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start namenode
    jps | grep -q DataNode || taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start datanode
  fi
  sleep 2
  jps
}

stop_local() {
  echo "Stopping local HDFS daemons (role=$NODE_ROLE)..."
  "$HADOOP_HOME/bin/hdfs" --daemon stop datanode || true
  if [ "$NODE_ROLE" = "main" ]; then
    "$HADOOP_HOME/bin/hdfs" --daemon stop namenode || true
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
      echo "Starting DataNode on worker laptop ($NODE2_HOST)..."
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/hdfs.sh start"
    fi
    ;;
  stop-all)
    if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "$NODE_ROLE" = "main" ]; then
      echo "Stopping DataNode on worker laptop ($NODE2_HOST)..."
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/hdfs.sh stop" || true
    fi
    stop_local
    ;;
  status)
    jps
    "$HADOOP_HOME/bin/hdfs" dfsadmin -report | head -n 30 || true
    ;;
  *)
    echo "Usage: $0 {start|stop|start-all|stop-all|status}"
    exit 1
    ;;
esac
