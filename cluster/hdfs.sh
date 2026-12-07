#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/cluster.env"

export JAVA_HOME
export HADOOP_HOME
export HADOOP_CONF_DIR
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$PATH"

cmd="${1:-status}"

case "$cmd" in
  start)
    echo "Starting HDFS NameNode and DataNode (pinned to system cores $SYSTEM_CPUS)..."
    jps | grep -q NameNode || taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start namenode
    jps | grep -q DataNode || taskset -c "$SYSTEM_CPUS" "$HADOOP_HOME/bin/hdfs" --daemon start datanode
    sleep 2
    jps
    ;;
  stop)
    echo "Stopping HDFS DataNode and NameNode..."
    "$HADOOP_HOME/bin/hdfs" --daemon stop datanode || true
    "$HADOOP_HOME/bin/hdfs" --daemon stop namenode || true
    jps
    ;;
  status)
    jps
    "$HADOOP_HOME/bin/hdfs" dfsadmin -report | head -n 25 || true
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac
