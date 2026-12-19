#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# Optional override: ./setup_hdfs.sh --role worker
if [ "${1:-}" = "--role" ] && [ -n "${2:-}" ]; then
  NODE_ROLE="$2"
  if [ "$NODE_ROLE" = "worker" ]; then
    SPARK_LOCAL_IP="${NODE2_HOST}"
    SYSTEM_CPUS="$(_clamp_cpus "${NODE2_SYSTEM_CPUS:-$SYSTEM_CPUS}")"
  else
    NODE_ROLE="main"
    SPARK_LOCAL_IP="${NODE1_HOST}"
    SYSTEM_CPUS="$(_clamp_cpus "${NODE1_SYSTEM_CPUS:-$SYSTEM_CPUS}")"
  fi
fi

export JAVA_HOME

mkdir -p "$BIGDATA_ROOT" "$DOWNLOADS_DIR" "$HDFS_DATANODE_DIR"
if [ "$NODE_ROLE" = "main" ]; then
  mkdir -p "$HDFS_NAMENODE_DIR"
fi

TARBALL="hadoop-${HADOOP_VERSION}.tar.gz"
TARBALL_PATH="$DOWNLOADS_DIR/$TARBALL"

if [ ! -d "$HADOOP_HOME/bin" ]; then
  if [ ! -f "$TARBALL_PATH" ]; then
    echo "Downloading $TARBALL..."
    DLCDN_URL="https://dlcdn.apache.org/hadoop/common/hadoop-${HADOOP_VERSION}/${TARBALL}"
    ARCHIVE_URL="https://archive.apache.org/dist/hadoop/common/hadoop-${HADOOP_VERSION}/${TARBALL}"
    if ! curl -fL --retry 3 -o "$TARBALL_PATH.part" "$DLCDN_URL"; then
      echo "dlcdn unavailable, falling back to archive.apache.org..."
      curl -fL --retry 3 -o "$TARBALL_PATH.part" "$ARCHIVE_URL"
    fi
    mv "$TARBALL_PATH.part" "$TARBALL_PATH"
  fi
  echo "Extracting $TARBALL to $BIGDATA_ROOT..."
  tar -xzf "$TARBALL_PATH" -C "$BIGDATA_ROOT"
fi

echo "Configuring $HADOOP_CONF_DIR (mode=${CLUSTER_MODE}, role=${NODE_ROLE})..."
if grep -q '^export JAVA_HOME=' "$HADOOP_CONF_DIR/hadoop-env.sh"; then
  sed -i "s|^export JAVA_HOME=.*|export JAVA_HOME=${JAVA_HOME}|" "$HADOOP_CONF_DIR/hadoop-env.sh"
elif grep -q '^# export JAVA_HOME=' "$HADOOP_CONF_DIR/hadoop-env.sh"; then
  sed -i "s|^# export JAVA_HOME=.*|export JAVA_HOME=${JAVA_HOME}|" "$HADOOP_CONF_DIR/hadoop-env.sh"
else
  echo "export JAVA_HOME=${JAVA_HOME}" >> "$HADOOP_CONF_DIR/hadoop-env.sh"
fi

cat > "$HADOOP_CONF_DIR/core-site.xml" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>fs.defaultFS</name>
    <value>${HDFS_DEFAULT_FS}</value>
  </property>
</configuration>
EOF

EXTRA_HDFS_PROPS=""
if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
  EXTRA_HDFS_PROPS=$(cat <<'PROPS'
  <property>
    <name>dfs.namenode.rpc-bind-host</name>
    <value>0.0.0.0</value>
  </property>
  <property>
    <name>dfs.namenode.http-bind-host</name>
    <value>0.0.0.0</value>
  </property>
  <property>
    <name>dfs.datanode.address</name>
    <value>0.0.0.0:9866</value>
  </property>
  <property>
    <name>dfs.datanode.http.address</name>
    <value>0.0.0.0:9864</value>
  </property>
  <property>
    <name>dfs.datanode.ipc.address</name>
    <value>0.0.0.0:9867</value>
  </property>
  <property>
    <name>dfs.datanode.use.datanode.hostname</name>
    <value>false</value>
  </property>
  <property>
    <name>dfs.client.use.datanode.hostname</name>
    <value>false</value>
  </property>
  <property>
    <name>dfs.namenode.datanode.registration.ip-hostname-check</name>
    <value>false</value>
  </property>
  <property>
    <name>dfs.permissions.enabled</name>
    <value>false</value>
  </property>
PROPS
)
fi

cat > "$HADOOP_CONF_DIR/hdfs-site.xml" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>dfs.replication</name>
    <value>${HDFS_REPLICATION}</value>
  </property>
  <property>
    <name>dfs.blocksize</name>
    <value>${HDFS_BLOCKSIZE}</value>
  </property>
  <property>
    <name>dfs.namenode.name.dir</name>
    <value>file://${HDFS_NAMENODE_DIR}</value>
  </property>
  <property>
    <name>dfs.datanode.data.dir</name>
    <value>file://${HDFS_DATANODE_DIR}</value>
  </property>
${EXTRA_HDFS_PROPS}
</configuration>
EOF

if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "${NODE2_HOST:-}" != "WORKER_LAPTOP_IP" ]; then
  printf "%s\n%s\n" "${NODE1_HOST}" "${NODE2_HOST}" > "$HADOOP_CONF_DIR/workers"
else
  printf "%s\n" "${NODE1_HOST}" > "$HADOOP_CONF_DIR/workers"
fi

if [ "$NODE_ROLE" = "main" ]; then
  if [ ! -f "$HDFS_NAMENODE_DIR/current/VERSION" ]; then
    echo "Formatting HDFS NameNode..."
    "$HADOOP_HOME/bin/hdfs" namenode -format -nonInteractive
  else
    echo "NameNode already formatted at $HDFS_NAMENODE_DIR."
  fi
else
  echo "Worker node role: skipping NameNode format (clearing any local namenode dir)."
  rm -rf "${HDFS_NAMENODE_DIR:?}/"* 2>/dev/null || true
fi

"$HADOOP_HOME/bin/hadoop" version
