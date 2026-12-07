#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/cluster.env"

export JAVA_HOME

mkdir -p "$BIGDATA_ROOT" "$DOWNLOADS_DIR" "$HDFS_NAMENODE_DIR" "$HDFS_DATANODE_DIR"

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

echo "Configuring $HADOOP_CONF_DIR..."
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
</configuration>
EOF

if [ ! -f "$HDFS_NAMENODE_DIR/current/VERSION" ]; then
  echo "Formatting HDFS NameNode..."
  "$HADOOP_HOME/bin/hdfs" namenode -format -nonInteractive
else
  echo "NameNode already formatted at $HDFS_NAMENODE_DIR."
fi

"$HADOOP_HOME/bin/hadoop" version
