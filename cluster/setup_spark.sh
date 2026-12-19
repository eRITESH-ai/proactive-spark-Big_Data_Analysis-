#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# Optional override: ./setup_spark.sh --role worker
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

mkdir -p "$BIGDATA_ROOT" "$DOWNLOADS_DIR" "$SPARK_WORK_DIR" "$SPARK_LOCAL_DIR"

TARBALL="spark-${SPARK_VERSION}-bin-${SPARK_HADOOP_TAG}.tgz"
TARBALL_PATH="$DOWNLOADS_DIR/$TARBALL"

if [ ! -d "$SPARK_HOME/bin" ]; then
  if [ ! -f "$TARBALL_PATH" ]; then
    echo "Downloading $TARBALL..."
    DLCDN_URL="https://dlcdn.apache.org/spark/spark-${SPARK_VERSION}/${TARBALL}"
    ARCHIVE_URL="https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/${TARBALL}"
    if ! curl -fL --retry 3 -o "$TARBALL_PATH.part" "$DLCDN_URL"; then
      echo "dlcdn unavailable, falling back to archive.apache.org..."
      curl -fL --retry 3 -o "$TARBALL_PATH.part" "$ARCHIVE_URL"
    fi
    mv "$TARBALL_PATH.part" "$TARBALL_PATH"
  fi
  echo "Extracting $TARBALL to $BIGDATA_ROOT..."
  tar -xzf "$TARBALL_PATH" -C "$BIGDATA_ROOT"
fi

# Create Python 3.11 venv on Linux/WSL2 ext4 and install pyspark matching SPARK_VERSION
export PATH="$HOME/.local/bin:$PATH"
VENV_DIR="$BIGDATA_ROOT/venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "Creating Python $PYTHON_VERSION virtualenv at $VENV_DIR..."
  uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
fi
if ! "$VENV_DIR/bin/python" -c "import pyspark; assert pyspark.__version__ == '$SPARK_VERSION'" 2>/dev/null; then
  echo "Installing pyspark==$SPARK_VERSION into $VENV_DIR..."
  uv pip install --python "$VENV_DIR/bin/python" "pyspark==$SPARK_VERSION"
fi

echo "Configuring Spark in $SPARK_HOME/conf (mode=${CLUSTER_MODE}, role=${NODE_ROLE}, local_ip=${SPARK_LOCAL_IP})..."
cat > "$SPARK_HOME/conf/spark-env.sh" <<EOF
#!/usr/bin/env bash
export JAVA_HOME="${JAVA_HOME}"
export HADOOP_CONF_DIR="${HADOOP_CONF_DIR}"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP}"
export SPARK_PUBLIC_DNS="${SPARK_LOCAL_IP}"
export SPARK_MASTER_HOST="${SPARK_MASTER_HOST}"
export SPARK_MASTER_PORT="${SPARK_MASTER_PORT}"
export SPARK_MASTER_WEBUI_PORT="${SPARK_MASTER_WEBUI_PORT}"
export SPARK_LOCAL_DIRS="${SPARK_LOCAL_DIR}"
export PATH="${VENV_DIR}/bin:\$PATH"
export PYSPARK_PYTHON="python3.11"
export PYSPARK_DRIVER_PYTHON="${VENV_DIR}/bin/python"
EOF
chmod +x "$SPARK_HOME/conf/spark-env.sh"

DRIVER_NET_CONFS=""
if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
  DRIVER_NET_CONFS=$(cat <<EOF
spark.driver.host                ${MAIN_HOST}
spark.driver.bindAddress         0.0.0.0
EOF
)
fi

cat > "$SCRIPT_DIR/spark-defaults.conf" <<EOF
# Generated from cluster.env — edit cluster.env and re-run setup_spark.sh
spark.master                     ${SPARK_MASTER_URL}
spark.eventLog.enabled           true
spark.eventLog.dir               ${HDFS_DEFAULT_FS}${SPARK_LOG_DIR}
spark.history.fs.logDirectory    ${HDFS_DEFAULT_FS}${SPARK_LOG_DIR}
spark.executor.cores             ${SPARK_EXECUTOR_CORES}
spark.executor.memory            ${SPARK_EXECUTOR_MEMORY}
spark.cores.max                  ${SPARK_CORES_MAX}
spark.local.dir                  ${SPARK_LOCAL_DIR}
spark.scheduler.minRegisteredResourcesRatio      1.0
spark.scheduler.maxRegisteredResourcesWaitingTime 60s
spark.speculation                false
${DRIVER_NET_CONFS}
EOF
cp "$SCRIPT_DIR/spark-defaults.conf" "$SPARK_HOME/conf/spark-defaults.conf"

if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "${NODE2_HOST:-}" != "WORKER_LAPTOP_IP" ]; then
  printf "%s\n%s\n" "${NODE1_HOST}" "${NODE2_HOST}" > "$SPARK_HOME/conf/workers"
else
  printf "%s\n" "${NODE1_HOST}" > "$SPARK_HOME/conf/workers"
fi

"$SPARK_HOME/bin/spark-submit" --version
