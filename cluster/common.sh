#!/usr/bin/env bash
# Shared cluster config loader and role/SSH helpers.

_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_COMMON_DIR/cluster.env"
if [ -f "$_COMMON_DIR/local.env" ]; then
  source "$_COMMON_DIR/local.env"
fi

# Resolve machine-specific defaults when CLUSTER_MODE="two_node"
if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
  NODE_ROLE="${NODE_ROLE:-main}"
  if [ "$NODE_ROLE" = "worker" ]; then
    SPARK_LOCAL_IP="${NODE2_HOST}"
    SYSTEM_CPUS="${NODE2_SYSTEM_CPUS:-${SYSTEM_CPUS}}"
    LOCAL_NODE_ID="${NODE2_ID}"
  else
    NODE_ROLE="main"
    SPARK_LOCAL_IP="${NODE1_HOST}"
    SYSTEM_CPUS="${NODE1_SYSTEM_CPUS:-${SYSTEM_CPUS}}"
    LOCAL_NODE_ID="${NODE1_ID}"
  fi
else
  NODE_ROLE="main"
  LOCAL_NODE_ID="${NODE1_ID}"
fi

# Clamp CPU range if the current host has fewer logical CPUs than configured
_clamp_cpus() {
  local spec="$1"
  local ncpu
  ncpu="$(nproc 2>/dev/null || echo 1)"
  if [[ "$spec" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    local lo="${BASH_REMATCH[1]}"
    local hi="${BASH_REMATCH[2]}"
    if [ "$lo" -ge "$ncpu" ]; then
      echo "0-$((ncpu - 1))"
      return
    fi
    if [ "$hi" -ge "$ncpu" ]; then
      echo "${lo}-$((ncpu - 1))"
      return
    fi
  fi
  echo "$spec"
}

SYSTEM_CPUS="$(_clamp_cpus "$SYSTEM_CPUS")"
if [ "$NODE_ROLE" = "worker" ]; then
  NODE2_CPUS="$(_clamp_cpus "$NODE2_CPUS")"
else
  NODE1_CPUS="$(_clamp_cpus "$NODE1_CPUS")"
fi

require_two_node_configured() {
  if [ "${CLUSTER_MODE:-pseudo}" != "two_node" ]; then
    return 0
  fi
  if [ -z "${MAIN_HOST:-}" ] || [ "${MAIN_HOST}" = "MAIN_LAPTOP_IP" ]; then
    echo "ERROR: Set MAIN_HOST in cluster/cluster.env to the main laptop's LAN IP." >&2
    exit 1
  fi
  if [ -z "${NODE2_HOST:-}" ] || [ "${NODE2_HOST}" = "WORKER_LAPTOP_IP" ]; then
    echo "ERROR: Set NODE2_HOST in cluster/cluster.env to the worker laptop's LAN IP." >&2
    exit 1
  fi
  if [ "${NODE_ROLE}" = "main" ] && { [ -z "${NODE2_SSH_USER:-}" ] || [ "${NODE2_SSH_USER}" = "WORKER_SSH_USER" ]; }; then
    echo "ERROR: Set NODE2_SSH_USER in cluster/cluster.env to the worker laptop's SSH username." >&2
    exit 1
  fi
}

ssh_node2() {
  require_two_node_configured
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new \
    "${NODE2_SSH_USER}@${NODE2_HOST}" "$@"
}
