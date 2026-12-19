#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/common.sh"

LOCAL_ONLY=0
if [ "${1:-}" = "--local" ]; then
  LOCAL_ONLY=1
  shift
fi

action="${1:-status}"
node_id="${2:-$NODE2_ID}"
profile="${3:-none}"

case "$node_id" in
  "$NODE1_ID") target_cpus="$NODE1_CPUS" ;;
  "$NODE2_ID") target_cpus="$NODE2_CPUS" ;;
  *)
    echo "Unknown node_id: $node_id (expected $NODE1_ID or $NODE2_ID)" >&2
    exit 1
    ;;
esac

# In two_node mode, forward n2 interference control from main laptop to worker laptop via SSH
if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ] && [ "$NODE_ROLE" = "main" ] && [ "$node_id" = "$NODE2_ID" ] && [ "$LOCAL_ONLY" -eq 0 ]; then
  ssh_node2 "cd '${NODE2_REPO_DIR}' && ./experiments/interference.sh --local '${action}' '${node_id}' '${profile}'"
  exit $?
fi

pid_file="/tmp/interference_${node_id}.pid"

stop_interference() {
  if [ -f "$pid_file" ]; then
    local pid
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      # Kill entire process group started by setsid
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      sleep 1
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
  fi
}

case "$action" in
  start)
    stop_interference
    if [ "$profile" = "none" ]; then
      exit 0
    fi
    case "$profile" in
      cpu_light)    args=(--cpu 4 --cpu-load 70) ;;
      cpu_medium)   args=(--cpu 4 --cpu-load 95) ;;
      cpu_heavy)    args=(--cpu 8) ;;
      cpu_contend)  args=(--cpu 16 --cpu-method matrixprod) ;;
      disk_contend) args=(--hdd 4 --hdd-bytes 512M) ;;
      *)
        echo "Unknown interference profile: $profile" >&2
        exit 1
        ;;
    esac
    echo "Starting interference [$profile] on $node_id (CPUs $target_cpus, host=$(hostname))..."
    setsid taskset -c "$target_cpus" stress-ng "${args[@]}" --timeout 600s >/tmp/interference_${node_id}.log 2>&1 < /dev/null &
    echo $! > "$pid_file"
    sleep 1
    ;;
  stop)
    stop_interference
    echo "Stopped interference on $node_id."
    ;;
  status)
    if [ -f "$pid_file" ] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
      echo "Interference active on $node_id (pid $(cat "$pid_file"))"
    else
      echo "No active interference on $node_id"
    fi
    ;;
  *)
    echo "Usage: $0 [--local] {start|stop|status} [node_id] [profile]" >&2
    exit 1
    ;;
esac
