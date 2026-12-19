#!/usr/bin/env bash
set -euo pipefail

# Phase 7 Live Placement & Speculation Approximation Demo on real Spark 3.5.5
# Compares live cluster behavior across:
#   1) none + live_auto_spec        -> confirms zero false clones on clean cluster
#   2) cpu_contend + off            -> baseline unspeculated degraded runtime
#   3) cpu_contend + default        -> Spark default reactive speculation
#   4) cpu_contend + live_auto_spec -> Phase 7 pre-launch controller enabling proactive spec
#   5) cpu_contend + live_placement -> Phase 7 pre-launch controller isolating slow n2 (n1 only)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/common.sh"
require_two_node_configured

export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
export PATH="$BIGDATA_ROOT/venv/bin:$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

"$REPO_DIR/cluster/hdfs.sh" start-all >/dev/null
hdfs dfsadmin -safemode wait >/dev/null
"$REPO_DIR/cluster/spark.sh" start-all >/dev/null

OUT_DIR="$REPO_DIR/data/phase7"
LOG_DIR="$OUT_DIR/logs"
RUNS_DIR="$OUT_DIR/runs"
TELEM_DIR="$REPO_DIR/data/telemetry/raw"
mkdir -p "$LOG_DIR" "$RUNS_DIR" "$TELEM_DIR"

run_one_live() {
  local mode="$1"        # live_auto_spec | off | default | live_placement
  local inf="$2"         # none | cpu_contend
  local rid="$3"
  local tgt="n2"
  local wl="wordcount"
  local sz="small"
  local tag="phase7__${wl}__${inf}__${mode}__${rid}"
  local meta="$RUNS_DIR/${tag}.json"
  local log="$LOG_DIR/${tag}.log"

  if [ -f "$meta" ] && grep -q '"exit_code": 0' "$meta"; then
    echo "Skipping completed Phase 7 run: $tag"
    return 0
  fi

  local telem_pids=()
  local remote_telem=0
  stop_live_collectors() {
    for pid in "${telem_pids[@]:-}"; do
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
      fi
    done
    telem_pids=()
    if [ "$remote_telem" -eq 1 ]; then
      ssh_node2 "if [ -f '/tmp/telem_${tag}_${NODE2_ID}.pid' ]; then \
        rpid=\$(cat '/tmp/telem_${tag}_${NODE2_ID}.pid'); \
        kill -TERM \"\$rpid\" 2>/dev/null || true; \
        while kill -0 \"\$rpid\" 2>/dev/null; do sleep 0.5; done; \
        rm -f '/tmp/telem_${tag}_${NODE2_ID}.pid'; \
      fi" || true
      remote_telem=0
    fi
  }

  cleanup_live() {
    stop_live_collectors
    "$REPO_DIR/experiments/interference.sh" stop "$tgt" >/dev/null 2>&1 || true
    if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/spark.sh start >/dev/null" || true
    elif ! jps | grep -q "Worker"; then
      "$REPO_DIR/cluster/spark.sh" start >/dev/null
    fi
  }
  trap cleanup_live RETURN

  "$REPO_DIR/experiments/interference.sh" start "$tgt" "$inf"
  if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
    taskset -c "$SYSTEM_CPUS" "$BIGDATA_ROOT/venv/bin/python" \
      "$REPO_DIR/telemetry/collector.py" \
      --node-id "$NODE1_ID" \
      --run-tag "$tag" \
      --interval "$TELEMETRY_INTERVAL_S" \
      --output-dir "$TELEM_DIR" \
      --cluster-env "$REPO_DIR/cluster/cluster.env" > "$LOG_DIR/${tag}__telem_${NODE1_ID}.log" 2>&1 &
    telem_pids+=("$!")

    ssh_node2 "cd '${NODE2_REPO_DIR}' && source cluster/common.sh && \
      export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR && \
      export PATH=\"\$BIGDATA_ROOT/venv/bin:\$JAVA_HOME/bin:\$HADOOP_HOME/bin:\$PATH\" && \
      mkdir -p data/phase7/logs data/telemetry/raw; \
      setsid taskset -c \"\$SYSTEM_CPUS\" \"\$BIGDATA_ROOT/venv/bin/python\" telemetry/collector.py \
        --node-id '${NODE2_ID}' \
        --run-tag '${tag}' \
        --interval '${TELEMETRY_INTERVAL_S}' \
        --output-dir data/telemetry/raw \
        --cluster-env cluster/cluster.env > 'data/phase7/logs/${tag}__telem_${NODE2_ID}.log' 2>&1 < /dev/null & \
      echo \$! > '/tmp/telem_${tag}_${NODE2_ID}.pid'"
    remote_telem=1
  else
    for nid in "$NODE1_ID" "$NODE2_ID"; do
      taskset -c "$SYSTEM_CPUS" "$BIGDATA_ROOT/venv/bin/python" \
        "$REPO_DIR/telemetry/collector.py" \
        --node-id "$nid" \
        --run-tag "$tag" \
        --interval "$TELEMETRY_INTERVAL_S" \
        --output-dir "$TELEM_DIR" \
        --cluster-env "$REPO_DIR/cluster/cluster.env" > "$LOG_DIR/${tag}__telem_${nid}.log" 2>&1 &
      telem_pids+=("$!")
    done
  fi
  sleep 16

  # In two_node mode, pull n2's trailing JSONL file locally so live_controller sees both nodes
  if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
    local remote_rel
    remote_rel="$(ssh_node2 "cd '${NODE2_REPO_DIR}' && find data/telemetry/raw -name '*${tag}*.jsonl' -type f | head -n 1")"
    if [ -n "$remote_rel" ]; then
      mkdir -p "$(dirname "$REPO_DIR/$remote_rel")"
      ssh_node2 "cat '${NODE2_REPO_DIR}/${remote_rel}'" > "$REPO_DIR/$remote_rel"
    fi
  fi

  # Consult live Phase 7 pre-launch controller
  local decision_json="$OUT_DIR/${tag}__decision.json"
  "$BIGDATA_ROOT/venv/bin/python" "$REPO_DIR/policy/live_controller.py" \
    --workload "$wl" --size "$sz" --run-tag "$tag" --lam 1.50 --model xgb > "$decision_json"

  local spec_args=()
  local action="static_${mode}"
  if [ "$mode" = "off" ]; then
    spec_args=(--conf spark.speculation=false)
  elif [ "$mode" = "default" ]; then
    spec_args=(--conf spark.speculation=true)
  elif [ "$mode" = "live_auto_spec" ]; then
    eval "$("$BIGDATA_ROOT/venv/bin/python" "$REPO_DIR/policy/live_controller.py" --workload "$wl" --size "$sz" --run-tag "$tag" --lam 1.50 --emit-shell)"
    action="$LIVE_ACTION"
    read -r -a spec_args <<< "$LIVE_SPARK_CONFS"
  elif [ "$mode" = "live_placement" ]; then
    eval "$("$BIGDATA_ROOT/venv/bin/python" "$REPO_DIR/policy/live_controller.py" --workload "$wl" --size "$sz" --run-tag "$tag" --lam 1.50 --emit-shell)"
    action="live_placement_${LIVE_ACTION}"
    if [ "$LIVE_FLAGGED_WORKER" = "n2" ]; then
      echo "Phase 7 controller flagged degraded worker n2; placing execution strictly on healthy n1..."
      if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
        ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/spark.sh stop >/dev/null" || true
      else
        SPARK_WORKER_OPTS="" "$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" >/dev/null || true
      fi
      spec_args=(--conf spark.speculation=false --conf spark.cores.max=4 --conf spark.scheduler.minRegisteredResourcesRatio=1.0)
    else
      read -r -a spec_args <<< "$LIVE_SPARK_CONFS"
    fi
  fi

  local t0_ms t1_ms wall_s app_id elapsed_s rc
  t0_ms="$(date +%s%3N)"
  set +e
  taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" \
    --name "$tag" \
    "${spec_args[@]}" \
    "$REPO_DIR/experiments/workloads.py" \
    --workload "$wl" \
    --size "$sz" \
    --hdfs-base "${HDFS_DEFAULT_FS}/datasets" > "$log" 2>&1
  rc=$?
  set -e
  t1_ms="$(date +%s%3N)"
  wall_s="$(python3 -c "print(round(($t1_ms - $t0_ms)/1000.0, 3))")"

  # Restore Worker 2 if temporarily paused for live placement test
  if [ "$mode" = "live_placement" ] && [ "${LIVE_FLAGGED_WORKER:-}" = "n2" ]; then
    if [ "${CLUSTER_MODE:-pseudo}" = "two_node" ]; then
      ssh_node2 "cd '${NODE2_REPO_DIR}' && ./cluster/spark.sh start >/dev/null" || true
    else
      taskset -c "$NODE2_CPUS" "$SPARK_HOME/sbin/spark-daemon.sh" start org.apache.spark.deploy.worker.Worker "$NODE2_WORKER_INSTANCE" \
        --host "$NODE2_HOST" --webui-port "$NODE2_WORKER_WEBUI_PORT" --port "$NODE2_WORKER_PORT" \
        -c "$NODE2_CORES" -m "$NODE2_WORKER_MEMORY" "$SPARK_MASTER_URL" >/dev/null || true
    fi
  fi

  stop_live_collectors
  "$REPO_DIR/experiments/interference.sh" stop "$tgt" >/dev/null 2>&1 || true

  app_id="$(grep -oE 'app-[0-9]{14}-[0-9]{4}' "$log" | head -n 1 || true)"
  elapsed_s="$(grep -oE 'elapsed_s=[0-9]+\.[0-9]+' "$log" | head -n 1 | cut -d= -f2 || true)"

  cat > "$meta" <<EOF
{
  "run_tag": "${tag}",
  "mode": "${mode}",
  "speculation": "${mode}",
  "run_id": "${rid}",
  "controller_action": "${action}",
  "workload": "${wl}",
  "size": "${sz}",
  "interference": "${inf}",
  "target_node": "${tgt}",
  "app_id": "${app_id}",
  "event_log_hdfs": "${HDFS_DEFAULT_FS}${SPARK_LOG_DIR}/${app_id}",
  "decision_file": "${decision_json}",
  "wall_time_s": ${wall_s},
  "workload_elapsed_s": ${elapsed_s:-null},
  "exit_code": ${rc}
}
EOF
  echo "Phase 7 live run finished: ${tag} rc=${rc} action=${action} workload_s=${elapsed_s:-NA} wall_s=${wall_s}"
}

run_one_live "live_auto_spec" "none" "r01_p7"
run_one_live "off" "cpu_contend" "r01_p7"
run_one_live "default" "cpu_contend" "r01_p7"
run_one_live "live_auto_spec" "cpu_contend" "r01_p7"
run_one_live "live_placement" "cpu_contend" "r01_p7"

echo "Analyzing Phase 7 live event logs..."
REPO_DIR="$REPO_DIR" "$BIGDATA_ROOT/venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path
import sys

repo = Path(os.environ["REPO_DIR"]).resolve()
sys.path.insert(0, str(repo))
from model.build_dataset import _load_webui_map, parse_event_log
from telemetry.config import load_cluster_config

cfg = load_cluster_config(repo / "cluster" / "cluster.env")
webui_map = _load_webui_map(repo / "cluster" / "cluster.env")
host_map = {n.host: nid for nid, n in cfg.nodes.items()}

rows = []
for rf in sorted((repo / "data" / "phase7" / "runs").glob("*.json")):
    meta = json.loads(rf.read_text())
    if int(meta.get("exit_code", 1)) != 0:
        continue
    tasks = parse_event_log(meta, webui_map, host_map)
    dec = json.loads(Path(meta["decision_file"]).read_text())
    clones = sum(1 for t in tasks if t["speculative"])
    killed_ms = sum(t["duration_ms"] for t in tasks if t["killed"])
    n1_tasks = sum(1 for t in tasks if t["node_id"] == "n1" and not t["killed"])
    n2_tasks = sum(1 for t in tasks if t["node_id"] == "n2" and not t["killed"])
    rows.append({
        "mode": meta["mode"],
        "interference": meta["interference"],
        "controller_action": meta["controller_action"],
        "p_n1_xgb": dec["node_scores"].get("n1", {}).get("p_xgb"),
        "p_n2_xgb": dec["node_scores"].get("n2", {}).get("p_xgb"),
        "p_n2_lgbm": dec["node_scores"].get("n2", {}).get("p_lgbm"),
        "workload_elapsed_s": meta["workload_elapsed_s"],
        "wall_time_s": meta["wall_time_s"],
        "clones_launched": clones,
        "wasted_task_s": round(killed_ms / 1000.0, 3),
        "n1_completed_tasks": n1_tasks,
        "n2_completed_tasks": n2_tasks,
    })

out = {"runs": rows}
(repo / "data" / "phase7" / "phase7_live_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
PY
