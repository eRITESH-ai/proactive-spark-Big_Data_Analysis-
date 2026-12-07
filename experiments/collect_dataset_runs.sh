#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/cluster.env"

export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
export PATH="$BIGDATA_ROOT/venv/bin:$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

"$REPO_DIR/cluster/hdfs.sh" start >/dev/null
hdfs dfsadmin -safemode wait >/dev/null
"$REPO_DIR/cluster/spark.sh" start >/dev/null

# Collect multi-run dataset across workloads, interference levels, and BOTH target nodes (n1 & n2)
# Format: "workload size interference speculation run_id target_node"
RUNS=(
  # Clean baseline runs (3 per workload so train, val, and test each have clean baselines)
  "wordcount small none off r01_ds n2"
  "wordcount small none off r02_ds n2"
  "wordcount small none off r03_ds n2"
  "sort small none off r01_ds n2"
  "sort small none off r02_ds n2"
  "sort small none off r03_ds n2"
  "groupby small none off r01_ds n2"
  "groupby small none off r02_ds n2"
  "groupby small none off r03_ds n2"

  # Interfered runs targeting BOTH n1 and n2 across varied CPU contention levels
  "wordcount small cpu_light off r01_ds n2"
  "wordcount small cpu_medium off r01_ds n1"
  "wordcount small cpu_heavy off r01_ds n2"
  "wordcount small cpu_contend off r01_ds n1"
  "wordcount small cpu_contend off r01_ds n2"

  "sort small cpu_medium off r01_ds n2"
  "sort small cpu_heavy off r01_ds n1"
  "sort small cpu_contend off r01_ds n2"
  "sort small cpu_contend off r01_ds n1"

  "groupby small cpu_medium off r01_ds n1"
  "groupby small cpu_heavy off r01_ds n2"
  "groupby small cpu_contend off r01_ds n2"
  "groupby small cpu_contend off r01_ds n1"

  # Held-out default-speculation runs for Phase 6 replay validation
  "wordcount small cpu_contend default r01_val n2"
  "sort small cpu_contend default r01_val n2"
  "groupby small cpu_contend default r01_val n2"
)

TOTAL="${#RUNS[@]}"
IDX=0
for entry in "${RUNS[@]}"; do
  IDX=$((IDX + 1))
  read -r wl sz inf sp rid tgt <<< "$entry"
  tag="${wl}__${sz}__${inf}__${tgt}__spec-${sp}__${rid}"
  meta="$REPO_DIR/data/runs/${tag}.json"
  if [ -f "$meta" ] && grep -q '"exit_code": 0' "$meta"; then
    echo "[$IDX/$TOTAL] Skipping completed: $tag"
    continue
  fi
  echo "[$IDX/$TOTAL] Running: $wl $sz $inf $sp $rid (target=$tgt)"
  "$REPO_DIR/experiments/run_experiment.sh" "$wl" "$sz" "$inf" "$sp" "$rid" "$tgt"
done

echo "All $TOTAL runs complete. Converting HDFS telemetry JSONL -> Parquet..."
taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" "$REPO_DIR/telemetry/to_parquet.py"
