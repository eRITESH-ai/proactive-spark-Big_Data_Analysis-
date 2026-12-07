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

# Phase 8 frozen held-out evaluation grid:
# 3 workloads x 3 interference levels x 3 repetitions = 27 runs (all spec=off for clean trace replay)
RUNS=()
for wl in wordcount sort groupby; do
  for inf in none cpu_heavy cpu_contend; do
    for rep in r01_p8 r02_p8 r03_p8; do
      RUNS+=("$wl small $inf off $rep n2")
    done
  done
done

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

echo "Phase 8 grid complete ($TOTAL runs). Updating HDFS Parquet telemetry..."
taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" "$REPO_DIR/telemetry/to_parquet.py"
