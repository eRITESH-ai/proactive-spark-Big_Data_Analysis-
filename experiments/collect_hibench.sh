#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/cluster.env"

export JAVA_HOME HADOOP_HOME HADOOP_CONF_DIR SPARK_HOME
export PATH="$BIGDATA_ROOT/venv/bin:$JAVA_HOME/bin:$HADOOP_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

RUNS=(
  "terasort none off r01_hb n2"
  "terasort cpu_contend off r01_hb n2"
  "terasort cpu_contend default r01_hb n2"
  "sql_join none off r01_hb n2"
  "sql_join cpu_contend off r01_hb n2"
  "sql_join cpu_contend default r01_hb n2"
  "ml_kmeans none off r01_hb n2"
  "ml_kmeans cpu_contend off r01_hb n2"
  "pagerank none off r01_hb n2"
  "pagerank cpu_contend off r01_hb n2"
)

TOTAL="${#RUNS[@]}"
IDX=0
for entry in "${RUNS[@]}"; do
  IDX=$((IDX + 1))
  read -r wl inf sp rid tgt <<< "$entry"
  tag="hibench_${wl}__small__${inf}__${tgt}__spec-${sp}__${rid}"
  meta="$REPO_DIR/data/hibench/runs/${tag}.json"
  if [ -f "$meta" ] && grep -q '"exit_code": 0' "$meta"; then
    echo "[$IDX/$TOTAL] Skipping completed HiBench run: $tag"
    continue
  fi
  echo "[$IDX/$TOTAL] Running HiBench: $wl $inf spec=$sp $rid ($tgt)"
  "$REPO_DIR/experiments/run_hibench.sh" "$wl" "$inf" "$sp" "$rid" "$tgt"
done

echo "All $TOTAL HiBench runs finished. Evaluating frozen Phase 5/6 models..."
"$BIGDATA_ROOT/venv/bin/python" "$REPO_DIR/experiments/eval_hibench.py"
