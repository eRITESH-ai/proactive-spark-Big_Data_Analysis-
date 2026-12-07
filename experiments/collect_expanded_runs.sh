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

# Collect +100 new dev runs (all spec=off) balanced across workloads, intensities, and BOTH n1 & n2.
# Existing Phase 4 dev dataset has 25 runs -> 125 total dev runs (~60% train / ~20% val / ~20% test).
# Phase 8 held-out runs (*_p8) remain untouched.
RUNS=()

# 1) 21 new clean baseline runs (3 workloads x 7 reps r04_ds..r10_ds)
for wl in wordcount sort groupby; do
  for rep in r04_ds r05_ds r06_ds r07_ds r08_ds r09_ds r10_ds; do
    RUNS+=("$wl small none off $rep n2")
  done
done

# 2) 72 new interfered runs (3 workloads x 4 intensities x 2 nodes x 3 reps r02_ds..r04_ds)
for wl in wordcount sort groupby; do
  for inf in cpu_light cpu_medium cpu_heavy cpu_contend; do
    for tgt in n1 n2; do
      for rep in r02_ds r03_ds r04_ds; do
        RUNS+=("$wl small $inf off $rep $tgt")
      done
    done
  done
done

# 3) 6 extra cpu_contend runs across both nodes + 1 cpu_light run = 7 more (21 + 72 + 7 = 100 new runs)
for wl in wordcount sort groupby; do
  for tgt in n1 n2; do
    RUNS+=("$wl small cpu_contend off r05_ds $tgt")
  done
done
RUNS+=("groupby small cpu_light off r05_ds n2")

TOTAL="${#RUNS[@]}"
if [ "$TOTAL" -ne 100 ]; then
  echo "Expected exactly 100 new runs, got $TOTAL" >&2
  exit 1
fi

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

echo "All $TOTAL expanded runs complete. Updating HDFS Parquet telemetry..."
taskset -c "$SYSTEM_CPUS" "$SPARK_HOME/bin/spark-submit" "$REPO_DIR/telemetry/to_parquet.py"
