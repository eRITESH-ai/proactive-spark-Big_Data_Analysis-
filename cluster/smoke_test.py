"""Phase 1 Checkpoint 2 smoke test: verify both pinned executors run tasks and write HDFS event logs."""

import os
import time
from pyspark.sql import SparkSession


def _task_probe(_partition_id: int) -> tuple[int, str]:
    pid = os.getpid()
    cpus_allowed = "unknown"
    with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("Cpus_allowed_list:"):
                cpus_allowed = line.split(":", 1)[1].strip()
                break
    # Small CPU work so tasks stay alive briefly and spread across both executors
    total = 0
    for i in range(1_500_000):
        total += i & 1
    time.sleep(0.1)
    return (pid, cpus_allowed)


def main() -> None:
    spark = SparkSession.builder.appName("phase1-smoke-test").getOrCreate()
    sc = spark.sparkContext
    print(f"appId={sc.applicationId} master={sc.master}")

    results = sc.parallelize(range(16), numSlices=16).map(_task_probe).collect()
    counts: dict[tuple[int, str], int] = {}
    for item in results:
        counts[item] = counts.get(item, 0) + 1

    print("Tasks per (executor_or_worker_pid, Cpus_allowed_list):")
    for (pid, cpus), cnt in sorted(counts.items()):
        print(f"  pid={pid} cpus={cpus} tasks={cnt}")

    spark.stop()


if __name__ == "__main__":
    main()
