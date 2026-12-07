"""Load raw JSONL telemetry from HDFS into partitioned Parquet tables in HDFS."""

import argparse
from pathlib import Path
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from telemetry.config import load_cluster_config  # noqa: E402


TELEMETRY_SCHEMA = StructType([
    StructField("ts_ms", LongType(), False),
    StructField("ts_iso", StringType(), False),
    StructField("dt", StringType(), False),
    StructField("hour", StringType(), False),
    StructField("node_id", StringType(), False),
    StructField("host", StringType(), True),
    StructField("run_tag", StringType(), True),
    StructField("cpu_user_pct", DoubleType(), True),
    StructField("cpu_system_pct", DoubleType(), True),
    StructField("cpu_iowait_pct", DoubleType(), True),
    StructField("cpu_steal_pct", DoubleType(), True),
    StructField("cpu_idle_pct", DoubleType(), True),
    StructField("cpu_busy_pct", DoubleType(), True),
    StructField("cpu_max_core_busy_pct", DoubleType(), True),
    StructField("host_cpu_busy_pct", DoubleType(), True),
    StructField("load_1m", DoubleType(), True),
    StructField("procs_running", IntegerType(), True),
    StructField("procs_blocked", IntegerType(), True),
    StructField("mem_used_pct", DoubleType(), True),
    StructField("mem_avail_mb", DoubleType(), True),
    StructField("swap_used_mb", DoubleType(), True),
    StructField("disk_read_mb_s", DoubleType(), True),
    StructField("disk_write_mb_s", DoubleType(), True),
    StructField("disk_iops_s", DoubleType(), True),
    StructField("disk_busy_ms_s", DoubleType(), True),
    StructField("net_rx_mb_s", DoubleType(), True),
    StructField("net_tx_mb_s", DoubleType(), True),
    StructField("net_drop_s", DoubleType(), True),
    StructField("spark_proc_count", IntegerType(), True),
    StructField("spark_proc_cpu_pct", DoubleType(), True),
    StructField("spark_proc_rss_mb", DoubleType(), True),
    StructField("spark_proc_threads", IntegerType(), True),
    StructField("spark_ctx_voluntary_s", DoubleType(), True),
    StructField("spark_ctx_involuntary_s", DoubleType(), True),
    StructField("spark_app_id", StringType(), True),
    StructField("worker_cores_used", IntegerType(), True),
    StructField("worker_mem_used_mb", IntegerType(), True),
    StructField("worker_executors", IntegerType(), True),
    StructField("spark_active_tasks", IntegerType(), True),
    StructField("spark_completed_tasks_s", DoubleType(), True),
    StructField("spark_failed_tasks", IntegerType(), True),
    StructField("spark_gc_time_ms_s", DoubleType(), True),
    StructField("spark_exec_mem_used_mb", DoubleType(), True),
    StructField("spark_exec_max_mem_mb", DoubleType(), True),
    StructField("spark_shuffle_read_mb_s", DoubleType(), True),
    StructField("spark_shuffle_write_mb_s", DoubleType(), True),
])


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw HDFS JSONL telemetry to partitioned Parquet.")
    parser.add_argument(
        "--cluster-env",
        default=str(Path(__file__).resolve().parent.parent / "cluster" / "cluster.env"),
    )
    parser.add_argument("--mode", default="overwrite", choices=["overwrite", "append"])
    args = parser.parse_args()

    cfg = load_cluster_config(args.cluster_env)
    raw_glob = f"{cfg.hdfs_default_fs}{cfg.telemetry_raw_dir}/dt=*/hour=*/node=*/*.jsonl"
    parquet_out = f"{cfg.hdfs_default_fs}{cfg.telemetry_parquet_dir}"

    spark = (
        SparkSession.builder
        .appName("telemetry_jsonl_to_parquet")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    df = spark.read.schema(TELEMETRY_SCHEMA).json(raw_glob)
    # Deduplicate by (node_id, ts_ms, run_tag) in case periodic uploads overlapped
    clean_df = df.dropDuplicates(["node_id", "ts_ms", "run_tag"]).orderBy("ts_ms")

    count = clean_df.count()
    clean_df.write.mode(args.mode).partitionBy("dt", "hour", "node_id").parquet(parquet_out)
    print(f"Wrote {count} telemetry rows to {parquet_out}")
    spark.stop()


if __name__ == "__main__":
    main()
