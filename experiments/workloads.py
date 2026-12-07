"""Uniformly partitioned PySpark workloads for straggler experiments."""

import argparse
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def run_wordcount(spark: SparkSession, input_path: str, shuffle_parts: int) -> None:
    df = spark.read.parquet(input_path)
    # 4 deterministic sha2 rounds give ~2.5-3.5s steady CPU compute per partition,
    # keeping Wave-1 JIT/I/O overhead well below the 1.5x clean-run straggler threshold.
    hashed = df.withColumn(
        "digest",
        F.sha2(F.sha2(F.sha2(F.sha2(F.col("line"), 256), 256), 256), 256),
    )
    words = hashed.select(
        F.explode(F.split(F.col("line"), " ")).alias("word"),
        F.length(F.col("digest")).alias("dlen"),
    )
    agg = words.groupBy("word").agg(F.count("*").alias("cnt"), F.sum("dlen").alias("dsum"))
    agg.repartition(shuffle_parts).write.format("noop").mode("overwrite").save()


def run_sort(spark: SparkSession, input_path: str, shuffle_parts: int) -> None:
    df = spark.read.parquet(input_path)
    work = df.withColumn(
        "mix_key",
        F.pmod(
            F.xxhash64(F.sha2(F.col("payload"), 256), F.col("key")),
            F.lit(100_000_000),
        ),
    )
    work.repartition(shuffle_parts).orderBy("mix_key", "key").write.format("noop").mode("overwrite").save()


def run_groupby(spark: SparkSession, input_path: str, shuffle_parts: int) -> None:
    df = spark.read.parquet(input_path)
    work = df.withColumn(
        "sig",
        F.sha2(F.sha2(F.sha2(F.col("tag"), 256), 256), 256),
    ).withColumn(
        "score",
        F.sqrt(F.col("v1") * F.col("v1") + F.col("v2") * F.col("v2")) + F.length(F.col("sig")),
    )
    agg = work.groupBy("group_id").agg(
        F.count("*").alias("n"),
        F.avg("score").alias("avg_score"),
        F.stddev("score").alias("std_score"),
        F.max("v1").alias("max_v1"),
    )
    agg.write.format("noop").mode("overwrite").save()


WORKLOADS = {
    "wordcount": run_wordcount,
    "sort": run_sort,
    "groupby": run_groupby,
}

DEFAULT_SHUFFLE_PARTS = {
    "small": 24,
    "medium": 32,
    "large": 48,
}


def warmup_executors(spark: SparkSession, hdfs_base: str) -> None:
    """Warm up JVM JIT, Parquet reader, and Spark SQL codegen on both executors."""
    sc = spark.sparkContext
    sc.setJobDescription("warmup")
    warmup_path = f"{hdfs_base}/_warmup_16k"
    # Create the tiny 8-partition Parquet warmup dataset once if absent
    jvm = sc._jvm
    hadoop_conf = sc._jsc.hadoopConfiguration()
    fs_path = jvm.org.apache.hadoop.fs.Path(f"{warmup_path}/_SUCCESS")
    fs = fs_path.getFileSystem(hadoop_conf)
    if not fs.exists(fs_path):
        spark.range(0, 16_000, 1, numPartitions=8).select(
            F.col("id"),
            F.sha2(F.col("id").cast("string"), 256).alias("s"),
        ).write.mode("overwrite").parquet(warmup_path)
    df = spark.read.parquet(warmup_path)
    df.withColumn("s2", F.sha2(F.col("s"), 256)).groupBy(
        F.pmod(F.col("id"), F.lit(16)).alias("g")
    ).agg(F.count("*").alias("c"), F.max("s2").alias("m")).write.format("noop").mode("overwrite").save()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a uniform PySpark workload.")
    parser.add_argument("--workload", required=True, choices=list(WORKLOADS.keys()))
    parser.add_argument("--size", required=True, choices=list(DEFAULT_SHUFFLE_PARTS.keys()))
    parser.add_argument("--hdfs-base", default="hdfs://localhost:9000/datasets")
    parser.add_argument("--shuffle-partitions", type=int, default=0)
    args = parser.parse_args()

    shuffle_parts = args.shuffle_partitions or DEFAULT_SHUFFLE_PARTS[args.size]

    spark = (
        SparkSession.builder
        .config("spark.sql.shuffle.partitions", str(shuffle_parts))
        .config("spark.sql.adaptive.enabled", "false")  # keep stage/partition counts deterministic
        .config("spark.sql.files.maxPartitionBytes", "16777216")  # 16 MB + 16 MB openCost -> 1 file = 1 task, no splits
        .config("spark.sql.files.openCostInBytes", "16777216")
        .getOrCreate()
    )

    warmup_executors(spark, args.hdfs_base)

    input_path = f"{args.hdfs_base}/{args.workload}_{args.size}"
    spark.sparkContext.setJobDescription(f"workload:{args.workload}:{args.size}")
    t0 = time.monotonic()
    WORKLOADS[args.workload](spark, input_path, shuffle_parts)
    elapsed = time.monotonic() - t0

    sc = spark.sparkContext
    print(f"RESULT app_id={sc.applicationId} workload={args.workload} size={args.size} elapsed_s={elapsed:.3f}")
    spark.stop()


if __name__ == "__main__":
    main()
