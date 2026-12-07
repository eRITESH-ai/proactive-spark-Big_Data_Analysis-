"""Generate uniform (skew-free) datasets in HDFS for Phase 2 workloads."""

import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# (num_rows, num_partitions)
SIZE_CONFIG = {
    "small": {
        "wordcount": (600_000, 24),
        "sort": (1_200_000, 24),
        "groupby": (2_000_000, 24),
    },
    "medium": {
        "wordcount": (1_500_000, 32),
        "sort": (3_000_000, 32),
        "groupby": (5_000_000, 32),
    },
    "large": {
        "wordcount": (3_000_000, 48),
        "sort": (6_000_000, 48),
        "groupby": (10_000_000, 48),
    },
}


def build_dataset(spark: SparkSession, workload: str, size: str, base_uri: str) -> str:
    num_rows, num_parts = SIZE_CONFIG[size][workload]
    out_path = f"{base_uri}/{workload}_{size}"

    # spark.range with numPartitions=num_parts gives exact uniform row counts per partition
    df = spark.range(0, num_rows, 1, numPartitions=num_parts)

    if workload == "wordcount":
        # 8 uniform tokens per row from a 10,000-word vocabulary -> zero key skew
        words = [
            F.concat(F.lit("w_"), F.pmod(F.xxhash64(F.col("id"), F.lit(k)), F.lit(10_000)))
            for k in range(8)
        ]
        out_df = df.select(F.concat_ws(" ", *words).alias("line"))
    elif workload == "sort":
        out_df = df.select(
            F.pmod(F.xxhash64(F.col("id")), F.lit(100_000_000)).alias("key"),
            F.sha2(F.col("id").cast("string"), 256).alias("payload"),
        )
    elif workload == "groupby":
        out_df = df.select(
            F.pmod(F.xxhash64(F.col("id")), F.lit(10_000)).alias("group_id"),
            F.pmod(F.xxhash64(F.col("id"), F.lit(1)), F.lit(10_000)).cast("double").alias("v1"),
            F.pmod(F.xxhash64(F.col("id"), F.lit(2)), F.lit(10_000)).cast("double").alias("v2"),
            F.sha2(F.col("id").cast("string"), 256).alias("tag"),
        )
    else:
        raise ValueError(f"Unsupported workload: {workload}")

    out_df.write.mode("overwrite").parquet(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate uniform HDFS datasets.")
    parser.add_argument("--workload", required=True, choices=["wordcount", "sort", "groupby"])
    parser.add_argument("--size", required=True, choices=list(SIZE_CONFIG.keys()))
    parser.add_argument("--hdfs-base", default="hdfs://localhost:9000/datasets")
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName(f"datagen_{args.workload}_{args.size}")
        .getOrCreate()
    )
    out_path = build_dataset(spark, args.workload, args.size, args.hdfs_base)
    print(f"Generated uniform dataset: {out_path}")
    spark.stop()


if __name__ == "__main__":
    main()
