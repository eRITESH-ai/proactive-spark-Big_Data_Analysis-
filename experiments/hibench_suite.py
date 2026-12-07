"""Spark 3.5.5 native HiBench-equivalent benchmark suite (TeraSort, SQL Join, KMeans ML, PageRank).

Upstream Intel-bigdata/HiBench builds Scala 2.11 / legacy Spark assemblies and requires Maven;
this module implements the four canonical HiBench benchmark families natively on PySpark 3.5.5
with uniform HDFS partitioning so clean-run baselines and pre-launch predictors remain valid.
"""

import argparse
import time
from pyspark.ml.clustering import KMeans
from pyspark.ml.linalg import Vectors
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


WORKLOAD_CHOICES = ("terasort", "sql_join", "ml_kmeans", "pagerank")


def ensure_hibench_datasets(spark: SparkSession, hdfs_base: str, num_parts: int = 24) -> None:
    """Generate uniform Parquet inputs for all 4 HiBench benchmark families if missing in HDFS."""
    jvm = spark._jvm
    hconf = spark._jsc.hadoopConfiguration()

    def exists(path_str: str) -> bool:
        p = jvm.org.apache.hadoop.fs.Path(f"{path_str}/_SUCCESS")
        return bool(p.getFileSystem(hconf).exists(p))

    # 1. TeraSort: 10-byte uniform ASCII key + 90-byte SHA payload (500k rows, 24 uniform parts)
    tera_path = f"{hdfs_base}/hibench_terasort"
    if not exists(tera_path):
        spark.range(0, 500_000, 1, numPartitions=num_parts).select(
            F.substring(F.sha2(F.col("id").cast("string"), 256), 1, 10).alias("tkey"),
            F.concat(
                F.sha2(F.concat(F.col("id").cast("string"), F.lit("_a")), 256),
                F.substring(F.sha2(F.concat(F.col("id").cast("string"), F.lit("_b")), 256), 1, 26),
            ).alias("tval"),
        ).write.mode("overwrite").parquet(tera_path)

    # 2. SQL Join: fact orders (800k) + uniform dimension table (50k)
    fact_path = f"{hdfs_base}/hibench_sql_fact"
    dim_path = f"{hdfs_base}/hibench_sql_dim"
    if not exists(fact_path) or not exists(dim_path):
        spark.range(0, 800_000, 1, numPartitions=num_parts).select(
            F.pmod(F.xxhash64(F.col("id")), F.lit(50_000)).alias("item_id"),
            F.pmod(F.xxhash64(F.col("id"), F.lit(7)), F.lit(200)).alias("store_id"),
            (F.pmod(F.xxhash64(F.col("id"), F.lit(3)), F.lit(1000)) / 10.0).alias("amount"),
            F.sha2(F.col("id").cast("string"), 256).alias("order_sig"),
        ).write.mode("overwrite").parquet(fact_path)
        spark.range(0, 50_000, 1, numPartitions=8).select(
            F.col("id").alias("item_id"),
            F.pmod(F.xxhash64(F.col("id"), F.lit(11)), F.lit(50)).alias("category_id"),
            (F.pmod(F.xxhash64(F.col("id"), F.lit(13)), F.lit(100)) / 100.0 + 0.5).alias("weight"),
        ).write.mode("overwrite").parquet(dim_path)

    # 3. ML KMeans: 240k rows x 8D uniform clusters across 24 partitions
    km_path = f"{hdfs_base}/hibench_ml_kmeans"
    if not exists(km_path):
        df = spark.range(0, 240_000, 1, numPartitions=num_parts)
        rdd = df.rdd.map(
            lambda r: (
                int(r.id),
                Vectors.dense([
                    float(((r.id * (k + 3) * 2654435761) % 1000) / 1000.0 + (r.id % 8))
                    for k in range(8)
                ]),
            )
        )
        spark.createDataFrame(rdd, ["id", "features"]).write.mode("overwrite").parquet(km_path)

    # 4. PageRank: 20k vertices, 240k uniform directed edges across 24 partitions
    pr_path = f"{hdfs_base}/hibench_pagerank"
    if not exists(pr_path):
        spark.range(0, 240_000, 1, numPartitions=num_parts).select(
            F.pmod(F.col("id"), F.lit(20_000)).alias("src"),
            F.pmod(F.xxhash64(F.col("id"), F.lit(99)), F.lit(20_000)).alias("dst"),
        ).write.mode("overwrite").parquet(pr_path)


def warmup_executors(spark: SparkSession, hdfs_base: str) -> None:
    """Warm up JVM JIT and Parquet readers across executors (tagged 'warmup')."""
    spark.sparkContext.setJobDescription("warmup")
    warmup_path = f"{hdfs_base}/_warmup_16k"
    df = spark.read.parquet(warmup_path)
    df.withColumn("s2", F.sha2(F.col("s"), 256)).groupBy(
        F.pmod(F.col("id"), F.lit(16)).alias("g")
    ).agg(F.count("*").alias("c"), F.max("s2").alias("m")).write.format("noop").mode("overwrite").save()


def run_terasort(spark: SparkSession, hdfs_base: str, shuffle_parts: int) -> None:
    df = spark.read.parquet(f"{hdfs_base}/hibench_terasort")
    # Global range sort on 10-byte key + digest verification
    df.withColumn("digest", F.sha2(F.col("tval"), 256)).orderBy("tkey").write.format("noop").mode("overwrite").save()


def run_sql_join(spark: SparkSession, hdfs_base: str, shuffle_parts: int) -> None:
    fact = spark.read.parquet(f"{hdfs_base}/hibench_sql_fact").withColumn(
        "sig2", F.sha2(F.sha2(F.col("order_sig"), 256), 256)
    )
    dim = spark.read.parquet(f"{hdfs_base}/hibench_sql_dim")
    joined = fact.join(dim.hint("merge"), on="item_id", how="inner")
    agg = joined.groupBy("category_id", "store_id").agg(
        F.count("*").alias("cnt"),
        F.sum(F.col("amount") * F.col("weight")).alias("weighted_rev"),
        F.max(F.length("sig2")).alias("max_sig"),
    )
    agg.repartition(shuffle_parts).write.format("noop").mode("overwrite").save()


def run_ml_kmeans(spark: SparkSession, hdfs_base: str, shuffle_parts: int) -> None:
    df = spark.read.parquet(f"{hdfs_base}/hibench_ml_kmeans").repartition(shuffle_parts)
    km = KMeans(k=8, maxIter=6, seed=42, featuresCol="features")
    model = km.fit(df)
    model.summary.predictions.select("prediction").groupBy("prediction").count().write.format("noop").mode("overwrite").save()


def run_pagerank(spark: SparkSession, hdfs_base: str, shuffle_parts: int) -> None:
    edges = spark.read.parquet(f"{hdfs_base}/hibench_pagerank").repartition(shuffle_parts, "src").cache()
    out_deg = edges.groupBy("src").agg(F.count("*").alias("deg")).cache()
    ranks = out_deg.select(F.col("src").alias("node"), F.lit(1.0).alias("rank"))

    damping = 0.85
    for _ in range(3):
        contribs = (
            edges.join(ranks, edges.src == ranks.node, "inner")
            .join(out_deg, on="src", how="inner")
            .select(F.col("dst").alias("node"), (F.col("rank") / F.col("deg")).alias("contrib"))
        )
        ranks = contribs.groupBy("node").agg(
            (F.lit(1.0 - damping) + F.lit(damping) * F.sum("contrib")).alias("rank")
        )
    ranks.write.format("noop").mode("overwrite").save()


RUNNERS = {
    "terasort": run_terasort,
    "sql_join": run_sql_join,
    "ml_kmeans": run_ml_kmeans,
    "pagerank": run_pagerank,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Spark 3.5.5 native HiBench benchmark suite.")
    parser.add_argument("--workload", required=True, choices=list(WORKLOAD_CHOICES) + ["datagen_only"])
    parser.add_argument("--hdfs-base", default="hdfs://localhost:9000/datasets")
    parser.add_argument("--shuffle-partitions", type=int, default=24)
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")  # keep sort-merge join stages observable
        .config("spark.sql.files.maxPartitionBytes", "16777216")
        .config("spark.sql.files.openCostInBytes", "16777216")
        .getOrCreate()
    )

    ensure_hibench_datasets(spark, args.hdfs_base, num_parts=args.shuffle_partitions)
    if args.workload == "datagen_only":
        print("HiBench HDFS datasets ready.")
        spark.stop()
        return

    warmup_executors(spark, args.hdfs_base)
    sc = spark.sparkContext
    sc.setJobDescription(f"hibench:{args.workload}")
    t0 = time.monotonic()
    RUNNERS[args.workload](spark, args.hdfs_base, args.shuffle_partitions)
    elapsed = time.monotonic() - t0
    print(f"RESULT app_id={sc.applicationId} workload=hibench_{args.workload} size=small elapsed_s={elapsed:.3f}")
    spark.stop()


if __name__ == "__main__":
    main()
