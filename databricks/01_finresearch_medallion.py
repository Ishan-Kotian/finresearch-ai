# Databricks notebook source
print("FinResearch AI - Databricks environment ready")
print(spark.version)

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW CATALOGS;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE CATALOG IF NOT EXISTS finresearch;

# COMMAND ----------

CATALOG = "finresearch"

for schema in ["bronze", "silver", "gold"]:
    spark.sql(
        f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}"
    )
    print(f"Schema ready: {CATALOG}.{schema}")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS finresearch.bronze.raw_files;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW VOLUMES IN finresearch.bronze;

# COMMAND ----------

VOLUME_PATH = "/Volumes/finresearch/bronze/raw_files"

display(dbutils.fs.ls(VOLUME_PATH))

# COMMAND ----------

VOLUME_PATH = "/Volumes/finresearch/bronze/raw_files"

files = dbutils.fs.ls(VOLUME_PATH)

print("Number of files:", len(files))

for file in files:
    print("Name:", file.name)
    print("Path:", file.path)
    print("Size:", file.size)
    print("-" * 50)

# COMMAND ----------

financials = spark.read.parquet(
    "dbfs:/Volumes/finresearch/bronze/raw_files/financial_facts.parquet"
)

display(financials.limit(5))

# COMMAND ----------

VOLUME_PATH = "/Volumes/finresearch/bronze/raw_files"

financials = spark.read.parquet(
    f"{VOLUME_PATH}/financial_facts.parquet"
)

market = spark.read.parquet(
    f"{VOLUME_PATH}/market_prices.parquet"
)

filings = spark.read.parquet(
    f"{VOLUME_PATH}/filing_index.parquet"
)

print("Financial facts:", financials.count())
print("Market records:", market.count())
print("SEC filings:", filings.count())

# COMMAND ----------

financials.printSchema()
display(financials.limit(5))

# COMMAND ----------

CATALOG = "finresearch"
VOLUME_PATH = f"/Volumes/{CATALOG}/bronze/raw_files"

financials = spark.read.parquet(
    f"{VOLUME_PATH}/financial_facts.parquet"
)

market = spark.read.parquet(
    f"{VOLUME_PATH}/market_prices.parquet"
)

filings = spark.read.parquet(
    f"{VOLUME_PATH}/filing_index.parquet"
)

assert financials.count() == 4139
assert market.count() == 8680
assert filings.count() == 40

print("All three datasets validated successfully!")

# COMMAND ----------

datasets = {
    "financial_facts_raw": financials,
    "market_prices_raw": market,
    "filing_index_raw": filings
}

for table_name, df in datasets.items():

    full_name = f"{CATALOG}.bronze.{table_name}"

    (
        df.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(full_name)
    )

    print(f"Created: {full_name}")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN finresearch.bronze;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT metric) AS unique_metrics
# MAGIC FROM finresearch.bronze.financial_facts_raw
# MAGIC GROUP BY ticker
# MAGIC ORDER BY total_records DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     MIN(date) AS start_date,
# MAGIC     MAX(date) AS end_date,
# MAGIC     COUNT(*) AS trading_days,
# MAGIC     ROUND(AVG(close), 2) AS avg_close
# MAGIC FROM finresearch.bronze.market_prices_raw
# MAGIC GROUP BY ticker
# MAGIC ORDER BY ticker;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     form,
# MAGIC     COUNT(*) AS filing_count
# MAGIC FROM finresearch.bronze.filing_index_raw
# MAGIC GROUP BY ticker, form
# MAGIC ORDER BY ticker, form;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     metric,
# MAGIC     COUNT(*) AS total_records
# MAGIC FROM finresearch.bronze.financial_facts_raw
# MAGIC GROUP BY metric
# MAGIC ORDER BY total_records DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL finresearch.bronze.market_prices_raw;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY finresearch.bronze.market_prices_raw;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM finresearch.bronze.market_prices_raw
# MAGIC VERSION AS OF 0
# MAGIC LIMIT 10;

# COMMAND ----------

expected_counts = {
    "financial_facts_raw": 4139,
    "market_prices_raw": 8680,
    "filing_index_raw": 40
}

for table, expected in expected_counts.items():

    actual = spark.table(
        f"{CATALOG}.bronze.{table}"
    ).count()

    assert actual == expected, (
        f"{table}: Expected {expected}, found {actual}"
    )

    print(f"PASS | {table} | {actual} records")

print("\nBronze Layer completed successfully!")

# COMMAND ----------

