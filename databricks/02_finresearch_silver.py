# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import *

CATALOG = "finresearch"

BRONZE = f"{CATALOG}.bronze"
SILVER = f"{CATALOG}.silver"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SILVER}")

print("Silver Layer initialized")
print("Spark version:", spark.version)

# COMMAND ----------

financials_raw = spark.table(
    f"{BRONZE}.financial_facts_raw"
)

market_raw = spark.table(
    f"{BRONZE}.market_prices_raw"
)

filings_raw = spark.table(
    f"{BRONZE}.filing_index_raw"
)

print("Financial facts:", financials_raw.count())
print("Market records:", market_raw.count())
print("SEC filings:", filings_raw.count())

# COMMAND ----------

financials_raw.printSchema()
market_raw.printSchema()
filings_raw.printSchema()

# COMMAND ----------

market_clean = (
    market_raw

    .withColumn(
        "ticker",
        F.upper(F.trim(F.col("ticker")))
    )

    .withColumn("date", F.to_date("date"))

    .withColumn("open", F.col("open").cast("double"))
    .withColumn("high", F.col("high").cast("double"))
    .withColumn("low", F.col("low").cast("double"))
    .withColumn("close", F.col("close").cast("double"))

    .withColumn(
        "adj_close",
        F.col("adj_close").cast("double")
    )

    .withColumn(
        "volume",
        F.col("volume").cast("long")
    )

    .withColumn(
        "ingested_at",
        F.col("ingested_at").cast("timestamp")
    )

    .dropna(
        subset=[
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume"
        ]
    )

    .filter(F.col("ticker") != "")
    .filter(F.col("open") > 0)
    .filter(F.col("close") > 0)
    .filter(F.col("adj_close") > 0)
    .filter(F.col("low") > 0)
    .filter(F.col("volume") >= 0)
    .filter(F.col("high") >= F.col("low"))
    .filter(F.col("high") >= F.col("open"))
    .filter(F.col("high") >= F.col("close"))
    .filter(F.col("low") <= F.col("open"))
    .filter(F.col("low") <= F.col("close"))
)

display(market_clean.limit(10))

# COMMAND ----------

market_window = (
    Window
    .partitionBy("ticker", "date")
    .orderBy(F.col("ingested_at").desc_nulls_last())
)

market_silver = (
    market_clean

    .withColumn(
        "row_num",
        F.row_number().over(market_window)
    )

    .filter(F.col("row_num") == 1)

    .drop("row_num")

    .withColumn(
        "processed_at",
        F.current_timestamp()
    )

    .withColumn(
        "data_source",
        F.lit("Yahoo Finance")
    )
)

print("Bronze records:", market_raw.count())
print("Silver records:", market_silver.count())

display(market_silver.limit(10))

# COMMAND ----------

(
    market_silver.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{SILVER}.market_prices")
)

print("Silver market_prices table created")

# COMMAND ----------

financials_clean = (
    financials_raw

    .withColumn(
        "ticker",
        F.upper(F.trim(F.col("ticker")))
    )

    .withColumn("cik", F.col("cik").cast("string"))

    .withColumn(
        "metric",
        F.lower(F.trim(F.col("metric")))
    )

    .withColumn("value", F.col("value").cast("double"))

    .withColumn("start_date", F.to_date("start_date"))
    .withColumn("end_date", F.to_date("end_date"))
    .withColumn("filed_date", F.to_date("filed_date"))

    .withColumn(
        "fiscal_year",
        F.col("fiscal_year").cast("int")
    )

    .withColumn(
        "fiscal_period",
        F.upper(F.trim(F.col("fiscal_period")))
    )

    .withColumn(
        "form",
        F.upper(F.trim(F.col("form")))
    )

    .dropna(
        subset=[
            "ticker",
            "metric",
            "value",
            "unit",
            "end_date",
            "filed_date",
            "accession",
            "xbrl_concept"
        ]
    )

    .filter(~F.isnan("value"))

    .filter(
        F.col("form").isin(
            "10-K", "10-Q", "10-K/A", "10-Q/A"
        )
    )

    .filter(
        (
            (F.col("metric") == "eps_diluted") &
            (F.col("unit") == "USD/shares")
        ) |
        (
            (F.col("metric") != "eps_diluted") &
            (F.col("unit") == "USD")
        )
    )

    .filter(
        F.col("start_date").isNull() |
        (F.col("start_date") <= F.col("end_date"))
    )

    .filter(
        F.col("filed_date") >= F.col("end_date")
    )

    .dropDuplicates()
)

display(financials_clean.limit(10))

# COMMAND ----------

financials_silver = (
    financials_clean

    .withColumn(
        "period_days",
        F.datediff(
            F.col("end_date"),
            F.col("start_date")
        ) + 1
    )

    .withColumn(
        "reporting_lag_days",
        F.datediff(
            F.col("filed_date"),
            F.col("end_date")
        )
    )

    .withColumn(
        "period_type",

        F.when(
            F.col("start_date").isNull(),
            "instant"
        )

        .when(
            F.col("period_days").between(350, 380),
            "annual"
        )

        .when(
            F.col("period_days").between(80, 100),
            "quarterly"
        )

        .when(
            F.col("period_days").between(170, 200),
            "six_month"
        )

        .when(
            F.col("period_days").between(250, 290),
            "nine_month"
        )

        .otherwise("other")
    )

    .withColumn(
        "is_amendment",
        F.col("form").endswith("/A")
    )

    .withColumn(
        "processed_at",
        F.current_timestamp()
    )

    .withColumn(
        "data_source",
        F.lit("SEC EDGAR")
    )
)

display(
    financials_silver.select(
        "ticker",
        "metric",
        "value",
        "period_type",
        "period_days",
        "reporting_lag_days",
        "is_amendment"
    ).limit(20)
)

# COMMAND ----------

financial_version_window = (
    Window

    .partitionBy(
        "ticker",
        "xbrl_concept",
        "unit",
        "start_date",
        "end_date"
    )

    .orderBy(
        F.col("filed_date").desc(),
        F.col("accession").desc()
    )
)

financials_silver = (
    financials_silver

    .withColumn(
        "reporting_version_rank",
        F.dense_rank().over(financial_version_window)
    )

    .withColumn(
        "is_latest_reported",
        F.col("reporting_version_rank") == 1
    )
)

display(
    financials_silver.select(
        "ticker",
        "metric",
        "value",
        "end_date",
        "filed_date",
        "reporting_version_rank",
        "is_latest_reported"
    ).limit(20)
)

# COMMAND ----------

(
    financials_silver.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{SILVER}.financial_facts")
)

print("Silver financial_facts table created")

# COMMAND ----------

filings_clean = (
    filings_raw

    .withColumn(
        "ticker",
        F.upper(F.trim(F.col("ticker")))
    )

    .withColumn("cik", F.col("cik").cast("string"))

    .withColumn(
        "form",
        F.upper(F.trim(F.col("form")))
    )

    .withColumn(
        "filing_date",
        F.to_date("filing_date")
    )

    .withColumn(
        "report_date",
        F.to_date("report_date")
    )

    .dropna(
        subset=[
            "ticker",
            "accession",
            "filing_date",
            "source_url"
        ]
    )

    .filter(
        F.col("form").isin(
            "10-K", "10-Q", "10-K/A", "10-Q/A"
        )
    )

    .filter(
        F.col("source_url").startswith(
            "https://www.sec.gov/"
        )
    )

    .withColumn(
        "document_type",

        F.when(
            F.col("form").isin("10-K", "10-K/A"),
            "annual_report"
        )

        .otherwise("quarterly_report")
    )

    .withColumn(
        "document_id",

        F.sha2(
            F.concat_ws(
                "|",
                F.col("ticker"),
                F.col("accession")
            ),
            256
        )
    )

    .withColumn(
        "filing_year",
        F.year("filing_date")
    )

    .withColumn(
        "filing_quarter",
        F.quarter("filing_date")
    )

    .withColumn(
        "processed_at",
        F.current_timestamp()
    )

    .withColumn(
        "data_source",
        F.lit("SEC EDGAR")
    )
)

filing_window = (
    Window
    .partitionBy("ticker", "accession")
    .orderBy(
        F.col("filing_date").desc(),
        F.col("source_url").asc()
    )
)

filings_silver = (
    filings_clean

    .withColumn(
        "row_num",
        F.row_number().over(filing_window)
    )

    .filter(F.col("row_num") == 1)

    .drop("row_num")
)

display(filings_silver.limit(10))

# COMMAND ----------

(
    filings_silver.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{SILVER}.filing_index")
)

print("Silver filing_index table created")

# COMMAND ----------

def check_nulls(df, columns):

    return df.select(
        *[
            F.count(
                F.when(F.col(c).isNull(), 1)
            ).alias(c)

            for c in columns
        ]
    )


def check_duplicates(df, keys):

    return (
        df.groupBy(*keys)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )


def check_row_count(df, table_name):

    count = df.count()

    assert count > 0, f"{table_name} is empty"

    print(f"PASS | {table_name} | {count} rows")

    return count

# COMMAND ----------

market_df = spark.table(f"{SILVER}.market_prices")
financial_df = spark.table(f"{SILVER}.financial_facts")
filing_df = spark.table(f"{SILVER}.filing_index")

check_row_count(market_df, "market_prices")
check_row_count(financial_df, "financial_facts")
check_row_count(filing_df, "filing_index")

assert check_duplicates(
    market_df,
    ["ticker", "date"]
) == 0

assert check_duplicates(
    filing_df,
    ["ticker", "accession"]
) == 0

assert check_duplicates(
    filing_df,
    ["document_id"]
) == 0

print("PASS | Duplicate validation")

print("\nMarket null checks:")

display(
    check_nulls(
        market_df,
        ["ticker", "date", "close", "adj_close"]
    )
)

print("\nFinancial null checks:")

display(
    check_nulls(
        financial_df,
        ["ticker", "metric", "value", "end_date"]
    )
)

print("\nFiling null checks:")

display(
    check_nulls(
        filing_df,
        ["document_id", "ticker", "source_url"]
    )
)

# COMMAND ----------

quality_rules = {
    "market_required_fields": (
        market_df.filter(
            F.col("ticker").isNull() |
            F.col("date").isNull() |
            F.col("close").isNull()
        ).count()
    ),

    "invalid_market_prices": (
        market_df.filter(
            (F.col("close") <= 0) |
            (F.col("adj_close") <= 0) |
            (F.col("high") < F.col("low"))
        ).count()
    ),

    "missing_financial_values": (
        financial_df.filter(
            F.col("value").isNull() |
            F.isnan("value")
        ).count()
    ),

    "missing_document_ids": (
        filing_df.filter(
            F.col("document_id").isNull()
        ).count()
    ),

    "invalid_reporting_dates": (
        financial_df.filter(
            F.col("filed_date") < F.col("end_date")
        ).count()
    )
}

for rule, violations in quality_rules.items():

    assert violations == 0, (
        f"FAILED: {rule} | {violations} violations"
    )

    print(f"PASS | {rule}")

print("\nAll critical data quality checks passed!")

# COMMAND ----------

table_mapping = [
    ("financial_facts_raw", "financial_facts"),
    ("market_prices_raw", "market_prices"),
    ("filing_index_raw", "filing_index")
]

audit_results = []

for bronze_table, silver_table in table_mapping:

    bronze_count = spark.table(
        f"{BRONZE}.{bronze_table}"
    ).count()

    silver_count = spark.table(
        f"{SILVER}.{silver_table}"
    ).count()

    removed = bronze_count - silver_count

    retention = (
        round(silver_count / bronze_count * 100, 2)
        if bronze_count > 0 else 0.0
    )

    audit_results.append(
        (
            silver_table,
            bronze_count,
            silver_count,
            removed,
            retention
        )
    )

audit_df = spark.createDataFrame(
    audit_results,

    [
        "dataset",
        "bronze_records",
        "silver_records",
        "removed_records",
        "retention_pct"
    ]
)

audit_df = audit_df.withColumn(
    "audit_timestamp",
    F.current_timestamp()
)

display(audit_df)

# COMMAND ----------

(
    audit_df.write
    .format("delta")
    .mode("append")
    .saveAsTable(f"{SILVER}.pipeline_audit")
)

print("Pipeline audit saved successfully")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN finresearch.silver;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     period_type,
# MAGIC     COUNT(*) AS records
# MAGIC FROM finresearch.silver.financial_facts
# MAGIC GROUP BY ticker, period_type
# MAGIC ORDER BY ticker, period_type;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     ROUND(AVG(reporting_lag_days), 2) AS avg_reporting_lag,
# MAGIC     MIN(reporting_lag_days) AS min_lag,
# MAGIC     MAX(reporting_lag_days) AS max_lag
# MAGIC FROM finresearch.silver.financial_facts
# MAGIC GROUP BY ticker
# MAGIC ORDER BY avg_reporting_lag;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     document_type,
# MAGIC     COUNT(*) AS documents
# MAGIC FROM finresearch.silver.filing_index
# MAGIC GROUP BY ticker, document_type
# MAGIC ORDER BY ticker, document_type;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM finresearch.silver.pipeline_audit
# MAGIC ORDER BY audit_timestamp DESC;

# COMMAND ----------

