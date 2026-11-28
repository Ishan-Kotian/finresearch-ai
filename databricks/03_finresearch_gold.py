# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "finresearch"

SILVER = f"{CATALOG}.silver"
GOLD = f"{CATALOG}.gold"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")

print("Gold Layer initialized")
print("Spark version:", spark.version)

# COMMAND ----------

market = spark.table(f"{SILVER}.market_prices")

financials = spark.table(f"{SILVER}.financial_facts")

filings = spark.table(f"{SILVER}.filing_index")

for name, df in {
    "Market prices": market,
    "Financial facts": financials,
    "SEC filings": filings
}.items():

    count = df.count()

    assert count > 0, f"{name} is empty"

    print(f"{name}: {count}")

# COMMAND ----------

ticker_window = (
    Window
    .partitionBy("ticker")
    .orderBy("date")
)

window_20 = ticker_window.rowsBetween(-19, 0)

window_30 = ticker_window.rowsBetween(-29, 0)

window_50 = ticker_window.rowsBetween(-49, 0)

window_200 = ticker_window.rowsBetween(-199, 0)

historical_window = ticker_window.rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

# COMMAND ----------

market_metrics = (
    market

    .withColumn(
        "previous_close",
        F.lag("adj_close", 1).over(ticker_window)
    )

    .withColumn(
        "daily_return",

        F.try_divide(
            F.col("adj_close"),
            F.col("previous_close")
        ) - 1
    )
)

display(
    market_metrics.select(
        "ticker",
        "date",
        "adj_close",
        "previous_close",
        "daily_return"
    ).limit(10)
)

# COMMAND ----------

market_metrics = (
    market_metrics

    .withColumn(
        "sma_20",
        F.when(
            F.count("adj_close").over(window_20) == 20,
            F.avg("adj_close").over(window_20)
        )
    )

    .withColumn(
        "sma_50",
        F.when(
            F.count("adj_close").over(window_50) == 50,
            F.avg("adj_close").over(window_50)
        )
    )

    .withColumn(
        "sma_200",
        F.when(
            F.count("adj_close").over(window_200) == 200,
            F.avg("adj_close").over(window_200)
        )
    )
)

# COMMAND ----------

market_metrics = (
    market_metrics

    .withColumn(
        "price_30_days_ago",
        F.lag("adj_close", 30).over(ticker_window)
    )

    .withColumn(
        "return_30d",

        F.try_divide(
            F.col("adj_close"),
            F.col("price_30_days_ago")
        ) - 1
    )

    .withColumn(
        "price_252_days_ago",
        F.lag("adj_close", 252).over(ticker_window)
    )

    .withColumn(
        "return_1y",

        F.try_divide(
            F.col("adj_close"),
            F.col("price_252_days_ago")
        ) - 1
    )
)

# COMMAND ----------

market_metrics = (
    market_metrics

    .withColumn(
        "volatility_30d",

        F.when(
            F.count("daily_return").over(window_30) == 30,

            F.stddev_samp("daily_return")
            .over(window_30) * F.sqrt(F.lit(252))
        )
    )
)

# COMMAND ----------

market_metrics = (
    market_metrics

    .withColumn(
        "historical_peak",
        F.max("adj_close").over(historical_window)
    )

    .withColumn(
        "drawdown",

        F.try_divide(
            F.col("adj_close"),
            F.col("historical_peak")
        ) - 1
    )

    .withColumn(
        "max_drawdown",
        F.min("drawdown").over(historical_window)
    )
)

# COMMAND ----------

market_metrics = (
    market_metrics

    .withColumn(
        "calculated_at",
        F.current_timestamp()
    )
)

(
    market_metrics.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{GOLD}.market_metrics")
)

print("Gold market_metrics created")

display(market_metrics.limit(10))

# COMMAND ----------

duration_metrics = [
    "revenue",
    "net_income",
    "gross_profit",
    "operating_income",
    "operating_cash_flow",
    "capital_expenditure",
    "eps_diluted",
    "rd_expense"
]

annual_candidates = (
    financials

    .filter(
        F.col("form").isin("10-K", "10-K/A")
    )

    .filter(F.col("period_type") == "annual")

    .filter(F.col("metric").isin(duration_metrics))
)

display(annual_candidates.limit(10))

# COMMAND ----------

annual_candidates = (
    annual_candidates

    .withColumn(
        "concept_priority",

        F.when(
            F.col("xbrl_concept") ==
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            1
        )

        .when(
            F.col("xbrl_concept") == "Revenues",
            2
        )

        .when(
            F.col("xbrl_concept") == "SalesRevenueNet",
            3
        )

        .otherwise(1)
    )
)

# COMMAND ----------

annual_window = (
    Window

    .partitionBy(
        "ticker",
        "metric",
        "end_date"
    )

    .orderBy(
        F.col("filed_date").desc(),
        F.col("concept_priority").asc(),
        F.col("accession").desc(),
        F.col("period_days").desc(),
        F.col("xbrl_concept").asc(),
        F.col("value").desc()
    )
)

annual_duration = (
    annual_candidates

    .withColumn(
        "row_num",
        F.row_number().over(annual_window)
    )

    .filter(F.col("row_num") == 1)

    .drop("row_num", "concept_priority")
)

# COMMAND ----------

annual_dates = (
    annual_duration

    .filter(F.col("metric") == "revenue")

    .select("ticker", "end_date")

    .distinct()
)

display(
    annual_dates.orderBy("ticker", "end_date")
)

# COMMAND ----------

balance_metrics = [
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
    "cash_equivalents"
]

balance_candidates = (
    financials

    .filter(F.col("period_type") == "instant")

    .filter(F.col("metric").isin(balance_metrics))

    .filter(
        F.col("form").isin("10-K", "10-K/A")
    )

    .join(
        annual_dates,
        ["ticker", "end_date"],
        "inner"
    )
)

balance_window = (
    Window

    .partitionBy(
        "ticker",
        "metric",
        "end_date"
    )

    .orderBy(
        F.col("filed_date").desc(),
        F.col("accession").desc(),
        F.col("xbrl_concept").asc(),
        F.col("value").desc()
    )
)

annual_balance = (
    balance_candidates

    .withColumn(
        "row_num",
        F.row_number().over(balance_window)
    )

    .filter(F.col("row_num") == 1)

    .drop("row_num")
)

# COMMAND ----------

financial_evidence = (
    annual_duration

    .join(
        annual_dates,
        ["ticker", "end_date"],
        "inner"
    )

    .unionByName(annual_balance)

    .select(
        "ticker",
        "cik",
        "metric",
        "value",
        "unit",
        "xbrl_concept",
        "start_date",
        "end_date",
        "filed_date",
        "form",
        "accession",
        "source_url",
        "period_type"
    )

    .withColumn(
        "evidence_id",

        F.sha2(
            F.concat_ws(
                "|",
                F.col("ticker"),
                F.col("metric"),
                F.col("end_date").cast("string"),
                F.col("accession"),
                F.col("xbrl_concept")
            ),
            256
        )
    )
)

(
    financial_evidence.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{GOLD}.financial_evidence")
)

display(financial_evidence.limit(10))

# COMMAND ----------

all_metrics = duration_metrics + balance_metrics

annual_fundamentals = (
    financial_evidence

    .groupBy(
        "ticker",
        "end_date"
    )

    .pivot("metric", all_metrics)

    .agg(F.first("value"))
)

display(
    annual_fundamentals.orderBy(
        "ticker",
        "end_date"
    )
)

# COMMAND ----------

annual_fundamentals = (
    annual_fundamentals

    .withColumn(
        "gross_margin",

        F.try_divide(
            F.col("gross_profit"),
            F.col("revenue")
        )
    )

    .withColumn(
        "operating_margin",

        F.try_divide(
            F.col("operating_income"),
            F.col("revenue")
        )
    )

    .withColumn(
        "net_margin",

        F.try_divide(
            F.col("net_income"),
            F.col("revenue")
        )
    )

    .withColumn(
        "rd_intensity",

        F.try_divide(
            F.col("rd_expense"),
            F.col("revenue")
        )
    )
)

# COMMAND ----------

annual_fundamentals = (
    annual_fundamentals

    .withColumn(
        "free_cash_flow",

        F.col("operating_cash_flow") -
        F.col("capital_expenditure")
    )

    .withColumn(
        "fcf_margin",

        F.try_divide(
            F.col("free_cash_flow"),
            F.col("revenue")
        )
    )

    .withColumn(
        "liabilities_to_equity",

        F.when(
            F.col("shareholders_equity") > 0,

            F.try_divide(
                F.col("total_liabilities"),
                F.col("shareholders_equity")
            )
        )
    )

    .withColumn(
        "return_on_ending_assets",

        F.try_divide(
            F.col("net_income"),
            F.col("total_assets")
        )
    )

    .withColumn(
        "return_on_ending_equity",

        F.when(
            F.col("shareholders_equity") > 0,

            F.try_divide(
                F.col("net_income"),
                F.col("shareholders_equity")
            )
        )
    )
)

# COMMAND ----------

fundamental_window = (
    Window

    .partitionBy("ticker")

    .orderBy("end_date")
)

annual_fundamentals = (
    annual_fundamentals

    .withColumn(
        "previous_period_end",
        F.lag("end_date").over(fundamental_window)
    )

    .withColumn(
        "previous_revenue",
        F.lag("revenue").over(fundamental_window)
    )

    .withColumn(
        "previous_net_income",
        F.lag("net_income").over(fundamental_window)
    )

    .withColumn(
        "annual_gap_days",

        F.datediff(
            "end_date",
            "previous_period_end"
        )
    )

    .withColumn(
        "revenue_growth_yoy",

        F.when(
            F.col("annual_gap_days").between(350, 380) &
            (F.col("previous_revenue") > 0),

            F.try_divide(
                F.col("revenue"),
                F.col("previous_revenue")
            ) - 1
        )
    )

    .withColumn(
        "earnings_growth_yoy",

        F.when(
            F.col("annual_gap_days").between(350, 380) &
            (F.col("previous_net_income") > 0),

            F.try_divide(
                F.col("net_income"),
                F.col("previous_net_income")
            ) - 1
        )
    )

    .withColumn(
        "calculated_at",
        F.current_timestamp()
    )
)

# COMMAND ----------

(
    annual_fundamentals.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{GOLD}.annual_fundamentals")
)

print("Gold annual_fundamentals created")

display(
    annual_fundamentals.orderBy(
        "ticker",
        F.col("end_date").desc()
    )
)

# COMMAND ----------

latest_market_window = (
    Window
    .partitionBy("ticker")
    .orderBy(F.col("date").desc())
)

latest_market = (
    market_metrics

    .withColumn(
        "row_num",
        F.row_number().over(latest_market_window)
    )

    .filter(F.col("row_num") == 1)

    .select(
        "ticker",

        F.col("date").alias("market_date"),

        F.col("close").alias("latest_close"),

        "adj_close",
        "daily_return",
        "return_30d",
        "return_1y",
        "sma_20",
        "sma_50",
        "sma_200",
        "volatility_30d",
        "drawdown",
        "max_drawdown"
    )
)

# COMMAND ----------

latest_fundamental_window = (
    Window
    .partitionBy("ticker")
    .orderBy(F.col("end_date").desc())
)

latest_fundamentals = (
    annual_fundamentals

    .withColumn(
        "row_num",

        F.row_number()
        .over(latest_fundamental_window)
    )

    .filter(F.col("row_num") == 1)

    .drop(
        "row_num",
        "calculated_at",
        "previous_period_end",
        "previous_revenue",
        "previous_net_income",
        "annual_gap_days"
    )

    .withColumnRenamed(
        "end_date",
        "financial_period_end"
    )
)

# COMMAND ----------

filing_summary = (
    filings

    .groupBy("ticker")

    .agg(
        F.countDistinct("document_id")
        .alias("available_filings"),

        F.max("filing_date")
        .alias("latest_filing_date"),

        F.count(
            F.when(
                F.col("document_type") == "annual_report",
                1
            )
        ).alias("annual_reports"),

        F.count(
            F.when(
                F.col("document_type") == "quarterly_report",
                1
            )
        ).alias("quarterly_reports")
    )
)

# COMMAND ----------

company_snapshot = (
    latest_market

    .join(
        latest_fundamentals,
        "ticker",
        "left"
    )

    .join(
        filing_summary,
        "ticker",
        "left"
    )

    .withColumn(
        "company_name",

        F.when(F.col("ticker") == "NVDA", "NVIDIA")
        .when(F.col("ticker") == "MSFT", "Microsoft")
        .when(F.col("ticker") == "AAPL", "Apple")
        .when(F.col("ticker") == "GOOGL", "Alphabet")
        .when(F.col("ticker") == "AMD", "AMD")
        .otherwise(F.col("ticker"))
    )

    .withColumn(
        "snapshot_at",
        F.current_timestamp()
    )
)

display(company_snapshot)

# COMMAND ----------

(
    company_snapshot.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(f"{GOLD}.company_snapshot")
)

print("Gold company_snapshot created")

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     company_name,
# MAGIC     financial_period_end,
# MAGIC     ROUND(revenue / 1e9, 2) AS revenue_billions,
# MAGIC     ROUND(net_income / 1e9, 2) AS income_billions,
# MAGIC     ROUND(gross_margin * 100, 2) AS gross_margin_pct,
# MAGIC     ROUND(net_margin * 100, 2) AS net_margin_pct
# MAGIC FROM finresearch.gold.company_snapshot
# MAGIC ORDER BY revenue DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     financial_period_end,
# MAGIC     ROUND(revenue / 1e9, 2) AS revenue_billions,
# MAGIC     ROUND(revenue_growth_yoy * 100, 2) AS growth_pct
# MAGIC FROM finresearch.gold.company_snapshot
# MAGIC ORDER BY revenue_growth_yoy DESC NULLS LAST;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     market_date,
# MAGIC     ROUND(latest_close, 2) AS stock_price,
# MAGIC     ROUND(return_30d * 100, 2) AS return_30d_pct,
# MAGIC     ROUND(volatility_30d * 100, 2) AS volatility_pct,
# MAGIC     ROUND(max_drawdown * 100, 2) AS max_drawdown_pct
# MAGIC FROM finresearch.gold.company_snapshot
# MAGIC ORDER BY volatility_30d DESC NULLS LAST;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     end_date,
# MAGIC     ROUND(revenue / 1e9, 2) AS revenue_billions,
# MAGIC     ROUND(net_income / 1e9, 2) AS income_billions,
# MAGIC     ROUND(free_cash_flow / 1e9, 2) AS fcf_billions,
# MAGIC     ROUND(revenue_growth_yoy * 100, 2) AS growth_pct
# MAGIC FROM finresearch.gold.annual_fundamentals
# MAGIC WHERE ticker = 'NVDA'
# MAGIC ORDER BY end_date;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     ticker,
# MAGIC     metric,
# MAGIC     value,
# MAGIC     unit,
# MAGIC     end_date,
# MAGIC     filed_date,
# MAGIC     xbrl_concept,
# MAGIC     source_url
# MAGIC FROM finresearch.gold.financial_evidence
# MAGIC WHERE ticker = 'NVDA'
# MAGIC AND metric = 'revenue'
# MAGIC ORDER BY end_date DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     date,
# MAGIC     ticker,
# MAGIC     adj_close,
# MAGIC     sma_20,
# MAGIC     sma_50,
# MAGIC     sma_200
# MAGIC FROM finresearch.gold.market_metrics
# MAGIC WHERE ticker = 'NVDA'
# MAGIC ORDER BY date;

# COMMAND ----------

gold_tables = [
    "market_metrics",
    "annual_fundamentals",
    "financial_evidence",
    "company_snapshot"
]

for table_name in gold_tables:

    df = spark.table(f"{GOLD}.{table_name}")

    count = df.count()

    assert count > 0, f"{table_name} is empty"

    print(f"PASS | {table_name} | {count} rows")

# COMMAND ----------

def validate_unique(df, keys):

    duplicates = (
        df.groupBy(*keys)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    assert duplicates == 0, (
        f"Duplicate keys detected: {keys}"
    )

    print(f"PASS | Unique keys: {keys}")


validate_unique(
    spark.table(f"{GOLD}.market_metrics"),
    ["ticker", "date"]
)

validate_unique(
    spark.table(f"{GOLD}.annual_fundamentals"),
    ["ticker", "end_date"]
)

validate_unique(
    spark.table(f"{GOLD}.financial_evidence"),
    ["ticker", "metric", "end_date"]
)

validate_unique(
    spark.table(f"{GOLD}.company_snapshot"),
    ["ticker"]
)

snapshot = spark.table(f"{GOLD}.company_snapshot")

expected_tickers = {
    "NVDA", "MSFT", "AAPL", "GOOGL", "AMD"
}

actual_tickers = {
    row["ticker"]
    for row in snapshot.select("ticker").distinct().collect()
}

assert actual_tickers == expected_tickers

assert snapshot.filter(
    F.col("revenue").isNull()
).count() == 0

assert snapshot.filter(
    F.col("financial_period_end").isNull()
).count() == 0

print("PASS | All five companies present")
print("PASS | Annual revenue coverage")

# COMMAND ----------

gold_market = spark.table(f"{GOLD}.market_metrics")

assert gold_market.filter(
    F.col("drawdown") > 0.00000001
).count() == 0

assert gold_market.filter(
    F.col("max_drawdown") > 0.00000001
).count() == 0

assert gold_market.filter(
    F.col("volatility_30d") < 0
).count() == 0

assert gold_market.count() == market.count()

evidence = spark.table(f"{GOLD}.financial_evidence")

assert evidence.filter(
    F.col("source_url").isNull() |
    F.col("accession").isNull()
).count() == 0

print("PASS | Drawdown validation")
print("PASS | Volatility validation")
print("PASS | Market record retention")
print("PASS | Financial source lineage")

print("\nGOLD LAYER COMPLETED SUCCESSFULLY!")

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SHOW TABLES IN finresearch.gold;

# COMMAND ----------

