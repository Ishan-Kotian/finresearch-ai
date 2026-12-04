import numpy as np
import pandas as pd

from market.settings import (
    MARKET_REQUIRED_COLUMNS,
    MARKET_SUPPORTED_TICKERS,
)


def validate_market_dataframe(data):

    missing = set(
        MARKET_REQUIRED_COLUMNS
    ) - set(data.columns)

    if missing:

        raise ValueError(
            f"Missing market columns: {sorted(missing)}"
        )

    df = data.copy().reset_index(drop=True)

    df["ticker"] = (
        df["ticker"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["date"] = pd.to_datetime(
        df["date"],
        format="ISO8601",
        errors="coerce",
    ).dt.normalize()

    df["ingested_at"] = pd.to_datetime(
        df["ingested_at"],
        format="ISO8601",
        errors="coerce",
        utc=True,
    )

    numeric_columns = [

        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    checks = {}

    checks["invalid_ticker"] = (
        ~df["ticker"].isin(
            MARKET_SUPPORTED_TICKERS
        )
    )

    checks["invalid_date"] = (
        df["date"].isna()
    )

    checks["invalid_ingestion_timestamp"] = (
        df["ingested_at"].isna()
    )

    prices = df[
        ["open", "high", "low", "close"]
    ]

    checks["invalid_ohlc_price"] = (

        ~np.isfinite(prices).all(axis=1)

        | prices.le(0).any(axis=1)
    )

    checks["invalid_adjusted_close"] = (

        df["adj_close"].notna()

        & (
            ~np.isfinite(df["adj_close"])
            | df["adj_close"].le(0)
        )
    )

    checks["invalid_high_low"] = (
        df["high"] < df["low"]
    )

    checks["open_outside_range"] = (

        (df["open"] > df["high"])

        | (df["open"] < df["low"])
    )

    checks["close_outside_range"] = (

        (df["close"] > df["high"])

        | (df["close"] < df["low"])
    )

    checks["invalid_volume"] = (

        ~np.isfinite(df["volume"])

        | df["volume"].lt(0)

        | df["volume"].mod(1).ne(0)

        | df["volume"].ge(2**63)
    )

    checks["duplicate_observation"] = (

        df.duplicated(
            ["ticker", "date"],
            keep=False,
        )
    )

    checks["observation_after_ingestion"] = (

        df["date"]

        > df["ingested_at"]
        .dt.tz_convert(None)
        .dt.normalize()
    )

    check_frame = pd.DataFrame(checks)

    invalid = check_frame.any(axis=1)

    quarantined = df.loc[invalid].copy()

    quarantined["validation_errors"] = [

        ", ".join(
            row.index[row].tolist()
        )

        for _, row in (
            check_frame.loc[invalid].iterrows()
        )
    ]

    valid = df.loc[~invalid].copy()

    valid["volume"] = (
        valid["volume"].astype("int64")
    )

    valid = valid.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    report = {

        "total_records": len(df),

        "valid_records": len(valid),

        "quarantined_records": len(quarantined),

        "validation_rate": (
            len(valid) / len(df)
            if len(df)
            else 0
        ),

        "missing_adjusted_close": int(
            valid["adj_close"].isna().sum()
        ),

        "validation_errors": {

            name: int(mask.sum())

            for name, mask in checks.items()
        },

        "company_counts": {

            str(ticker): int(count)

            for ticker, count in (
                valid["ticker"]
                .value_counts()
                .items()
            )
        },
    }

    return valid, quarantined, report
