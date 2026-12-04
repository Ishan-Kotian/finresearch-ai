import json
import hashlib
import time

import pandas as pd

from market.settings import (
    MARKET_DATA_PATH,
    MARKET_OUTPUT_DIR,
    MARKET_VALIDATED_PATH,
    MARKET_AUDIT_PATH,
    MARKET_VERSION,
)

from market.data_validation import (
    validate_market_dataframe,
)


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def main():

    started = time.perf_counter()

    MARKET_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not MARKET_DATA_PATH.exists():

        raise FileNotFoundError(
            MARKET_DATA_PATH
        )

    raw = pd.read_parquet(
        MARKET_DATA_PATH
    )

    valid, quarantined, report = (
        validate_market_dataframe(raw)
    )

    if valid.empty:

        raise ValueError(
            "No valid market observations"
        )

    valid.to_parquet(

        MARKET_VALIDATED_PATH,

        index=False,

        engine="pyarrow",

        coerce_timestamps="us",

        allow_truncated_timestamps=True,
    )

    quarantined.to_parquet(

        MARKET_OUTPUT_DIR
        / "quarantined_market_prices.parquet",

        index=False,
    )

    report["version"] = MARKET_VERSION

    report["input_sha256"] = file_hash(
        MARKET_DATA_PATH
    )

    report["validated_sha256"] = file_hash(
        MARKET_VALIDATED_PATH
    )

    report["first_date"] = str(
        valid["date"].min().date()
    )

    report["last_date"] = str(
        valid["date"].max().date()
    )

    report["elapsed_seconds"] = round(
        time.perf_counter() - started,
        4,
    )

    MARKET_AUDIT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print(
        "\nFINRESEARCH AI — MARKET DATA AUDIT"
    )

    print(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":

    main()
