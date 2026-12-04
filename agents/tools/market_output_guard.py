from datetime import date

from market.tools.serialization import normalize_json


DATE_FIELDS = {
    "date",
    "start_date",
    "end_date",
    "first_observation",
    "last_observation",
    "as_of",
}

TICKER_MAP_FIELDS = {
    "weights",
    "risk_contributions",
    "percentage_risk_contributions",
    "dropped_observations",
}

MATRIX_FIELDS = {
    "correlation_matrix",
    "covariance_matrix",
}


def validate_market_output(
    payload,
    arguments,
    trusted_cutoff,
):

    payload = normalize_json(payload)

    allowed = set(
        arguments.get("tickers", [])
    )

    if arguments.get("ticker"):
        allowed.add(arguments["ticker"])

    start = date.fromisoformat(
        arguments["start_date"]
    )

    end = date.fromisoformat(
        arguments["end_date"]
    )

    def validate_ticker(value):

        if value not in allowed:

            raise ValueError(
                "Output contains unauthorized ticker"
            )

    def walk(value):

        if isinstance(value, list):

            for item in value:
                walk(item)

            return

        if not isinstance(value, dict):
            return

        for key, item in value.items():

            if key in DATE_FIELDS and item is not None:

                parsed = date.fromisoformat(item)

                if parsed > trusted_cutoff:
                    raise ValueError(
                        "Output exceeds trusted cutoff"
                    )

                if key == "as_of":

                    if parsed != trusted_cutoff:
                        raise ValueError(
                            "Output cutoff mismatch"
                        )

                elif not start <= parsed <= end:

                    raise ValueError(
                        "Output date outside requested period"
                    )

            elif key in {"ticker", "benchmark_ticker"}:

                if item is not None:
                    validate_ticker(item)

            elif key == "tickers":

                for ticker in item:
                    validate_ticker(ticker)

            elif key in TICKER_MAP_FIELDS:

                if (
                    key == "weights"
                    and item is None
                    and value is payload["request"]
                ):
                    continue

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Invalid ticker map: {key}"
                    )

                for ticker in item:
                    validate_ticker(ticker)

            elif key in MATRIX_FIELDS:

                for ticker, row in item.items():

                    validate_ticker(ticker)

                    for column in row:
                        validate_ticker(column)

            walk(item)

    request = payload.get("request")

    if not isinstance(request, dict):
        raise ValueError(
            "Missing output request provenance"
        )

    if request != arguments:
        raise ValueError(
            "Output request differs from authorized arguments"
        )

    walk(payload)

    return payload
