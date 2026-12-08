import argparse

from datetime import date

import pandas as pd

from competitor.market_schemas import MarketPeerRequest

from competitor.market_engine import MarketPeerEngine

from competitor.settings import COMPETITOR_OUTPUT_DIR


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--target", required=True)

    parser.add_argument(
        "--peers",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--price-type",
        choices=["close", "adj_close"],
        default="adj_close",
    )

    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0,
    )

    parser.add_argument(
        "--include-history",
        action="store_true",
    )

    args = parser.parse_args()

    request = MarketPeerRequest(
        target=args.target,
        peers=args.peers,
        start_date=args.start_date,
        end_date=args.end_date,
        as_of=args.as_of,
        price_type=args.price_type,
        risk_free_rate=args.risk_free_rate,
        include_history=args.include_history,
    )

    result = MarketPeerEngine().analyze(
        request
    )

    print("\nMARKET COMPETITIVE BENCHMARKING")

    print("Status:", result.status.value)

    print("Target:", request.target)

    print("Peers:", request.peers)

    print("Price basis:", request.price_type.value)

    print("Common observations:", result.common_observations)

    print("Peer weights:", result.peer_weights)

    if result.companies:

        rows = [
            item.model_dump()
            for item in result.companies
        ]

        if result.benchmark:

            rows.append(
                result.benchmark.model_dump()
            )

        print("\nMARKET PERFORMANCE")

        print(
            pd.DataFrame(rows)
            .round(6)
            .to_string(index=False)
        )

    if result.relative:

        print("\nRELATIVE PERFORMANCE")

        for key, value in (
            result.relative.model_dump().items()
        ):

            print(
                key,
                ":",
                round(value, 6)
                if value is not None
                else "N/A",
            )

    print("\nRANKINGS")

    for metric, ranks in result.rankings.items():

        print(metric, ranks)

    print("\nWARNINGS")

    for warning in result.warnings:

        print("-", warning)

    print("\nLatency:", result.latency_ms, "ms")

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        COMPETITOR_OUTPUT_DIR
        / "latest_market_comparison.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("Saved:", output)

    if result.history:

        rows = []

        for item in result.history:

            row = item.model_dump(mode="json")

            prices = row.pop("normalized_prices")

            rows.append({
                **row,
                **prices,
            })

        history_path = (
            COMPETITOR_OUTPUT_DIR
            / "latest_market_history.csv"
        )

        pd.DataFrame(rows).to_csv(
            history_path,
            index=False,
        )

        print("Saved:", history_path)

    if result.status.value in {"failed", "blocked"}:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
