import re


COMPANY_ALIASES = {
    "NVDA": (
        "NVIDIA",
        "NVIDIA Corporation",
        "NVDA",
    ),
    "AAPL": (
        "Apple",
        "Apple Inc",
        "AAPL",
    ),
    "MSFT": (
        "Microsoft",
        "Microsoft Corporation",
        "MSFT",
    ),
    "GOOGL": (
        "Alphabet",
        "Alphabet Inc",
        "Google",
        "GOOGLE",
        "GOOGL",
        "GOOG",
    ),
    "AMD": (
        "Advanced Micro Devices",
        "AMD",
    ),
}


COMPANY_NAMES = {
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "AMD": "Advanced Micro Devices",
}


def extract_tickers(question: str) -> list[str]:

    matches = []

    for ticker, aliases in COMPANY_ALIASES.items():

        for alias in aliases:

            pattern = (
                r"(?<!\w)"
                + re.escape(alias)
                + r"(?!\w)"
            )

            for match in re.finditer(
                pattern,
                question,
                flags=re.IGNORECASE,
            ):

                matches.append(
                    (match.start(), ticker)
                )

    matches.sort()

    return list(
        dict.fromkeys(
            ticker
            for _, ticker in matches
        )
    )


def get_company_name(ticker: str) -> str:

    ticker = ticker.strip().upper()

    if ticker not in COMPANY_NAMES:

        raise ValueError(
            f"Unsupported ticker: {ticker}"
        )

    return COMPANY_NAMES[ticker]


def normalize_company_mentions(
    question: str,
) -> str:

    aliases = [
        (alias, ticker)
        for ticker, values in COMPANY_ALIASES.items()
        for alias in values
    ]

    aliases.sort(
        key=lambda item: len(item[0]),
        reverse=True,
    )

    lookup = {
        alias.lower(): ticker
        for alias, ticker in aliases
    }

    pattern = (
        r"(?<!\w)(?:"
        + "|".join(
            re.escape(alias)
            for alias, _ in aliases
        )
        + r")(?!\w)"
    )

    return re.sub(
        pattern,
        lambda match: COMPANY_NAMES[
            lookup[match.group().lower()]
        ],
        question,
        flags=re.IGNORECASE,
    )
