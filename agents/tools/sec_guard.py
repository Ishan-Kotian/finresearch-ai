from datetime import date
from urllib.parse import urlparse


def to_dictionary(value):

    if hasattr(value, "model_dump"):

        return value.model_dump(mode="json")

    if isinstance(value, dict):

        return value

    raise TypeError("Unsupported evidence object")


def is_sec_url(url):

    if not isinstance(url, str):

        return False

    try:

        parsed = urlparse(url)

        return (

            parsed.scheme == "https"

            and parsed.hostname in {
                "www.sec.gov",
                "sec.gov",
            }

            and parsed.username is None

            and parsed.password is None

            and parsed.path.startswith("/Archives/")

        )

    except ValueError:

        return False


def validate_sec_evidence(
    sources,
    claims,
    tickers,
    as_of,
    start_date=None,
):

    allowed = set(tickers)

    registry = {}

    violations = {

        "cutoff": 0,

        "scope": 0,

        "citation": 0,
    }

    warnings = []

    for source in sources:

        item = to_dictionary(source)

        evidence_id = item.get("evidence_id")

        if not evidence_id or evidence_id in registry:

            violations["citation"] += 1

            warnings.append(
                "Missing or duplicate evidence identifier"
            )

            continue

        registry[evidence_id] = item

        try:

            filing_date = date.fromisoformat(
                str(item["filing_date"])
            )

        except (KeyError, TypeError, ValueError):

            violations["cutoff"] += 1

            warnings.append(
                f"Invalid filing date: {evidence_id}"
            )

            continue

        if filing_date > as_of:

            violations["cutoff"] += 1

            warnings.append(
                f"Future disclosure: {evidence_id}"
            )

        if start_date and filing_date < start_date:

            violations["cutoff"] += 1

            warnings.append(
                f"Disclosure outside date range: {evidence_id}"
            )

        if item.get("ticker") not in allowed:

            violations["scope"] += 1

            warnings.append(
                f"Unauthorized company: {evidence_id}"
            )

        if item.get("form") not in {"10-K", "10-Q"}:

            violations["citation"] += 1

            warnings.append(
                f"Unsupported filing type: {evidence_id}"
            )

        if not is_sec_url(item.get("source_url")):

            violations["citation"] += 1

            warnings.append(
                f"Invalid SEC source URL: {evidence_id}"
            )

    for claim in claims:

        item = to_dictionary(claim)

        evidence_ids = item.get("evidence_ids", [])

        if (

            not isinstance(evidence_ids, list)

            or not evidence_ids

            or any(
                not isinstance(value, str)
                or value not in registry
                for value in evidence_ids
            )
        ):

            violations["citation"] += 1

            warnings.append(
                "Claim contains missing or invalid citations"
            )

    return {

        "valid": sum(violations.values()) == 0,

        "violations": violations,

        "warnings": warnings,
    }
