import pandas as pd

from financial.calculations import to_decimal

from financial.metric_registry import get_metric

from financial.metric_schemas import MetricPeriodType


REQUIRED_FIELDS = {

    "ticker",
    "metric",
    "xbrl_concept",
    "value",
    "unit",
    "start_date",
    "end_date",
    "filed_date",
    "accession",
    "source_url",
}


def validate_fact(record):

    errors = []

    missing = REQUIRED_FIELDS - set(record)

    if missing:

        return [
            f"Missing field: {field}"
            for field in sorted(missing)
        ]

    try:

        definition = get_metric(record["metric"])

    except (ValueError, TypeError):

        return ["Unknown financial metric"]

    if record["xbrl_concept"] not in definition.concepts:

        errors.append("XBRL concept mismatch")

    if record["unit"] != definition.unit:

        errors.append("Reporting unit mismatch")

    try:

        value = to_decimal(record["value"])

        if definition.nonnegative and value < 0:

            errors.append("Unexpected negative value")

    except ValueError:

        errors.append("Invalid financial value")

    start = pd.to_datetime(
        record["start_date"],
        errors="coerce",
    )

    end = pd.to_datetime(
        record["end_date"],
        errors="coerce",
    )

    filed = pd.to_datetime(
        record["filed_date"],
        errors="coerce",
    )

    if pd.isna(end):

        errors.append("Missing reporting end date")

    if pd.isna(filed):

        errors.append("Missing filing date")

    if definition.period_type == MetricPeriodType.DURATION:

        if pd.isna(start):

            errors.append("Duration metric missing start date")

        elif not pd.isna(end) and start > end:

            errors.append("Invalid reporting date range")

    elif not pd.isna(start):

        errors.append("Instant metric has a start date")

    if (
        not pd.isna(end)
        and not pd.isna(filed)
        and filed < end
    ):

        errors.append("Filing precedes reporting period end")

    for field in ["ticker", "accession", "source_url"]:

        value = record[field]

        if not isinstance(value, str) or not value.strip():

            errors.append(f"Missing {field}")

    return errors


def validate_dataframe(df):

    missing = REQUIRED_FIELDS - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    accepted = []

    rejected = []

    for index, record in enumerate(
        df.to_dict("records")
    ):

        errors = validate_fact(record)

        if errors:

            rejected.append({
                "row_index": index,
                **record,
                "validation_errors": errors,
            })

        else:

            accepted.append(record)

    valid_df = pd.DataFrame(
        accepted,
        columns=df.columns,
    )

    rejected_df = pd.DataFrame(
        rejected,
        columns=[
            "row_index",
            *df.columns,
            "validation_errors",
        ],
    )

    return valid_df, rejected_df
