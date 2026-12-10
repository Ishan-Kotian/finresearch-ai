import hashlib
import re

from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation

from bs4 import BeautifulSoup

from segments.schemas import DimensionalFact
from segments.settings import METRIC_CONCEPTS


def local_name(value):
    return str(value).split(":")[-1]


def tags_named(root, name):

    return root.find_all(
        lambda tag:
        tag.name
        and local_name(tag.name).lower() == name.lower()
    )


def first_named(root, name):

    matches = tags_named(root, name)

    return matches[0] if matches else None


def parse_number(tag):

    if str(tag.get("xsi:nil", "")).lower() in {
        "true", "1"
    }:
        raise ValueError("Nil fact")

    text = tag.get_text("", strip=True)

    text = text.replace("\u00a0", "").replace(" ", "")

    fmt = local_name(
        tag.get("format", "")
    ).lower()

    if fmt in {
        "num-dot-decimal",
        "numdotdecimal",
    }:

        if not re.fullmatch(
            r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
            r"(?:\.[0-9]+)?",
            text,
        ):
            raise ValueError("Invalid dot-decimal value")

        text = text.replace(",", "")

    elif fmt in {
        "num-comma-decimal",
        "numcommadecimal",
    }:

        if not re.fullmatch(
            r"(?:[0-9]+|[0-9]{1,3}(?:\.[0-9]{3})+)"
            r"(?:,[0-9]+)?",
            text,
        ):
            raise ValueError("Invalid comma-decimal value")

        text = text.replace(".", "").replace(",", ".")

    elif fmt in {
        "fixed-zero",
        "zerodash",
    }:

        if text not in {"-", "—", "–", "0"}:
            raise ValueError("Unexpected zero representation")

        text = "0"

    elif fmt == "":

        if not re.fullmatch(
            r"[0-9]+(?:\.[0-9]+)?",
            text,
        ):
            raise ValueError("Unsupported numeric text")

    else:
        raise ValueError("Unsupported transformation")

    try:

        value = Decimal(text)

        scale = int(tag.get("scale", "0"))

        if not -12 <= scale <= 12:
            raise ValueError("Unsupported scale")

        value = value.scaleb(scale)

        sign = tag.get("sign", "")

        if sign == "-":
            value = -value

        elif sign not in {"", "+"}:
            raise ValueError("Invalid sign")

        if not value.is_finite():
            raise ValueError("Nonfinite value")

        return value

    except InvalidOperation as error:

        raise ValueError("Invalid numeric fact") from error


def parse_contexts(soup):

    contexts = {}

    invalid = set()

    for tag in tags_named(soup, "context"):

        context_id = tag.get("id")

        if not context_id:
            continue

        if context_id in contexts or context_id in invalid:

            contexts.pop(context_id, None)

            invalid.add(context_id)

            continue

        try:

            if tags_named(tag, "typedmember"):
                raise ValueError("Typed dimension unsupported")

            dimensions = {}

            for member in tags_named(tag, "explicitmember"):

                axis = member.get("dimension")

                value = member.get_text(strip=True)

                if not axis or not value or axis in dimensions:
                    raise ValueError("Invalid dimension")

                dimensions[axis] = value

            identifier = first_named(tag, "identifier")

            if identifier is None:
                raise ValueError("Missing entity identifier")

            entity = identifier.get_text(strip=True)

            instant = first_named(tag, "instant")

            start = first_named(tag, "startdate")

            end = first_named(tag, "enddate")

            if instant is not None:

                if start is not None or end is not None:
                    raise ValueError("Ambiguous period")

                start_date = None

                end_date = date.fromisoformat(
                    instant.get_text(strip=True)
                )

            else:

                if start is None or end is None:
                    raise ValueError("Incomplete period")

                start_date = date.fromisoformat(
                    start.get_text(strip=True)
                )

                end_date = date.fromisoformat(
                    end.get_text(strip=True)
                )

                if start_date > end_date:
                    raise ValueError("Invalid period")

            contexts[context_id] = {
                "entity": entity,
                "dimensions": dimensions,
                "start_date": start_date,
                "end_date": end_date,
            }

        except ValueError:

            invalid.add(context_id)

    return contexts


def parse_usd_units(soup):

    valid = set()

    seen = set()

    for unit in tags_named(soup, "unit"):

        unit_id = unit.get("id")

        if not unit_id:
            continue

        if unit_id in seen:

            valid.discard(unit_id)

            continue

        seen.add(unit_id)

        measures = tags_named(unit, "measure")

        if tags_named(unit, "divide"):
            continue

        if (
            len(measures) == 1
            and measures[0].get_text(strip=True)
            == "iso4217:USD"
        ):

            valid.add(unit_id)

    return valid


def parse_filing(
    content,
    *,
    ticker,
    cik,
    accession,
    form,
    filing_date,
    source_url,
):

    soup = BeautifulSoup(content, "lxml")

    document_hash = hashlib.sha256(
        content
    ).hexdigest()

    contexts = parse_contexts(soup)

    usd_units = parse_usd_units(soup)

    facts = []

    audit = Counter()

    for index, tag in enumerate(
        soup.find_all("ix:nonfraction")
    ):

        audit["numeric_facts_seen"] += 1

        concept = tag.get("name", "")

        if not concept.startswith("us-gaap:"):

            audit["unsupported_concept_namespace"] += 1

            continue

        metric = METRIC_CONCEPTS.get(
            local_name(concept)
        )

        if metric is None:

            audit["unsupported_metric"] += 1

            continue

        context_id = tag.get("contextref")

        context = contexts.get(context_id)

        if context is None:

            audit["invalid_context"] += 1

            continue

        if tag.get("unitref") not in usd_units:

            audit["unsupported_unit"] += 1

            continue

        try:

            if int(context["entity"]) != int(cik):

                audit["entity_mismatch"] += 1

                continue

            value = parse_number(tag)

            fact = DimensionalFact(
                ticker=ticker,
                accession=accession,
                form=form,
                filing_date=filing_date,
                source_url=source_url,
                document_sha256=document_hash,
                fact_id=f"{accession}:{index}",
                context_id=context_id,
                concept=concept,
                metric=metric,
                dimensions=context["dimensions"],
                start_date=context["start_date"],
                end_date=context["end_date"],
                value=value,
                decimals=tag.get("decimals"),
            )

            facts.append(fact)

            audit["accepted_facts"] += 1

            if fact.dimensions:
                audit["dimensional_facts"] += 1
            else:
                audit["consolidated_facts"] += 1

        except (ValueError, TypeError, ArithmeticError):

            audit["invalid_or_unsupported_fact"] += 1

    return facts, dict(audit)
