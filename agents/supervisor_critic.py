"""Decides which specialist findings may appear in the report.

These are fixed rules, not model judgments. A finding is dropped when it
has no source, cites a source that was not returned, covers a company
outside the request, relies on something published after the cutoff, or
disagrees with another specialist about the same number.
"""

import re
from collections import defaultdict
from decimal import Decimal

from agents.supervisor_schemas import RejectedFinding
from agents.supervisor_settings import CONFLICT_RELATIVE_TOLERANCE


ADVICE_WORDS = re.compile(
    r"\b(?:buy|sell|undervalued|overvalued|price target|"
    r"will (?:rise|fall|grow|increase|decrease)|"
    r"recommend\w*|should invest)\b",
    re.I,
)


def merge_evidence(outcomes):
    merged = {}
    for outcome in outcomes:
        for item in outcome.evidence:
            merged.setdefault(item.key, item)
    return merged


def check_finding(finding, evidence, tickers, as_of):
    reasons = []
    if not finding.evidence_keys:
        reasons.append("No source was given")
    if finding.ticker is not None and finding.ticker not in tickers:
        reasons.append("Covers a company outside the request")

    for key in finding.evidence_keys:
        source = evidence.get(key)
        if source is None:
            reasons.append("Cites a source that was not returned")
            continue
        if source.ticker is not None and source.ticker not in tickers:
            reasons.append("Source is about a company outside the request")
        elif (
            finding.ticker is not None
            and source.ticker is not None
            and source.ticker != finding.ticker
        ):
            reasons.append("Source is about a different company")
        if source.available_date is None:
            reasons.append("Source has no publication date")
        elif source.available_date > as_of:
            reasons.append("Source was published after the cutoff date")
    return list(dict.fromkeys(reasons))


def values_agree(first, second):
    if first == second:
        return True
    scale = max(abs(first), abs(second))
    return abs(first - second) <= scale * Decimal(
        CONFLICT_RELATIVE_TOLERANCE
    )


def review(outcomes, tickers, as_of):
    """Return (findings, evidence, rejected) with report IDs assigned."""
    evidence = merge_evidence(outcomes)
    rejected = []
    passed = []

    for outcome in outcomes:
        for finding in outcome.findings:
            reasons = check_finding(finding, evidence, tickers, as_of)
            if reasons:
                rejected.append(
                    RejectedFinding(finding=finding, reasons=reasons)
                )
            else:
                passed.append(finding)

    # Group findings that state the same number for the same period.
    groups = defaultdict(list)
    for index, finding in enumerate(passed):
        if finding.metric is None or finding.value is None:
            groups[("unique", index)].append(finding)
        else:
            groups[
                (finding.ticker, finding.metric, finding.period_end)
            ].append(finding)

    accepted = []
    for group in groups.values():
        first = group[0]
        if all(
            values_agree(first.value, other.value) for other in group[1:]
        ):
            confirmed_by = [
                agent
                for agent in dict.fromkeys(item.agent for item in group)
                if agent != first.agent
            ]
            accepted.append(
                first.model_copy(update={"confirmed_by": confirmed_by})
            )
            continue
        # Report neither side of a disagreement as fact.
        for finding in group:
            others = "; ".join(
                f"{other.agent.value}: {other.statement}"
                for other in group
                if other is not finding
            )
            rejected.append(
                RejectedFinding(
                    finding=finding,
                    reasons=[f"Conflicts with {others}"],
                )
            )

    numbered = {}
    findings = []
    for finding in accepted:
        ids = []
        for key in finding.evidence_keys:
            if key not in numbered:
                numbered[key] = f"S{len(numbered) + 1:03d}"
            ids.append(numbered[key])
        findings.append(
            finding.model_copy(
                update={
                    "finding_id": f"F{len(findings) + 1:03d}",
                    "evidence_ids": ids,
                }
            )
        )

    sources = [
        evidence[key].model_copy(update={"evidence_id": evidence_id})
        for key, evidence_id in numbered.items()
    ]
    return findings, sources, rejected


# Checks on the optional model-written summary


def numbers_in(text):
    """Numbers as written, without separators: '$1,200.50' -> '1200.50'."""
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {item.replace(",", "") for item in found}


def compares_unlike_measures(cited):
    """True if a sentence cites one measure for one company and a
    different one for another, such as gross against operating margin."""
    measures = {}
    for finding in cited:
        if finding.row and finding.ticker:
            measures.setdefault(finding.ticker, set()).add(finding.row)
    return len({frozenset(rows) for rows in measures.values()}) > 1


def check_narrative(narrative, findings):
    """Return (sentences that may be shown, problems with the others).

    A sentence must cite real findings, every number in it must appear in
    the findings it cites, and companies must be compared on the same
    measures.
    """
    known = {item.finding_id: item for item in findings}
    kept = []
    problems = []
    for position, sentence in enumerate(narrative.sentences, start=1):
        before = len(problems)
        unknown = set(sentence.finding_ids) - set(known)
        if unknown:
            problems.append(
                f"Sentence {position} cites unknown findings: "
                + ", ".join(sorted(unknown))
            )
            continue
        allowed = set()
        for finding_id in sentence.finding_ids:
            allowed |= numbers_in(known[finding_id].statement)
        extra = numbers_in(sentence.text) - allowed
        if extra:
            problems.append(
                f"Sentence {position} has numbers that are not in its "
                "sources: " + ", ".join(sorted(extra))
            )
        if compares_unlike_measures(
            [known[finding_id] for finding_id in sentence.finding_ids]
        ):
            problems.append(
                f"Sentence {position} compares different measures"
            )
        if ADVICE_WORDS.search(sentence.text):
            problems.append(
                f"Sentence {position} reads as a forecast or advice"
            )
        if len(problems) == before:
            kept.append(sentence)
    return kept, problems
