"""Ask one question and get a cited report.

    python -m agents.research "Compare AMD and NVDA margins in FY2025"
"""

import argparse
from datetime import date
from functools import partial
from pathlib import Path

from agents.graphs.supervisor import ResearchSupervisor
from agents.supervisor_schemas import SupervisorRequest, SupervisorStatus


OUTPUT_DIR = Path("data/agents/reports")


def save_response(response, directory=OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{response.request.as_of}_{response.request_id[:8]}"
    markdown = directory / f"{stem}.md"
    data = directory / f"{stem}.json"
    markdown.write_text(response.report, encoding="utf-8")
    data.write_text(
        response.model_dump_json(indent=2, exclude={"report"}),
        encoding="utf-8",
    )
    return markdown, data


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Research one question about "
        "AAPL, AMD, GOOGL, MSFT or NVDA."
    )
    parser.add_argument("question")
    parser.add_argument("--tickers", nargs="*", default=[])
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=None,
        help="use nothing published after this date (default: today)",
    )
    parser.add_argument(
        "--mode",
        choices=["fast", "deep"],
        default="fast",
        help="deep also reads SEC filings with the local model",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="add a short summary written by the local model",
    )
    args = parser.parse_args(argv)

    request = SupervisorRequest(
        question=args.question,
        tickers=args.tickers,
        as_of=args.as_of or date.today(),
        mode=args.mode,
        summarize=args.summarize,
    )
    response = ResearchSupervisor().research(request, on_event=partial(print, flush=True))
    print("\n" + response.report)

    if response.outcomes:
        markdown, data = save_response(response)
        print(f"Saved {markdown} and {data}")
    return 0 if response.status in {
        SupervisorStatus.COMPLETE, SupervisorStatus.PARTIAL,
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
