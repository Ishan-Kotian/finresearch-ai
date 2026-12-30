"""Set up FinResearch AI and open it in your browser.

    python3 quickstart.py            the website, with SEC figures only
    python3 quickstart.py --full     all specialists except filing text
    python3 quickstart.py --filings  everything (also needs Ollama)

Uses only the standard library, so it runs before anything is installed.
Running it again skips the steps that are already done.
"""

import argparse
import os
import re
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
FACTS = ROOT / "data/financial/validated_facts.parquet"
PRICES = ROOT / "data/market_intelligence/validated_market_prices.parquet"
INDEX = ROOT / "data/vectorstore"
TICKERS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMD"]

PERIODS = [["financial.registry_audit"], ["financial.build_periods"]]
WEBSITE_DATA = [["demo.local_data"], *PERIODS]
FULL_DATA = [
    ["pipelines.ingest"],
    ["pipelines.prepare"],
    *PERIODS,
    ["market.build_market_data"],
]
NEWS_DATA = [
    ["news.ingest", "--start-date", "2024-01-01",
     "--end-date", date.today().isoformat()],
    ["news.corporate.registry", "--tickers", *TICKERS],
    ["news.corporate.ingest", "--tickers", *TICKERS],
]
FILING_DATA = [
    ["rag.build_corpus"], ["rag.adaptive_chunker"], ["rag.build_index"],
]


def say(text):
    print(f"\n==> {text}", flush=True)


def venv_python(root=ROOT):
    folder = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return root / ".venv" / folder


def run(*command, optional=False):
    result = subprocess.run([str(part) for part in command], cwd=ROOT)
    if result.returncode == 0:
        return
    if optional:
        print("That step failed. Carrying on without it.")
        return
    raise SystemExit(
        "\nThe step above failed. Fix the problem it names, "
        "then run quickstart.py again. Finished downloads are reused."
    )


def valid_contact(text):
    word = r"[^\s@\"<>]+"
    pattern = rf"[^\"\n]*[^\s\"]\s+<?{word}@{word}\.{word}>?"
    return bool(re.fullmatch(pattern, text)) and "example.com" not in text


def saved_contact(path=ENV_FILE):
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("SEC_USER_AGENT="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def save_contact(contact, path=ENV_FILE):
    """Set one line of .env and leave the rest alone."""
    lines = (
        path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    )
    lines = [
        line for line in lines
        if not line.strip().startswith("SEC_USER_AGENT=")
    ]
    lines.insert(0, f'SEC_USER_AGENT="{contact}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_contact(given):
    contact = given or saved_contact()
    if not valid_contact(contact) and not given and sys.stdin.isatty():
        print(
            "\nThe SEC asks every program to say who is downloading. Your "
            "name and email\nare saved in .env on this computer and sent only "
            "to the SEC and the news feeds."
        )
        contact = f"{input('Name:  ').strip()} {input('Email: ').strip()}"
    if not valid_contact(contact):
        raise SystemExit(
            'Give your name and email: --contact "Jane Doe jane@mail.com"'
        )
    if contact != saved_contact():
        save_contact(contact)


def open_when_ready(address, health):
    for _ in range(120):
        try:
            urllib.request.urlopen(health, timeout=2)
        except OSError:
            threading.Event().wait(1)
        else:
            print(f"\nReady: {address}   (Ctrl+C stops it)\n", flush=True)
            webbrowser.open(address)
            return


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--filings", action="store_true")
    parser.add_argument("--contact", help="your name and email, for the SEC")
    parser.add_argument(
        "--refresh", action="store_true", help="download the data again"
    )
    parser.add_argument(
        "--no-start", action="store_true", help="set up only"
    )
    parser.add_argument("--port", type=int)
    args = parser.parse_args(argv)
    full = args.full or args.filings

    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or newer is needed: python.org/downloads")

    get_contact(args.contact)

    python = venv_python()
    if not python.exists():
        say("Creating a private Python environment in .venv")
        run(sys.executable, "-m", "venv", ROOT / ".venv")
    say("Installing libraries" + (" (several GB)" if full else ""))
    files = (
        ["requirements.txt", "requirements-agents.txt"]
        if full
        else ["demo/requirements.txt", "demo/requirements-local.txt"]
    )
    run(python, "-m", "pip", "install", "-q", "--disable-pip-version-check",
        *(part for name in files for part in ("-r", name)))

    steps = []
    if args.refresh or not (PRICES if full else FACTS).exists():
        steps += [(step, False) for step in (FULL_DATA if full else WEBSITE_DATA)]
        if full:
            steps += [(step, True) for step in NEWS_DATA]
    if args.filings and (args.refresh or not INDEX.exists()
                         or not any(INDEX.iterdir())):
        steps += [(step, False) for step in FILING_DATA]
    for step, optional in steps:
        say(" ".join(step))
        run(python, "-m", *step, optional=optional)

    if full:
        port = args.port or 8501
        command = [python, "-m", "streamlit", "run", "apps/research_page.py",
                   "--server.address", "127.0.0.1", "--server.port", port,
                   "--server.headless", "true",
                   "--browser.gatherUsageStats", "false"]
        health = "_stcore/health"
    else:
        port = args.port or 8000
        command = [python, "-m", "uvicorn", "demo.server:app",
                   "--host", "127.0.0.1", "--port", port,
                   "--log-level", "warning"]
        health = "api/health"
    if args.no_start:
        say("Set up. Start it with: python3 quickstart.py"
            + (" --full" if full else ""))
        return
    say("Starting")
    address = f"http://127.0.0.1:{port}"
    threading.Thread(
        target=open_when_ready, args=(address, f"{address}/{health}"),
        daemon=True,
    ).start()
    try:
        run(*command)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
