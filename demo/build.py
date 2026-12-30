"""Collect the public demo into folders that can be uploaded as they are.

    python -m demo.build
    python -m demo.build --api https://your-project.vercel.app

The first writes build/finresearch-demo for Vercel. The second also writes
build/space, a page for a free static Hugging Face Space that calls it.
"""

import argparse
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FACTS = Path("data/financial/validated_facts.parquet")
CALENDAR = Path("data/financial/fiscal_calendar.json")
# Only code the demo imports. No .env, prices, news or filing text.
PACKAGES = (
    "agents", "competitor", "config", "demo", "financial", "market", "news",
    "rag", "research", "risk", "segments", "verification",
)
API_LINE = 'const API = "";'
VERCEL = {
    "$schema": "https://openapi.vercel.sh/vercel.json",
    "functions": {"app.py": {"maxDuration": 60}},
}
SPACE_README = """---
title: FinResearch AI
colorFrom: green
colorTo: gray
sdk: static
pinned: false
short_description: Company financials with a link to every SEC filing
---

Ask about the financials of Apple, AMD, Alphabet, Microsoft or NVIDIA. The
page calls a Python API on Vercel. The code is at
https://github.com/Ishan-Kotian/finresearch-ai
"""


def fresh(folder):
    # Keep .vercel, which links the folder to the project between builds.
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.name == ".vercel":
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()
    return folder


def build_vercel(output, root=ROOT):
    for path in (FACTS, CALENDAR):
        if not (root / path).exists():
            raise SystemExit(
                f"{path} is missing. Run pipelines.prepare, "
                "financial.registry_audit and financial.build_periods first."
            )
    folder = fresh(output / "finresearch-demo")
    for name in PACKAGES:
        for source in sorted((ROOT / name).rglob("*.py")):
            target = folder / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    shutil.copyfile(ROOT / "demo/index.html", folder / "demo/index.html")
    shutil.copyfile(
        ROOT / "demo/requirements.txt", folder / "requirements.txt"
    )
    for path in (FACTS, CALENDAR):
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    (folder / "app.py").write_text("from demo.server import app  # noqa: F401\n")
    (folder / ".python-version").write_text("3.12\n")
    (folder / "vercel.json").write_text(json.dumps(VERCEL, indent=2) + "\n")
    return folder


def build_space(output, api):
    api = api.rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+", api):
        raise SystemExit("Give the full address, like https://name.vercel.app")
    page = (ROOT / "demo/index.html").read_text(encoding="utf-8")
    if page.count(API_LINE) != 1:
        raise SystemExit("demo/index.html no longer has its API line")
    folder = fresh(output / "space")
    (folder / "index.html").write_text(
        page.replace(API_LINE, f'const API = "{api}";'), encoding="utf-8"
    )
    (folder / "README.md").write_text(SPACE_README, encoding="utf-8")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m demo.build")
    parser.add_argument("--api", help="address of the Vercel project")
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args(argv)
    print("Vercel folder:", build_vercel(args.output))
    if args.api:
        print("Hugging Face folder:", build_space(args.output, args.api))


if __name__ == "__main__":
    main()
