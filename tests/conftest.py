"""Skip tests that need the generated datasets when those are absent.

The datasets are large and not in Git, so a fresh checkout (and CI) lacks
them. Where the files exist, nothing here has any effect.
"""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

DATASETS = (
    ROOT / "data/financial/validated_facts.parquet",
    ROOT / "data/market_intelligence/validated_market_prices.parquet",
)

# Reports missing data as a status instead of raising an error.
STATUS_BASED_TESTS = {"test_real_financial_integration"}


def missing_dataset(error):
    if not isinstance(error, FileNotFoundError) or not error.filename:
        return None
    path = Path(error.filename)
    path = path if path.is_absolute() else ROOT / path
    for dataset in DATASETS:
        if path == dataset and not dataset.exists():
            return dataset
    return None


def pytest_collection_modifyitems(items):
    if all(dataset.exists() for dataset in DATASETS):
        return
    marker = pytest.mark.skip(reason="needs the local datasets")
    for item in items:
        if item.name in STATUS_BASED_TESTS:
            item.add_marker(marker)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if call.excinfo is None:
        return
    dataset = missing_dataset(call.excinfo.value)
    if dataset is not None:
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path), item.location[1], f"Skipped: needs {dataset.name}"
        )
