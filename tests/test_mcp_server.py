import asyncio
import json
import os
import sys
from datetime import date
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from synthetic_research_data import AS_OF, SyntheticCoverage, build_team
from test_supervisor import FakeSEC, news_records

from agents.graphs.supervisor import ResearchSupervisor
from agents.schemas import AgentName
from agents.supervisor_planner import SupervisorPlanner
from mcp_server.__main__ import client_config
from mcp_server.server import create_server


TODAY = date(2026, 12, 30)


@pytest.fixture(scope="module")
def supervisor(tmp_path_factory):
    team = build_team(
        tmp_path_factory.mktemp("d"), {"SEC 8-K": news_records}
    )
    team.agents[AgentName.SEC_RESEARCH] = FakeSEC("partial")
    return ResearchSupervisor(
        planner=SupervisorPlanner(coverage=SyntheticCoverage()), team=team
    )


@pytest.fixture
def server(supervisor, monkeypatch):
    monkeypatch.setattr("mcp_server.server.current_date", lambda: TODAY)
    return create_server(lambda: supervisor)


def call(server, tool, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def facts(result):
    assert not result.is_error, result.content
    return result.structured_content


def error(result):
    assert result.is_error
    return result.content[0].text


def test_tools_are_read_only_and_described(server):
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(run())
    assert {tool.name for tool in tools} == {
        "research_question", "company_financials", "share_price_performance",
        "risk_indicators", "search_filings", "company_news", "data_coverage",
    }
    for tool in tools:
        assert tool.description
        assert tool.annotations.read_only_hint is True


def test_financials_are_cited(server):
    data = facts(call(server, "company_financials", company="AMD",
                      as_of=str(AS_OF)))
    text = " ".join(item["text"] for item in data["facts"])
    assert "AMD gross margin: 60.0%" in text
    assert "revenue grew 25.0%" in text
    ids = {source["id"] for source in data["sources"]}
    assert all(set(item["source_ids"]) <= ids for item in data["facts"])


def test_cutoff_limits_the_year(server):
    data = facts(call(server, "company_financials", company="AMD",
                      as_of="2025-06-30"))
    assert "2024-12-31" in data["facts"][0]["text"]
    assert all(s["published"] <= "2025-06-30" for s in data["sources"])


@pytest.mark.parametrize(
    "tool,arguments,message",
    [
        ("company_financials", {"company": "AMD", "fiscal_year": 2019},
         "Available: 2023, 2024, 2025"),
        ("company_financials", {"company": "AMD", "as_of": "2027-01-01"},
         "future"),
        ("share_price_performance",
         {"companies": ["AMD"], "start": "2026-12-01"}, "2026-03-20"),
        ("company_news", {"company": "AMD", "start": "2026-05-01",
                          "as_of": "2026-01-01"}, "after the cutoff"),
        ("company_financials", {"company": "TSLA"}, "NVDA"),
    ],
)
def test_mistakes_get_a_useful_message(server, tool, arguments, message):
    assert message in error(call(server, tool, **arguments))


def test_prices(server):
    data = facts(
        call(server, "share_price_performance", companies=["AMD", "NVDA"])
    )
    assert len(data["facts"]) == 2
    assert "to 2026-03-20" in data["facts"][0]["text"]


def test_risk_and_news(server):
    risk = facts(call(server, "risk_indicators", company="NVDA",
                      as_of=str(AS_OF)))
    assert "NVDA operating margin: 30.0%, rated low" in str(risk["facts"])
    news = facts(call(server, "company_news", company="AMD",
                      as_of=str(AS_OF)))
    assert len(news["facts"]) == 1


def test_filings(server, monkeypatch):
    data = facts(call(server, "search_filings", company="AMD",
                      topic="supply chain", as_of=str(AS_OF)))
    assert data["facts"][0]["text"] == "AMD relies on outside manufacturers."


def test_empty_result_says_so(server):
    data = facts(call(server, "company_news", company="AMD",
                      start="2025-01-01", as_of="2025-02-01"))
    assert data["facts"] == []
    assert data["notes"][0] == "No evidence was found."


def test_research_question(server):
    answer = facts(call(server, "research_question",
                        question="Compare AMD and NVDA gross margin",
                        as_of=str(AS_OF)))
    assert answer["status"] == "complete"
    assert "| Gross margin | 60.0%" in answer["report"]

    refused = facts(call(server, "research_question",
                         question="Should I buy AMD?"))
    assert refused["status"] == "clarification_required"
    assert refused["report"] == ""


def test_coverage(server):
    data = facts(call(server, "data_coverage"))
    amd = next(c for c in data["companies"] if c["company"] == "AMD")
    assert amd["fiscal_years"]["2025"] == "2025-12-31"
    assert amd["latest_price"] == "2026-03-20"


def test_starts_the_way_claude_starts_it(tmp_path):
    """A real process, from another folder, over standard input and output."""
    settings = client_config()["mcpServers"]["finresearch"]
    assert settings["command"] == sys.executable

    async def run():
        parameters = StdioServerParameters(
            command=settings["command"],
            args=settings["args"],
            env={**os.environ, **settings["env"]},
            cwd=str(tmp_path),
        )
        async with Client(parameters) as client:
            tools = await client.list_tools()
            answer = await client.call_tool(
                "research_question", {"question": "Should I buy AMD?"}
            )
            return tools.tools, answer

    tools, answer = asyncio.run(run())
    assert len(tools) == 7
    assert "clarification_required" in json.dumps(answer.structured_content)


def test_no_project_folder_hides_the_mcp_package():
    # The virtual environment may sit inside the project, so check for a
    # clashing name instead of where the package was loaded from.
    root = Path(__file__).resolve().parents[1]
    assert not (root / "mcp").exists()
    assert not (root / "mcp.py").exists()
