"""One-command setup. The steps themselves are tested elsewhere."""

import importlib.util

import pytest

import quickstart
from demo import local_data


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Jane Doe jane@mail.com", True),
        ("Jane <jane@mail.com>", True),
        ("jane@mail.com", False),
        ("Jane Doe", False),
        ("Your Name you@example.com", False),
        ('Jane" jane@mail.com', False),
        ("Jane\nX=1 jane@mail.com", False),
    ],
)
def test_contact_needs_a_name_and_an_email(text, expected):
    assert quickstart.valid_contact(text) is expected


def test_saving_the_contact_keeps_other_settings(tmp_path):
    path = tmp_path / ".env"
    path.write_text('START_DATE=2020-01-01\nSEC_USER_AGENT="old"\n')
    quickstart.save_contact("Jane Doe jane@mail.com", path)
    assert quickstart.saved_contact(path) == "Jane Doe jane@mail.com"
    assert "START_DATE=2020-01-01" in path.read_text()
    assert path.read_text().count("SEC_USER_AGENT") == 1


def test_every_step_is_a_real_module():
    steps = (
        quickstart.WEBSITE_DATA + quickstart.FULL_DATA
        + quickstart.NEWS_DATA + quickstart.FILING_DATA
    )
    for step in steps:
        assert importlib.util.find_spec(step[0]), step[0]


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self.body = status, body
        self.ok = status == 200

    def json(self):
        return self.body


class Session:
    def __init__(self, *replies):
        self.replies = list(replies)

    def get(self, url, timeout):
        assert url.endswith("/companyfacts/CIK0000002488.json")
        return self.replies.pop(0)


def test_download_retries_then_returns(monkeypatch):
    monkeypatch.setattr(local_data.time, "sleep", lambda seconds: None)
    session = Session(Reply(503), Reply(200, {"facts": 1}))
    assert local_data.download(session, "AMD", "0000002488") == {"facts": 1}


def test_refusal_names_the_setting_to_fix(monkeypatch):
    monkeypatch.setattr(local_data.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="SEC_USER_AGENT"):
        local_data.download(Session(Reply(403)), "AMD", "0000002488")
