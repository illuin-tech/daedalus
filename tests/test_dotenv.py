"""`.env` values are read the way python-dotenv reads them: a quote or an inline comment
must never end up inside an API key (it did, and every call came back 401)."""

from __future__ import annotations

import pytest

from daedalus.core.env import load_dotenv


@pytest.mark.parametrize(
    "line,expected",
    [
        ("K=plain", "plain"),
        ('K="quoted"', "quoted"),
        ("K='single'", "single"),
        ('K="quoted" # a comment', "quoted"),
        ('K="quoted"#tight', "quoted"),
        ("K=plain # a comment", "plain"),
        ("K=plain\t# tab comment", "plain"),
        ("K=has#hash", "has#hash"),  # no space before '#': part of the value
        ('K="with # inside"', "with # inside"),
        ("export K=exported", "exported"),
        ('K="unterminated', '"unterminated'),
    ],
)
def test_values(tmp_path, monkeypatch, line, expected):
    monkeypatch.delenv("K", raising=False)
    env = tmp_path / ".env"
    env.write_text(line + "\n", encoding="utf-8")
    load_dotenv(env)
    import os

    assert os.environ["K"] == expected
