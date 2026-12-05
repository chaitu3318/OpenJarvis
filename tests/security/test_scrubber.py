"""Tests for the fork's Scrubber (PII removal on skill export)."""

from __future__ import annotations

import zipfile

import pytest
from click.testing import CliRunner

from openjarvis.security.scrubber import PIIFound, export_skill_dir, scrub


@pytest.mark.parametrize(
    "text,label,expected",
    [
        ("mail jane.doe@example.com now", "email", "mail [REDACTED_EMAIL] now"),
        ("call (415) 555-0134", "phone", "call [REDACTED_PHONE]"),
        ("call +14155550134", "phone", "call [REDACTED_PHONE]"),
        ("ssn 123-45-6789", "ssn", "ssn [REDACTED_SSN]"),
        ("card 4111 1111 1111 1111", "credit_card", "card [REDACTED_CREDIT_CARD]"),
        (
            r"open C:\Users\chaitu\notes.txt",
            "windows_user_path",
            r"open C:\Users\[REDACTED_USER]\notes.txt",
        ),
        ("cd /home/chaitu/proj", "unix_home_path", "cd /home/[REDACTED_USER]/proj"),
        ("cd /Users/chaitu/proj", "unix_home_path", "cd /Users/[REDACTED_USER]/proj"),
        (
            "key sk-ant-abcdefghijklmnopqrstuv",
            "api_token",
            "key [REDACTED_API_TOKEN]",
        ),
        ("ghp_" + "a" * 36, "api_token", "[REDACTED_API_TOKEN]"),
        ("AKIAABCDEFGHIJKLMNOP", "api_token", "[REDACTED_API_TOKEN]"),
        (
            "Authorization: Bearer abcdefghijklmnop1234",
            "bearer_token",
            "Authorization: Bearer [REDACTED_TOKEN]",
        ),
        (
            'password = "hunter2hunter2"',
            "secret_assignment",
            'password = "[REDACTED_SECRET]"',
        ),
        (
            "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
            "private_key",
            "[REDACTED_PRIVATE_KEY]",
        ),
    ],
)
def test_scrub_patterns(text, label, expected):
    result = scrub(text)
    assert result.text == expected
    assert label in result.findings
    assert not result.clean


@pytest.mark.parametrize(
    "text",
    [
        "Use lookup_airport -> search_flights -> get_weather",
        "order 1234 5678 9012 3456",  # fails Luhn: not a card
        "version 1.2.3 released 2026-12-05",
        "see /home/[REDACTED_USER]/x",  # already scrubbed stays stable
    ],
)
def test_scrub_leaves_ordinary_text(text):
    result = scrub(text)
    assert result.clean and result.text == text


def _skill(tmp_path):
    d = tmp_path / "skills" / "trip-planner"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: trip-planner\n---\nEmail results to jane@example.com.\n",
        encoding="utf-8",
    )
    (d / "skill.toml").write_text('name = "trip-planner"\n', encoding="utf-8")
    (d / "scripts").mkdir()
    (d / "scripts" / "run.sh").write_text("cd /home/jane/trips\n", encoding="utf-8")
    (d / "logo.png").write_bytes(b"\x89PNG\x00\x01")
    (d / ".env").write_text("TOKEN=ghp_" + "b" * 36, encoding="utf-8")
    return d


def test_export_to_zip_redacts_and_skips(tmp_path):
    src = _skill(tmp_path)
    report = export_skill_dir(src, tmp_path / "out.zip")
    assert sorted(report.files) == ["SKILL.md", "scripts/run.sh", "skill.toml"]
    assert sorted(report.skipped) == [".env", "logo.png"]
    assert report.findings == {
        "SKILL.md": {"email": 1},
        "scripts/run.sh": {"unix_home_path": 1},
    }
    with zipfile.ZipFile(tmp_path / "out.zip") as zf:
        names = sorted(zf.namelist())
        assert names == [
            "trip-planner/SKILL.md",
            "trip-planner/scripts/run.sh",
            "trip-planner/skill.toml",
        ]
        assert "[REDACTED_EMAIL]" in zf.read("trip-planner/SKILL.md").decode()
    # The source is untouched.
    assert "jane@example.com" in (src / "SKILL.md").read_text(encoding="utf-8")


def test_export_strict_writes_nothing(tmp_path):
    src = _skill(tmp_path)
    with pytest.raises(PIIFound) as exc:
        export_skill_dir(src, tmp_path / "out.zip", strict=True)
    assert "email" in str(exc.value)
    assert not (tmp_path / "out.zip").exists()


def test_export_to_directory(tmp_path):
    src = _skill(tmp_path)
    export_skill_dir(src, tmp_path / "shared")
    assert (tmp_path / "shared" / "scripts" / "run.sh").read_text(
        encoding="utf-8"
    ) == "cd /home/[REDACTED_USER]/trips\n"


def test_cli_export(tmp_path, monkeypatch):
    from openjarvis.cli.skill_cmd import skill
    from openjarvis.skills.manager import SkillManager

    src = _skill(tmp_path)
    monkeypatch.setattr(
        SkillManager, "find_installed_paths", lambda self, name, roots=None: [src]
    )
    runner = CliRunner()
    out = tmp_path / "x.zip"
    res = runner.invoke(skill, ["export", "trip-planner", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.exists()
    res = runner.invoke(
        skill, ["export", "trip-planner", "--out", str(tmp_path / "y.zip"), "--strict"]
    )
    assert res.exit_code == 2
    assert not (tmp_path / "y.zip").exists()
    res = runner.invoke(skill, ["export", "trip-planner", "--out", str(src / "in.zip")])
    assert res.exit_code == 1


def test_cli_export_missing_skill(monkeypatch):
    from openjarvis.cli.skill_cmd import skill
    from openjarvis.skills.manager import SkillManager

    monkeypatch.setattr(
        SkillManager, "find_installed_paths", lambda self, name, roots=None: []
    )
    assert CliRunner().invoke(skill, ["export", "nope"]).exit_code == 1
