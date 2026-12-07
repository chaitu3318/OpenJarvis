"""Tests for Profiles (separate users on one install)."""

from __future__ import annotations

import os
import stat

import pytest
from click.testing import CliRunner

from openjarvis import profiles
from openjarvis.core import paths


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "oj"
    root.mkdir()
    monkeypatch.setenv("OPENJARVIS_HOME", str(root))
    monkeypatch.delenv("OPENJARVIS_PROFILE", raising=False)
    return root.resolve()


def test_profile_env_switches_config_dir(home, monkeypatch):
    assert paths.get_config_dir() == home
    monkeypatch.setenv("OPENJARVIS_PROFILE", "alice")
    assert paths.get_config_dir() == home / "profiles" / "alice"
    assert paths.get_base_dir() == home
    assert paths.get_config_path() == home / "profiles" / "alice" / "config.toml"


def test_config_defaults_follow_profile(home, monkeypatch):
    from openjarvis.core.config import MemoryFilesConfig

    monkeypatch.setenv("OPENJARVIS_PROFILE", "bob")
    mf = MemoryFilesConfig()
    assert mf.soul_path.startswith(str(home / "profiles" / "bob"))


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "-x", "x" * 33, "a b"])
def test_invalid_names_rejected(home, bad, monkeypatch):
    with pytest.raises(profiles.ProfileError):
        profiles.profile_dir(bad)
    monkeypatch.setenv("OPENJARVIS_PROFILE", "../escape")
    with pytest.raises(profiles.ProfileError):
        paths.get_config_dir()


def test_names_are_lowercased(home):
    assert profiles.profile_dir("Alice").name == "alice"


def test_create_copies_config_soul_but_not_credentials(home):
    (home / "config.toml").write_text(
        f'[memory]\ndb_path = "{home}/memory.db"\n', encoding="utf-8"
    )
    (home / "SOUL.md").write_text("I am Jarvis.", encoding="utf-8")
    (home / "credentials.toml").write_text('[x]\nK = "secret"\n', encoding="utf-8")
    (home / "MEMORY.md").write_text("shared memory", encoding="utf-8")

    path = profiles.create_profile("alice", display_name="Alice")
    assert path == home / "profiles" / "alice"
    config = (path / "config.toml").read_text()
    assert f'"{path}/memory.db"' in config  # pointed at the profile
    assert (path / "SOUL.md").read_text() == "I am Jarvis."
    assert "Alice" in (path / "USER.md").read_text()
    assert (path / "MEMORY.md").read_text() == "# Memory\n"
    assert not (path / "credentials.toml").exists()

    with pytest.raises(profiles.ProfileError):
        profiles.create_profile("alice")


def test_create_blank_and_shared_credentials(home):
    (home / "config.toml").write_text("x = 1\n")
    (home / "credentials.toml").write_text('[x]\nK = "secret"\n')
    path = profiles.create_profile("bob", copy_config=False, copy_credentials=True)
    assert not (path / "config.toml").exists()
    creds = path / "credentials.toml"
    assert creds.exists()
    if os.name == "posix":
        assert stat.S_IMODE(creds.stat().st_mode) == 0o600


def test_list_and_remove(home, monkeypatch):
    assert profiles.list_profiles() == []
    profiles.create_profile("alice")
    profiles.create_profile("bob")
    monkeypatch.setenv("OPENJARVIS_PROFILE", "bob")
    items = profiles.list_profiles()
    assert [i["name"] for i in items] == ["alice", "bob"]
    assert [i["active"] for i in items] == [False, True]
    with pytest.raises(profiles.ProfileError, match="using"):
        profiles.remove_profile("bob")
    profiles.remove_profile("alice")
    assert not (home / "profiles" / "alice").exists()
    with pytest.raises(profiles.ProfileError):
        profiles.remove_profile("alice")


def test_profile_env_requires_existing(home):
    with pytest.raises(profiles.ProfileError, match="create"):
        profiles.profile_env("ghost")
    profiles.create_profile("carol")
    assert profiles.profile_env("carol")["OPENJARVIS_PROFILE"] == "carol"


def test_data_is_isolated_between_profiles(home, monkeypatch):
    from openjarvis.travel.pricewatch import PriceWatchStore, default_db_path

    monkeypatch.delenv("OPENJARVIS_PRICEWATCH_DB", raising=False)
    profiles.create_profile("alice")
    profiles.create_profile("bob")
    monkeypatch.setenv("OPENJARVIS_PROFILE", "alice")
    a = PriceWatchStore(default_db_path())
    a.add("product", "alice item", {"url": "https://shop.example/a"})
    monkeypatch.setenv("OPENJARVIS_PROFILE", "bob")
    b = PriceWatchStore(default_db_path())
    assert b.list() == []
    assert a.db_path != b.db_path
    a.close()
    b.close()


def test_cli(home, monkeypatch):
    from openjarvis.cli.profile_cmd import profile

    runner = CliRunner()
    res = runner.invoke(profile, ["create", "dana", "--display-name", "Dana"])
    assert res.exit_code == 0, res.output
    assert "jarvis profile run dana" in res.output

    res = runner.invoke(profile, ["list"])
    assert "dana" in res.output and "shared root" in res.output

    res = runner.invoke(profile, ["env", "dana"])
    assert res.output.strip() == "export OPENJARVIS_PROFILE=dana"

    res = runner.invoke(profile, ["path", "dana"])
    assert res.output.strip() == str(home / "profiles" / "dana")

    res = runner.invoke(profile, ["create", "Bad Name"])
    assert res.exit_code != 0 and "Invalid profile name" in res.output

    calls = {}

    def fake_call(cmd, env):
        calls["cmd"], calls["env"] = cmd, env
        return 0

    monkeypatch.setattr("openjarvis.cli.profile_cmd.subprocess.call", fake_call)
    res = runner.invoke(profile, ["run", "dana", "--", "memory", "stats"])
    assert res.exit_code == 0, res.output
    assert calls["cmd"][-2:] == ["memory", "stats"]
    assert calls["env"]["OPENJARVIS_PROFILE"] == "dana"

    res = runner.invoke(profile, ["remove", "dana"], input="n\n")
    assert res.exit_code != 0
    assert (home / "profiles" / "dana").exists()
    res = runner.invoke(profile, ["remove", "dana", "--yes"])
    assert res.exit_code == 0
    assert not (home / "profiles" / "dana").exists()


def test_profile_registered_on_main_cli():
    from openjarvis.cli import cli

    assert "profile" in cli.commands
