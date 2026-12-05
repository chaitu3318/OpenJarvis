"""``jarvis profile``: separate users on one install (fork: Profiles)."""

from __future__ import annotations

import shlex
import subprocess
import sys

import click

from openjarvis import profiles


@click.group()
def profile() -> None:
    """Manage profiles: separate memory, config and history per user."""


@profile.command("list")
def list_cmd() -> None:
    """List profiles."""
    items = profiles.list_profiles()
    current = profiles.active_profile() or "(shared root)"
    click.echo(f"Active: {current}")
    if not items:
        click.echo("No profiles yet. Create one with `jarvis profile create NAME`.")
        return
    for item in items:
        mark = "*" if item["active"] else " "
        click.echo(f"{mark} {item['name']}  {item['path']}")


@profile.command("create")
@click.argument("name")
@click.option("--display-name", default="", help="The person's name, for USER.md.")
@click.option(
    "--blank",
    is_flag=True,
    help="Start without copying the shared config.toml.",
)
@click.option(
    "--share-credentials",
    is_flag=True,
    help="Copy the shared credentials.toml (API keys) into the profile.",
)
def create_cmd(name: str, display_name: str, blank: bool, share_credentials: bool):
    """Create a profile."""
    try:
        path = profiles.create_profile(
            name,
            display_name=display_name,
            copy_config=not blank,
            copy_credentials=share_credentials,
        )
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Created profile {path.name!r} at {path}")
    click.echo(f"Use it with: jarvis profile run {path.name} -- chat")


@profile.command("remove")
@click.argument("name")
@click.option("--yes", is_flag=True, help="Don't ask for confirmation.")
def remove_cmd(name: str, yes: bool) -> None:
    """Delete a profile and ALL of its data."""
    try:
        path = profiles.profile_dir(name)
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    if not yes:
        click.confirm(
            f"Delete profile {path.name!r} and everything in {path}?", abort=True
        )
    try:
        profiles.remove_profile(name)
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Removed profile {path.name!r}")


@profile.command("path")
@click.argument("name", required=False)
def path_cmd(name: str | None) -> None:
    """Print a profile's directory (or the active home)."""
    from openjarvis.core.paths import get_config_dir

    try:
        click.echo(profiles.profile_dir(name) if name else get_config_dir())
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc


@profile.command("env")
@click.argument("name")
def env_cmd(name: str) -> None:
    """Print a shell line that switches this shell to a profile."""
    try:
        env = profiles.profile_env(name)
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    value = shlex.quote(env[profiles.PROFILE_ENV])
    click.echo(f"export {profiles.PROFILE_ENV}={value}")


@profile.command(
    "run",
    context_settings={"ignore_unknown_options": True, "allow_interspersed_args": False},
)
@click.argument("name")
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def run_cmd(name: str, args: tuple[str, ...]) -> None:
    """Run a jarvis command as a profile: jarvis profile run NAME -- chat"""
    try:
        env = profiles.profile_env(name)
    except profiles.ProfileError as exc:
        raise click.ClickException(str(exc)) from exc
    argv = list(args)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise click.UsageError("Give a jarvis command, e.g. `-- chat`.")
    cmd = [sys.executable, "-m", "openjarvis.cli", *argv]
    sys.exit(subprocess.call(cmd, env=env))


__all__ = ["profile"]
