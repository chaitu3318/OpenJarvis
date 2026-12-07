"""Profiles: separate users on one OpenJarvis install (fork, see FORK_CHANGES.md).

A profile is a complete OpenJarvis home of its own at
``<root>/profiles/<name>/``: config, credentials, memory databases (Hindsight,
Compass, Pricewatch...), SOUL.md / USER.md / MEMORY.md, skills and logs.
Nothing is shared between profiles unless it is copied at creation.

Select one per process with ``OPENJARVIS_PROFILE=<name>`` (every
``get_config_dir()`` call then resolves to the profile), or with
``jarvis profile run <name> -- <command>``.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

PROFILE_ENV = "OPENJARVIS_PROFILE"
PROFILES_DIRNAME = "profiles"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# Files a new profile may inherit from the shared root.
SHARED_CONFIG = "config.toml"
SHARED_CREDENTIALS = "credentials.toml"


class ProfileError(ValueError):
    """Bad profile name, or a profile that does or does not exist."""


def validate_name(name: str) -> str:
    name = (name or "").strip().lower()
    if not NAME_RE.match(name):
        raise ProfileError(
            f"Invalid profile name {name!r}: use 1-32 lowercase letters, digits,"
            " '-' or '_', starting with a letter or digit."
        )
    return name


def _base(base: Optional[Path] = None) -> Path:
    if base is not None:
        return Path(base)
    from openjarvis.core.paths import get_base_dir

    return get_base_dir()


def profile_dir(name: str, base: Optional[Path] = None) -> Path:
    """The directory of profile *name* (it may not exist yet)."""
    return _base(base) / PROFILES_DIRNAME / validate_name(name)


def active_profile() -> str:
    """Name of the profile this process uses, or '' for the shared root."""
    return os.environ.get(PROFILE_ENV, "").strip().lower()


def list_profiles(base: Optional[Path] = None) -> List[Dict[str, object]]:
    root = _base(base) / PROFILES_DIRNAME
    if not root.is_dir():
        return []
    current = active_profile()
    out = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and NAME_RE.match(child.name):
            out.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "active": child.name == current,
                    "has_config": (child / SHARED_CONFIG).exists(),
                    "has_credentials": (child / SHARED_CREDENTIALS).exists(),
                }
            )
    return out


def _seed_persona(path: Path, display_name: str) -> None:
    files = {
        "USER.md": (
            "# User\n\n"
            + (f"- Name: {display_name}\n" if display_name else "- Name:\n")
            + "- Preferences:\n"
        ),
        "MEMORY.md": "# Memory\n",
    }
    for fname, text in files.items():
        target = path / fname
        if not target.exists():
            target.write_text(text, encoding="utf-8")


def create_profile(
    name: str,
    *,
    display_name: str = "",
    copy_config: bool = True,
    copy_credentials: bool = False,
    base: Optional[Path] = None,
) -> Path:
    """Create profile *name*. Optionally inherit the shared config/credentials.

    The shared ``SOUL.md`` is copied too, so the assistant keeps its
    personality while memory, user notes and history start empty.
    """
    from openjarvis.security.file_utils import secure_mkdir

    root = _base(base)
    path = profile_dir(name, root)
    if path.exists():
        raise ProfileError(f"Profile {path.name!r} already exists at {path}")
    secure_mkdir(root / PROFILES_DIRNAME)
    secure_mkdir(path)
    if copy_config and (root / SHARED_CONFIG).is_file():
        # Absolute paths into the shared root (a custom db_path, say) would
        # make the profile write to the shared data, so point them at the
        # profile instead.
        text = (root / SHARED_CONFIG).read_text(encoding="utf-8")
        text = re.sub(
            re.escape(str(root)) + r"(?=[/\\\\\"'])",
            lambda _m: str(path),
            text,
        )
        (path / SHARED_CONFIG).write_text(text, encoding="utf-8")
    if copy_credentials and (root / SHARED_CREDENTIALS).is_file():
        shutil.copy2(root / SHARED_CREDENTIALS, path / SHARED_CREDENTIALS)
        os.chmod(path / SHARED_CREDENTIALS, 0o600)
    if (root / "SOUL.md").is_file():
        shutil.copy2(root / "SOUL.md", path / "SOUL.md")
    _seed_persona(path, display_name.strip())
    return path


def remove_profile(name: str, base: Optional[Path] = None) -> Path:
    """Delete profile *name* and all of its data. Refuses the active profile."""
    path = profile_dir(name, base)
    if not path.is_dir():
        raise ProfileError(f"No profile named {path.name!r}")
    if path.name == active_profile():
        raise ProfileError("Can't remove the profile this process is using.")
    if path.is_symlink():
        raise ProfileError(f"{path} is a link; remove it by hand.")
    shutil.rmtree(path)
    return path


def profile_env(name: str, base: Optional[Path] = None) -> Dict[str, str]:
    """Environment for a child process that should run as profile *name*."""
    path = profile_dir(name, base)
    if not path.is_dir():
        raise ProfileError(
            f"No profile named {path.name!r}. Create it with"
            f" `jarvis profile create {path.name}`."
        )
    env = dict(os.environ)
    env[PROFILE_ENV] = path.name
    return env


__all__ = [
    "PROFILE_ENV",
    "ProfileError",
    "active_profile",
    "create_profile",
    "list_profiles",
    "profile_dir",
    "profile_env",
    "remove_profile",
    "validate_name",
]
