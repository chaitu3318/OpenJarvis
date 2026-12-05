"""Resolve the active persona's SOUL.md / MEMORY.md paths (fork helper)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional


def persona_files(config: Any = None) -> Any:
    """Return the effective :class:`MemoryFilesConfig` (persona-aware)."""
    from openjarvis.core.config import MemoryFilesConfig
    from openjarvis.prompt.builder import SystemPromptBuilder

    if config is None:
        try:
            from openjarvis.core.config import load_config

            config = load_config()
        except Exception:
            config = None
    mf = getattr(config, "memory_files", None) or MemoryFilesConfig()
    return SystemPromptBuilder._resolve_persona(mf)


def memory_md_path(config: Any = None) -> Optional[Path]:
    path = persona_files(config).memory_path
    return Path(path).expanduser() if path else None


def soul_md_path(config: Any = None) -> Optional[Path]:
    path = persona_files(config).soul_path
    return Path(path).expanduser() if path else None
