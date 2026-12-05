"""Register the fork's tools (see FORK_CHANGES.md).

Listed once in ``tools/__init__.py``; new fork tools are imported here so
upstream's module list only ever needs this one entry.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

_FORK_TOOL_MODULES = ("openjarvis.mind.tools", "openjarvis.travel.tools")


def ensure_registered() -> None:
    """Import fork tool modules and re-register their tools if a test (or
    ``ensure_registries_populated``) cleared the registry."""
    for name in _FORK_TOOL_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError as exc:  # pragma: no cover - optional deps
            logger.debug("Fork tool module %s not loaded: %s", name, exc)
            continue
        hook = getattr(module, "ensure_registered", None)
        if hook is not None:
            hook()


ensure_registered()
