"""``jarvis skill export``: share a skill without personal data (fork, Scrubber)."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console


@click.command("export")
@click.argument("skill_name")
@click.option(
    "--out",
    "out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output .zip file or directory (default: ./<skill>.zip).",
)
@click.option(
    "--strict",
    is_flag=True,
    help="Refuse to export if any personal data is found, instead of redacting.",
)
def export(skill_name: str, out: Path | None, strict: bool) -> None:
    """Export an installed skill with personal data and secrets scrubbed."""
    from openjarvis.cli.skill_cmd import _get_skill_paths
    from openjarvis.core.events import EventBus
    from openjarvis.security.scrubber import PIIFound, export_skill_dir
    from openjarvis.skills.manager import SkillManager

    console = Console(stderr=True)
    manager = SkillManager(bus=EventBus())
    paths = manager.find_installed_paths(skill_name, roots=_get_skill_paths())
    if not paths:
        console.print(f"[red]Skill '{skill_name}' is not installed.[/red]")
        raise SystemExit(1)
    src = paths[0]
    out = out or Path(f"{src.name}.zip")
    if out.resolve() == src.resolve() or src.resolve() in out.resolve().parents:
        console.print("[red]Output must be outside the skill directory.[/red]")
        raise SystemExit(1)
    try:
        report = export_skill_dir(src, out, strict=strict)
    except PIIFound as exc:
        console.print(f"[red]Not exported: {exc}.[/red]")
        for rel, found in exc.findings.items():
            console.print(
                f"  {rel}: {', '.join(f'{k} x{v}' for k, v in found.items())}"
            )
        raise SystemExit(2)
    console.print(
        f"[green]Exported {len(report.files)} file(s) to {report.output}[/green]"
    )
    if report.findings:
        console.print(f"Redacted {report.total_findings} item(s):")
        for rel, found in report.findings.items():
            console.print(
                f"  {rel}: {', '.join(f'{k} x{v}' for k, v in found.items())}"
            )
    if report.skipped:
        console.print(
            "Left out (binary, hidden, linked or too large to check): "
            + ", ".join(report.skipped)
        )


__all__ = ["export"]
